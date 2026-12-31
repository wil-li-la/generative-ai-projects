"""Build the evidence string for a (review, paper) pair.

Modes:
  - retrieval disabled: truncate paper_text to cfg.data.max_evidence_chars
  - retrieval enabled : chunk → (dense | bm25 | hybrid) top-k → optional
                        cross-encoder rerank → optional section boost → join

Heavy imports (sentence_transformers) are deferred so a no-retrieval run never
loads them. Per-paper chunks + embeddings are cached by paper_text hash so we
don't recompute them across the many reviews that reference the same paper
(typical hit rate ~87% on this dataset: 9250 rows / 1182 unique papers).

Variant configuration (all optional, defaults preserve legacy behavior):
  retrieval.method        : 'dense' (default) | 'bm25' | 'hybrid_rrf'
  retrieval.rrf_c         : RRF damping constant (default 60)
  retrieval.chunker       : 'char' (default) | 'sentence'
  retrieval.section_boost : float >= 0; if > 0, score-add a per-section bonus
                            for reviews matching certain topic keywords.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import TYPE_CHECKING

from omegaconf import DictConfig

if TYPE_CHECKING:  # pragma: no cover
    from sentence_transformers import CrossEncoder, SentenceTransformer


# ────────────────────────────────────────────────────────────────────────────
# Chunking
# ────────────────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Sliding-window character chunks. Final chunk may be shorter."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    step = max(1, chunk_size - chunk_overlap)
    chunks = []
    i = 0
    while i < len(text):
        chunks.append(text[i : i + chunk_size])
        if i + chunk_size >= len(text):
            break
        i += step
    return chunks


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


def chunk_sentences(text: str, target_size: int, overlap_sents: int = 1) -> list[str]:
    """Sentence-aware chunking. Group sentences until ~target_size chars then
    overlap the last `overlap_sents` sentences into the next chunk."""
    sents = _SENT_SPLIT_RE.split(text)
    if not sents:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sents:
        if cur and cur_len + len(s) > target_size:
            chunks.append(" ".join(cur).strip())
            # overlap
            cur = cur[-overlap_sents:] if overlap_sents > 0 else []
            cur_len = sum(len(x) + 1 for x in cur)
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        chunks.append(" ".join(cur).strip())
    return [c for c in chunks if c]


# ────────────────────────────────────────────────────────────────────────────
# Section detection
# ────────────────────────────────────────────────────────────────────────────

# Common paper-section header patterns. PDF parsing is lossy; we look for short
# lines that resemble headers.
_SECTION_RE = re.compile(
    r"(?im)^\s*(?:\d+(?:\.\d+)*\s+)?"
    r"(abstract|introduction|related\s+work|background|preliminaries|"
    r"method(?:s|ology)?|approach|model(?:s)?|architecture|experiment(?:s|al)?|"
    r"setup|setting(?:s)?|baseline(?:s)?|dataset(?:s)?|implementation|"
    r"result(?:s)?|analysis|discussion|ablation(?:s)?|"
    r"limitation(?:s)?|conclusion(?:s)?|future\s+work|"
    r"reference(?:s)?|appendix|acknowledgement(?:s)?|acknowledgment(?:s)?)"
    r"\s*$"
)


def _label_chunks_by_section(paper_text: str, chunks: list[str]) -> list[str]:
    """For each chunk, return the most recently encountered section label.

    Walks paper_text once, marking which character offsets begin which section.
    Each chunk's first occurrence in paper_text gives an approx position. Falls
    back to "" when no section header found before that position.
    """
    section_marks: list[tuple[int, str]] = []
    for m in _SECTION_RE.finditer(paper_text):
        section_marks.append((m.start(), m.group(1).lower().strip()))
    if not section_marks:
        return [""] * len(chunks)

    # Map each chunk to a position in paper_text via simple substring search
    # starting from a moving cursor (chunks were built in order, so this is
    # roughly monotonic).
    labels: list[str] = []
    cursor = 0
    for chunk in chunks:
        # Use first 60 chars as a key for robust position lookup.
        key = chunk[: min(60, len(chunk))]
        pos = paper_text.find(key, cursor)
        if pos < 0:
            pos = paper_text.find(key)  # full search fallback
        if pos < 0:
            labels.append("")
            continue
        cursor = pos
        # Find latest section header at or before pos.
        sect = ""
        for off, name in section_marks:
            if off <= pos:
                sect = name
            else:
                break
        labels.append(sect)
    return labels


# Map review-topic keywords → section names whose chunks should be boosted.
_TOPIC_BOOST: list[tuple[re.Pattern, list[str]]] = [
    # Citations / baselines / related work
    (re.compile(r"(?i)\b(baseline|cit(e|ation|ed)|related\s+work|prior\s+work|"
                r"reference|attribut|previous\s+work|earlier\s+work|"
                r"missing\s+(?:reference|citation))"),
     ["related work", "background", "introduction", "baseline", "baselines",
      "references"]),
    # Numerical/experimental results
    (re.compile(r"(?i)\b(\d+\s*(?:%|percent|points?|fps|gb|mb|x)|accuracy|"
                r"f1|score|metric|result|table|figure|outperform|"
                r"benchmark|evaluation)"),
     ["experiments", "experimental", "results", "result", "analysis",
      "ablation", "ablations", "evaluation"]),
    # Methods / architecture
    (re.compile(r"(?i)\b(method|approach|architecture|model|algorithm|"
                r"propose|loss|objective|training|optimi[sz])"),
     ["method", "methods", "methodology", "approach", "model", "models",
      "architecture", "implementation"]),
    # Datasets
    (re.compile(r"(?i)\b(dataset|corpus|data\s+(?:set|used)|training\s+data|"
                r"benchmark)"),
     ["dataset", "datasets", "experiments", "experimental", "setup"]),
    # Limitations / scope
    (re.compile(r"(?i)\b(limit|generaliz|broader|scope|domain|always|never|"
                r"all\s+(?:domain|case|scenario))"),
     ["limitation", "limitations", "discussion", "conclusion", "conclusions"]),
]


def _section_boost_scores(review: str, sections: list[str]) -> "list[float]":
    """Return per-chunk boost in [0, 1] based on review topic matching.

    Sums up to 1.0 across triggered topics; clamped at 1.0.
    """
    review_l = review or ""
    bonus = [0.0] * len(sections)
    matched_secs: set[str] = set()
    for pat, sects in _TOPIC_BOOST:
        if pat.search(review_l):
            matched_secs.update(sects)
    if not matched_secs:
        return bonus
    for i, s in enumerate(sections):
        if s and s in matched_secs:
            bonus[i] = 1.0
    return bonus


# ────────────────────────────────────────────────────────────────────────────
# Encoders & caches
# ────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=4)
def _load_bi_encoder(model_name: str):
    from sentence_transformers import SentenceTransformer

    # Jina embedding/reranker models ship custom modeling code (e.g. the
    # `custom_st` module for jina-embeddings-v3, custom XLM-RoBERTa heads for
    # the rerankers); they require trust_remote_code=True to load. Other ST
    # models accept the kwarg harmlessly.
    return SentenceTransformer(model_name, trust_remote_code=True)


@lru_cache(maxsize=4)
def _load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, trust_remote_code=True)


# Cache of chunk embeddings keyed by (model_name, hash-of-joined-chunks). Many
# reviews share the same paper, so the chunks list and its embeddings are
# identical across them — caching saves ~87% of bi-encoder calls.
_CHUNK_EMBED_CACHE: dict = {}
_BM25_CACHE: dict = {}
_CHUNKS_CACHE: dict = {}
_SECTION_LABEL_CACHE: dict = {}


def _chunks_key(chunks: list[str]) -> str:
    return hashlib.md5(
        "\x00".join(chunks).encode("utf-8", errors="replace")
    ).hexdigest()


def _bi_encoder_scores(review: str, chunks: list[str], model: str):
    """Return raw cosine similarity scores for query vs each chunk.

    Chunk embeddings are cached by (model, chunks-hash).

    Jina-embeddings-v3 uses task-specific LoRA adapters: queries should be
    encoded with `task="retrieval.query"` and passages with
    `task="retrieval.passage"`. Without those, the default adapter is used and
    retrieval quality drops noticeably. Other ST models (MiniLM, BGE, mxbai,
    EmbeddingGemma) take no `task=` argument.
    """
    import numpy as np

    enc = _load_bi_encoder(model)
    encode_kwargs: dict = {"normalize_embeddings": True}
    if "jina-embeddings-v3" in model:
        encode_kwargs_q = dict(encode_kwargs, task="retrieval.query")
        encode_kwargs_p = dict(encode_kwargs, task="retrieval.passage")
    else:
        encode_kwargs_q = encode_kwargs
        encode_kwargs_p = encode_kwargs
    qv = enc.encode([review], **encode_kwargs_q)
    cache_key = (model, _chunks_key(chunks))
    cv = _CHUNK_EMBED_CACHE.get(cache_key)
    if cv is None:
        cv = enc.encode(chunks, **encode_kwargs_p)
        _CHUNK_EMBED_CACHE[cache_key] = cv
    return (qv @ cv.T).flatten()


def _bi_encoder_top_k(
    review: str, chunks: list[str], k: int, model: str
) -> list[str]:
    """Top-k chunks by query–chunk cosine similarity (legacy API)."""
    import numpy as np

    scores = _bi_encoder_scores(review, chunks, model)
    order = np.argsort(-scores)[:k]
    return [chunks[i] for i in order]


def _cross_encoder_rerank(
    review: str, chunks: list[str], k: int, model: str
) -> list[str]:
    import numpy as np

    enc = _load_cross_encoder(model)
    pairs = [(review, c) for c in chunks]
    scores = enc.predict(pairs)
    order = np.argsort(-np.asarray(scores))[:k]
    return [chunks[i] for i in order]


# ─── BM25 ───────────────────────────────────────────────────────────────────

# Token regex: captures alphanumeric words (e.g. "BERT-base", "GPT-4",
# "ResNet50"), hyphenated terms ("state-of-the-art"), and standalone numbers
# with optional percent. Requires alphanumeric end so trailing hyphens
# (e.g. "gpt-") aren't carried into the token.
_TOKEN_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9\-_]*[A-Za-z0-9]"
    r"|\d+(?:\.\d+)?%?"
)

# A small generic English stopword list. Removed BEFORE indexing/scoring so
# BM25's IDF doesn't waste capacity on ultra-frequent tokens that contribute
# nothing to disambiguation in this domain. Kept short to avoid filtering
# domain-meaningful function words.
_STOPWORDS: set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "of", "in", "on",
    "at", "to", "for", "with", "by", "from", "as", "is", "are", "was",
    "were", "be", "been", "being", "do", "does", "did", "this", "that",
    "these", "those", "it", "its", "he", "she", "they", "we", "you", "i",
    "his", "her", "their", "our", "your", "have", "has", "had", "not",
    "can", "could", "would", "should", "may", "might", "must", "will",
    "than", "so", "such",
}


def _tokenize(s: str) -> list[str]:
    out: list[str] = []
    for t in _TOKEN_RE.findall(s):
        tl = t.lower()
        if len(tl) < 2 or tl in _STOPWORDS:
            continue
        out.append(tl)
    return out


def _get_bm25(chunks: list[str]):
    from rank_bm25 import BM25Okapi

    key = _chunks_key(chunks)
    cached = _BM25_CACHE.get(key)
    if cached is not None:
        return cached
    tokenized = [_tokenize(c) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    _BM25_CACHE[key] = bm25
    return bm25


def _bm25_scores(review: str, chunks: list[str]):
    bm25 = _get_bm25(chunks)
    return bm25.get_scores(_tokenize(review))


# ─── Hybrid retrieval ────────────────────────────────────────────────────────

def _rrf_fuse(
    review: str,
    chunks: list[str],
    bi_model: str,
    k: int,
    rrf_c: int = 60,
    section_labels: list[str] | None = None,
    section_boost: float = 0.0,
):
    """Reciprocal Rank Fusion over dense and BM25 rankings.

    Optionally adds a section boost to the fused score for chunks whose section
    label matches the review's topic.
    """
    import numpy as np

    dense_scores = _bi_encoder_scores(review, chunks, bi_model)
    bm25_scores = _bm25_scores(review, chunks)

    dense_rank = np.argsort(-dense_scores)
    bm25_rank = np.argsort(-bm25_scores)

    n = len(chunks)
    rrf = np.zeros(n, dtype=np.float64)
    for r, i in enumerate(dense_rank):
        rrf[i] += 1.0 / (rrf_c + r)
    for r, i in enumerate(bm25_rank):
        rrf[i] += 1.0 / (rrf_c + r)

    if section_boost > 0 and section_labels is not None:
        bonus = _section_boost_scores(review, section_labels)
        # bonus is in [0,1]; scale to typical RRF score magnitude (~1/rrf_c).
        for i, b in enumerate(bonus):
            rrf[i] += section_boost * b * (1.0 / rrf_c)

    order = np.argsort(-rrf)[:k]
    return [chunks[i] for i in order]


# ────────────────────────────────────────────────────────────────────────────
# Public API
# ────────────────────────────────────────────────────────────────────────────

def _cfg_get(cfg, key: str, default):
    """Safe nested cfg getter."""
    try:
        v = cfg.retrieval.get(key, default) if hasattr(cfg.retrieval, "get") else getattr(cfg.retrieval, key, default)
    except Exception:
        v = default
    return v if v is not None else default


def build(
    review: str,
    paper_text: str,
    cfg: DictConfig,
    query: str | None = None,
) -> str:
    """Return the evidence string to feed the LLM alongside the review sentence.

    `query` overrides the retrieval query (defaults to `review`).
    """
    if not cfg.retrieval.enabled:
        return paper_text[: cfg.data.max_evidence_chars]

    q = query if query else review

    # ── chunking ────────────────────────────────────────────────────────────
    chunker = _cfg_get(cfg, "chunker", "char")
    chunks_key = (chunker, cfg.retrieval.chunk_size, cfg.retrieval.chunk_overlap, hash(paper_text))
    chunks = _CHUNKS_CACHE.get(chunks_key)
    if chunks is None:
        if chunker == "sentence":
            chunks = chunk_sentences(
                paper_text,
                target_size=cfg.retrieval.chunk_size,
                overlap_sents=1,
            )
        else:
            chunks = chunk_text(
                paper_text,
                chunk_size=cfg.retrieval.chunk_size,
                chunk_overlap=cfg.retrieval.chunk_overlap,
            )
        _CHUNKS_CACHE[chunks_key] = chunks

    if not chunks:
        return paper_text[: cfg.data.max_evidence_chars]

    # ── section labels (computed lazily once per paper) ─────────────────────
    section_boost = float(_cfg_get(cfg, "section_boost", 0.0))
    section_labels: list[str] | None = None
    if section_boost > 0:
        sl_key = (chunks_key, "sections")
        section_labels = _SECTION_LABEL_CACHE.get(sl_key)
        if section_labels is None:
            section_labels = _label_chunks_by_section(paper_text, chunks)
            _SECTION_LABEL_CACHE[sl_key] = section_labels

    # ── retrieval method dispatch ───────────────────────────────────────────
    method = _cfg_get(cfg, "method", "dense")
    rrf_c = int(_cfg_get(cfg, "rrf_c", 60))

    if method == "bm25":
        import numpy as np
        scores = _bm25_scores(q, chunks)
        if section_boost > 0 and section_labels is not None:
            bonus = _section_boost_scores(q, section_labels)
            scores = scores + section_boost * np.asarray(bonus) * (scores.max() if scores.size else 1.0)
        order = np.argsort(-np.asarray(scores))[: cfg.retrieval.k]
        top = [chunks[i] for i in order]
    elif method == "hybrid_rrf":
        top = _rrf_fuse(
            q, chunks,
            bi_model=cfg.retrieval.bi_encoder,
            k=cfg.retrieval.k,
            rrf_c=rrf_c,
            section_labels=section_labels,
            section_boost=section_boost,
        )
    else:  # dense (default)
        if section_boost > 0 and section_labels is not None:
            import numpy as np
            scores = _bi_encoder_scores(q, chunks, cfg.retrieval.bi_encoder)
            bonus = _section_boost_scores(q, section_labels)
            scores = scores + section_boost * np.asarray(bonus) * 0.1
            order = np.argsort(-scores)[: cfg.retrieval.k]
            top = [chunks[i] for i in order]
        else:
            top = _bi_encoder_top_k(
                q, chunks, k=cfg.retrieval.k, model=cfg.retrieval.bi_encoder
            )

    # ── cross-encoder rerank ────────────────────────────────────────────────
    if cfg.retrieval.use_reranker:
        top = _cross_encoder_rerank(
            q, top,
            k=cfg.retrieval.rerank_k,
            model=cfg.retrieval.cross_encoder,
        )
    return "\n\n".join(top)
