from omegaconf import OmegaConf

from src.data.evidence import build


def test_no_retrieval_returns_truncated_text():
    cfg = OmegaConf.create(
        {
            "data": {"max_evidence_chars": 100},
            "retrieval": {"enabled": False},
        }
    )
    paper = "x" * 500
    out = build(review="anything", paper_text=paper, cfg=cfg)
    assert len(out) == 100
    assert out == "x" * 100


def test_no_retrieval_returns_full_when_short():
    cfg = OmegaConf.create(
        {
            "data": {"max_evidence_chars": 1000},
            "retrieval": {"enabled": False},
        }
    )
    paper = "short paper"
    out = build(review="anything", paper_text=paper, cfg=cfg)
    assert out == "short paper"


import pytest


@pytest.fixture
def fake_paper():
    return "\n".join(
        [
            "Section 1: Introduction. We propose a method for X.",
            "Section 2: Methods. We use a neural network with 12 layers.",
            "Section 3: Results. Accuracy was 87.3% on benchmark Y.",
            "Section 4: Discussion. The 12-layer choice was empirical.",
            "Section 5: Conclusion. Future work includes Z.",
        ]
    )


def test_chunk_text_yields_overlapping_chunks():
    from src.data.evidence import chunk_text

    text = "abcdefghij" * 10  # 100 chars
    chunks = chunk_text(text, chunk_size=20, chunk_overlap=5)
    # chunks of 20 chars stepping by 15 → starts at 0,15,30,...
    assert chunks[0] == "abcdefghij" + "abcdefghij"
    assert len(chunks) >= 5
    assert all(len(c) <= 20 for c in chunks)


def test_chunk_sentences_keeps_sentence_boundaries():
    from src.data.evidence import chunk_sentences

    text = "First sentence. Second sentence is longer. Third sentence."
    chunks = chunk_sentences(text, target_size=32, overlap_sents=0)
    assert chunks == [
        "First sentence.",
        "Second sentence is longer.",
        "Third sentence.",
    ]


def test_bm25_retrieval_selects_lexical_match_without_dense_model():
    import src.data.evidence as ev

    cfg = OmegaConf.create(
        {
            "data": {"max_evidence_chars": 1000},
            "retrieval": {
                "enabled": True,
                "method": "bm25",
                "k": 1,
                "use_reranker": False,
                "rerank_k": 1,
                "bi_encoder": "unused",
                "cross_encoder": "unused",
                "chunk_size": 80,
                "chunk_overlap": 0,
            },
        }
    )
    paper = "alpha beta gamma. " * 8 + "rareterm appears in this result section."
    out = ev.build(review="rareterm", paper_text=paper, cfg=cfg)
    assert "rareterm appears" in out


def test_section_boost_scores_targets_results_for_metric_review():
    import src.data.evidence as ev

    scores = ev._section_boost_scores(
        "The review claims an accuracy of 87.3%.",
        ["introduction", "results", "method"],
    )
    assert scores == [0.0, 1.0, 0.0]


def test_retrieval_returns_top_k_chunks(fake_paper, monkeypatch):
    """Retrieval-on path: stub the bi-encoder to return deterministic scores."""
    import src.data.evidence as ev

    # Stub: score = position of "Results" mention; chunk containing 'Results' wins.
    def fake_top_k(review, chunks, k, model):
        scored = [(c, 1.0 if "Results" in c else 0.0) for c in chunks]
        scored.sort(key=lambda x: -x[1])
        return [c for c, _ in scored[:k]]

    monkeypatch.setattr(ev, "_bi_encoder_top_k", fake_top_k)

    cfg = OmegaConf.create(
        {
            "data": {"max_evidence_chars": 1000},
            "retrieval": {
                "enabled": True,
                "k": 1,
                "use_reranker": False,
                "rerank_k": 1,
                "bi_encoder": "stub",
                "cross_encoder": "stub",
                "chunk_size": 80,
                "chunk_overlap": 10,
            },
        }
    )
    out = ev.build(review="What was the accuracy?", paper_text=fake_paper, cfg=cfg)
    assert "Results" in out


def test_retrieval_falls_back_when_paper_text_empty(monkeypatch):
    """Regression: scanned-only PDFs parse to empty text and chunk_text returns
    []. Build must not crash; it should fall back to truncated raw."""
    import src.data.evidence as ev

    called = {"bi": False}

    def fake_top_k(*args, **kwargs):
        called["bi"] = True
        return []

    monkeypatch.setattr(ev, "_bi_encoder_top_k", fake_top_k)

    cfg = OmegaConf.create(
        {
            "data": {"max_evidence_chars": 500},
            "retrieval": {
                "enabled": True,
                "k": 5,
                "use_reranker": False,
                "rerank_k": 1,
                "bi_encoder": "stub",
                "cross_encoder": "stub",
                "chunk_size": 80,
                "chunk_overlap": 10,
            },
        }
    )
    out = ev.build(review="anything", paper_text="", cfg=cfg)
    assert out == ""  # truncated empty stays empty
    assert called["bi"] is False  # short-circuited before any model call


def test_retrieval_with_reranker_calls_both(fake_paper, monkeypatch):
    import src.data.evidence as ev

    calls = {"bi": 0, "cross": 0}

    def fake_top_k(review, chunks, k, model):
        calls["bi"] += 1
        return chunks[:k]

    def fake_rerank(review, chunks, k, model):
        calls["cross"] += 1
        return chunks[:k]

    monkeypatch.setattr(ev, "_bi_encoder_top_k", fake_top_k)
    monkeypatch.setattr(ev, "_cross_encoder_rerank", fake_rerank)

    cfg = OmegaConf.create(
        {
            "data": {"max_evidence_chars": 1000},
            "retrieval": {
                "enabled": True,
                "k": 3,
                "use_reranker": True,
                "rerank_k": 1,
                "bi_encoder": "stub",
                "cross_encoder": "stub",
                "chunk_size": 80,
                "chunk_overlap": 10,
            },
        }
    )
    ev.build(review="q", paper_text=fake_paper, cfg=cfg)
    assert calls["bi"] == 1
    assert calls["cross"] == 1
