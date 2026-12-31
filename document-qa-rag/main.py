"""Document-QA RAG pipeline: chunk, retrieve, rerank, answer, one paper at a time."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from chunking import chunk_document
from embedding import EmbeddingModel
from ollama_client import answer_with_ollama
from query_expansion import expand_query
from reranker import CrossEncoderReranker
from retrieval import retrieve_ranked


DEFAULT_DATASET = "data/public_dataset.json"
DEFAULT_OUTPUT = "predictions.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the document-QA RAG pipeline.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Input dataset JSON path.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output prediction JSON path.")
    parser.add_argument("--limit", type=int, default=None, help="Optional paper count.")
    parser.add_argument("--top-k", type=int, default=1, help="Evidence chunks submitted per paper.")
    parser.add_argument("--generator-k", type=int, default=1, help="Chunks fed to the LLM.")
    parser.add_argument("--candidate-k", type=int, default=30, help="RRF → reranker pool size.")
    parser.add_argument("--rerank-alpha", type=float, default=0.15, help="Cross-encoder weight.")
    parser.add_argument("--chunk-chars", type=int, default=450, help="Chunk target size in characters.")
    parser.add_argument("--chunk-overlap", type=int, default=90, help="Chunk overlap in characters.")
    parser.add_argument(
        "--dynamic-k-threshold",
        type=float,
        default=None,
        help="If set, use per-paper variable K: keep chunks whose normalized "
             "score >= top*threshold (range 0..1). Always keep top-1; cap at --top-k.",
    )
    parser.add_argument("--reranker", dest="use_reranker", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bm25", dest="use_bm25", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--multiquery", dest="use_multiquery", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args(argv)


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    dataset_path = Path(path)
    try:
        with dataset_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"failed to parse dataset {dataset_path}: {exc}") from exc
    except OSError as exc:
        raise OSError(f"failed to read dataset {dataset_path}: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError(f"{dataset_path} must contain a JSON list")
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"dataset item {idx} must be an object")
        for key in ("title", "full_text", "question"):
            if key not in item:
                raise ValueError(f"dataset item {idx} missing key: {key}")
            if not isinstance(item[key], str) or not item[key].strip():
                raise ValueError(
                    f"dataset item {idx} has invalid {key}: expected non-empty string"
                )
    return data


def validate_results(results: list[dict[str, Any]]) -> None:
    if not isinstance(results, list):
        raise ValueError("results must be a list")
    expected_keys = {"title", "answer", "evidence"}
    for idx, item in enumerate(results, start=1):
        actual_keys = set(item.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"result item {idx} must contain title, answer, evidence; "
                f"missing={missing}, extra={extra}"
            )
        if not isinstance(item["title"], str) or not item["title"].strip():
            raise ValueError(f"result item {idx} has invalid title")
        if not isinstance(item["answer"], str) or not item["answer"].strip():
            raise ValueError(f"result item {idx} has invalid answer")
        evidence = item["evidence"]
        if not isinstance(evidence, list) or not 1 <= len(evidence) <= 40:
            raise ValueError(f"result item {idx} evidence length must be 1..40")
        if not all(isinstance(chunk, str) and chunk.strip() for chunk in evidence):
            raise ValueError(f"result item {idx} evidence must be non-empty strings")


def write_results(results: list[dict[str, Any]], output_path: str | Path) -> None:
    validate_results(results)
    path = Path(output_path)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)


def run_pipeline(
    dataset_path: str | Path,
    output_path: str | Path,
    limit: int | None = None,
    *,
    top_k: int = 1,
    generator_k: int = 1,
    candidate_k: int = 30,
    rerank_alpha: float = 0.15,
    chunk_chars: int = 450,
    chunk_overlap: int = 90,
    dynamic_k_threshold: float | None = None,
    use_reranker: bool = True,
    use_bm25: bool = False,
    use_multiquery: bool = False,
) -> list[dict[str, Any]]:
    if top_k <= 0 or top_k > 40:
        raise ValueError("top_k must be in 1..40")
    if generator_k <= 0 or generator_k > top_k:
        raise ValueError("generator_k must be in 1..top_k")
    if candidate_k <= 0 or candidate_k > 200:
        raise ValueError("candidate_k must be in 1..200")
    if candidate_k < top_k:
        # Silently widen so the reranker has at least top_k candidates to choose
        # from; otherwise the submission would be truncated below top_k.
        candidate_k = top_k
    if not 0.0 <= rerank_alpha <= 1.0:
        raise ValueError("rerank_alpha must be in [0, 1]")

    data = load_dataset(dataset_path)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive when provided")
        data = data[:limit]

    embedder = EmbeddingModel()
    reranker = CrossEncoderReranker() if use_reranker else None
    results: list[dict[str, Any]] = []
    total = len(data)
    partial_path = Path(output_path).with_suffix(".partial.json")

    for idx, item in enumerate(data, start=1):
        title = item["title"]
        question = item["question"]
        print(f"[{idx}/{total}] {title}", flush=True)

        chunks = chunk_document(
            item["full_text"],
            target_chars=chunk_chars,
            overlap_chars=chunk_overlap,
        )
        variants = expand_query(question) if use_multiquery else [question]
        if dynamic_k_threshold is not None:
            ranked, scores = retrieve_ranked(
                question,
                chunks,
                embedder,
                reranker,
                candidate_k=candidate_k,
                rerank_alpha=rerank_alpha,
                query_variants=variants,
                use_bm25=use_bm25,
                return_scores=True,
            )
        else:
            ranked = retrieve_ranked(
                question,
                chunks,
                embedder,
                reranker,
                candidate_k=candidate_k,
                rerank_alpha=rerank_alpha,
                query_variants=variants,
                use_bm25=use_bm25,
            )
            scores = None

        if dynamic_k_threshold is not None and ranked and scores:
            top_score = scores[0]
            kept = [ranked[0]]
            cap = min(top_k, len(ranked))
            if top_score > 0:
                for i in range(1, cap):
                    if scores[i] / top_score >= dynamic_k_threshold:
                        kept.append(ranked[i])
                    else:
                        break
            evidence = kept
        else:
            evidence = ranked[:top_k] if ranked else ["No document text available."]
        generator_ctx = evidence[:generator_k]
        answer = answer_with_ollama(title, question, generator_ctx)
        results.append({"title": title, "answer": answer, "evidence": evidence})
        write_results(results, partial_path)

    write_results(results, output_path)
    if partial_path.exists():
        partial_path.unlink()
    return results


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_pipeline(
        dataset_path=args.dataset,
        output_path=args.output,
        limit=args.limit,
        top_k=args.top_k,
        generator_k=args.generator_k,
        candidate_k=args.candidate_k,
        rerank_alpha=args.rerank_alpha,
        chunk_chars=args.chunk_chars,
        chunk_overlap=args.chunk_overlap,
        dynamic_k_threshold=args.dynamic_k_threshold,
        use_reranker=args.use_reranker,
        use_bm25=args.use_bm25,
        use_multiquery=args.use_multiquery,
    )


if __name__ == "__main__":
    main()
