"""Run multiple retrieval variants on dev with a single model load.

Each variant tweaks only `cfg.retrieval.*` and re-runs predict_split on dev.
Macro F1 + per-class report are printed for each. Predictions are written to
runs/retrieval_variants/<name>/dev.csv.

Designed to be re-runnable: skip variants whose dev.csv already exists unless
--force is passed.

Usage:
  python run_retrieval_variants.py
  python run_retrieval_variants.py --variants A,B,baseline
  python run_retrieval_variants.py --force
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "classifier"))

import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import classification_report, f1_score

from src.config import load_config
from src.model_loader import load_for_inference
from src.predict import predict_split
from src.utils import set_seed, setup_logging


def f1(pred_path: Path, gold_path: Path) -> float:
    p = pd.read_csv(pred_path)
    g = pd.read_csv(gold_path)[["id", "label"]]
    m = p.merge(g, on="id", suffixes=("_pred", "_true"))
    return f1_score(
        m["label_true"], m["label_pred"],
        labels=[0, 1, 2, 3, 4], average="macro", zero_division=0,
    )


def per_class(pred_path: Path, gold_path: Path) -> str:
    p = pd.read_csv(pred_path)
    g = pd.read_csv(gold_path)[["id", "label"]]
    m = p.merge(g, on="id", suffixes=("_pred", "_true"))
    return classification_report(
        m["label_true"], m["label_pred"], labels=[0, 1, 2, 3, 4],
        target_names=["Attribution Failure", "Entity", "Number",
                      "Overgeneralization", "Temporal"],
        zero_division=0,
    )


# Variants override sub-fields of cfg.retrieval (and optionally other stages).
# Each variant returns a list of (dotpath, value) overrides applied via
# OmegaConf.merge.
VARIANTS: dict[str, dict] = {
    "baseline": {
        # exp_07 retrieval (sanity check the harness reproduces 0.5937)
        "retrieval.enabled": True,
        "retrieval.method": "dense",
        "retrieval.k": 10,
        "retrieval.use_reranker": True,
        "retrieval.rerank_k": 5,
        "retrieval.chunk_size": 512,
        "retrieval.chunk_overlap": 64,
        "retrieval.chunker": "char",
        "retrieval.section_boost": 0.0,
    },
    "A_hybrid_rrf": {
        # BM25 + dense fused via RRF, then cross-encoder rerank to 5
        "retrieval.enabled": True,
        "retrieval.method": "hybrid_rrf",
        "retrieval.k": 20,
        "retrieval.use_reranker": True,
        "retrieval.rerank_k": 5,
        "retrieval.chunk_size": 512,
        "retrieval.chunk_overlap": 64,
        "retrieval.chunker": "char",
        "retrieval.section_boost": 0.0,
        "retrieval.rrf_c": 60,
    },
    "B_section_boost": {
        # dense + section-aware boost, then rerank
        "retrieval.enabled": True,
        "retrieval.method": "dense",
        "retrieval.k": 20,
        "retrieval.use_reranker": True,
        "retrieval.rerank_k": 5,
        "retrieval.chunk_size": 512,
        "retrieval.chunk_overlap": 64,
        "retrieval.chunker": "char",
        "retrieval.section_boost": 1.0,
    },
    "C_sentence_chunks": {
        # sentence-level chunks (target ~400 chars), dense + rerank
        "retrieval.enabled": True,
        "retrieval.method": "dense",
        "retrieval.k": 20,
        "retrieval.use_reranker": True,
        "retrieval.rerank_k": 5,
        "retrieval.chunk_size": 400,
        "retrieval.chunk_overlap": 0,
        "retrieval.chunker": "sentence",
        "retrieval.section_boost": 0.0,
    },
    "D_hybrid_section": {
        # BM25 + dense via RRF + section boost, then rerank to 5
        "retrieval.enabled": True,
        "retrieval.method": "hybrid_rrf",
        "retrieval.k": 20,
        "retrieval.use_reranker": True,
        "retrieval.rerank_k": 5,
        "retrieval.chunk_size": 512,
        "retrieval.chunk_overlap": 64,
        "retrieval.chunker": "char",
        "retrieval.section_boost": 1.0,
        "retrieval.rrf_c": 60,
    },
    "R1_bge_rerank": {
        # B_section_boost retrieval, only the reranker is upgraded.
        # Isolates the cross-encoder's contribution.
        "retrieval.enabled": True,
        "retrieval.method": "dense",
        "retrieval.k": 20,
        "retrieval.use_reranker": True,
        "retrieval.rerank_k": 5,
        "retrieval.chunk_size": 512,
        "retrieval.chunk_overlap": 64,
        "retrieval.chunker": "char",
        "retrieval.section_boost": 1.0,
        "retrieval.cross_encoder": "BAAI/bge-reranker-v2-m3",
    },
    "E_bge_strong": {
        # Both bi-encoder and reranker upgraded to BGE.
        "retrieval.enabled": True,
        "retrieval.method": "dense",
        "retrieval.k": 20,
        "retrieval.use_reranker": True,
        "retrieval.rerank_k": 5,
        "retrieval.chunk_size": 512,
        "retrieval.chunk_overlap": 64,
        "retrieval.chunker": "char",
        "retrieval.section_boost": 1.0,
        "retrieval.bi_encoder": "BAAI/bge-large-en-v1.5",
        "retrieval.cross_encoder": "BAAI/bge-reranker-v2-m3",
    },
    "F_gemma_strong": {
        # EmbeddingGemma bi-encoder + BGE reranker.
        "retrieval.enabled": True,
        "retrieval.method": "dense",
        "retrieval.k": 20,
        "retrieval.use_reranker": True,
        "retrieval.rerank_k": 5,
        "retrieval.chunk_size": 512,
        "retrieval.chunk_overlap": 64,
        "retrieval.chunker": "char",
        "retrieval.section_boost": 1.0,
        "retrieval.bi_encoder": "google/embeddinggemma-300m",
        "retrieval.cross_encoder": "BAAI/bge-reranker-v2-m3",
    },
}


def apply_overrides(cfg, overrides: dict):
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist(
        [f"{k}={v}" for k, v in overrides.items()]
    ))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default="classifier/configs/final.yaml",
        help="experiment config to merge with classifier/configs/default.yaml",
    )
    ap.add_argument(
        "--adapter-path",
        default="classifier/adapter_checkpoint",
        help="LoRA adapter directory to evaluate",
    )
    ap.add_argument(
        "--out-root",
        default="runs/retrieval_variants",
        help="directory under which variant prediction folders are written",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="override inference batch size",
    )
    ap.add_argument("--variants", default=",".join(VARIANTS.keys()),
                    help="comma-separated variant names")
    ap.add_argument("--force", action="store_true",
                    help="re-run variants even if predictions cached")
    ap.add_argument("--split", default="dev",
                    help="split to evaluate (dev or test)")
    return ap.parse_args(argv)


def _resolve_repo_path(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def main():
    args = parse_args()

    cfg = load_config(
        str(REPO / "classifier/configs/default.yaml"),
        str(_resolve_repo_path(args.config)),
    )
    cfg.inference.adapter_path = str(_resolve_repo_path(args.adapter_path))
    cfg.data.data_dir = str(REPO / "data")
    cfg.data.cache_dir = str(REPO / "cache")
    if args.batch_size is not None:
        cfg.inference.batch_size = args.batch_size
    set_seed(cfg.run.seed)
    setup_logging()

    print("Loading model + adapter ...", flush=True)
    t0 = time.time()
    model, tok = load_for_inference(cfg)
    print(f"  loaded in {time.time() - t0:.1f}s", flush=True)

    out_root = _resolve_repo_path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    summary: list[dict] = []
    selected = [v.strip() for v in args.variants.split(",") if v.strip()]
    gold = REPO / "data" / f"{args.split}.csv"

    for name in selected:
        if name not in VARIANTS:
            print(f"!! unknown variant: {name}; skipping")
            continue
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_csv = out_dir / f"{args.split}.csv"

        if out_csv.exists() and not args.force:
            print(f"\n=== {name} (cached) ===", flush=True)
            score = f1(out_csv, gold) if args.split == "dev" else float("nan")
            summary.append({"variant": name, "f1": score, "fallback": -1})
            print(f"  cached Macro F1: {score:.4f}")
            continue

        print(f"\n=== {name} ===", flush=True)
        v_cfg = apply_overrides(cfg, VARIANTS[name])
        print(f"  retrieval cfg: {OmegaConf.to_container(v_cfg.retrieval)}")
        t1 = time.time()
        stats = predict_split(model, tok, v_cfg, args.split, out_csv)
        elapsed = time.time() - t1
        print(f"  inference: {elapsed:.1f}s, fallback {stats['fallback']}/{stats['total']}")
        if args.split == "dev":
            score = f1(out_csv, gold)
            print(f"  Macro F1: {score:.4f}")
            print(per_class(out_csv, gold))
            summary.append({
                "variant": name, "f1": score, "fallback": stats["fallback"],
                "total": stats["total"], "elapsed_s": round(elapsed, 1),
            })
        else:
            summary.append({
                "variant": name, "f1": float("nan"),
                "fallback": stats["fallback"], "total": stats["total"],
                "elapsed_s": round(elapsed, 1),
            })

    print("\n────────── SUMMARY ──────────", flush=True)
    print(f"{'variant':24s} {'F1':>7s} {'fallback':>10s}")
    for s in summary:
        f1str = f"{s['f1']:.4f}" if s['f1'] == s['f1'] else "  n/a "
        fb = s.get("fallback", "?")
        print(f"{s['variant']:24s} {f1str:>7s} {str(fb):>10s}")
    print("Baseline (exp_07): 0.5937. Threshold to commit: 0.6137 (+0.020).")


if __name__ == "__main__":
    main()
