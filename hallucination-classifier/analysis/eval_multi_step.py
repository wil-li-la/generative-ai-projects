"""Multi-step evaluator: multi-step inference (extract → retrieve → classify)
on the exp_07 adapter. No retraining.

Run from repo root:
  python analysis/eval_multi_step.py
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "classifier"))

import pandas as pd
from sklearn.metrics import classification_report, f1_score

from src.config import load_config
from src.model_loader import load_for_inference
from src.multi_step import predict_split_multistep
from src.utils import set_seed, setup_logging


def f1(pred_path, gold_path):
    p = pd.read_csv(pred_path)
    g = pd.read_csv(gold_path)[["id", "label"]]
    m = p.merge(g, on="id", suffixes=("_pred", "_true"))
    return f1_score(m["label_true"], m["label_pred"],
                    labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)


def main():
    cfg = load_config(
        str(REPO / "classifier/configs/default.yaml"),
        str(REPO / "classifier/configs/final.yaml"),
    )
    cfg.inference.adapter_path = str(REPO / "classifier" / "adapter_checkpoint")
    cfg.data.data_dir = str(REPO / "data")
    cfg.data.cache_dir = str(REPO / "cache")
    cfg.inference.max_new_tokens = 64        # classification stage
    cfg.multistep.enabled = True
    cfg.multistep.extract_max_new_tokens = 96
    set_seed(cfg.run.seed)
    setup_logging()

    print("Loading model + adapter ...", flush=True)
    model, tok = load_for_inference(cfg)
    print("Loaded.", flush=True)

    out_dir = REPO / "runs" / "layer2_dev"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (out_dir / "dev.csv").exists():
        print("\n=== DEV (multi-step) ===", flush=True)
        stats = predict_split_multistep(model, tok, cfg, "dev", out_dir / "dev.csv")
        print(f"  fallback: {stats['fallback']}/{stats['total']}")
        score = f1(out_dir / "dev.csv", REPO / "data/dev.csv")
        print(f"  Macro F1: {score:.4f}")
    else:
        score = f1(out_dir / "dev.csv", REPO / "data/dev.csv")
        print(f"\n=== DEV (cached): Macro F1 {score:.4f} ===", flush=True)

    print("\n=== TEST (multi-step) ===", flush=True)
    stats = predict_split_multistep(model, tok, cfg, "test", out_dir / "test.csv")
    print(f"  fallback: {stats['fallback']}/{stats['total']}")


if __name__ == "__main__":
    main()
