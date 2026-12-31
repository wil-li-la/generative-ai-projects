"""Prefix-prompt evaluator: try several inference prefixes on the exp_07 adapter,
report dev Macro F1 for each. No retraining. ~3-5 min per prefix on dev.

Run from repo root:
  python analysis/eval_prefix_prompts.py
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "classifier"))

import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import classification_report, f1_score

from src.config import load_config
from src.model_loader import load_for_inference
from src.predict import predict_split
from src.utils import set_seed, setup_logging


PREFIXES = {
    "p0_baseline":     "",
    "p1_phrase":       "The suspicious claim in the review is: ",
    "p2_what_wrong":   "What is wrong in the review: ",
    "p3_compare":      "Comparing the review against the evidence:\n- The review claims: ",
    "p4_step":         "Step 1, the specific phrase under suspicion: ",
}


def f1(pred_path, gold_path):
    p = pd.read_csv(pred_path)
    g = pd.read_csv(gold_path)[["id", "label"]]
    m = p.merge(g, on="id", suffixes=("_pred", "_true"))
    return f1_score(m["label_true"], m["label_pred"],
                    labels=[0, 1, 2, 3, 4], average="macro", zero_division=0)


def per_class(pred_path, gold_path):
    p = pd.read_csv(pred_path)
    g = pd.read_csv(gold_path)[["id", "label"]]
    m = p.merge(g, on="id", suffixes=("_pred", "_true"))
    return classification_report(
        m["label_true"], m["label_pred"], labels=[0, 1, 2, 3, 4],
        target_names=["Attribution Failure", "Entity", "Number", "Overgeneralization", "Temporal"],
        zero_division=0,
    )


def main():
    base_cfg = load_config(
        str(REPO / "classifier/configs/default.yaml"),
        str(REPO / "classifier/configs/final.yaml"),
    )
    base_cfg.inference.adapter_path = str(REPO / "classifier" / "adapter_checkpoint")
    base_cfg.data.data_dir = str(REPO / "data")
    base_cfg.data.cache_dir = str(REPO / "cache")
    # Bump max_new_tokens so reasoning + final answer fit
    base_cfg.inference.max_new_tokens = 256
    set_seed(base_cfg.run.seed)
    setup_logging()

    print("Loading model + adapter ...", flush=True)
    model, tok = load_for_inference(base_cfg)
    print("Loaded.\n", flush=True)

    out_root = REPO / "runs" / "layer1_ablation"
    out_root.mkdir(parents=True, exist_ok=True)

    results = {}
    for name, prefix in PREFIXES.items():
        print(f"\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
        print(f"Prefix: {name!r}")
        print(f"  Text: {prefix!r}")
        cfg = OmegaConf.merge(base_cfg, OmegaConf.create({"prompt": {"inference_prefix": prefix}}))
        out_path = out_root / f"{name}_dev.csv"
        stats = predict_split(model, tok, cfg, "dev", out_path)
        score = f1(out_path, REPO / "data/dev.csv")
        results[name] = (score, stats["fallback"])
        print(f"  fallback: {stats['fallback']}/{stats['total']}")
        print(f"  Macro F1: {score:.4f}")

    print("\n\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("SUMMARY (sorted by F1)")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    for name, (score, fb) in sorted(results.items(), key=lambda kv: -kv[1][0]):
        print(f"  {name:18s}  F1={score:.4f}  fallback={fb}")

    best = max(results.items(), key=lambda kv: kv[1][0])
    print(f"\nBest: {best[0]} (F1={best[1][0]:.4f})")
    print(f"Per-class for best:")
    print(per_class(out_root / f"{best[0]}_dev.csv", REPO / "data/dev.csv"))


if __name__ == "__main__":
    main()
