"""Analyze predictions of one experiment run against dev labels.

Usage:
  python analysis/analyze_predictions.py runs/exp_07
  python analysis/analyze_predictions.py --pred runs/exp_07/predictions/dev.csv \
                                         --labels data/dev.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

# Make classifier/src importable.
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "classifier"))

from src.data.prompts import ID_TO_NAME  # noqa: E402
from src.eval import compute_macro_f1, per_class_report  # noqa: E402

_ALL_IDS = sorted(ID_TO_NAME.keys())
_ALL_NAMES = [ID_TO_NAME[i] for i in _ALL_IDS]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "run_dir", nargs="?", default=None,
        help="Path to runs/<exp>; uses runs/<exp>/predictions/dev.csv vs data/dev.csv",
    )
    p.add_argument("--pred", default=None, help="explicit predictions CSV (id,label)")
    p.add_argument("--labels", default="data/dev.csv", help="ground-truth CSV (id,paper_id,text,label)")
    p.add_argument("--top-n", type=int, default=5, help="top-N misclassifications per (true, pred) bucket")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_dir:
        pred_path = Path(args.run_dir) / "predictions" / "dev.csv"
    else:
        if args.pred is None:
            raise SystemExit("Provide either run_dir or --pred")
        pred_path = Path(args.pred)
    labels_path = Path(args.labels)

    preds_df = pd.read_csv(pred_path)
    gold_df = pd.read_csv(labels_path)
    merged = preds_df.merge(gold_df[["id", "text", "label"]], on="id", suffixes=("_pred", "_true"))

    f1 = compute_macro_f1(merged["label_pred"].tolist(), merged["label_true"].tolist())
    print(f"Macro F1: {f1['macro_f1']:.4f}")
    print()
    print(per_class_report(merged["label_pred"].tolist(), merged["label_true"].tolist()))

    cm = confusion_matrix(merged["label_true"], merged["label_pred"], labels=_ALL_IDS)
    print("Confusion matrix (rows=true, cols=pred):")
    header = "          " + " ".join(f"{n[:6]:>7}" for n in _ALL_NAMES)
    print(header)
    for name, row in zip(_ALL_NAMES, cm):
        print(f"{name[:9]:>9} " + " ".join(f"{c:>7}" for c in row))

    print()
    print(f"Top-{args.top_n} misclassifications per (true → pred) bucket:")
    wrong = merged[merged["label_pred"] != merged["label_true"]]
    for true_id in _ALL_IDS:
        for pred_id in _ALL_IDS:
            if true_id == pred_id:
                continue
            bucket = wrong[(wrong["label_true"] == true_id) & (wrong["label_pred"] == pred_id)]
            if bucket.empty:
                continue
            print(f"\n  [{ID_TO_NAME[true_id]} → {ID_TO_NAME[pred_id]}]  (n={len(bucket)})")
            for _, r in bucket.head(args.top_n).iterrows():
                print(f"    id={r['id']}: {r['text']}")


if __name__ == "__main__":
    main()
