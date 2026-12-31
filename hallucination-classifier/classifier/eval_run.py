"""Run generation-based dev evaluation for a saved adapter."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Make `src` importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_data import prepare_split
from src.config import load_config
from src.data import artifacts
from src.eval import compute_macro_f1, per_class_report
from src.model_loader import load_for_inference
from src.predict import predict_split
from src.utils import set_seed, setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--split", default="dev", choices=["dev"])
    p.add_argument("--out", default=None)
    p.add_argument("override", nargs="*", help="dotlist overrides like inference.batch_size=4")
    return p.parse_args()


def write_eval_summary(pred_path: str | Path, gold_path: str | Path, out_path: str | Path) -> dict[str, float]:
    pred_df = pd.read_csv(pred_path)
    gold_df = pd.read_csv(gold_path)
    merged = gold_df[["id", "label"]].merge(
        pred_df[["id", "label"]],
        on="id",
        suffixes=("_gold", "_pred"),
        validate="one_to_one",
    )
    if len(merged) != len(gold_df):
        raise RuntimeError(
            f"eval summary row mismatch: gold={len(gold_df)} merged={len(merged)}"
        )

    labels = merged["label_gold"].astype(int).tolist()
    preds = merged["label_pred"].astype(int).tolist()
    stats = compute_macro_f1(preds, labels)
    report = per_class_report(preds, labels)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        f"Macro F1: {stats['macro_f1']:.4f}\n\n{report}\n",
        encoding="utf-8",
    )
    return stats


def main() -> None:
    args = parse_args()
    cfg = load_config("configs/default.yaml", args.config, args.override)
    set_seed(cfg.run.seed)
    setup_logging()

    if artifacts.load_row_evidence(cfg, args.split) is None:
        prepare_split(cfg, args.split, overwrite=False)

    model, tokenizer = load_for_inference(cfg)
    out_path = (
        Path(args.out)
        if args.out is not None
        else Path(cfg.run.output_dir) / "predictions" / f"{args.split}.csv"
    )
    predict_split(model, tokenizer, cfg, split=args.split, out_path=out_path)
    summary_path = out_path.with_suffix(".summary.txt")
    stats = write_eval_summary(
        out_path,
        Path(cfg.data.data_dir) / f"{args.split}.csv",
        summary_path,
    )
    print(f"Macro F1: {stats['macro_f1']:.4f}")
    print(f"Wrote summary to {summary_path}")


if __name__ == "__main__":
    main()
