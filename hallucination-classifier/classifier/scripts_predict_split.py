"""Standalone predict-one-split helper — invoked as a subprocess from train.py.

Why a subprocess: `unsloth` monkeypatches Qwen2Attention at module-load time.
`del + gc + empty_cache` does NOT undo that patch, so a vanilla transformers
model loaded in the same process crashes with `'Qwen2Attention' has no
attribute 'apply_qkv'` during forward. A fresh Python interpreter where
unsloth was never imported cleanly avoids this.

Usage (from inside classifier/):
  python scripts_predict_split.py --config <yaml> --split dev --out path/to/dev.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config
from src.model_loader import load_for_inference
from src.predict import predict_split
from src.utils import set_seed, setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Resolved YAML to load")
    p.add_argument("--split", required=True, choices=("dev", "test"))
    p.add_argument("--out", required=True, help="Predictions CSV path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.run.seed)
    setup_logging()
    model, tokenizer = load_for_inference(cfg)
    stats = predict_split(model, tokenizer, cfg, args.split, Path(args.out))
    print(f"[{args.split}] wrote {stats['total']} predictions to {args.out} "
          f"({stats['fallback']} used id-0 fallback)")


if __name__ == "__main__":
    main()
