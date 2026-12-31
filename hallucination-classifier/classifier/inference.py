"""Inference entry point: load adapter, generate predictions, write submission CSV.

Uses standard transformers (not unsloth) because unsloth has a state-pollution
bug in batched generation. See src/model_loader.py for context.

Usage:
  python inference.py                              # uses configs/final.yaml if present, else default.yaml
  python inference.py --config configs/exp_X.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import DictConfig

# Make `src` importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare_data import prepare_split
from src.config import load_config
from src.data import artifacts
from src.model_loader import load_for_inference
from src.predict import predict_split
from src.utils import set_seed, setup_logging


def _pick_default_config() -> str | None:
    final = Path("configs/final.yaml")
    return str(final) if final.exists() else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("override", nargs="*", help="dotlist overrides like inference.batch_size=8")
    return p.parse_args()


def main(cfg: DictConfig | None = None) -> None:
    if cfg is None:
        args = parse_args()
        cfg_path = args.config or _pick_default_config()
        cfg = load_config("configs/default.yaml", cfg_path, args.override)

    set_seed(cfg.run.seed)
    setup_logging()

    if artifacts.load_row_evidence(cfg, "test") is None:
        prepare_split(cfg, "test", overwrite=False)

    model, tokenizer = load_for_inference(cfg)

    out_path = Path(cfg.inference.prediction_out)
    stats = predict_split(model, tokenizer, cfg, split="test", out_path=out_path)
    print(f"Wrote {stats['total']} predictions to {out_path} "
          f"({stats['fallback']} used id-0 fallback)")


if __name__ == "__main__":
    main()
