"""One-shot ablation: greedy vs beam=4 on dev, using whichever adapter is
currently in adapter_checkpoint/. Prints Macro F1 for each.

NOTE: both beam runs also set no_repeat_ngram_size=3. In transformers this
counts n-grams of the prompt too, and the prompt contains the text
"Final Answer: <one of: ...>", so the expected output is partly forbidden.
The score therefore does not isolate the effect of beam search.

Run from inside classifier/:
  python scripts_run_beam_ablation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from omegaconf import OmegaConf
from sklearn.metrics import f1_score

from src.config import load_config
from src.model_loader import load_for_inference
from src.predict import predict_split
from src.utils import set_seed, setup_logging


def f1_dev(preds_path: Path) -> float:
    preds = pd.read_csv(preds_path)
    gold = pd.read_csv(Path("../data/dev.csv"))[["id", "label"]]
    m = preds.merge(gold, on="id", suffixes=("_pred", "_true"))
    return f1_score(
        m["label_true"], m["label_pred"],
        labels=[0, 1, 2, 3, 4], average="macro", zero_division=0,
    )


def main():
    cfg = load_config("configs/default.yaml", "configs/final.yaml")
    set_seed(cfg.run.seed)
    setup_logging()

    # Load once
    print("Loading model + adapter ...", flush=True)
    model, tokenizer = load_for_inference(cfg)
    print("Loaded.", flush=True)

    out_dir = Path("../runs/beam_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ──────── Beam=4, bs=2 (memory: ~ same as greedy bs=8) ────────
    print("\n=== BEAM=4 (bs=2 to fit memory) ===", flush=True)
    cfg_beam = OmegaConf.merge(cfg, OmegaConf.create({"inference": {
        "num_beams": 4, "length_penalty": 1.0, "no_repeat_ngram_size": 3,
        "batch_size": 2,
    }}))
    beam_path = out_dir / "dev_beam4.csv"
    stats = predict_split(model, tokenizer, cfg_beam, "dev", beam_path)
    print(f"  fallback: {stats['fallback']}/{stats['total']}")
    print(f"  Macro F1: {f1_dev(beam_path):.4f}")

    # ──────── Beam=8, bs=1 (more search, even tighter memory) ────────
    print("\n=== BEAM=8 (bs=1) ===", flush=True)
    cfg_beam8 = OmegaConf.merge(cfg, OmegaConf.create({"inference": {
        "num_beams": 8, "length_penalty": 1.0, "no_repeat_ngram_size": 3,
        "batch_size": 1,
    }}))
    beam8_path = out_dir / "dev_beam8.csv"
    stats = predict_split(model, tokenizer, cfg_beam8, "dev", beam8_path)
    print(f"  fallback: {stats['fallback']}/{stats['total']}")
    print(f"  Macro F1: {f1_dev(beam8_path):.4f}")

    # Reference greedy (already computed in dev_greedy.csv from prior run)
    greedy_existing = out_dir / "dev_greedy.csv"
    if greedy_existing.exists():
        print(f"\n=== GREEDY (cached from prior run) ===")
        print(f"  Macro F1: {f1_dev(greedy_existing):.4f}")

    print("\nDone. Predictions in", out_dir)


if __name__ == "__main__":
    main()
