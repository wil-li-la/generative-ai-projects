"""Shared inference logic used by both train.py (post-train predict) and inference.py.

Centralises:
  - left-padding for batched generation (causal LMs are broken with right-padding)
  - prompt-strip + lenient label parse + fallback counting
  - id,label CSV output matching sample_submission schema

Both entry points must call predict_split rather than rolling their own loop.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig

from src.data import dataset as dataset_mod
from src.data.prompts import parse_label_strict

_log = logging.getLogger(__name__)


def predict_split(
    model,
    tokenizer,
    cfg: DictConfig,
    split: str,
    out_path: str | Path,
) -> dict[str, int]:
    """Run greedy generation across `<data_dir>/<split>.csv` and write `id,label` CSV.

    Returns a small stats dict (`{"total": int, "fallback": int}`) so callers can
    log how often `parse_label_strict` returned None and we defaulted to id 0.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Causal-LM batched generation requires left-padding so that new tokens
    # appear contiguously after each prompt rather than after a chunk of pads.
    tokenizer.padding_side = "left"
    # If we ever truncate, drop tokens from the START of the prompt — keeps the
    # `<|im_start|>assistant\n` generation cue at the end of the sequence intact.
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # for_inference=True ensures dev/train rows don't bake their gold label into
    # the prompt; the prompt ends with the assistant generation cue so the model
    # has somewhere to continue.
    ds = dataset_mod.build_dataset(cfg, split, tokenizer, for_inference=True)
    df = pd.read_csv(Path(cfg.data.data_dir) / f"{split}.csv")
    # Defense against silent row mis-pairing between dataset and CSV (e.g. if a
    # future filter ever drops rows in build_dataset). Crash early with a clear
    # message rather than write a corrupted submission CSV.
    if len(ds) != len(df):
        raise RuntimeError(
            f"predict_split[{split}]: dataset ({len(ds)}) and CSV ({len(df)}) "
            f"row counts differ; predictions would mis-pair to ids."
        )

    pred_ids: list[int] = []
    raw_outputs: list[str] = []
    is_fallback: list[bool] = []
    bs = cfg.inference.batch_size
    total = len(ds)

    for start in range(0, total, bs):
        batch = ds[start : start + bs]
        encoded = tokenizer(
            batch["text"],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=cfg.model.max_seq_length,
        ).to(model.device)
        with torch.inference_mode():
            num_beams = cfg.inference.get("num_beams", 1)
            out_ids = model.generate(
                **encoded,
                max_new_tokens=cfg.inference.max_new_tokens,
                do_sample=cfg.inference.do_sample,
                temperature=cfg.inference.temperature,
                pad_token_id=tokenizer.pad_token_id,
                num_beams=num_beams,
                length_penalty=cfg.inference.get("length_penalty", 1.0),
                no_repeat_ngram_size=cfg.inference.get("no_repeat_ngram_size", 0),
                early_stopping=num_beams > 1,
            )
        prompt_lens = encoded["input_ids"].shape[1]
        gen_only = out_ids[:, prompt_lens:]
        decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)
        for s in decoded:
            raw_outputs.append(s)
            label = parse_label_strict(s)
            if label is None:
                is_fallback.append(True)
                pred_ids.append(0)
            else:
                is_fallback.append(False)
                pred_ids.append(label)

    fallback_count = sum(is_fallback)
    if fallback_count:
        _log.warning(
            "predict_split[%s]: %d/%d generations did not contain a class name; "
            "defaulted to id 0 (Attribution Failure). This inflates AF predictions.",
            split, fallback_count, total,
        )

    # Submission CSV (id, label only — matches sample_submission.csv schema).
    pd.DataFrame({"id": df["id"], "label": pred_ids}).to_csv(out_path, index=False)

    # Side-channel raw output capture for human review. Same dir as predictions
    # CSV, suffix `.raw.csv`. Carries id, the full generated string, the parsed
    # label, and a flag for fallbacks so misparses are easy to filter.
    raw_path = out_path.with_suffix(".raw.csv")
    pd.DataFrame(
        {
            "id": df["id"],
            "raw_generated": raw_outputs,
            "parsed_label": pred_ids,
            "is_fallback": is_fallback,
        }
    ).to_csv(raw_path, index=False)
    _log.info("predict_split[%s]: raw outputs saved to %s", split, raw_path)

    return {"total": total, "fallback": fallback_count}
