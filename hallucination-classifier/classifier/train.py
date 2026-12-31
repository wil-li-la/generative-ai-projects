"""Train entry point: load config, fine-tune QLoRA via SFTTrainer, save adapter,
then run inference on dev and test to seed runs/<name>/predictions/.

Usage:
  python train.py --config configs/exp_12_r64_lr7e5_long.yaml [override...]
"""
from __future__ import annotations

# IMPORTANT: must run before any unsloth import, including transitive ones.
# Unsloth ≥2024.11 reads UNSLOTH_RETURN_LOGITS at import time and caches it
# in a module-level constant. Without this, our class_weights compute_loss
# override crashes with "Logits are empty". Setting unconditionally is fine —
# without class_weights we just don't use the logits, so no harm.
import os
os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "1")

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

# Make `src` importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import dump_resolved, load_config
from src.data import dataset as dataset_mod
from src.eval import compute_macro_f1_for_generation
from src.model_loader import load_for_training
from src.predict import predict_split
from src.utils import set_seed, setup_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("override", nargs="*", help="dotlist overrides like train.lr=1e-4")
    return p.parse_args()


# Strategy/string fields that OmegaConf's CLI dotlist parser may incorrectly
# coerce to YAML booleans (e.g. `train.eval_strategy=no` becomes False).
_STRING_FIELDS_THAT_LOOK_BOOLEAN = (
    "eval_strategy",
    "save_strategy",
    "logging_strategy",
    "hub_strategy",
    "lr_scheduler_type",
    "optim",
    "report_to",
)


def _coerce_string_fields(kwargs: dict) -> None:
    """Coerce known string-typed SFTConfig fields back to strings if a YAML bool
    leaked through OmegaConf's CLI dotlist parser."""
    for k in _STRING_FIELDS_THAT_LOOK_BOOLEAN:
        v = kwargs.get(k)
        if isinstance(v, bool):
            kwargs[k] = "no" if v is False else "yes"


def _build_sample_weights(imb_cfg, train_ds) -> list[float] | None:
    """Compute per-example sampling weights for the weighted_sampler strategy.

    Returns None when this strategy isn't selected. Length matches train_ds.
    """
    strategy = imb_cfg.strategy
    if strategy not in ("weighted_sampler", "class_weights_sampler"):
        return None
    from collections import Counter

    labels = train_ds["label"]
    counts = Counter(labels)
    alpha = float(imb_cfg.get("sample_weights_alpha", 1.0))
    # alpha=1.0 preserves exact inverse-frequency balancing. Lower values are
    # useful when combining sampler and loss weights without over-correcting.
    return [(1.0 / counts[lbl]) ** alpha for lbl in labels]


def _build_class_weights(imb_cfg, train_ds, num_classes: int = 5) -> list[float] | None:
    """Compute per-class loss weights for the class_weights strategy.

    Returns None when this strategy isn't selected. The returned list has length
    `num_classes`; index = class id, value = scalar weight to multiply per-example
    loss by during compute_loss.

    Uses smoothed inverse frequency: weight_c = (N / (C * count_c)) ** alpha.
    alpha=1.0 is hard inverse-frequency (very aggressive on minorities).
    alpha=0.5 is sqrt-inverse (a reasonable middle ground; default).
    alpha=0.0 is uniform (no weighting).
    """
    if imb_cfg.strategy not in ("class_weights", "class_weights_sampler"):
        return None
    from collections import Counter

    alpha = float(imb_cfg.get("class_weights_alpha", 0.5))
    labels = train_ds["label"]
    counts = Counter(labels)
    n = len(labels)
    weights = []
    for c in range(num_classes):
        count_c = counts.get(c, 0)
        if count_c == 0:
            weights.append(1.0)
        else:
            weights.append((n / (num_classes * count_c)) ** alpha)
    multipliers = imb_cfg.get("class_weight_multipliers", None)
    if multipliers is not None:
        if len(multipliers) != num_classes:
            raise ValueError(
                "imbalance.class_weight_multipliers must have "
                f"{num_classes} values, got {len(multipliers)}"
            )
        weights = [w * float(m) for w, m in zip(weights, multipliers)]
    return weights


def _validate_strategy(imb_cfg) -> None:
    """Reject unknown / unimplemented strategies up front."""
    strategy = imb_cfg.strategy
    if strategy in ("none", "weighted_sampler", "class_weights", "class_weights_sampler"):
        return
    if strategy == "focal":
        raise NotImplementedError(
            "imbalance strategy 'focal' not yet implemented; "
            "use 'none', 'weighted_sampler', or 'class_weights'."
        )
    raise ValueError(f"unknown imbalance strategy: {strategy!r}")


def _make_imbalanced_trainer_class(use_class_weights: bool = False):
    """Lazily build an SFTTrainer subclass for the chosen imbalance strategy.

    If `use_class_weights` is True, the subclass overrides compute_loss to
    weight each example's loss by `self._class_weights[example_class_id]`.
    Otherwise (weighted_sampler path) it just swaps in a WeightedRandomSampler
    via _get_train_sampler.

    Both modes can co-exist per instance (sampler set if `_sample_weights`
    attribute present; class weighting if `_class_weights_tensor` present).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import WeightedRandomSampler
    from trl import SFTTrainer

    class _ImbalancedSFTTrainer(SFTTrainer):
        def _get_train_sampler(self, *args, **kwargs):
            weights = getattr(self, "_sample_weights", None)
            if weights is not None:
                return WeightedRandomSampler(
                    weights=weights,
                    num_samples=len(weights),
                    replacement=True,
                )
            return super()._get_train_sampler(*args, **kwargs)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            cw = getattr(self, "_class_weights_tensor", None)
            cl_per_ex = inputs.pop("class_labels_for_weighting", None)

            if cw is None or cl_per_ex is None:
                # Fall back to default SFTTrainer loss path
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)

            # Pop labels BEFORE the forward call. Unsloth's fused-CE path
            # activates whenever `labels` is in the kwargs and replaces logits
            # with EMPTY_LOGITS for memory. We're doing CE ourselves, so we
            # need real logits — call the model without labels.
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            per_token = nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.size())
            mask = (shift_labels != -100).float()
            denom = mask.sum(dim=1).clamp(min=1.0)
            per_example = (per_token * mask).sum(dim=1) / denom

            ex_weights = cw.to(per_example.device)[cl_per_ex.to(per_example.device)]
            loss = (per_example * ex_weights).mean()

            # Restore labels in inputs so callers like return_outputs see them.
            inputs["labels"] = labels
            return (loss, outputs) if return_outputs else loss

    return _ImbalancedSFTTrainer


def _wrap_collator_with_class_labels(base_collator):
    """Return a collator that augments each batch with `class_labels_for_weighting`
    sourced from the dataset's `label` column. Pass-through for everything else.
    """
    import torch

    def _collate(features):
        # Each feature is a dict with our dataset's columns + the tokenized fields.
        class_labels = torch.tensor(
            [int(f.get("label", 0)) for f in features], dtype=torch.long
        )
        # Strip 'label' so the base collator doesn't try to interpret it as
        # something else (e.g. SFTTrainer's collator may not know what to do
        # with a non-standard column).
        for f in features:
            f.pop("label", None)
        batch = base_collator(features)
        batch["class_labels_for_weighting"] = class_labels
        return batch

    return _collate


def main() -> None:
    args = parse_args()
    cfg = load_config("configs/default.yaml", args.config, args.override)
    out_dir = Path(cfg.run.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_resolved(cfg, out_dir / "resolved_config.yaml")

    set_seed(cfg.run.seed)
    setup_logging(out_dir / "train.log")

    # UNSLOTH_RETURN_LOGITS env var was set at module import time (top of file)
    # so it takes effect before any unsloth import. See the os.environ.setdefault
    # call at the top of this module for the why.

    model, tokenizer = load_for_training(cfg)

    from unsloth import FastLanguageModel

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora.r,
        target_modules=list(cfg.lora.target_modules),
        lora_alpha=cfg.lora.lora_alpha,
        lora_dropout=cfg.lora.lora_dropout,
        bias=cfg.lora.bias,
        use_gradient_checkpointing=cfg.lora.use_gradient_checkpointing,
        random_state=cfg.lora.random_state,
        use_rslora=cfg.lora.use_rslora,
    )

    train_ds = dataset_mod.build_dataset(cfg, "train", tokenizer)
    dev_ds = dataset_mod.build_dataset(cfg, "dev", tokenizer)

    # Imbalance handling. Validate strategy first so a typo in the YAML
    # crashes early (before model loading) rather than silently behaving
    # like 'none'.
    _validate_strategy(cfg.imbalance)
    sample_weights = _build_sample_weights(cfg.imbalance, train_ds)
    class_weights = _build_class_weights(cfg.imbalance, train_ds, num_classes=5)

    from trl import SFTConfig, SFTTrainer

    sft_config_kwargs = OmegaConf.to_container(cfg.train, resolve=True)
    sft_config_kwargs["output_dir"] = str(out_dir)
    _coerce_string_fields(sft_config_kwargs)

    sft_config = SFTConfig(**sft_config_kwargs)

    use_imbalanced = sample_weights is not None or class_weights is not None
    TrainerClass = _make_imbalanced_trainer_class(
        use_class_weights=class_weights is not None,
    ) if use_imbalanced else SFTTrainer

    trainer = TrainerClass(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        processing_class=tokenizer,
        compute_metrics=compute_macro_f1_for_generation(tokenizer),
    )

    import logging
    log = logging.getLogger(__name__)
    if sample_weights is not None:
        trainer._sample_weights = sample_weights
        log.info(
            "Imbalance: weighted_sampler with %d weights (min=%.4f, max=%.4f)",
            len(sample_weights), min(sample_weights), max(sample_weights),
        )
    if class_weights is not None:
        import torch
        trainer._class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
        # Wrap the trainer's collator so each batch carries class_labels
        trainer.data_collator = _wrap_collator_with_class_labels(trainer.data_collator)
        log.info(
            "Imbalance: class_weights = %s (alpha=%.2f)",
            [f"{w:.3f}" for w in class_weights],
            float(cfg.imbalance.get("class_weights_alpha", 0.5)),
        )

    trainer.train()
    model.save_pretrained(str(out_dir / "adapter"))

    # Seed runs/<name>/predictions/. Spawn a clean subprocess for inference
    # rather than reloading in this process — unsloth monkeypatches Qwen2Attention
    # at module load and `del + gc + empty_cache` doesn't undo it. The patch
    # leaks into the vanilla transformers model and crashes with `apply_qkv`
    # not found. A subprocess gets a fresh Python interpreter where unsloth
    # was never imported, so the patch isn't there.
    import subprocess
    import sys

    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    cfg_for_predict = OmegaConf.merge(
        cfg,
        OmegaConf.create({"inference": {"adapter_path": str(out_dir / "adapter")}}),
    )
    cfg_dump_path = out_dir / "_predict_config.yaml"
    dump_resolved(cfg_for_predict, cfg_dump_path)

    failed = []
    for split, out_csv in [("dev", pred_dir / "dev.csv"), ("test", pred_dir / "test.csv")]:
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).parent / "scripts_predict_split.py"),
                "--config", str(cfg_dump_path),
                "--split", split,
                "--out", str(out_csv),
            ],
            check=False,
        )
        if result.returncode != 0:
            failed.append(f"{split} (exit {result.returncode})")
    if failed:
        raise SystemExit(
            f"post-train prediction failed for: {', '.join(failed)}; "
            f"the adapter is saved at {out_dir / 'adapter'}"
        )


if __name__ == "__main__":
    main()
