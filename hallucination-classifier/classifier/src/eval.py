"""Macro F1 and per-class report. Plus a Trainer-compatible compute_metrics builder
that decodes generated tokens and maps them back to class ids."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import classification_report, f1_score

from src.data.prompts import ID_TO_NAME, parse_label

_ALL_IDS = sorted(ID_TO_NAME.keys())
_ALL_NAMES = [ID_TO_NAME[i] for i in _ALL_IDS]


def compute_macro_f1(preds: Sequence[int], labels: Sequence[int]) -> dict[str, float]:
    """Macro-averaged F1 over the 5 fixed class ids."""
    macro = f1_score(labels, preds, labels=_ALL_IDS, average="macro", zero_division=0)
    return {"macro_f1": float(macro)}


def per_class_report(preds: Sequence[int], labels: Sequence[int]) -> str:
    """Pretty per-class precision/recall/F1/support report."""
    return classification_report(
        labels, preds, labels=_ALL_IDS, target_names=_ALL_NAMES, zero_division=0
    )


def compute_teacher_forcing_macro_f1(tokenizer):
    """Returns a compute_metrics(EvalPrediction) callable for SFTTrainer.

    IMPORTANT: With SFTTrainer (no `predict_with_generate`), `predictions` are
    teacher-forced argmax over logits — NOT free generation. The reported
    `tf_macro_f1` is therefore an UPPER BOUND on the real generation F1. Use
    the post-train predict pass on dev (predict_split → analyze_predictions)
    as the source of truth for model selection.

    The metric is renamed `tf_macro_f1` so callers can't confuse it with the
    real (generation-based) macro F1 we ship.
    """

    def _compute(eval_pred):
        preds, labels = eval_pred.predictions, eval_pred.label_ids
        # `preds` may be a tuple (logits, ...) for some models — take the first.
        if isinstance(preds, tuple):
            preds = preds[0]
        if preds.ndim == 3:  # logits (batch, seq, vocab) — argmax
            preds = preds.argmax(axis=-1)

        # Mask -100 prompt-region positions in BOTH preds and labels before
        # decoding, so only the assistant-completion tokens contribute to the
        # decoded string. Without masking preds, the decoded text contains the
        # whole prompt (which mentions every class name in the system message).
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        preds_masked = np.where(labels == -100, pad, preds)
        labels_masked = np.where(labels == -100, pad, labels)

        decoded_preds = tokenizer.batch_decode(preds_masked, skip_special_tokens=True)
        decoded_gold = tokenizer.batch_decode(labels_masked, skip_special_tokens=True)
        pred_ids = [parse_label(s) for s in decoded_preds]
        gold_ids = [parse_label(s) for s in decoded_gold]

        # Rename macro_f1 → tf_macro_f1 so checkpoint-selection on this metric
        # surfaces as an obvious teacher-forcing reference, not real F1.
        out = compute_macro_f1(pred_ids, gold_ids)
        return {"tf_macro_f1": out["macro_f1"]}

    return _compute


# Backwards-compat alias — train.py still imports the old name.
compute_macro_f1_for_generation = compute_teacher_forcing_macro_f1
