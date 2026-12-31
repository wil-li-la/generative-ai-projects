"""Prompt templates registry, message builder, and label parser."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

_HERE = Path(__file__).resolve().parent
_SUBMISSION_ROOT = _HERE.parent.parent  # classifier/

# Load class definitions from classes.json (single source of truth).
_CLASSES: list[dict[str, Any]] = json.loads(
    (_SUBMISSION_ROOT / "classes.json").read_text()
)
ID_TO_NAME: dict[int, str] = {c["id"]: c["concept"] for c in _CLASSES}
NAME_TO_ID: dict[str, int] = {c["concept"].lower(): c["id"] for c in _CLASSES}
CLASS_DEFINITIONS: str = "\n".join(
    f"- {c['concept']}: {c['concept_desc']}" for c in _CLASSES
)

# Load prompt templates registry.
PROMPTS: dict[str, dict[str, str]] = yaml.safe_load(
    (_HERE / "prompts.yaml").read_text()
)


def build_messages(
    template_name: str,
    review: str,
    evidence: str,
    label: int | None = None,
    rationale: str = "",
    evidence_quote: str = "",
) -> list[dict[str, str]]:
    """Build a chat-template-ready messages list for the given prompt template.

    `evidence_quote` is used by evidence-grounded templates (e.g. v6_grounded)
    that put a quote from the retrieved evidence into the assistant target. It
    is computed deterministically by the caller (e.g. first 120 chars of the
    top-1 retrieved chunk) — no LLM synthesis involved.
    """
    tpl = PROMPTS[template_name]
    messages = [
        {
            "role": "system",
            "content": tpl["system"].format(class_definitions=CLASS_DEFINITIONS),
        },
        {
            "role": "user",
            "content": tpl["user"].format(review=review, evidence=evidence),
        },
    ]
    if label is not None:
        messages.append(
            {
                "role": "assistant",
                "content": tpl["completion"].format(
                    class_name=ID_TO_NAME[label],
                    rationale=rationale,
                    evidence_quote=evidence_quote,
                ),
            }
        )
    return messages


import re

_FINAL_ANSWER_RE = re.compile(
    r"final\s*answer\s*:?\s*"
    r"(attribution\s*failure|entity|number|overgeneralization|temporal)",
    re.IGNORECASE,
)


def parse_label_strict(generated: str) -> int | None:
    """Map a generated string to a class id.

    1. Prefer an explicit `Final Answer: <class>` pattern. This is robust when
       the model's reasoning mentions multiple class names before deciding.
    2. Fall back to last case-insensitive substring match (legacy behavior).
    3. Returns None on no match (caller decides fallback).
    """
    # Pattern 1 — explicit Final Answer line. Take the LAST occurrence in case
    # the model emits multiple "Final Answer:" sections during reasoning.
    matches = _FINAL_ANSWER_RE.findall(generated)
    if matches:
        last = re.sub(r"\s+", " ", matches[-1].strip().lower())
        return NAME_TO_ID.get(last)

    # Pattern 2 — last substring mention.
    g = generated.lower()
    best_idx: int | None = None
    best_pos = -1
    for name, idx in NAME_TO_ID.items():
        pos = g.rfind(name)
        if pos > best_pos:
            best_pos, best_idx = pos, idx
    return best_idx


def parse_label(generated: str) -> int:
    """Convenience wrapper: parse_label_strict with id-0 fallback on no match.

    Prefer parse_label_strict + explicit fallback handling in production code paths
    (see src/predict.py) so silent fallbacks don't get hidden in metrics.
    """
    label = parse_label_strict(generated)
    return 0 if label is None else label
