"""Build HF datasets from CSV + PDF + prompts pipeline."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from datasets import Dataset
from omegaconf import DictConfig

from src.data import artifacts
from src.data import evidence as evidence_mod
from src.data import pdf_parser
from src.data import prompts as prompts_mod


# Deterministic per-class rationale templates. Used when a config sets
# `prompt.with_evidence_rationale: true` so the SFT completion target becomes
# a short reasoning chain that quotes a piece of evidence and explains why
# the example belongs to its labeled class. The model has to reproduce these
# tokens during training, which forces gradient flow through cross-attention
# from the completion back to the evidence region of the prompt — the same
# mechanism v6_grounded was meant to exercise. No LLM synthesis: the
# {evidence_quote} is a pure string slice from dataset.build_example.
_RATIONALE_TEMPLATES: dict[int, str] = {
    0: 'Relevant paper passage: "{evidence_quote}". '
       'The review attributes a claim to a source the paper does not actually '
       'support, or makes a citation-needing assertion without one. The '
       'sourcing/citation itself is wrong, so this is an Attribution Failure.',
    1: 'Relevant paper passage: "{evidence_quote}". '
       'The review names a specific entity — a model, dataset, method, term, '
       'or author — that does not match what the paper describes. The wrong '
       'thing is the noun phrase itself, so this is an Entity hallucination.',
    2: 'Relevant paper passage: "{evidence_quote}". '
       'The review states a specific numeric value (percentage, count, year, '
       'dimension) that conflicts with what the paper actually reports, so '
       'this is a Number hallucination.',
    3: 'Relevant paper passage: "{evidence_quote}". '
       'The review states a claim broader in scope than the paper\'s evidence '
       'supports — a sweeping quantifier or universal scope where the paper '
       'shows a narrower result, so this is an Overgeneralization.',
    4: 'Relevant paper passage: "{evidence_quote}". '
       'The review uses a tense, modality, or time reference that does not '
       'match the paper\'s wording (past indicative vs modal, "was deployed" '
       'vs "could be deployed"), so this is a Temporal hallucination.',
}


def _build_rationale(label: int, evidence_quote: str) -> str:
    """Render the deterministic CoT-style rationale for a labeled example."""
    template = _RATIONALE_TEMPLATES.get(label)
    if template is None:
        return ""
    return template.format(evidence_quote=evidence_quote)


def build_example(
    row: dict,
    split: str,
    cfg: DictConfig,
    tokenizer,
    for_inference: bool = False,
    row_evidence: dict[int, str] | None = None,
) -> dict:
    """Turn one CSV row + its paper PDF into an SFT-ready text example.

    When `for_inference=True` we ignore any `label` column: the prompt ends with
    `<|im_start|>assistant\\n` so the model has somewhere to generate. Used for
    running predictions on dev or test (both of which need this; dev happens to
    carry labels for local eval but those must not leak into the prompt).
    """
    evidence_str = None
    if row_evidence is not None and "id" in row:
        evidence_str = row_evidence.get(int(row["id"]))
    if evidence_str is None:
        paper_text = pdf_parser.parse(row["paper_id"], split, cfg)
        evidence_str = evidence_mod.build(row["text"], paper_text, cfg)
    label = None if for_inference else row.get("label")

    # For evidence-grounded templates (e.g. v6_grounded) the assistant target
    # quotes a piece of evidence. Use the FIRST joined chunk's first 120 chars
    # as the deterministic quote. No LLM synthesis — pure string slice.
    evidence_quote = ""
    rationale = ""
    if label is not None:
        first_chunk = evidence_str.split("\n\n", 1)[0] if evidence_str else ""
        evidence_quote = first_chunk[:120].strip().replace('"', "'")
        # Deterministic CoT-style rationale for SFT completion targets when
        # the experiment opts in via `prompt.with_evidence_rationale: true`.
        if bool(getattr(cfg.prompt, "with_evidence_rationale", False)):
            rationale = _build_rationale(label, evidence_quote)

    msgs = prompts_mod.build_messages(
        cfg.prompt.template,
        review=row["text"],
        evidence=evidence_str,
        label=label,
        rationale=rationale,
        evidence_quote=evidence_quote,
    )
    text = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=(label is None),
    )
    # Inference-time answer-prefix injection: append text after the assistant
    # generation cue so the model is forced to continue from a given prefix
    # (e.g. a reasoning scaffold) rather than jumping straight to its trained
    # `Final Answer: X` shortcut. Only applies at inference (not training).
    if for_inference:
        prefix = (cfg.prompt.get("inference_prefix") or "") if hasattr(cfg.prompt, "get") else getattr(cfg.prompt, "inference_prefix", "")
        if prefix:
            text = text + prefix
    return {"text": text}


def build_dataset(
    cfg: DictConfig,
    split: str,
    tokenizer,
    for_inference: bool = False,
) -> Dataset:
    """Load `<data_dir>/<split>.csv` and map each row through build_example."""
    df = pd.read_csv(Path(cfg.data.data_dir) / f"{split}.csv")
    ds = Dataset.from_pandas(df, preserve_index=False)
    row_evidence = artifacts.load_row_evidence(cfg, split)
    ds = ds.map(
        lambda r: build_example(
            r,
            split,
            cfg,
            tokenizer,
            for_inference=for_inference,
            row_evidence=row_evidence,
        ),
        remove_columns=[c for c in df.columns if c != "label"],
    )
    return ds
