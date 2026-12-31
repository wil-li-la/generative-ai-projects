"""Multi-step inference: extract the claim, retrieve evidence, classify.

Two LLM calls per row:
  1. Claim extraction (adapter OFF — base Qwen zero-shot). Produces a focused
     1-2 sentence query that captures the verifiable claim from the review.
  2. Classification (adapter ON — exp_07-style trained adapter). Uses the
     extracted claim ONLY for retrieval; the classification prompt itself is
     unchanged from training (review + retrieved evidence).

Why the split: our trained adapter is over-specialized. It maps
(review, evidence) → "Final Answer: X" with empty rationales. Any prompt
that diverges from that triggers garbage output (~30% fallback in Layer 1
tests). Multi-step preserves the adapter's prompt format for the call that
matters; Stage 1 uses base Qwen which can follow simple zero-shot
instructions.

The adapter is enabled/disabled via `model.disable_adapter()` context. With
PEFT's PeftModel this is a no-op for the merged-base path and a real toggle
for the LoRA delta.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

from src.data import dataset as dataset_mod
from src.data import evidence as evidence_mod
from src.data import pdf_parser
from src.data import prompts as prompts_mod
from src.data.prompts import parse_label_strict

_log = logging.getLogger(__name__)


def _build_extract_prompts(reviews: list[str], tokenizer) -> list[str]:
    """Apply chat template for the claim-extraction stage."""
    out = []
    for r in reviews:
        msgs = prompts_mod.build_messages("extract_claim", review=r, evidence="")
        out.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


def _build_classify_prompts(
    reviews: list[str],
    paper_ids: list[str],
    extracted_queries: list[str],
    split: str,
    cfg: DictConfig,
    tokenizer,
) -> list[str]:
    """Apply the trained classifier's prompt template, using extracted_queries
    for retrieval (NOT for the prompt body — the adapter expects the raw review
    in the user message, same as during training)."""
    out = []
    for review, paper_id, query in zip(reviews, paper_ids, extracted_queries):
        paper_text = pdf_parser.parse(paper_id, split, cfg)
        evid = evidence_mod.build(review, paper_text, cfg, query=query)
        msgs = prompts_mod.build_messages(
            cfg.prompt.template, review=review, evidence=evid
        )
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        out.append(text)
    return out


def _generate(model, tokenizer, prompts: list[str], cfg: DictConfig, max_new_tokens: int):
    """Tokenise + generate + decode for one batch of prompts."""
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=cfg.model.max_seq_length,
    ).to(model.device)
    with torch.inference_mode():
        out_ids = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=cfg.inference.do_sample,
            temperature=cfg.inference.temperature,
            pad_token_id=tokenizer.pad_token_id,
            num_beams=cfg.inference.get("num_beams", 1),
        )
    prompt_lens = encoded["input_ids"].shape[1]
    gen_only = out_ids[:, prompt_lens:]
    return tokenizer.batch_decode(gen_only, skip_special_tokens=True)


def predict_split_multistep(
    model,
    tokenizer,
    cfg: DictConfig,
    split: str,
    out_path: str | Path,
) -> dict[str, int]:
    """Multi-step prediction: extract claim → retrieve → classify.

    Returns the same {total, fallback} dict as predict_split.
    Writes both the submission CSV (id, label) and a side-channel
    .raw.csv with extracted_claim, raw_classify_output, parsed_label.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    df = pd.read_csv(Path(cfg.data.data_dir) / f"{split}.csv")
    reviews = df["text"].tolist()
    paper_ids = df["paper_id"].tolist()
    n = len(reviews)
    bs = cfg.inference.batch_size

    pred_ids: list[int] = []
    is_fallback: list[bool] = []
    extracted_claims: list[str] = []
    classify_outputs: list[str] = []

    extract_max_tokens = cfg.multistep.get("extract_max_new_tokens", 96)
    classify_max_tokens = cfg.inference.max_new_tokens

    for start in range(0, n, bs):
        batch_reviews = reviews[start : start + bs]
        batch_paper_ids = paper_ids[start : start + bs]

        # ── Stage 1: extract claim (adapter OFF) ────────────────────────────
        extract_prompts = _build_extract_prompts(batch_reviews, tokenizer)
        with model.disable_adapter():
            extracted = _generate(model, tokenizer, extract_prompts, cfg, extract_max_tokens)
        # Sanitise: strip whitespace, take first 2 lines
        extracted = [
            (e.strip().split("\n\n")[0].strip() or batch_reviews[i])
            for i, e in enumerate(extracted)
        ]
        extracted_claims.extend(extracted)

        # ── Stage 2: classify (adapter ON, retrieval uses extracted query) ──
        classify_prompts = _build_classify_prompts(
            batch_reviews, batch_paper_ids, extracted, split, cfg, tokenizer
        )
        decoded = _generate(model, tokenizer, classify_prompts, cfg, classify_max_tokens)

        for s in decoded:
            classify_outputs.append(s)
            label = parse_label_strict(s)
            if label is None:
                is_fallback.append(True)
                pred_ids.append(0)
            else:
                is_fallback.append(False)
                pred_ids.append(label)

        if (start // bs) % 20 == 0:
            _log.info("multi_step[%s]: %d/%d done (fallback so far: %d)",
                      split, start + len(batch_reviews), n, sum(is_fallback))

    fallback_count = sum(is_fallback)
    if fallback_count:
        _log.warning(
            "predict_split_multistep[%s]: %d/%d generations did not contain a "
            "class name; defaulted to id 0.", split, fallback_count, n,
        )

    pd.DataFrame({"id": df["id"], "label": pred_ids}).to_csv(out_path, index=False)

    raw_path = out_path.with_suffix(".raw.csv")
    pd.DataFrame({
        "id": df["id"],
        "review": reviews,
        "extracted_claim": extracted_claims,
        "raw_classify_output": classify_outputs,
        "parsed_label": pred_ids,
        "is_fallback": is_fallback,
    }).to_csv(raw_path, index=False)
    _log.info("multi_step[%s]: raw outputs saved to %s", split, raw_path)

    return {"total": n, "fallback": fallback_count}
