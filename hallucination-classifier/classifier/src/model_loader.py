"""Model loading helpers.

Two distinct paths because they have different correctness/perf trade-offs:

- `load_for_training`: unsloth.FastLanguageModel — 2-3x faster training, lower memory.
- `load_for_inference`: vanilla transformers AutoModelForCausalLM — unsloth has a
  caching bug in batched generation that pollutes state across batches and
  produces garbage on padded sequences. Vanilla transformers is correct out of
  the box.

After training, train.py runs inference in a fresh subprocess
(scripts_predict_split.py) so that unsloth's patches are not loaded there.
"""
from __future__ import annotations

import torch
from omegaconf import DictConfig


def load_for_training(cfg: DictConfig):
    """Load the base model + tokenizer via unsloth for QLoRA fine-tuning."""
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model.model_name,
        max_seq_length=cfg.model.max_seq_length,
        dtype=cfg.model.dtype,
        load_in_4bit=cfg.model.load_in_4bit,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    return model, tokenizer


def load_for_inference(cfg: DictConfig):
    """Load base model + adapter via standard transformers for batched inference.

    Bypasses unsloth because of a state-pollution bug in unsloth's batched
    generation (subsequent batches with shorter padding produce garbage).
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.model_name,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=cfg.model.trust_remote_code,
    )
    model = PeftModel.from_pretrained(model, cfg.inference.adapter_path)
    model.eval()
    return model, tokenizer
