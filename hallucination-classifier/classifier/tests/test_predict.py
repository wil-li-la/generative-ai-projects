"""Tests for src/predict.py — the shared inference helper.

We mock the model.generate path so this runs on CPU without GPU/weights.
"""
from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from src.predict import predict_split


class FakeTokenizer:
    """Minimal tokenizer that satisfies predict_split's contract."""

    pad_token = "<pad>"
    pad_token_id = 0
    eos_token = "<eos>"
    eos_token_id = 1
    padding_side = "right"  # intentionally wrong default — predict_split must flip it

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)

    def __call__(self, texts, return_tensors=None, padding=None, truncation=None, max_length=None):
        # Pad to a small fixed length so prompt_lens is consistent.
        ids = [[2, 3, 4] for _ in texts]
        return _BatchEncoding(input_ids=torch.tensor(ids), attention_mask=torch.ones_like(torch.tensor(ids)))

    def batch_decode(self, ids, skip_special_tokens=False):
        # Map each row to a class-name string for testing.
        return self._decoded_batch.pop(0)


class _BatchEncoding(dict):
    def __init__(self, input_ids, attention_mask):
        super().__init__(input_ids=input_ids, attention_mask=attention_mask)

    def to(self, device):
        return self


class FakeModel:
    device = torch.device("cpu")

    def __init__(self, decoded_per_batch):
        self._decoded = decoded_per_batch
        self.generate_kwargs_seen: list[dict] = []

    def generate(self, input_ids=None, attention_mask=None, **kwargs):
        self.generate_kwargs_seen.append(kwargs)
        # Return input_ids + 4 fake new tokens per row.
        new = torch.full((input_ids.shape[0], 4), 99, dtype=input_ids.dtype)
        return torch.cat([input_ids, new], dim=1)


@pytest.fixture
def cfg(tmp_path: Path):
    fixture = Path(__file__).parent / "fixtures" / "sample_paper.pdf"
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    (data_dir / "paper_evidence" / "test").mkdir(parents=True)
    (data_dir / "paper_evidence" / "test" / "paper_x.pdf").write_bytes(fixture.read_bytes())

    pd.DataFrame(
        [
            {"id": 0, "paper_id": "paper_x", "text": "review A"},
            {"id": 1, "paper_id": "paper_x", "text": "review B"},
            {"id": 2, "paper_id": "paper_x", "text": "review C"},
        ]
    ).to_csv(data_dir / "test.csv", index=False)

    return OmegaConf.create(
        {
            "data": {
                "data_dir": str(data_dir),
                "cache_dir": str(cache_dir),
                "parser": "pypdf",
                "max_evidence_chars": 200,
            },
            "retrieval": {"enabled": False},
            "prompt": {"template": "v1_basic"},
            "model": {"max_seq_length": 64},
            "inference": {
                "batch_size": 2,
                "max_new_tokens": 4,
                "do_sample": False,
                "temperature": 1.0,
            },
        }
    )


def test_predict_split_sets_padding_side_left(cfg, tmp_path):
    tok = FakeTokenizer()
    tok._decoded_batch = [["Entity", "Number"], ["Temporal"]]
    model = FakeModel(tok._decoded_batch)
    out = tmp_path / "preds.csv"
    predict_split(model, tok, cfg, split="test", out_path=out)
    assert tok.padding_side == "left"


def test_predict_split_writes_id_label_csv(cfg, tmp_path):
    tok = FakeTokenizer()
    tok._decoded_batch = [["Entity", "Number"], ["Temporal"]]
    model = FakeModel(None)
    out = tmp_path / "preds.csv"
    stats = predict_split(model, tok, cfg, split="test", out_path=out)
    df = pd.read_csv(out)
    assert list(df.columns) == ["id", "label"]
    assert df["label"].tolist() == [1, 2, 4]  # Entity, Number, Temporal
    assert stats == {"total": 3, "fallback": 0}


def test_predict_split_writes_raw_output_csv(cfg, tmp_path):
    """Side-channel raw-output file lets the user inspect what the model said."""
    tok = FakeTokenizer()
    tok._decoded_batch = [["Entity", "Number"], ["nothing here"]]
    model = FakeModel(None)
    out = tmp_path / "preds.csv"
    predict_split(model, tok, cfg, split="test", out_path=out)
    raw = pd.read_csv(out.with_suffix(".raw.csv"))
    assert list(raw.columns) == ["id", "raw_generated", "parsed_label", "is_fallback"]
    assert raw["raw_generated"].tolist() == ["Entity", "Number", "nothing here"]
    assert raw["parsed_label"].tolist() == [1, 2, 0]  # last is fallback
    assert raw["is_fallback"].tolist() == [False, False, True]


def test_predict_split_passes_beam_decoding_kwargs(cfg, tmp_path):
    """Beam-decoding kwargs must reach model.generate() when set in cfg."""
    from omegaconf import OmegaConf

    cfg2 = OmegaConf.merge(cfg, OmegaConf.create({
        "inference": {"num_beams": 4, "length_penalty": 1.2, "no_repeat_ngram_size": 3}
    }))
    tok = FakeTokenizer()
    tok._decoded_batch = [["Entity", "Number"], ["Temporal"]]
    model = FakeModel(None)
    out = tmp_path / "preds.csv"
    predict_split(model, tok, cfg2, split="test", out_path=out)
    assert model.generate_kwargs_seen[0]["num_beams"] == 4
    assert model.generate_kwargs_seen[0]["length_penalty"] == 1.2
    assert model.generate_kwargs_seen[0]["no_repeat_ngram_size"] == 3
    assert model.generate_kwargs_seen[0]["early_stopping"] is True


def test_predict_split_defaults_to_greedy_when_beam_unset(cfg, tmp_path):
    """num_beams=1 (default) → greedy → early_stopping False."""
    tok = FakeTokenizer()
    tok._decoded_batch = [["Entity", "Number"], ["Temporal"]]
    model = FakeModel(None)
    out = tmp_path / "preds.csv"
    predict_split(model, tok, cfg, split="test", out_path=out)
    assert model.generate_kwargs_seen[0]["num_beams"] == 1
    assert model.generate_kwargs_seen[0]["early_stopping"] is False


def test_predict_split_counts_fallbacks(cfg, tmp_path, caplog):
    import logging

    tok = FakeTokenizer()
    # Two rows decode to garbage (no class name), one decodes to a class.
    tok._decoded_batch = [["nothing here", "still nothing"], ["Entity"]]
    model = FakeModel(None)
    out = tmp_path / "preds.csv"
    with caplog.at_level(logging.WARNING):
        stats = predict_split(model, tok, cfg, split="test", out_path=out)
    assert stats == {"total": 3, "fallback": 2}
    assert any("did not contain a class name" in r.message for r in caplog.records)
