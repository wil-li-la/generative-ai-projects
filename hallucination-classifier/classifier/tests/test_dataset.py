from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from src.data.dataset import build_dataset, build_example


class FakeTokenizer:
    """Minimal tokenizer mock implementing apply_chat_template."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)


@pytest.fixture
def cfg(tmp_path: Path):
    fixture = Path(__file__).parent / "fixtures" / "sample_paper.pdf"
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    for split in ("train", "test"):
        (data_dir / "paper_evidence" / split).mkdir(parents=True)
        (data_dir / "paper_evidence" / split / "paper_x.pdf").write_bytes(
            fixture.read_bytes()
        )

    pd.DataFrame(
        [{"id": 0, "paper_id": "paper_x", "text": "review sentence A", "label": 1}]
    ).to_csv(data_dir / "train.csv", index=False)
    pd.DataFrame(
        [{"id": 0, "paper_id": "paper_x", "text": "review sentence B"}]
    ).to_csv(data_dir / "test.csv", index=False)

    return OmegaConf.create(
        {
            "data": {
                "data_dir": str(data_dir),
                "cache_dir": str(cache_dir),
                "parser": "pypdf",
                "max_evidence_chars": 500,
            },
            "retrieval": {"enabled": False},
            "prompt": {"template": "v1_basic", "use_cot": False},
        }
    )


def test_build_example_train_includes_assistant_message(cfg):
    row = {"paper_id": "paper_x", "text": "review sentence A", "label": 1}
    out = build_example(row, "train", cfg, FakeTokenizer())
    assert "text" in out
    assert "<assistant>Entity</assistant>" in out["text"]


def test_build_example_test_uses_generation_prompt(cfg):
    row = {"paper_id": "paper_x", "text": "review sentence B"}
    out = build_example(row, "test", cfg, FakeTokenizer())
    # No assistant message for inference; generation prompt at the end.
    assert out["text"].rstrip().endswith("<assistant>")


def test_build_dataset_train_shape(cfg):
    ds = build_dataset(cfg, "train", FakeTokenizer())
    assert len(ds) == 1
    assert "text" in ds.column_names


def test_build_example_for_inference_strips_label_from_prompt(cfg):
    """for_inference=True must drop any gold label so the model can generate."""
    row = {"paper_id": "paper_x", "text": "review", "label": 2}  # Number
    out = build_example(row, "train", cfg, FakeTokenizer(), for_inference=True)
    # No assistant message in the prompt; ends with the generation cue.
    assert "<assistant>Number</assistant>" not in out["text"]
    assert out["text"].rstrip().endswith("<assistant>")


def test_build_example_appends_inference_prefix(cfg):
    """Layer 1: cfg.prompt.inference_prefix is appended after the assistant cue
    at inference time, forcing the model to continue from the prefix."""
    from omegaconf import OmegaConf

    cfg2 = OmegaConf.merge(cfg, OmegaConf.create({
        "prompt": {"inference_prefix": "Reasoning step 1, the suspicious phrase is: "}
    }))
    row = {"paper_id": "paper_x", "text": "review", "label": 1}
    out = build_example(row, "train", cfg2, FakeTokenizer(), for_inference=True)
    assert out["text"].endswith("Reasoning step 1, the suspicious phrase is: ")


def test_build_example_no_prefix_when_inference_prefix_empty(cfg):
    row = {"paper_id": "paper_x", "text": "review", "label": 1}
    out = build_example(row, "train", cfg, FakeTokenizer(), for_inference=True)
    # Default cfg in the fixture doesn't set inference_prefix, so output ends
    # at the bare assistant cue (FakeTokenizer's "<assistant>").
    assert out["text"].rstrip().endswith("<assistant>")


def test_build_example_prefix_not_applied_during_training(cfg):
    """Prefix must only appear at inference (for_inference=True), never in
    training examples (would corrupt the supervised target)."""
    from omegaconf import OmegaConf

    cfg2 = OmegaConf.merge(cfg, OmegaConf.create({
        "prompt": {"inference_prefix": "Reasoning step 1: "}
    }))
    row = {"paper_id": "paper_x", "text": "review", "label": 1}
    out = build_example(row, "train", cfg2, FakeTokenizer(), for_inference=False)
    assert "Reasoning step 1:" not in out["text"]


def test_build_dataset_for_inference_excludes_label_from_text(cfg):
    """build_dataset(..., for_inference=True) must produce inference-style prompts
    even when the CSV carries labels (as dev.csv does)."""
    # Patch the cfg to also set up a 'dev' split with labels.
    import shutil

    fixture = Path(cfg.data.data_dir) / "paper_evidence" / "train" / "paper_x.pdf"
    dev_dir = Path(cfg.data.data_dir) / "paper_evidence" / "dev"
    dev_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(fixture, dev_dir / "paper_x.pdf")
    pd.DataFrame(
        [{"id": 0, "paper_id": "paper_x", "text": "dev review", "label": 4}]
    ).to_csv(Path(cfg.data.data_dir) / "dev.csv", index=False)

    ds = build_dataset(cfg, "dev", FakeTokenizer(), for_inference=True)
    assert "<assistant>Temporal</assistant>" not in ds[0]["text"]
    assert ds[0]["text"].rstrip().endswith("<assistant>")


def test_build_example_uses_cached_row_evidence(cfg, monkeypatch):
    from src.data import artifacts

    artifacts.write_row_evidence(
        cfg,
        "train",
        [{"id": 0, "paper_id": "paper_x", "evidence": "CACHED EVIDENCE"}],
    )

    def fail_parse(*args, **kwargs):
        raise AssertionError("pdf parser should not run when row evidence exists")

    monkeypatch.setattr("src.data.dataset.pdf_parser.parse", fail_parse)
    row = {"id": 0, "paper_id": "paper_x", "text": "review sentence A", "label": 1}
    row_evidence = artifacts.load_row_evidence(cfg, "train")
    out = build_example(row, "train", cfg, FakeTokenizer(), row_evidence=row_evidence)
    assert "CACHED EVIDENCE" in out["text"]
