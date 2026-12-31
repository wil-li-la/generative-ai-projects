from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from prepare_data import prepare_split
from src.data import artifacts


def _cfg(tmp_path: Path):
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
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
        }
    )


def _write_split_csv(cfg, split: str):
    data_dir = Path(cfg.data.data_dir)
    (data_dir / "paper_evidence" / split).mkdir(parents=True)
    (data_dir / "paper_evidence" / split / "p1.pdf").write_bytes(b"%PDF-1.4\n")
    pd.DataFrame(
        [
            {"id": 1, "paper_id": "p1", "text": "review", "label": 2},
            {"id": 2, "paper_id": "p1", "text": "other review", "label": 4},
        ]
    ).to_csv(data_dir / f"{split}.csv", index=False)


def test_prepare_split_writes_row_evidence(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _write_split_csv(cfg, "train")

    monkeypatch.setattr(
        "prepare_data.pdf_parser.parse",
        lambda paper_id, split, cfg: f"parsed {paper_id} {split}",
    )
    monkeypatch.setattr(
        "prepare_data.evidence_mod.build",
        lambda review, paper_text, cfg: f"selected for {review} from {paper_text}",
    )

    path = prepare_split(cfg, "train", overwrite=True)
    loaded = artifacts.load_row_evidence(cfg, "train")

    assert path.exists()
    assert loaded == {
        1: "selected for review from parsed p1 train",
        2: "selected for other review from parsed p1 train",
    }


def test_prepare_split_skips_existing_artifact_without_overwrite(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    _write_split_csv(cfg, "train")
    artifacts.write_row_evidence(cfg, "train", [{"id": 1, "evidence": "existing"}])

    def fail_parse(*args, **kwargs):
        raise AssertionError("prepare_split should reuse existing artifacts")

    monkeypatch.setattr("prepare_data.pdf_parser.parse", fail_parse)

    path = prepare_split(cfg, "train", overwrite=False)
    assert path == artifacts.row_evidence_path(cfg, "train")
    assert artifacts.load_row_evidence(cfg, "train") == {1: "existing"}
