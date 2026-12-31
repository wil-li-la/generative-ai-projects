from pathlib import Path

from omegaconf import OmegaConf

from src.data import artifacts


def _cfg(tmp_path: Path):
    return OmegaConf.create(
        {
            "data": {
                "cache_dir": str(tmp_path / "cache"),
                "parser": "pypdf",
                "max_evidence_chars": 12000,
            },
            "retrieval": {
                "enabled": True,
                "method": "bm25",
                "k": 3,
                "rerank_k": 2,
                "use_reranker": False,
                "chunker": "sentence",
                "chunk_size": 512,
                "chunk_overlap": 64,
                "section_boost": 0.5,
            },
            "prompt": {"template": "v4_disambig"},
        }
    )


def test_evidence_cache_key_changes_when_retrieval_changes(tmp_path):
    cfg = _cfg(tmp_path)
    key_a = artifacts.evidence_cache_key(cfg)
    cfg.retrieval.k = 5
    key_b = artifacts.evidence_cache_key(cfg)
    assert key_a != key_b


def test_row_evidence_round_trip(tmp_path):
    cfg = _cfg(tmp_path)
    path = artifacts.row_evidence_path(cfg, split="dev")
    artifacts.write_row_evidence(
        cfg,
        "dev",
        [{"id": 7, "paper_id": "paper_x", "evidence": "paper text"}],
    )
    assert path.exists()
    loaded = artifacts.load_row_evidence(cfg, "dev")
    assert loaded == {7: "paper text"}


def test_load_row_evidence_returns_none_when_missing(tmp_path):
    cfg = _cfg(tmp_path)
    assert artifacts.load_row_evidence(cfg, "test") is None
