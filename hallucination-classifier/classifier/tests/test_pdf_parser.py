from pathlib import Path

import pytest
from omegaconf import OmegaConf

from src.data.pdf_parser import PARSERS, parse


@pytest.fixture
def cfg(tmp_path: Path):
    """Minimal cfg pointing data_dir at a temp tree built around the fixture PDF."""
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    fixture = Path(__file__).parent / "fixtures" / "sample_paper.pdf"
    target = data_dir / "paper_evidence" / "train"
    target.mkdir(parents=True)
    (target / "paper_test.pdf").write_bytes(fixture.read_bytes())
    return OmegaConf.create(
        {"data": {"data_dir": str(data_dir), "cache_dir": str(cache_dir), "parser": "pypdf"}}
    )


def test_parsers_registry_contains_pypdf():
    assert "pypdf" in PARSERS
    assert callable(PARSERS["pypdf"])


def test_parse_returns_nonempty_text(cfg):
    text = parse("paper_test", "train", cfg)
    assert isinstance(text, str)
    assert len(text) > 0


def test_parse_writes_cache_keyed_by_parser(cfg):
    parse("paper_test", "train", cfg)
    expected = Path(cfg.data.cache_dir) / "parsed_pdfs" / "train" / "paper_test__pypdf.txt"
    assert expected.exists()


def test_parse_uses_cache_on_second_call(cfg):
    parse("paper_test", "train", cfg)
    cache_path = Path(cfg.data.cache_dir) / "parsed_pdfs" / "train" / "paper_test__pypdf.txt"
    cache_path.write_text("STUB CACHED CONTENT")
    text = parse("paper_test", "train", cfg)
    assert text == "STUB CACHED CONTENT"


def test_parse_cache_key_changes_with_parser(cfg, monkeypatch):
    # Register a fake second parser and verify a separate cache file is created.
    PARSERS["fake"] = lambda p: "fake-output"
    cfg.data.parser = "fake"
    parse("paper_test", "train", cfg)
    expected = Path(cfg.data.cache_dir) / "parsed_pdfs" / "train" / "paper_test__fake.txt"
    assert expected.exists()
    assert expected.read_text() == "fake-output"
    del PARSERS["fake"]


def test_parse_handles_unpaired_surrogates(cfg, caplog):
    """Regression: scientific PDFs sometimes emit standalone \\ud8xx high-surrogates
    from math-italic glyphs. Sanitiser must replace them and log the count."""
    import logging

    PARSERS["bad_utf8"] = lambda p: "math italic: \ud835 and ok text"
    cfg.data.parser = "bad_utf8"
    with caplog.at_level(logging.WARNING):
        text = parse("paper_test", "train", cfg)
    # Sanitiser should have produced valid UTF-8 (no exceptions) with replacement char.
    text.encode("utf-8")  # would raise if surrogate still present
    assert "�" in text or "?" in text  # replacement marker landed somewhere
    assert "ok text" in text
    cache_path = Path(cfg.data.cache_dir) / "parsed_pdfs" / "train" / "paper_test__bad_utf8.txt"
    assert cache_path.exists()
    assert any("invalid UTF-8" in r.message for r in caplog.records)
    del PARSERS["bad_utf8"]
