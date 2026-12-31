"""PDF parsing with a parser registry and on-disk cache keyed by (paper_id, parser)."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Callable

from omegaconf import DictConfig
from pypdf import PdfReader

_log = logging.getLogger(__name__)

# Lone surrogate code points (\ud800-\udfff) — Python lets you have these in a
# str, but they're invalid UTF-8 and crash file writes.
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _parse_with_pypdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


PARSERS: dict[str, Callable[[Path], str]] = {
    "pypdf": _parse_with_pypdf,
    # Add new parsers here, e.g.:
    # "pdfplumber": _parse_with_pdfplumber,
    # "pymupdf": _parse_with_pymupdf,
}


def _sanitize_for_utf8(text: str, paper_id: str) -> str:
    """Strip unpaired surrogates / invalid UTF-8 sequences from extracted text.

    Scientific PDFs sometimes emit standalone \\ud8xx high-surrogates from
    math-italic glyphs that pypdf doesn't pair correctly. We replace them with
    the Unicode replacement char (U+FFFD) and log how many we touched so the
    loss isn't silent.
    """
    # Targeted substitution: replace each lone surrogate code point with U+FFFD
    # (the official replacement char). `re.sub` lets us count exactly how many
    # we touched. `text.encode("utf-8", errors="replace")` would substitute
    # ASCII '?' (0x3F), making post-hoc counting impossible.
    clean, n_replaced = _LONE_SURROGATE_RE.subn("�", text)
    if n_replaced:
        _log.warning(
            "pdf_parser: replaced %d invalid UTF-8 char(s) in paper %s",
            n_replaced, paper_id,
        )
    return clean


def parse(paper_id: str, split: str, cfg: DictConfig) -> str:
    """Parse `paper_evidence/<split>/<paper_id>.pdf` to text, with a cache."""
    parser_name = cfg.data.parser
    cache_path = (
        Path(cfg.data.cache_dir)
        / "parsed_pdfs"
        / split
        / f"{paper_id}__{parser_name}.txt"
    )
    if cache_path.exists():
        return cache_path.read_text(errors="replace")

    pdf_path = (
        Path(cfg.data.data_dir) / "paper_evidence" / split / f"{paper_id}.pdf"
    )
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)
    text = PARSERS[parser_name](pdf_path)
    text = _sanitize_for_utf8(text, paper_id)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text)
    return text
