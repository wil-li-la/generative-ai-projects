"""Prepare deterministic row-level evidence artifacts."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

# Make `src` importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import load_config
from src.data import artifacts
from src.data import evidence as evidence_mod
from src.data import pdf_parser
from src.utils import setup_logging

_log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument(
        "--splits",
        nargs="+",
        default=["train", "dev", "test"],
        choices=["train", "dev", "test"],
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("override", nargs="*", help="dotlist overrides like retrieval.k=8")
    return p.parse_args()


def prepare_split(cfg, split: str, overwrite: bool = False) -> Path:
    out_path = artifacts.row_evidence_path(cfg, split)
    if out_path.exists() and not overwrite:
        _log.info("prepare_data[%s]: reusing existing %s", split, out_path)
        return out_path

    df = pd.read_csv(Path(cfg.data.data_dir) / f"{split}.csv")
    paper_text_cache: dict[str, str] = {}
    rows: list[dict] = []

    for row in df.to_dict("records"):
        paper_id = str(row["paper_id"])
        paper_text = paper_text_cache.get(paper_id)
        if paper_text is None:
            paper_text = pdf_parser.parse(paper_id, split, cfg)
            paper_text_cache[paper_id] = paper_text

        selected = evidence_mod.build(str(row["text"]), paper_text, cfg)
        rows.append(
            {
                "id": int(row["id"]),
                "paper_id": paper_id,
                "evidence": selected,
            }
        )

    path = artifacts.write_row_evidence(cfg, split, rows)
    _log.info("prepare_data[%s]: wrote %d rows to %s", split, len(rows), path)
    return path


def main() -> None:
    args = parse_args()
    cfg = load_config("configs/default.yaml", args.config, args.override)
    setup_logging()
    for split in args.splits:
        prepare_split(cfg, split, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
