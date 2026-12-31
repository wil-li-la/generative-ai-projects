"""Cache helpers for prepared row-level evidence artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from omegaconf import DictConfig, OmegaConf


def _cfg_payload(cfg: DictConfig) -> dict:
    """Return only fields that can change selected evidence text."""
    return {
        "parser": cfg.data.parser,
        "max_evidence_chars": int(cfg.data.max_evidence_chars),
        "retrieval": OmegaConf.to_container(cfg.retrieval, resolve=True),
        "prompt_template": cfg.prompt.template,
    }


def evidence_cache_key(cfg: DictConfig) -> str:
    payload = json.dumps(_cfg_payload(cfg), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def row_evidence_path(cfg: DictConfig, split: str) -> Path:
    return (
        Path(cfg.data.cache_dir)
        / "row_evidence"
        / evidence_cache_key(cfg)
        / f"{split}.jsonl"
    )


def write_row_evidence(cfg: DictConfig, split: str, rows: Iterable[dict]) -> Path:
    path = row_evidence_path(cfg, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def load_row_evidence(cfg: DictConfig, split: str) -> dict[int, str] | None:
    path = row_evidence_path(cfg, split)
    if not path.exists():
        return None

    out: dict[int, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            out[int(row["id"])] = row["evidence"]
    return out
