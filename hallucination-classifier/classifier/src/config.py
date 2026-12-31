"""Load YAML configs with OmegaConf, supporting default + experiment + CLI overrides."""
from __future__ import annotations
from pathlib import Path
from typing import Sequence

from omegaconf import DictConfig, OmegaConf


def load_config(
    default_path: str | Path,
    exp_path: str | Path | None = None,
    cli_overrides: Sequence[str] | None = None,
) -> DictConfig:
    """Merge default YAML + (optional) experiment YAML + (optional) dotlist CLI overrides."""
    cfg = OmegaConf.load(str(default_path))
    if exp_path is not None:
        cfg = OmegaConf.merge(cfg, OmegaConf.load(str(exp_path)))
    if cli_overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(cli_overrides)))
    OmegaConf.resolve(cfg)
    return cfg


def dump_resolved(cfg: DictConfig, path: str | Path) -> None:
    """Write a resolved (interpolation-expanded) YAML for reproducibility."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, str(path), resolve=True)
