from pathlib import Path
import textwrap

from src.config import load_config


def test_load_default_only(tmp_path: Path):
    default = tmp_path / "default.yaml"
    default.write_text(textwrap.dedent("""
        run:
          name: base
          seed: 42
        train:
          learning_rate: 2.0e-4
    """))
    cfg = load_config(default)
    assert cfg.run.name == "base"
    assert cfg.run.seed == 42
    assert cfg.train.learning_rate == 2e-4


def test_experiment_overrides_default(tmp_path: Path):
    default = tmp_path / "default.yaml"
    default.write_text("run:\n  name: base\n  seed: 42\ntrain:\n  learning_rate: 2.0e-4\n")
    exp = tmp_path / "exp.yaml"
    exp.write_text("run:\n  name: exp_a\ntrain:\n  learning_rate: 1.0e-4\n")
    cfg = load_config(default, exp)
    assert cfg.run.name == "exp_a"
    assert cfg.run.seed == 42  # not overridden
    assert cfg.train.learning_rate == 1e-4


def test_cli_dotlist_overrides(tmp_path: Path):
    default = tmp_path / "default.yaml"
    default.write_text("run:\n  name: base\n  seed: 42\n")
    cfg = load_config(default, cli_overrides=["run.seed=7"])
    assert cfg.run.seed == 7


def test_omegaconf_interpolation(tmp_path: Path):
    default = tmp_path / "default.yaml"
    default.write_text("run:\n  name: base\n  output_dir: runs/${run.name}\n")
    cfg = load_config(default)
    assert cfg.run.output_dir == "runs/base"
