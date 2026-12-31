from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_runner_module():
    repo = Path(__file__).resolve().parents[2]
    path = repo / "run_retrieval_variants.py"
    spec = importlib.util.spec_from_file_location("run_retrieval_variants", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_parse_args_accepts_explicit_config_adapter_output_and_batch_size():
    runner = _load_runner_module()

    args = runner.parse_args(
        [
            "--config",
            "classifier/configs/exp_12_r64_lr7e5_long.yaml",
            "--adapter-path",
            "runs/exp_12_r64_lr7e5_long/adapter",
            "--out-root",
            "runs/retrieval_variants_exp12",
            "--batch-size",
            "4",
            "--variants",
            "baseline,B_section_boost",
            "--split",
            "dev",
        ]
    )

    assert args.config == "classifier/configs/exp_12_r64_lr7e5_long.yaml"
    assert args.adapter_path == "runs/exp_12_r64_lr7e5_long/adapter"
    assert args.out_root == "runs/retrieval_variants_exp12"
    assert args.batch_size == 4
