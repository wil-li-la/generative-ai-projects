"""Tests for imbalance handling in train.py.

We import the helper directly without spinning up the trl/SFTTrainer machinery,
so these run on CPU in milliseconds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

# Make classifier root importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train import (  # noqa: E402
    _build_class_weights,
    _build_sample_weights,
    _validate_strategy,
    _wrap_collator_with_class_labels,
)


class _FakeTrainDS:
    """Minimal stand-in for an HF Dataset that supports `ds["label"]`."""

    def __init__(self, labels):
        self._labels = labels

    def __getitem__(self, key):
        if key == "label":
            return list(self._labels)
        raise KeyError(key)

    def __len__(self):
        return len(self._labels)


def test_strategy_none_returns_none():
    assert _build_sample_weights(OmegaConf.create({"strategy": "none"}), _FakeTrainDS([0, 1, 2])) is None


def test_weighted_sampler_inverse_frequency():
    # 4 of class 0, 1 of class 1
    labels = [0, 0, 0, 0, 1]
    w = _build_sample_weights(
        OmegaConf.create({"strategy": "weighted_sampler"}),
        _FakeTrainDS(labels),
    )
    assert len(w) == 5
    # Class 0 weight: 1/4. Class 1 weight: 1/1.
    assert w[0] == pytest.approx(0.25)
    assert w[4] == pytest.approx(1.0)
    # Same class same weight.
    assert w[0] == w[1] == w[2] == w[3]


def test_weighted_sampler_balances_expected_draws():
    # Across labels with 5:1 ratio, weighted sampling makes each class equally
    # likely per draw (in expectation).
    labels = [0]*15 + [1]*3
    w = _build_sample_weights(
        OmegaConf.create({"strategy": "weighted_sampler"}),
        _FakeTrainDS(labels),
    )
    total_class_0 = sum(wi for wi, lbl in zip(w, labels) if lbl == 0)
    total_class_1 = sum(wi for wi, lbl in zip(w, labels) if lbl == 1)
    assert total_class_0 == pytest.approx(total_class_1)


def test_combined_sampler_class_weights_strategy_builds_both():
    labels = [0, 0, 0, 0, 1]
    cfg = OmegaConf.create(
        {
            "strategy": "class_weights_sampler",
            "sample_weights_alpha": 0.5,
            "class_weights_alpha": 0.5,
        }
    )

    sample_weights = _build_sample_weights(cfg, _FakeTrainDS(labels))
    class_weights = _build_class_weights(cfg, _FakeTrainDS(labels), num_classes=2)

    assert sample_weights[0] == pytest.approx(0.5)
    assert sample_weights[4] == pytest.approx(1.0)
    assert class_weights[0] == pytest.approx((5 / (2 * 4)) ** 0.5)
    assert class_weights[1] == pytest.approx((5 / (2 * 1)) ** 0.5)


def test_unknown_strategy_raises():
    with pytest.raises(ValueError, match="unknown imbalance strategy"):
        _validate_strategy(OmegaConf.create({"strategy": "magic"}))


def test_focal_still_unimplemented():
    with pytest.raises(NotImplementedError):
        _validate_strategy(OmegaConf.create({"strategy": "focal"}))


def test_class_weights_alpha_default_is_sqrt_inverse_freq():
    """alpha=0.5 → weight_c = sqrt(N / (C * count_c)). Verify shape and values."""
    labels = [0]*10 + [1]*5 + [2]*1   # N=16, counts: 10, 5, 1
    cfg = OmegaConf.create({"strategy": "class_weights", "class_weights_alpha": 0.5})
    w = _build_class_weights(cfg, _FakeTrainDS(labels), num_classes=3)
    # weight_0 = sqrt(16/(3*10)) = sqrt(0.5333) ≈ 0.7303
    # weight_1 = sqrt(16/(3*5))  = sqrt(1.0667) ≈ 1.0328
    # weight_2 = sqrt(16/(3*1))  = sqrt(5.3333) ≈ 2.3094
    assert w[0] == pytest.approx(0.7303, abs=1e-3)
    assert w[1] == pytest.approx(1.0328, abs=1e-3)
    assert w[2] == pytest.approx(2.3094, abs=1e-3)


def test_class_weights_alpha_zero_yields_uniform():
    cfg = OmegaConf.create({"strategy": "class_weights", "class_weights_alpha": 0.0})
    w = _build_class_weights(cfg, _FakeTrainDS([0]*10 + [1]*5 + [2]*1), num_classes=3)
    assert all(wi == pytest.approx(1.0) for wi in w)


def test_class_weights_alpha_one_is_hard_inv_freq():
    cfg = OmegaConf.create({"strategy": "class_weights", "class_weights_alpha": 1.0})
    w = _build_class_weights(cfg, _FakeTrainDS([0]*10 + [1]*5 + [2]*1), num_classes=3)
    # alpha=1 → weight_c = N / (C * count_c)
    assert w[0] == pytest.approx(16/(3*10))
    assert w[2] == pytest.approx(16/(3*1))


def test_class_weights_applies_optional_per_class_multipliers():
    cfg = OmegaConf.create(
        {
            "strategy": "class_weights",
            "class_weights_alpha": 0.0,
            "class_weight_multipliers": [1.0, 1.5, 2.0],
        }
    )
    w = _build_class_weights(cfg, _FakeTrainDS([0, 1, 2]), num_classes=3)
    assert w == pytest.approx([1.0, 1.5, 2.0])


def test_class_weights_returns_none_for_other_strategies():
    for s in ("none", "weighted_sampler"):
        assert _build_class_weights(OmegaConf.create({"strategy": s}), _FakeTrainDS([0,1])) is None


def test_class_weights_handles_missing_class():
    """If a class has 0 examples in train, weight defaults to 1.0 (no division by zero)."""
    cfg = OmegaConf.create({"strategy": "class_weights", "class_weights_alpha": 0.5})
    w = _build_class_weights(cfg, _FakeTrainDS([0, 0, 0]), num_classes=3)
    assert w[1] == 1.0  # missing class
    assert w[2] == 1.0


def test_collator_wrapper_extracts_class_labels():
    """The collator wrapper must move 'label' from feature dicts into a tensor
    on the batch under the key 'class_labels_for_weighting'."""
    import torch

    def base_collator(features):
        # Pretend base collator builds a batch with input_ids, ignoring extras
        ids = torch.tensor([[1, 2, 3] for _ in features])
        return {"input_ids": ids, "labels": ids.clone()}

    wrapped = _wrap_collator_with_class_labels(base_collator)
    features = [
        {"text": "a", "label": 0, "input_ids": [1, 2, 3]},
        {"text": "b", "label": 4, "input_ids": [1, 2, 3]},
        {"text": "c", "label": 2, "input_ids": [1, 2, 3]},
    ]
    batch = wrapped(features)
    assert "class_labels_for_weighting" in batch
    assert batch["class_labels_for_weighting"].tolist() == [0, 4, 2]
    # 'label' should be stripped from features so base_collator doesn't choke
    assert all("label" not in f for f in features)
