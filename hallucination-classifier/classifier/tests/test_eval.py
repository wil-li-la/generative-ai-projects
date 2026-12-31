import numpy as np

from src.eval import compute_macro_f1, per_class_report


def test_compute_macro_f1_perfect():
    out = compute_macro_f1(preds=[0, 1, 2, 3, 4], labels=[0, 1, 2, 3, 4])
    assert out["macro_f1"] == 1.0


def test_compute_macro_f1_all_wrong():
    out = compute_macro_f1(preds=[1, 0, 1, 0, 1], labels=[0, 1, 0, 1, 0])
    # F1=0 for every class with TP=0
    assert out["macro_f1"] == 0.0


def test_compute_macro_f1_partial():
    # 3-correct, 2-swapped within {0,1}
    out = compute_macro_f1(preds=[0, 0, 0, 1, 1], labels=[0, 0, 1, 1, 0])
    assert 0.0 < out["macro_f1"] < 1.0


def test_per_class_report_returns_string_with_all_classes():
    s = per_class_report(preds=[0, 1, 2, 3, 4], labels=[0, 1, 2, 3, 4])
    for name in ("Attribution Failure", "Entity", "Number", "Overgeneralization", "Temporal"):
        assert name in s


def test_per_class_report_handles_missing_classes_in_preds():
    # preds have only class 0; should not raise on absent classes
    s = per_class_report(preds=[0, 0, 0], labels=[0, 1, 2])
    assert "Entity" in s
