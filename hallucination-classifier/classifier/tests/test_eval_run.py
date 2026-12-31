from pathlib import Path

import pandas as pd

from eval_run import write_eval_summary


def test_write_eval_summary_outputs_macro_f1_and_report(tmp_path: Path):
    pred = tmp_path / "dev.csv"
    gold = tmp_path / "gold_dev.csv"
    rows = [
        {"id": 1, "paper_id": "p", "text": "a", "label": 0},
        {"id": 2, "paper_id": "p", "text": "b", "label": 1},
        {"id": 3, "paper_id": "p", "text": "c", "label": 2},
        {"id": 4, "paper_id": "p", "text": "d", "label": 3},
        {"id": 5, "paper_id": "p", "text": "e", "label": 4},
    ]
    pd.DataFrame([{"id": r["id"], "label": r["label"]} for r in rows]).to_csv(
        pred, index=False
    )
    pd.DataFrame(rows).to_csv(gold, index=False)

    out = tmp_path / "summary.txt"
    stats = write_eval_summary(pred, gold, out)
    text = out.read_text()

    assert stats["macro_f1"] == 1.0
    assert "Macro F1: 1.0000" in text
    assert "Temporal" in text


def test_write_eval_summary_aligns_by_id(tmp_path: Path):
    pred = tmp_path / "dev.csv"
    gold = tmp_path / "gold_dev.csv"
    pd.DataFrame(
        [
            {"id": 2, "label": 1},
            {"id": 1, "label": 0},
            {"id": 3, "label": 2},
            {"id": 4, "label": 3},
            {"id": 5, "label": 4},
        ]
    ).to_csv(pred, index=False)
    pd.DataFrame(
        [
            {"id": 1, "paper_id": "p", "text": "a", "label": 0},
            {"id": 2, "paper_id": "p", "text": "b", "label": 1},
            {"id": 3, "paper_id": "p", "text": "c", "label": 2},
            {"id": 4, "paper_id": "p", "text": "d", "label": 3},
            {"id": 5, "paper_id": "p", "text": "e", "label": 4},
        ]
    ).to_csv(gold, index=False)

    stats = write_eval_summary(pred, gold, tmp_path / "summary.txt")
    assert stats["macro_f1"] == 1.0
