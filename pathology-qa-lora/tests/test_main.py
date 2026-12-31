"""Checks that need no model weights, GPU or dataset."""
import csv
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main as m

ROW = {"question": "Q", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "ans": "2"}


class CharTokenizer:
    """One token per character, so token counts are easy to reason about."""

    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = [ord(c) for c in text]
        return {"input_ids": ids[:max_length] if truncation else ids}


@pytest.mark.parametrize("mode", list(m.PROMPT_TEMPLATES))
def test_loss_only_covers_the_answer(mode):
    item = m.QADataset([ROW], CharTokenizer(), mode, max_length=4096)[0]
    trained = [int(t) for t in item["labels"] if t != -100]
    assert trained == [ord(" "), ord("2"), CharTokenizer.eos_token_id]


@pytest.mark.parametrize(
    "text,expected", [("2", "2"), (" 3\n", "3"), ("Answer: 1.", "1"), ("7", None), ("none", None)]
)
def test_normalize_label(text, expected):
    assert m.normalize_label(text) == expected


def test_prepare_data_makes_disjoint_stratified_split(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m.ensure_dirs()
    rows = [dict(ROW, question_id=str(i), ans=str(i % 4)) for i in range(200)]
    m.write_csv(Path("dataset/dataset.csv"), rows, m.DATASET_COLUMNS)
    bench = [{k: r[k] for k in m.BENCHMARK_COLUMNS} for r in rows[:4]]
    m.write_csv(Path("dataset/bench_src.csv"), bench, m.BENCHMARK_COLUMNS)
    m.prepare_data(Namespace(source_dataset="dataset/dataset.csv",
                             source_benchmark="dataset/bench_src.csv", seed=42, overwrite_raw=True))
    train, val = (list(csv.DictReader(open(f"dataset/{n}.csv"))) for n in ("train", "val"))
    assert (len(train), len(val)) == (180, 20)
    assert not {r["question_id"] for r in train} & {r["question_id"] for r in val}
    assert m.label_distribution(val) == {"0": 5, "1": 5, "2": 5, "3": 5}


def test_recorded_accuracies_are_out_of_200_questions():
    """README says every recorded val_accuracy was measured on 200 questions."""
    path = Path(m.__file__).parent / "results" / "metrics.jsonl"
    for line in path.read_text().splitlines():
        n_correct = json.loads(line)["val_accuracy"] * 200
        assert n_correct == pytest.approx(round(n_correct))
