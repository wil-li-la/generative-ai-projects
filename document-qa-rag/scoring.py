"""Evidence scorer: ROUGE-L F-measure, averaged over the K submitted chunks.

For each submitted chunk, take the best ROUGE-L against any of the n reference
passages, then average over the K chunks ("precision" formula). A weak extra
chunk therefore lowers the score. This matches the course's returned scores
(K=2 -> 0.2479, K=3 -> 0.2241 for the same base config).

An earlier version averaged over the n reference passages instead ("coverage"
formula), which can only go up as K grows. Rows in runs/summary.csv recorded
before the switch are marked `coverage` and are not comparable with the rest.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rouge_score import rouge_scorer


_ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def evidence_score(retrieved: list[str], golden: list[str]) -> float:
    """Return the precision-formula ROUGE-L score in [0, 1]."""
    if not golden:
        return 1.0
    if not retrieved:
        return 0.0
    total = 0.0
    for chunk in retrieved:
        best = 0.0
        for gt in golden:
            score = _ROUGE.score(gt, chunk)["rougeL"].fmeasure
            if score > best:
                best = score
        total += best
    return total / len(retrieved)


def score_submission(pred_path: str | Path, dataset_path: str | Path) -> dict:
    """Score a prediction file against the public or private dataset."""
    with open(pred_path, "r", encoding="utf-8") as handle:
        predictions = json.load(handle)
    with open(dataset_path, "r", encoding="utf-8") as handle:
        dataset = json.load(handle)
    gt_map = {item["title"]: item for item in dataset}

    per_paper: list[dict] = []
    total = 0.0
    scored = 0
    for item in predictions:
        title = item.get("title")
        gt = gt_map.get(title)
        if gt is None:
            continue
        score = evidence_score(item.get("evidence", []), gt.get("evidence", []))
        per_paper.append({"title": title, "evidence_score_ta": score})
        total += score
        scored += 1

    avg = total / scored if scored else 0.0
    return {
        "summary": {"evidence_score_ta": avg, "n_scored": scored},
        "per_paper": per_paper,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evidence scorer (ROUGE-L, precision formula).")
    parser.add_argument("pred", help="Prediction JSON path.")
    parser.add_argument("--dataset", default="data/public_dataset.json")
    parser.add_argument("--output", default=None, help="Optional full-JSON output path.")
    args = parser.parse_args(argv)

    result = score_submission(args.pred, args.dataset)
    summary = result["summary"]
    print(
        f"Evidence (precision formula): {summary['evidence_score_ta']:.5f}   "
        f"(scored {summary['n_scored']} papers)"
    )
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
