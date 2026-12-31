"""Experiment driver: run a config, score it, log it, compare runs.

Commands:
  run   --name X [pipeline flags]   # execute the pipeline, score, log
  list                              # formatted table from summary.csv
  show  NAME                        # config + best/worst papers
  diff  NAME_A NAME_B               # paper-level delta + movers
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

from main import run_pipeline
from scoring import score_submission


RUNS_DIR = Path("runs")
SUMMARY_CSV = RUNS_DIR / "summary.csv"
SUMMARY_COLS = [
    "run_id", "name", "timestamp", "git_sha",
    "evidence_ta", "formula", "evidence_local", "correctness",
    "top_k", "generator_k", "candidate_k", "rerank_alpha",
    "bm25", "multiquery", "duration_s", "notes",
]


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _assign_run_id(name: str) -> str:
    RUNS_DIR.mkdir(exist_ok=True)
    date = dt.date.today().isoformat()
    existing = [
        p for p in RUNS_DIR.iterdir()
        if p.is_dir() and p.name.startswith(date)
    ]
    return f"{date}-{len(existing) + 1:03d}-{name}"


def _append_summary(row: dict) -> None:
    RUNS_DIR.mkdir(exist_ok=True)
    is_new = not SUMMARY_CSV.exists()
    with SUMMARY_CSV.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLS)
        if is_new:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in SUMMARY_COLS})


def cmd_run(args: argparse.Namespace) -> int:
    run_id = _assign_run_id(args.name)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir()

    config = {
        "name": args.name,
        "dataset": args.dataset,
        "limit": args.limit,
        "top_k": args.top_k,
        "generator_k": args.generator_k,
        "candidate_k": args.candidate_k,
        "rerank_alpha": args.rerank_alpha,
        "use_reranker": args.use_reranker,
        "use_bm25": args.use_bm25,
        "use_multiquery": args.use_multiquery,
        "chunk_chars": args.chunk_chars,
        "chunk_overlap": args.chunk_overlap,
        "dynamic_k_threshold": args.dynamic_k_threshold,
        "git_sha": _git_sha(),
    }
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    pred_path = run_dir / "pred.json"
    t0 = time.time()
    run_pipeline(
        dataset_path=args.dataset,
        output_path=pred_path,
        limit=args.limit,
        top_k=args.top_k,
        generator_k=args.generator_k,
        candidate_k=args.candidate_k,
        rerank_alpha=args.rerank_alpha,
        chunk_chars=args.chunk_chars,
        chunk_overlap=args.chunk_overlap,
        dynamic_k_threshold=args.dynamic_k_threshold,
        use_reranker=args.use_reranker,
        use_bm25=args.use_bm25,
        use_multiquery=args.use_multiquery,
    )
    duration = round(time.time() - t0, 1)

    ta_result = score_submission(pred_path, args.dataset)
    scores: dict = {"ta": ta_result}
    (run_dir / "scores.json").write_text(
        json.dumps(scores, indent=2), encoding="utf-8"
    )
    (run_dir / "meta.json").write_text(
        json.dumps(
            {
                "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                "duration_s": duration,
                "host": socket.gethostname(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    _append_summary({
        "run_id": run_id,
        "name": args.name,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_sha": config["git_sha"],
        "evidence_ta": round(ta_result["summary"]["evidence_score_ta"], 5),
        "formula": "precision",
        "top_k": args.top_k,
        "generator_k": args.generator_k,
        "candidate_k": args.candidate_k,
        "rerank_alpha": args.rerank_alpha,
        "bm25": args.use_bm25,
        "multiquery": args.use_multiquery,
        "duration_s": duration,
        "notes": args.notes or "",
    })
    print(
        f"[{run_id}]  evidence_ta={ta_result['summary']['evidence_score_ta']:.5f}  "
        f"duration={duration}s"
    )
    return 0


def _find_run(name: str) -> Path | None:
    """Match by exact run_id, by suffix after the last `-`, or by full suffix."""
    if not RUNS_DIR.exists():
        return None
    for candidate in sorted(RUNS_DIR.iterdir()):
        if not candidate.is_dir():
            continue
        if candidate.name == name or candidate.name.endswith(f"-{name}"):
            return candidate
    return None


def cmd_list(args: argparse.Namespace) -> int:
    if not SUMMARY_CSV.exists():
        print("No runs yet.")
        return 0
    with SUMMARY_CSV.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print("No runs yet.")
        return 0
    # The two formulas are not comparable, so rank within each one.
    rows.sort(key=lambda r: (r.get("formula") != "precision", -float(r.get("evidence_ta") or 0.0)))
    cols = ["run_id", "formula", "evidence_ta",
            "top_k", "rerank_alpha", "bm25", "multiquery", "duration_s"]
    widths = {
        col: max(len(col), *(len(str(r.get(col, ""))) for r in rows))
        for col in cols
    }
    header = " | ".join(col.ljust(widths[col]) for col in cols)
    print(header)
    print("-" * len(header))
    for row in rows:
        print(" | ".join(str(row.get(col, "")).ljust(widths[col]) for col in cols))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    run_dir = _find_run(args.name)
    if run_dir is None:
        print(f"Run not found: {args.name}", file=sys.stderr)
        return 1
    print(f"=== {run_dir.name} ===")
    print((run_dir / "config.json").read_text(encoding="utf-8"))
    scores = json.loads((run_dir / "scores.json").read_text(encoding="utf-8"))
    per_paper = list(scores["ta"]["per_paper"])
    per_paper.sort(key=lambda r: r["evidence_score_ta"])
    print(f"\nSummary: evidence_ta={scores['ta']['summary']['evidence_score_ta']:.5f}  "
          f"(scored {scores['ta']['summary']['n_scored']})")
    print("\nWorst 5 papers:")
    for row in per_paper[:5]:
        print(f"  {row['evidence_score_ta']:.3f}  {row['title']}")
    print("\nBest 5 papers:")
    for row in per_paper[-5:]:
        print(f"  {row['evidence_score_ta']:.3f}  {row['title']}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    a_dir = _find_run(args.run_a)
    b_dir = _find_run(args.run_b)
    if a_dir is None or b_dir is None:
        print(f"run not found: a={a_dir} b={b_dir}", file=sys.stderr)
        return 1
    a = json.loads((a_dir / "scores.json").read_text(encoding="utf-8"))["ta"]
    b = json.loads((b_dir / "scores.json").read_text(encoding="utf-8"))["ta"]
    a_map = {r["title"]: r["evidence_score_ta"] for r in a["per_paper"]}
    b_map = {r["title"]: r["evidence_score_ta"] for r in b["per_paper"]}
    shared = sorted(set(a_map) & set(b_map))
    deltas = [(title, b_map[title] - a_map[title]) for title in shared]
    deltas.sort(key=lambda item: item[1])

    a_avg = a["summary"]["evidence_score_ta"]
    b_avg = b["summary"]["evidence_score_ta"]
    print(
        f"evidence_ta:  {a_avg:.4f} → {b_avg:.4f}   "
        f"({b_avg - a_avg:+.4f})   "
        f"[{a_dir.name} → {b_dir.name}]"
    )

    print("\nTop 10 regressions:")
    for title, delta in deltas[:10]:
        print(f"  {delta:+.3f}  {title}")
    print("\nTop 10 improvements:")
    for title, delta in deltas[-10:]:
        print(f"  {delta:+.3f}  {title}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG experiment driver.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--name", required=True)
    p_run.add_argument("--dataset", default="data/public_dataset.json")
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--top-k", type=int, default=1)
    p_run.add_argument("--generator-k", type=int, default=1)
    p_run.add_argument("--candidate-k", type=int, default=30)
    p_run.add_argument("--rerank-alpha", type=float, default=0.15)
    p_run.add_argument("--chunk-chars", type=int, default=450)
    p_run.add_argument("--chunk-overlap", type=int, default=90)
    p_run.add_argument("--dynamic-k-threshold", type=float, default=None)
    p_run.add_argument("--reranker", dest="use_reranker", action=argparse.BooleanOptionalAction, default=True)
    p_run.add_argument("--bm25", dest="use_bm25", action=argparse.BooleanOptionalAction, default=False)
    p_run.add_argument("--multiquery", dest="use_multiquery", action=argparse.BooleanOptionalAction, default=False)
    p_run.add_argument("--notes", default="")
    p_run.set_defaults(func=cmd_run)

    p_list = sub.add_parser("list")
    p_list.set_defaults(func=cmd_list)

    p_show = sub.add_parser("show")
    p_show.add_argument("name")
    p_show.set_defaults(func=cmd_show)

    p_diff = sub.add_parser("diff")
    p_diff.add_argument("run_a")
    p_diff.add_argument("run_b")
    p_diff.set_defaults(func=cmd_diff)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
