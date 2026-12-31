"""Compare baseline retrieval vs section_boost retrieval for given dev rows.
Shows the chunks each variant surfaces, lets you judge if section_boost is
finding genuinely better evidence for hallucination classification.

  python analysis/compare_retrieval.py --ids 0 282 820 1761 36
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "classifier"))

import pandas as pd
from omegaconf import OmegaConf

from src.config import load_config
from src.data import evidence as ev
from src.data import pdf_parser
from src.data.prompts import ID_TO_NAME


def show(label, chunks, sections=None):
    print(f"\n  ── {label} ──")
    for i, c in enumerate(chunks):
        sec = f" [{sections[i]}]" if sections else ""
        snip = c[:160].replace("\n", " | ").replace("|", "／")
        print(f"    [{i+1}]{sec}  {snip}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", type=int, nargs="+", required=True)
    args = ap.parse_args()

    base_cfg = load_config(
        str(REPO / "classifier/configs/default.yaml"),
        str(REPO / "classifier/configs/final.yaml"),
    )
    base_cfg.data.data_dir = str(REPO / "data")
    base_cfg.data.cache_dir = str(REPO / "cache")

    cfg_baseline = OmegaConf.merge(base_cfg, OmegaConf.create({
        "retrieval": {
            "method": "dense",
            "section_boost": 0.0,
            "chunker": "char",
            "k": 10,
            "rerank_k": 5,
        },
    }))
    cfg_section = OmegaConf.merge(base_cfg, OmegaConf.create({
        "retrieval": {
            "method": "dense",
            "section_boost": 1.0,
            "chunker": "char",
            "k": 20,                  # winner used k=20
            "rerank_k": 5,
        },
    }))

    dev = pd.read_csv(REPO / "data" / "dev.csv")

    for row_id in args.ids:
        row = dev[dev["id"] == row_id].iloc[0]
        review = row["text"]
        paper_id = row["paper_id"]
        gold = ID_TO_NAME[int(row["label"])]

        print(f"\n{'━' * 78}")
        print(f"  id={row_id}  paper={paper_id}  GOLD={gold}")
        print(f"  REVIEW: {review[:200].replace(chr(10), ' | ')}")
        print(f"{'━' * 78}")

        paper_text = pdf_parser.parse(paper_id, "dev", cfg_baseline)

        # baseline (recorded, k=10)
        evid_base = ev.build(review, paper_text, cfg_baseline)
        chunks_base = evid_base.split("\n\n")
        # try to label baseline chunks too for honesty
        all_chunks = ev.chunk_text(paper_text,
                                   cfg_baseline.retrieval.chunk_size,
                                   cfg_baseline.retrieval.chunk_overlap)
        sections_all = ev._label_chunks_by_section(paper_text, all_chunks)
        chunk_to_sec = {c: s for c, s in zip(all_chunks, sections_all)}
        sections_base = [chunk_to_sec.get(c, "?") for c in chunks_base]
        show(f"BASELINE (k=10, no section boost) [{len(chunks_base)} chunks]",
             chunks_base, sections_base)

        evid_section = ev.build(review, paper_text, cfg_section)
        chunks_section = evid_section.split("\n\n")
        sections_section = [chunk_to_sec.get(c, "?") for c in chunks_section]
        show(f"SECTION_BOOST (k=20, section_boost=1.0) [{len(chunks_section)} chunks]",
             chunks_section, sections_section)

        # Also show which topic patterns triggered for this review
        triggered = []
        for pat, sects in ev._TOPIC_BOOST:
            if pat.search(review):
                triggered.append((pat.pattern[:50], sects[:5]))
        if triggered:
            print(f"\n  ── TOPIC BOOST TRIGGERED ──")
            for pat, sects in triggered:
                print(f"    pattern: {pat}...")
                print(f"    boosted sections: {sects}")
        else:
            print(f"\n  ── NO TOPIC BOOST TRIGGERED — section_boost is a no-op for this row ──")


if __name__ == "__main__":
    main()
