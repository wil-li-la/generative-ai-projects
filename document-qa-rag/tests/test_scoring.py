"""Tests for the evidence scorer (ROUGE-L, precision formula)."""
from scoring import evidence_score


def test_empty_golden_returns_one():
    assert evidence_score(["anything"], []) == 1.0


def test_empty_retrieved_returns_zero():
    assert evidence_score([], ["golden evidence"]) == 0.0


def test_perfect_match_single_gt():
    score = evidence_score(["the cat sat on the mat"], ["the cat sat on the mat"])
    assert score == 1.0


def test_single_chunk_takes_max_over_gt():
    # One retrieved chunk, two GT pieces. Max over GT = 1.0 on exact match,
    # ~0 on the other. Only the max is taken, then divided by len(retrieved)=1.
    retrieved = ["alpha beta gamma"]
    golden = ["alpha beta gamma", "totally different content"]
    assert evidence_score(retrieved, golden) == 1.0


def test_adding_weaker_chunk_lowers_average():
    # Precision formula: adding a chunk with lower per-chunk score dilutes
    # the mean. This is what the returned course scores showed (k=2 → k=3 dropped).
    base = evidence_score(["alpha beta gamma"], ["alpha beta gamma"])
    diluted = evidence_score(
        ["alpha beta gamma", "completely unrelated zzz"],
        ["alpha beta gamma"],
    )
    assert diluted < base


def test_score_is_average_over_retrieved_not_golden():
    # 2 retrieved chunks, 4 GT pieces. Second chunk matches nothing.
    # Mean over retrieved: (1.0 + 0) / 2 = 0.5.
    retrieved = ["alpha beta gamma", "zzzzzzz"]
    golden = ["alpha beta gamma", "delta", "epsilon", "zeta"]
    score = evidence_score(retrieved, golden)
    assert 0.45 < score < 0.55


def test_monotonic_non_increasing_at_same_top_chunk():
    # If the top chunk perfectly matches a GT, extra chunks can only lower
    # the precision-formula mean (or leave it equal if they also match perfectly).
    single = evidence_score(["alpha beta gamma"], ["alpha beta gamma"])
    with_extra = evidence_score(
        ["alpha beta gamma", "something else", "more noise"],
        ["alpha beta gamma"],
    )
    assert with_extra <= single
