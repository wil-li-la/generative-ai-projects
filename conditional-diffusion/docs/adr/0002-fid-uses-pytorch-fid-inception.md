# 0002 — Local FID must use pytorch-fid's InceptionV3, not the course's score.py

- Status: accepted
- Date: 2026-06-05

## Context

The course materials ship two things that look like they define FID:

1. the scoring script (`score.py`), which extracts features with **torchvision**
   `inception_v3(weights=IMAGENET1K_V1, transform_input=False)` + `fc=Identity`.
2. `ref/test_mu.npy` / `ref/test_sigma.npy` — the reference statistics.

Early H1 evaluation produced absurd FID (~370), and even **real training images
scored FID 335** against the reference stats — impossible for same-distribution
data (the real-image floor should be a few tens). Investigation:

| Extractor | corr(my_mu, test_mu) | FID(real, ref) |
| --- | --- | --- |
| torchvision `inception_v3`, fc=Identity (score.py) | **0.055** | **335** |
| `pytorch_fid.inception.InceptionV3` (pool3, 2048-d) | **0.9947** | **24.3** |

The reference stats were computed with the **canonical pytorch-fid InceptionV3**,
not torchvision's classifier-penultimate features. Both are 2048-d and
all-positive with the same variance scale, which is why dimensionality checks
passed and the bug hid — only the *feature correspondence* differs. The grading
thresholds (FID 49.25 / 58 / 75 / 90) are typical pytorch-fid values, and a
real-image floor of ~24 makes baseline4 (49.25) ≈ 2× the floor — sane. The
bundled `score.py` is misleading.

## Decision

Compute local FID with **`pytorch-fid`'s `InceptionV3`** (block index for 2048-d,
default `resize_input`/`normalize_input`, inputs as `[0,1]` tensors). Ignore
`score.py`'s feature extractor. CLIP-T is unaffected — it uses `open_clip
ViT-B-32-quickgelu/openai` directly, independent of Inception.

## Consequences

- `src/eval_local.py::compute_fid` uses pytorch-fid; `requirements.txt` pins
  `pytorch-fid==0.3.0`.
- Local FID now gives sane values: real-vs-ref = 24.3, and the H1 model at 8k
  steps lands FID ≈ 87 (passes baseline1) instead of a meaningless 370.
- **Verify against the live Codabench leaderboard on the first upload.** If
  Codabench actually runs the bundled torchvision `score.py`, this conclusion
  flips — but the real-image floor of 24.3 (vs 335) makes pytorch-fid the only
  self-consistent reading.

## Alternatives considered

- **Trust the bundled `score.py`.** Rejected: it makes real images score 335 and
  would make baselines (49–90) impossible to reach, since no generator can beat
  the real-image floor in its own feature space.

## Still open

The leaderboard result was not recorded in the repo, so the check asked for above
cannot be confirmed from here.
