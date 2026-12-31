# Experiment log: 64×64 animal + object generation

This is the working log from the project, one hypothesis (H) per run. "Grade",
"t90" and "baseline 1–4" are the course's scoring tiers. All numbers were
measured by the author; the leaderboard result is not recorded.

**Note added when this repo was prepared.** The H1 numbers from step 20k on come
from a run with a 250k-step learning-rate schedule, where the rate at 40k is
still about 94% of its peak. H2, H3 and H4 are logged as 40k-step runs. If their
schedule was also 40k (not recorded), their rate had already decayed to 5% at
that point. The H1 vs H4 gap may therefore come partly from the schedule, not
only from flow matching. Sampling cost differs too: with "50 steps" the flow
sampler (Heun) calls the network 99 times, DDIM calls it 50 times. Each cell is
one run with one seed.

The "EMA vs raw" comparison at step 50k quotes raw scores (45 / 0.266) that match
the step-40k sweep, so the two may not come from the same step.

"Combined proxy" averages both metrics after rescaling each so that baseline 1
is 0 and baseline 4 is 1. "Tier-grade" is the course grade computed locally.

Bakeoff = capacity-matched (~62.5M) single-variable
chain; long-train the winner (+ Pareto-rival if FID/CLIP-T split). Rank bakeoff
runs by the **Combined proxy**; pick the final submission by **Tier-grade** after
a CFG **guidance sweep**. All metrics measured locally (FID via provided
`test_mu/sigma`; CLIP-T via `open_clip ViT-B-32-quickgelu/openai`).

Baselines (per metric, % of that metric's 50%): FID ≤ 90.0/75.1/58.1/49.3 →
70/80/90/100; CLIP-T ≥ 0.217/0.254/0.262/0.270 → 70/80/90/100.

Shared (held constant across the bakeoff): pixel-space 64×64, factored
animal+object conditioning + CFG (dropout 0.1), uniform-per-pair sampling +
h-flip, AdamW lr 2e-4 + warmup 1000 + cosine decay, EMA 0.9999, bf16.

---

## H1 — UNet/DDPM(v-pred) is a viable 64px conditional baseline
- Predicted: a conv UNet (ADM-style, AdaGN cond) crosses ≥ baseline1 on both
  metrics; conv inductive bias suits the 4,799-image set.
- Changed: (baseline — first arm)
- Arch / Formulation: conv UNet / DDPM v-pred, cosine, DDIM
- Compute: local 5080, batch 64 (128 OOMs w/ display), ~4.3 it/s
- Run: `outputs/h1_unet` 40k pilot (killed at 16k), then `outputs/h1_long` 250k
- Result (pilot, pytorch-fid, step 14k raw):
  | guidance | FID | CLIP-T |
  |---|---|---|
  | 1.0 | 73.7 | 0.2225 |
  | 2.0 | 65.0 | 0.2409 |
  | 3.0 | 63.3 | 0.2488 |
  At 8k→14k FID fell 87→63 (g3). Both metrics still *improving* with guidance at
  this undertrained stage (guidance sharpens blur). Passes baseline1 on both by
  8k; nears baseline3 FID (58) by 14k.
- Verdict: 🔄 long-train in flight (250k), targeting baseline4.
- **Calibration @ step 30k (true 2000-sample FID, best.pth):**
  | g | FID | CLIP-T | grade |
  |---|---|---|---|
  | 3 | 50.50 (t90) | 0.2578 | 85% |
  | 4 | 48.21 (t100) | 0.2614 | 90% |
  | 5 | 48.35 (t100) | 0.2635 (t90) | 95% |
  | 6 | 49.21 (t100) | 0.2637 | 95% |
  → **FID baseline4 already met** (g4–5 ≤49.25). Only gap = CLIP-T (0.2637 vs
  0.2703, plateaus w/ guidance). In-process 1000-sample FID over-reads by ~1.25×
  (62.9→50.5 at g3). Calibration map: g5 CLIP-T ≈ in-process-g3 CLIP-T + 0.004.
  → Target: train until in-process g3 CLIP-T ≳ 0.266, then accurate g4–6 ×
  steps{50,100} sweep should clear CLIP-T 0.2703 at FID ≤49.25. Est. ~step 50–70k.
- **Finalize sweep @ step 40k (2000-sample):** g4/s100 FID 45.15(t100)
  CLIP-T 0.2658; g4/s250 FID 44.98 CLIP-T 0.2650; g5/s100 FID 46.67 CLIP-T 0.2662.
  → grade **95%** (FID t100, CLIP-T t90). **CLIP-T saturates ~0.266 across
  guidance & steps** — guidance can't close the last 0.004; needs more training.
  FID has big headroom (45 << 49.25). In-process g3 CLIP-T now ≈ accurate CLIP-T
  (offset collapsed as guidance saturates) → watch in-process g3 ≥ ~0.270.
  Resumed training at 40k; re-finalize around step 55–65k.
- **✅ BASELINE4 @ step 50k — EMA weights were the key.** Sweep on EMA (not raw):
  g4/s100 **FID 40.13, CLIP-T 0.2763, grade 100%**; g5/s100 FID 40.8, CLIP-T
  0.2763. EMA ≫ raw (FID 40 vs 45, CLIP-T 0.276 vs 0.266) — raw never crossed
  0.2703, EMA cleared it with margin. The in-process eval's EMA-gating skip had
  hidden this; lesson: **always evaluate EMA, not just raw.**
- **Verified on the actual packaged `generated_images/`:** FID 40.15 (t100),
  CLIP-T 0.2771 (t100), **tier-grade 100%**. Submission: EMA@50k, g4, DDIM 100,
  seed 42. (A zombie-process OOM once silently crashed finalize and packaged
  stale smoke images — caught by re-scoring the real files. Always kill stray GPU
  procs before a GPU job; always re-score the packaged files.)
- Verdict: ✅ **CONFIRMED — baseline4 (FID & CLIP-T both 100%) achieved with H1
  alone.** H2/H3 (DiT/SiT) bakeoff not needed for the goal.

### Key findings (apply to all H)
- **FID extractor**: provided stats are **pytorch-fid** InceptionV3, NOT the
  bundled score.py torchvision one (real-vs-ref: 24.3 vs 335). See ADR 0002.
- **CLIP-T ceiling = 0.2736** (real train images). Baseline4 CLIP-T (0.2703) is
  ~0.003 below the data ceiling → needs near-real recognizability; the lever is
  high CFG guidance, which must not push FID back over 49.25.
- **GPU discipline**: 5080 holds one batch-64 train job (~11.5GB). Never run a
  second GPU process concurrently (OOM); eval is in-process. Kill strays by PID,
  not `pkill -f src/train.py` (matches the launching shell → self-kill).

## H2 — DiT/DDPM: does Transformer beat conv at 5K images?
- Predicted: DiT ≈ or slightly below H1 FID at this data scale (Transformers
  data-hungry), possibly higher CLIP-T from cleaner AdaLN conditioning.
- Changed: architecture (UNet → Transformer, both 62–63M), DDPM formulation held.
- Run: `outputs/h2_dit_ddpm` (DiT dim512/depth13, 63.21M), 40k @ 10.2 it/s.
- Result (in-process g3, 1000-sample, vs H1 UNet at same steps):
  | step | H2 DiT FID / CLIP-T | H1 UNet FID / CLIP-T |
  |---|---|---|
  | 10k | 103.0 / 0.2224 | 94.7 / 0.2320 |
  | 20k | 93.3 / 0.2316 | 70.5 / 0.2492 |
  | 30k | 76.6 / 0.2428 | 62.9 / 0.2592 |
  | 40k | 73.5 / 0.2483 | **59.6 / 0.2666** |
- Verdict: ❌ **rejected — UNet beats DiT on BOTH metrics at every checkpoint.**
  Conv inductive bias wins at 4,799 imgs (DiT is data-hungry); CLIP-T also lower,
  so no AdaLN advantage materialized. (DiT trains 2.3× faster, but loses quality.)
- Next: H3 isolates the formulation axis on the same DiT backbone.

## H3 — SiT/flow: does flow-matching beat DDPM on the same Transformer?
- Predicted: flow-matching improves FID vs H2 at equal arch (SiT paper signal).
- Changed: formulation (DDPM → flow), DiT arch held vs H2.
- Run: `outputs/h3_sit_flow` (DiT 63.21M + rectified-flow, Heun ODE), 40k.
- Result (in-process g3 vs H2 DiT/DDPM):
  | step | H3 flow FID/CLIP-T | H2 DDPM FID/CLIP-T |
  |---|---|---|
  | 10k | 124.7 / 0.2185 | 103.0 / 0.2224 |
  | 20k | 87.1 / 0.2384 | 93.3 / 0.2316 |
  | 30k | 89.3 / 0.2504 | 76.6 / 0.2428 |
  | 40k | 83.2 / **0.2540** | 73.5 / 0.2483 |
- Verdict: 🟡 **mixed — flow gives consistently higher CLIP-T but worse FID** than
  DDPM on DiT (starts slower, CLIP-T overtakes by 20k). Not a clean FID win (paper
  signal didn't replicate at 5K imgs / pixel space), but the CLIP-T lift is real.
- Next: H4 tests whether flow's CLIP-T lift transfers to the winning UNet arch.

## H4 — UNet + flow (cross: winning arch × CLIP-T-favoring formulation)
- Predicted: UNet+flow keeps conv's strong FID while gaining flow's CLIP-T lift
  → potentially higher CLIP-T than H1 (UNet/DDPM), whose bottleneck was CLIP-T.
- Changed: formulation on the winning UNet arch (vs H1). Completes the 2×2 grid.
- Run: `outputs/h4_unet_flow` (UNet 62.49M + flow), 40k @ 4.3 it/s.
- Result (in-process g3, vs H1 UNet/DDPM at same steps):
  | step | H4 UNet/flow FID/CLIP-T | H1 UNet/DDPM FID/CLIP-T |
  |---|---|---|
  | 10k | 87.1 / 0.2322 | 94.7 / 0.2320 |
  | 20k | 62.4 / 0.2574 | 70.5 / 0.2492 |
  | 30k | 56.4 / 0.2647 | 62.9 / 0.2592 |
  | 40k | **53.8 / 0.2669** | 59.6 / 0.2666 |
- Verdict: ✅ **confirmed — UNet+flow beats UNet+DDPM**: better FID at every step
  (53.8 vs 59.6 @40k), CLIP-T equal-or-better. **Best cell in the grid.** Unlike
  DiT (where flow traded FID for CLIP-T), on the conv UNet flow improves BOTH.

## Bakeoff synthesis (40k budget, in-process g3 1000-sample proxy)

|        | DDPM            | flow                |
|--------|-----------------|---------------------|
| **UNet** | H1 59.6 / 0.2666 | **H4 53.8 / 0.2669** ← best |
| **DiT**  | H2 73.5 / 0.2483 | H3 83.2 / 0.2540    |

- **Architecture: UNet ≫ DiT** on both formulations — conv inductive bias wins at
  4,799 imgs (DiT is data-hungry; it trains 2.3× faster but loses quality).
- **Formulation: flow ≥ DDPM** — clearly better on UNet (both metrics), mixed on
  DiT (better CLIP-T, worse FID).
- **Winner: UNet + flow (H4).** Recommended for a future best-margin submission.
- **Submitted model = H1 (UNet/DDPM)**, which already scores **100% grade
  (baseline4)** — the grade is capped, so H4 wouldn't raise it, but H4 is the
  stronger model (better FID + CLIP-T margin / leaderboard ranking).
