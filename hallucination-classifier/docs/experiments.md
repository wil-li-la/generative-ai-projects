# Experiment report: classifying hallucination types in peer reviews

This is the report written during the project (2026-04-29 to 2026-05-05).
Personal and submission details were removed. All scores are Macro F1 on the
same 1,777 dev rows, which were also used to choose every setting. The raw
prediction files are not in this repo, so the scores cannot be recomputed here.

**Notes added when this repo was prepared**

- The "pre-audit" 0.156 came from a broken pipeline. It is not a baseline.
- exp_10 was listed as −0.097; 0.5840 − 0.5937 is −0.0097. Corrected below.
- exp_03 changed the prompt *and* trained five times longer, so its +0.194
  cannot be credited to the prompt alone. exp_07 changed the prompt, the loss
  weights and the step count together. exp_12 changed three things too.
- The beam search result (section 4.2) is confounded. The ablation script also
  set `no_repeat_ngram_size=3`. In `transformers` this counts n-grams in the
  prompt, and the prompt contains "Final Answer: ...", so the expected output
  was partly forbidden. The explanation given in 4.2 is therefore not proven.
- exp_08 is the only run with the "traps" prompt, whose hard cases came from
  studying errors on the dev set.

**Final dev Macro F1**: **0.6370** (exp_12 plus section-boost retrieval)

---

## 1 Problem and constraints

Classify peer-review sentences into one of 5 hallucination types
(Attribution Failure | Entity | Number | Overgeneralization | Temporal)
by comparing the review against the cited paper. Macro F1 is the only metric;
minority classes (Number 249 train rows, Temporal 130) carry equal weight to
the majority classes (~1900 each).

Rules of the assignment:
- Base model fixed to `unsloth/Qwen2.5-3B-Instruct-bnb-4bit`. PEFT/QLoRA only.
- The model must emit the class **name** as text; `inference.py` maps it to
  the integer id from `classes.json`. No constrained decoding, no logit head.
- No synthetic data augmentation with another LLM; no test pseudo-labelling.

Hardware (local): NVIDIA RTX 5080 (Blackwell SM 12.0), 16 GB VRAM, Ubuntu 24.04.

---

## 2 Headline trajectory

| Run | One-line description | Steps | Dev F1 | Δ |
|---|---|---:|---:|---:|
| pre-audit | Pipeline existed but produced garbage | 300 | 0.156 | — |
| exp_01 | Bugs fixed (unsloth state pollution + label leak) | 300 | 0.286 | +0.130 |
| exp_02 | + weighted sampler | 300 | 0.306 | +0.020 |
| exp_03 | 1500 steps + v3_cot prompt | 1500 | 0.500 | **+0.194** |
| exp_04 | + full 12k context | 1500 | 0.400 | −0.100 |
| exp_05 | + retrieval top-5 (no rerank) | 1500 | 0.450 | −0.050 |
| exp_06 | 3000 steps + retrieval + rerank | 3000 | 0.5399 | +0.040 |
| exp_07 | 6000 steps + v4_disambig + class_weights α=0.5 | 6000 | 0.5937 | **+0.054** |
| exp_08 | v5 traps prompt + α=0.7 | 6000 | 0.5812 | −0.012 |
| exp_10 | Train *on* B_section_boost evidence | 6000 | 0.5840 | −0.0097 |
| exp_11 | exp_10 + sampler | 6000 | 0.6035 | +0.020 |
| **exp_12** | r=32→**r=64** + lr 7e-5 + 8000 steps | 8000 | **0.6367** | **+0.043** |
| exp_12 + B_section_boost retrieval at inference | inference-only tweak | — | **0.6370** | +0.0003 |
| exp_13 | exp_12 + sampler | 8000 | 0.5889–0.6052 | −0.05 |
| exp_14 | exp_12 + temporal class-weight tilt | 8000 | 0.6305–0.6355 | −0.002 |
| exp_15 | r=128 attempt | (failed in 2 launches) | — | — |
| exp_16 | v3_cot retrained at modern recipe | 8000 | 0.4773 | −0.16 |
| exp_17 | CoT-in-completion + Jina v3 + Jina rerank | 10000 | 0.6048 | −0.032 |

**Single biggest jumps**: prompt v1→v3_cot (+0.194), prompt v3_cot→v4_disambig (+0.054), capacity r=32→r=64 (+0.043).

---

## 3 What worked, ranked

### 3.1 Prompt engineering (largest deltas-per-axis)

- **v3_cot** — taught the model to reason briefly before answering (still emit
  `Final Answer: X`). The biggest single jump in the project came from going
  from v1 to v3_cot at 1500 steps (+0.194). Caveat: this was bundled with a
  5× step-budget bump.
- **v4_disambig** — explicitly contrasts the 5 classes in the system prompt
  (decision rules in priority order, with examples). Drove **Entity F1 from
  0.46 to 0.66** at exp_07 — that one class jump alone explained most of the
  +0.054 macro F1 lift.

### 3.2 Class-weighted loss (α = 0.5, sqrt-inverse frequency)

Replacing the weighted sampler with per-class loss weights was the second
big lift in exp_07. Heavier weighting (α = 0.7) immediately overfits.

### 3.3 LoRA capacity scaling — but only with companion changes

Going r=32 → r=64 alone is not enough. exp_12 required **r=64 + lr 7e-5
(down from 1e-4) + 8000 steps (up from 6000)**. All three together: +0.043.

### 3.4 Retrieval + cross-encoder rerank, applied at the right scale

Retrieval *hurts* at 1500 training steps (exp_05: −0.050) because the model
never learns the new format. At 3000+ steps it pays off (exp_06: +0.040).
Section-boost retrieval at *inference time* is a marginal win (+0.0003 to
+0.018 depending on adapter) — not the lever I'd pick if forced to pick one.

---

## 4 What failed and why

### 4.1 Heavier imbalance handling on top of α = 0.5

α = 0.7 (exp_08), exp_11/13 sampler+class_weight stacks, exp_14 manual
temporal class-weight multipliers — all underperform exp_12. The minority
classes have so few examples (130 Temporal) that weighted gradients quickly
overfit.

### 4.2 Inference-time retrieval upgrades on a model that wasn't trained for them

| Inference variant | Adapter | Δ vs same-adapter baseline |
|---|---|---:|
| BGE-large + bge-reranker-v2-m3 | exp_12 | **−0.005** |
| MiniLM bi + bge-reranker-v2-m3 | exp_12 | **−0.004** |
| jina-embeddings-v3 + jina-reranker-v2 | exp_12 (untested standalone, see exp_17) | — |
| beam decoding (num_beams = 4) | exp_06 | **−0.260** |

Beam decoding catastrophically failed because beams pick high-cumulative-
probability sequences that drift off-distribution from training (typos,
hyphenation, dropped spaces) — the strict label parser then fails. Greedy
is structurally correct here.

### 4.3 Multi-step extract → retrieve → classify

Helped slightly on exp_07 (0.6008, +0.007) but **hurt** on stronger adapters:
exp_12 dropped to 0.6245 and exp_14 to 0.6320. The extraction step adds
noise the strong adapters can do without.

### 4.4 Simple majority-vote ensembles

Pairwise prediction agreement across exp_07/12/14 is **88-92 %**. With that
much agreement, majority vote regresses to the mean and tanks the minority
class recall (Temporal F1 collapsed from 0.36 to 0.23). I tried max-precision
routing, weighted vote, per-class trust — every stacker overfit dev to
0.60-0.63. Oracle bound (any-correct-adapter) was 0.7014, but that bound is
unreachable without genuinely diverse predictors.

### 4.5 v3_cot brought into the modern recipe (exp_16)

Trained v3_cot prompt at exp_12's recipe (r=64, class_weights α=0.5,
retrieval+rerank, 8000 steps). Result: **0.4773** — wholesale regression
across every class, 5 % unparseable outputs. The longer v3_cot completions
need more training budget than v4_disambig and the "Step 1: ... Final
Answer:" structure didn't transfer cleanly.

### 4.6 CoT-in-completion + Jina retrieval (exp_17, the final big bet)

The plan: combine all theoretical bests — v4_disambig prompt + per-class
deterministic rationale in the completion target (forcing the model to
quote evidence and reason before answering) + jina-embeddings-v3 +
jina-reranker-v2 + class_weights α=0.5 + r=64 + 10000 steps. Trained
cleanly in 4h 20m, final loss 0.72 (vs exp_12's ~0.5 — under-converged).

Dev result with **matching Jina retrieval at inference**: **0.6048** (-0.032
vs exp_12). Worse on every class. Likely causes:
1. The deterministic per-class rationale templates taught the model to
   memorize template-to-class mappings rather than reason from evidence.
2. Longer completion targets at the same step budget = under-convergence
   (loss 0.72 vs 0.5 on shorter targets).

A first-pass eval with the WRONG inference config (default MiniLM
retrieval) gave 0.6070 — basically the same. The train/inference distribution
mismatch theory I had hoped would explain the regression turned out not to.

### 4.7 r=128 capacity bump (exp_15)

Attempted twice, blocked twice by separate infra bugs in the orchestrator
(relative path resolution under cwd change). Never got past process startup,
so we never got a real datapoint on whether r=128 actually helps.

---

## 5 Infrastructure notes

The project ran on a fresh RTX 5080 box (Blackwell SM 12.0, CUDA 13.0).

- The local venv worked out-of-the-box with `unsloth + peft + bitsandbytes
  + accelerate + transformers 4.57.2 + sentence-transformers 5.4.1`.
- `xformers` shipped via pip is built for `torch 2.10+cu128`; we have
  `torch 2.11+cu130`, so xformers' C++ extensions don't load and unsloth
  falls back to PyTorch native attention. The warning is annoying but
  functionally a no-op.
- Late in the run I installed `cuda-toolkit-13-0` via NVIDIA's apt repo and
  built `flash-attn 2.8.3` from source against `/usr/local/cuda-13.0`,
  pinning `TORCH_CUDA_ARCH_LIST=12.0` for a faster Blackwell-only build
  (~10 min vs 30+). flash-attn meaningfully accelerated the Jina embedding
  + rerank pipeline used by exp_17.
- Jina models (`jina-embeddings-v3`, `jina-reranker-v2-base-multilingual`)
  ship custom modeling code and require `trust_remote_code=True` in the
  ST loaders. `jina-embeddings-v3` further uses task-specific LoRA adapters,
  so queries should be encoded with `task="retrieval.query"` and passages
  with `task="retrieval.passage"`. Wired both into `src/data/evidence.py`.
- `google/embeddinggemma-300m` is a gated repo on HF; without an account
  it 401s. Skipped in favour of Jina v3 (open).

---

## 6 What I'd try with more compute / more time

In rough priority order, given an additional ~24 h of compute:

1. **r=128 done properly** — exp_12 recipe, but with the LoRA capacity bumped
   to r=128 and the LR dropped to 5e-5. The single highest-EV untested
   training axis.
2. **Self-consistency at inference** — sample 5–7 generations at temperature
   0.7 and majority-vote. Cheap (~5× inference time) and works exactly when
   the predictors are uncertain on borderline classes (Temporal/Number).
3. **Fine-tuning the cross-encoder on this domain** — the rerankers we use
   are off-the-shelf MS-MARCO/multilingual; a domain-tuned reranker would
   pick more discriminative top-5 chunks at inference.
4. **A *trained* meta-classifier** that takes (review embedding, top-5
   chunk embeddings, base-adapter logits over 5 classes — using the
   `Final Answer:` token softmax) and outputs the final class. The oracle
   ensemble bound (0.7014) says the right answer lives somewhere in the
   adapter pool — we just need a better selector.
5. **Two full diverse adapters trained on different prompts**, then a
   weighted ensemble. exp_16 was the right idea; it just needed more training
   budget than I gave it.
6. **Distillation from a larger model** — train an 8B-parameter adapter, use
   its confident predictions as teacher signal for the 3B adapter. Bumps up
   against the "no synthetic data" rule at the edge — would need to confirm
   with the course.

---

## 7 Reproduction check

This was checked before submission: a fresh `python
-m venv` + `pip install -r requirements.txt` + `python inference.py
--config configs/final.yaml` produces a CSV that agrees with the bundled
one on **99.4 %** of rows (10 borderline disagreements; 4-bit GPU inference
is not bit-exact across runs, but F1 delta is < 0.005).

---

## 8 Appendix — all experiments

| Run | Prompt | LoRA | Steps | Imbalance | Retrieval (train) | Dev F1 |
|---|---|:---:|---:|---|---|---:|
| pre-audit | v1 | r=32 | 300 | none | trunc 2k | 0.156 |
| exp_01 | v1 | r=32 | 300 | none | trunc 2k | 0.286 |
| exp_02 | v1 | r=32 | 300 | sampler | trunc 2k | 0.306 |
| exp_03 | v3_cot | r=32 | 1500 | sampler | trunc 2k | **0.500** |
| exp_04 | v3_cot | r=32 | 1500 | sampler | trunc 12k | 0.400 |
| exp_05 | v3_cot | r=32 | 1500 | sampler | dense top-5 | 0.450 |
| exp_06 | v3_cot | r=32 | 3000 | sampler | dense + rerank top-5 | 0.5399 |
| exp_07 | v4_disambig | r=32 | 6000 | class_weights α=0.5 | dense + rerank | **0.5937** |
| exp_08 | v5_traps | r=32 | 6000 | class_weights α=0.7 | dense + rerank | 0.5812 |
| exp_10 | v4_disambig | r=32 | 6000 | class_weights α=0.5 | section_boost | 0.5840 |
| exp_11 | v4_disambig | r=32 | 6000 | sampler+class_w | section_boost | 0.6035 |
| **exp_12** | v4_disambig | r=64 | 8000 | class_weights α=0.5 | dense + rerank | **0.6367 / 0.6370** |
| exp_13 | v4_disambig | r=64 | 8000 | sampler+class_w | dense + rerank | 0.5889–0.6052 |
| exp_14 | v4_disambig | r=64 | 8000 | class_w + temporal tilt | dense + rerank | 0.6305–0.6355 |
| exp_15 | v4_disambig | r=128 | 8000 | class_weights α=0.5 | dense + rerank | (infra fail) |
| exp_16 | v3_cot | r=64 | 8000 | class_weights α=0.5 | dense + rerank | 0.4773 |
| exp_17 | v4_disambig + CoT in completion | r=64 | 10000 | class_weights α=0.5 | Jina v3 + Jina rerank | 0.6048 |

**Inference-only ablations (exp_07 adapter)**: trunc 0.6012, hybrid_rrf 0.6097, B_section_boost 0.6184, sentence_chunks 0.6098, hybrid_section 0.6144, multistep 0.6008, beam=4 **0.2797**, layer-1 prefix prompts 0.18 / 0.26.

**Inference-only ablations (exp_12 adapter)**: baseline 0.6367, B_section_boost 0.6370, hybrid_section 0.6288, BGE-rerank 0.6328, BGE-bi+rerank 0.6319.
