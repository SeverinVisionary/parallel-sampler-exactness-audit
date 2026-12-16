# SCD maximal coupling, Tier 1 preregistration (frozen before any SCD1 data; AI-prepared, 2026-11-20)
This is part of the exactness audit ([…] 36 CU cap for the GPU
phase on 2026-11-20). Tier 0 ([…]) found the released SCD-MC sampler not exact on toy Markov
targets (TV 0.02–0.03). Restoring the break, or the one-line fix at L293, made it clean. Frozen files are hashed in
`FREEZE_SCD1.sha256`. Code: `scd1_run.py`, `analyze_scd1.py`, `run_scd1.sh`.

**Run order.** Launched only after G4 (the SJD-PAC fix control) is not FAIL. The […] kill rule is: fix control
fails → stop.

**Question.** On Lumina-mGPT-7B-768 at the repo's own settings, is the first tested draft of each SCD-MC round drawn
from the proposal the code records for it? Conditioning is on the causal information available before the carried
token is revealed: the committed prefix, the round's inputs other than d, and the previous rounds. Tier 0 says no for
drafts carried after a coupled acceptance. Their stored proposal is the old draft row (`SCDMC.py:293` in the live
`__call__`; L369 is the same text in an unused duplicate, `__call__max`), while their law is the previous advanced
row.

**Setup.**
- Code: junhyukso/SCD @7322379d, `lumina1/scheduler/jacobi_iteration_lumina_mgpt_SCDMC.py` (sha256 898e00b4…),
  unmodified in the code arm.
- Model: Lumina-mGPT-7B-768 @755e7e40, bf16, 768².
- Settings as `lumina1/test_SCD_MC.py`: `max_num_new_tokens` 32, CFG 3.0, image top-k 2000, text top-k 10, random
  init, `jacobi_loop_interval_l` 3, temperature 1.0.
- Hardware: Colab L4, transformers 4.48.1 (the repo README's pin). The Chameleon tokenizer is stubbed as in G0–G4:
  no image is encoded or decoded.

**Prompts and seeds.** 96 PartiPrompts rows: `random.Random(20261121).sample` from the rows not used by G1–G4
(recorded in RESULT_JSON).
- Code arm: shards a and b (items 0–47 and 48–95), seeds 40001+i.
- Fix arm: shard f (items 0–47, seeds 41001+i), the clone patched at L293 to store `advanced_prob`. The patched file's
  sha256 is recorded.
- A failed shard may be rerun once (same items and seeds; attempts archived, never overwritten). Custody and
  deduplication are as in G4.
- An optional 2-image diagnostic (seeds 97001+i) may run first. It is never analysed.

**Instrument** (`scd1_run.py`; a wrapper around `SpeculativeSampler.__call__`, lines unchanged). For every Jacobi
round, take the target row p at slot 0, the recorded proposal q at input index 1 and the draft d there, with
f = max(log p, −30), a = min(1, p(d)/q(d)) and R = (p − q)₊. Then

    T = a·f(d) + (1 − a)·E_R[f] − E_p[f].

If d follows q given that information, E[T | ·] = 0 exactly, because the committed first token then follows the
pipeline's target row p. One-hot q (random drafts) gives T = 0 identically. q is the recorded row normalised; field 8
keeps its raw sum.

The source labels are revealed with d. Given d itself, even an exact sampler with p = q commits d deterministically.
Per-source means are therefore not null-zero, and only the pooled mean is tested. Exact ties (q = p on forced rows)
are labelled source 2. This affects only the report-only per-source split.

A step that bypasses the sampler (prefill, width one) breaks the carry chain. The wrapper sees this from the
model-forward count and starts a new chain (source −1 or 0).

The source of d comes from the previous return:
- 1: a coupled-accepted carry (the returned token equals that position's draft, and its stored row is the draft row,
  not p);
- 2: a residual or target carry;
- 0: random.

Also recorded:
- the in-situ control T* (d* redrawn from q by its own generator, 8 draws per round);
- a handoff check (d and q equal the previous return's first carried token and its stored row);
- Σp and Σq.

**Primary (code arm, n = 96).** Pooled T over rounds whose d is carried (source 1 or 2), as an image-clustered ratio
mean, Student t with n−1 df, two-sided α 0.001.
- **PASS** (the defect is shown on the real model): p ≤ 0.001. PASS means a nonzero pooled first-token contrast
  against the pipeline's own target row, conditional as above. It is not a comparison with a serial decoder, which
  would need its own reference check.
- **NOT CONFIRMED:** p > 0.001. The 99.9% CI is reported.

Pooling over sources is required: the source labels condition on the previous coin, so a per-source mean is not
null-zero even for an exact sampler.

**Secondary (fix arm, n = 48; positive control for attribution).** This is evaluated only after a valid primary
PASS and a valid fix arm. Fix-arm items are the code arm's items 0–47 with different seeds. The rule has two parts,
on the same ratio estimand as the primary, paired by item (image-clustered influence values, t with n − 1 df):
- the code − fix difference must be significant at p ≤ 0.001;
- the fix arm's pooled carried T must have a 90% CI inside ±½ |code-arm estimate|. That is equivalence to a residual
  of at most half the code's effect.

Both hold → "the L293 line is the cause" is supported. Otherwise attribution is reported as not established.

**Validity (all required, per arm).**
- At least 90% of images ok, at least 43 per 48-image shard.
- Records = sampler calls, no record errors.
- Handoff exact in every carried round.
- |T| < 1e-4 in every one-hot round.
- In-situ control T* |t| < 4.
- |Σp − 1| and |Σq − 1| < 1e-3 (bf16 model, float32 softmax).
- At least 20,000 carried rounds in the code arm.
- B = 1 and L ≥ 2 in every call (asserted).
- q(d) > 0 in every carried round.
- A finite control in every non-one-hot carried round.
- Every image complete: an end-of-image token, and at least 48 × 48 image tokens.
- The t statistic is finite (anything undefined → INVALID).
- dtypes are recorded.

If any check fails, the arm is INVALID: fix the instrument and rerun once with the gate unchanged.

**Selftest (CPU, gated; the GPU run repeats it).** The released class and its sjd/fix variants (built from the cloned
file) run on Tier 0's toy through the wrapper, 4,000 sequences each. Required:
- one-hot T = 0 (to float32 rounding, < 1e-6);
- control |t| < 4;
- handoff exact;
- source labels consistent;
- the code arm's pooled carried T with |t| > 5 and more than 100 coupled-accepted rounds;
- sjd and fix with |t| < 4.

**Predictions** (not used for α):
- PASS;
- the code-arm mean is negative (toys: −0.04 and −0.009 nats/round);
- the fix arm is null.

**Report-only:**
- T by source (not null-zero);
- the rate of coupled-accepted carries;
- accepted tokens per round, compared with the paper's speedup;
- U-type committed-token f against E_p f;
- the control.

**What a PASS means.** State-conditional, as with SJD-PAC: given the sampler's visible state at a round, the committed
first token's law is not the target's. Tier 0 shows that the same defect biases the full committed-sequence law in
toys. A whole-image output-level claim on the real model is not made: that needs its own emitted-token-law test
([…]).

**Compute.** About 144 images × 80–110 s ≈ 3.5–4.5 L4-h plus setup, ≈ 7–8 CU. The cap is 14 CU for SCD1 within the
approved 36. A 2-image diagnostic first measures the real time per image. If the projection then exceeds 14 CU, the
run stops for re-planning; no reduced design is preregistered.

**Limitations.**
- The tests are cluster-asymptotic.
- Only the first tested draft of each round is tested.
- The source label is computed from tensor equality (ties have measure zero).
- The global RNG seeds the random drafts. The control has its own generator.

**Custody and run order.** `run_scd1.sh` refuses to launch unless:
- the frozen hashes verify;
- G4 is DONE and not FAIL or INVALID;
- the shard has at most one earlier attempt. Refusals don't count, and attempts are archived and never overwritten.

`colab run`'s exit code is appended to each log. The analyzer keeps only records whose arm, index and seed match
the design, preferring an ok copy.

**Review.** One light review […] said DO NOT FREEZE, with one CRITICAL and six
MAJOR findings. All seven were verified and addressed:
1. The fix patch is now applied by line index to the live `__call__` (the text also appears in the unused
   `__call__max`). Tier 0 had already patched the right line.
2. The conditioning is now stated explicitly.
3. The carry chain resets on forward gaps, shapes are asserted, image completeness gates validity, and dtypes are
   logged.
4. Attribution is gated on a valid PASS, paired by item on the same ratio estimand, with an equivalence margin.
5. The q(d) > 0 and control-coverage checks are added, q is normalised for T, and undefined statistics give INVALID.
6. The 24-image fallback is removed.
7. The launcher now gates on G4, the frozen hashes and the retry limit.
