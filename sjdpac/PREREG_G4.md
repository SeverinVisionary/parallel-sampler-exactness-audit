# SJD-PAC G4 preregistration: fix positive control (frozen before any G4 data; AI-prepared, 2026-11-20)
Scope and order were set […]: the fix control
is the first GPU step, in the live handoff, with a preregistered equivalence margin. Budget: […]
36 CU cap for the audit's GPU phase (2026-11-20). Frozen files are hashed in `FREEZE_G4.sha256`. Code: `g4_run.py`
(G3's instrument plus the fix), `analyze_g4.py` (this gate, exactly), `run_g4.sh`.

**Question.** G3 found that the code's siblings 1–2 at the next root are not drawn from the recorded proposal (D
−0.0192, E −0.0432). Does a one-place fix of that mechanism remove the whole signal? If it does, the instrument
attributes G3's signal to defect 2 and nothing else. If it does not, the audit's real-model instrument cannot be used
as planned, and the audit expansion stops ([…] kill rule).

**The fix** (`apply_fix` in `g4_run.py`, applied in the wrapper to the tensors the sampler returns, before the
scheduler builds the next round's tree):
- for every returned residual column j = 1..res_len−1, keep sibling 0 as the code drew it;
- redraw siblings 1..W−1 without replacement from that column's recorded proposal (`r[3][0, j]`) with sibling 0
  removed, using a dedicated generator (seed 990000 + image seed).

Column 0 (the committed token), the returned proposal and uniform-pad columns are untouched. So are the authors' sampler
lines, the current call's coins and their generator. The scheduler consumes the patched tokens and the returned scores
(its L923–924). Column 1 supplies the next root, column 2 its children, and later columns row 0 only. The model then
runs on the fixed tree, so the fix lives in the live handoff.

Under the fix, H0′ holds by construction for every eligible next root: conditional on the pre-redraw state, the
stratum and s_0, siblings 1–2 follow q∖s_0 without replacement. So E[T_rest] = E[E] = 0 in each stratum. A next root
is eligible when q∖s_0 has at least W−1 positive entries. A root left unfixed is V1e-untestable in the next round,
and G3's validity rule allows no such round with a_0 < 1, so it can only contribute an exact-zero contrast.

Sibling 0 is unchanged in the current call. Later trajectories, S and T_s0 can still differ from G3's, because the
model sees a different tree.

Fields 70–73 record:
- the columns redrawn;
- the columns left;
- L_t;
- the next root's status (redrawn, left, or not a residual column).

**Setup.** As G3: Lumina-mGPT-7B-768 @755e7e40, bf16, 768², window 64, W=3, D=3, CFG 3.0, image top-k 2000, T=1,
KangJialiang/SJD-PAC @4fbc099 (scheduler sha256 aefde379…), Colab L4.
- Prompts: 144 PartiPrompts rows, `random.Random(20261120).sample` from the rows not in G1/G2's 96 or G3's 192
  (asserted in `fetch_code`). Seeds 30001+i, i = 0..143.
- Three shards a–c of 48 images. A refused allocation is queueing. A failed shard may be rerun once with the same items
  and seeds.
- Custody: `run_g4.sh` never overwrites an attempt. An earlier log is moved aside as `.attemptN`. The analyzer first
  keeps only records whose index, prompt row and seed match this design, then deduplicates by index (first copy kept).
- An optional 2-image diagnostic (seeds 96001+i) may run first. It is never analysed, and custody rejects it.

**Strata, contrasts, controls.** As G3 (`PREREG_G3.md`): recycled (field 28 = 1) and residual root (field 28 = 0,
not a pad), all rounds but each image's first. The per-round contrasts T_rest and E and the V1d/V1e in-situ controls
are G3's own code, with one amendment (review finding 2). V1d's full-triple control replaces sibling 0 too, so its
residual-after-sibling-0 terms (fields 47–50) now come from the control triple. G3 reused the real sibling 0's
residual, which could bias T*_rest and give a false INVALID. G3's V1d passed regardless, with T*_rest t +0.39.

**Gate: equivalence, all three required.** Each uses a 90% two-sided image-clustered t interval (n−1 df), i.e. TOST at
α 0.05 per contrast. All three must hold, so no multiplicity correction is applied. Each margin is half the effect
under the code, as measured on G3's first 144 images (dry run below). A margin is a tolerated residual effect: half
the code's.
- P1: D = T_rest(recycled) − T_rest(residual root) lies inside ±0.0096 (code −0.0192).
- P2a: E in the recycled stratum lies inside ±0.0097 (code −0.0193).
- P2b: E in the residual-root stratum lies inside ±0.0393 (code −0.0785).

E is bounded per stratum, so no cancellation between strata can pass. Stratum T_rest is report-only: at n = 144 its
SEs (0.0017, 0.0024) are too large for a margin below G3's stratum effects (−0.0084, +0.0095) to have useful power.
- **PASS:** all valid and P1–P2b hold.
- **FAIL (measured residual effect):** an interval leaves its margin and, for that contrast, either the point estimate
  lies outside the margin or 0 lies outside its 99.9% interval. The audit expansion stops, and the instrument is
  investigated before any other real-model audit.
- **NOT ESTABLISHED (imprecise):** an interval crosses its margin without a measured residual effect. This is reported
  as an underpowered control, not as a failure.
- **INVALID:** a validity check fails. Fix the instrument and rerun once with the gate unchanged.

**Validity (all required).** G3's V1a–V1e, V2 and V3, with two changes and one addition.
- V2: at least 60,000 primary rounds (G3's 80,000 scaled to 144 images; G3 had 512 per image); at least 90% of 144
  images ok and at least 43 per shard.
- V4 (new; review finding 1): the fix ran. In every round, columns redrawn + columns left = max(0, L_t − acc_len − 1),
  using L_t as recorded (53 here). The fix is on in every round, and at least one column was redrawn. Next roots left
  unfixed are counted, and V2's V1e rule covers them.

**Selftest (CPU, gated; the GPU run repeats it before any image).** G3's (i)–(v) and (ii-b), plus (vi), the fix toy
(G3's two-round defect instance with the fix on round 1). It requires:
- E[T_rest] and E[E] = 0 exactly (< 1e-6; the toy's inputs are float32) in both strata, by enumeration of the fixed
  law. In this instance the recycled stratum is identically 0, as in G3's toy, so the residual-root stratum carries
  the test: under the code its exact T_rest is +0.046;
- Monte Carlo through the wrapper with |t| < 4 in both strata;
- the fixed (s_1, s_2) pairs matching the without-replacement law given s_0 (χ² p > 0.001), in the recycled stratum
  and in the residual-root stratum (its most frequent s_0);
- no impossible pair (zero proposal mass, or equal to s_0);
- every residual column redrawn;
- distinct siblings;
- the handoff exact in all 3,000 two-round draws;
- under matched RNG states, fixed and unfixed returns differing only in rows 1..W−1 of columns 1..res_len−1, with the
  proposal tensor identical (200 draws).

**Dry run (before freeze, recorded).** `analyze_g4.py` was run on G3's first 144 images: the unfixed code, with fix
fields filled as if every residual column were redrawn, to exercise V4. All validity checks were ok. All three
intervals failed as measured residual effects (verdict FAIL):
- D −0.0179, 90% CI [−0.0226, −0.0132];
- E −0.0193 (recycled) and −0.0785 (residual root).

Custody rejected an injected diagnostic record. This run shows the gate's direction and its SEs on real data. It is
not a G4 result.

**Power** (a projection from G3's variance, assuming true effects of 0 under the fix). It uses the dry run's per-image
SEs at n = 144: D 0.00283, E 0.0012 and 0.0017.
- At n = 144: P1 92%, P2a and P2b ≈ 100%, jointly about 92%.
- Sensitivity, 130 valid images with SEs 25% larger: P1 about 64%.
- The […] n = 96 would give P1 about 77%, so n = 144 is used (deviation disclosed).

**Predictions** (not used for α):
- PASS;
- S replicates (t > 4);
- T_s0 stays non-zero by stratum with the pooled value null;
- no duplicate-sibling rounds;
- U stays not significant.

**Report-only:**
- D's two-sided test against 0;
- the D difference G4 − G3;
- the Hotelling test on the stratum means;
- E by stratum, T_s0 by stratum, pooled T_rest, U, S;
- fix column counts, handoff, duplicates.

**What a PASS means.** Equivalence on G4's own trajectories. With the defect-2 mechanism fixed in the live handoff, the
instrument's defect-2 contrasts (D, and E in both strata) are within half of the code's values of zero. This supports
attributing G3's signal to that mechanism. It is not a same-state comparison: G4's prompts and trajectories differ from
G3's. It is also not a claim that the fixed sampler is exact. Defect 1 (S) is untouched, and only the first token of
each round is tested.

**Compute.** About 144 × 120–130 s ≈ 5 L4-h plus setup, ≈ 9–10 CU, including at most one shard rerun. The cap is 14 CU
for G4 within the approved 36.

**Limitations.** G3's, plus the following:
- the fix generator is separate from the code's coins, and the independence of the two is assumed;
- columns whose q∖s_0 has fewer than W−1 positive entries are left as the code returned them. For next roots this is
  covered by the V1e rule, as above.

**Review.** One light review […] said DO NOT FREEZE, with one CRITICAL and six
MAJOR findings. All seven were verified and addressed before freeze:
1. V4 used a wrong cutoff (L_t is 53; three G3 rounds have acc_len 52 and correctly zero redraws). It now checks every
   round against the recorded L_t.
2. The V1d control fields are fixed.
3. The support-exception wording is fixed.
4. The PASS meaning is narrowed.
5. The selftest is strengthened.
6. Custody checks are added.
7. The gate is changed: per-stratum E bounds, no stratum T_rest margin, a three-way outcome and a power
   sensitivity.
