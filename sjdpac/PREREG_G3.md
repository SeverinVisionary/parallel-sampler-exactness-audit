# SJD-PAC G3 preregistration (frozen before any G3 data; AI-prepared, 2026-11-19)
Design reviewed […]. Frozen files are hashed in `FREEZE_G3.sha256`. Code: `g3_run.py` (G2's instrument plus the fields
below), `analyze_g3.py` (this gate, exactly), `run_g3.sh`.

**Provenance (disclosed).** G2 (`PREREG_G2.md`) ended INCONCLUSIVE: pooled T_rest −0.0033 nats/round, p 0.048.
After G2 closed, T_rest split by root stratum showed opposite signs: recycled −0.0101 (t −4.6), residual root +0.0084
(t +3.3), D −0.0185 (t −5.4) ([…]). That hypothesis was chosen from G2's data, so G2
cannot claim it. G3 is a standalone confirmatory test on fresh prompts and seeds. G2 is not pooled.

**Question.** Given the root state and sibling 0, are the code's siblings 1–2 drawn from the recorded proposal
(without replacement, s_0 removed)? Under that premise H0′, E[T_rest | H_t, s_0] = 0 exactly, because the 2-sibling
recursion on (p_1, q∖s_0) is exact. The root stratum is fixed by the previous round's coins before the siblings are
drawn (scheduler L183 before L208), so T_rest is mean-zero within each stratum. H0′ follows from the paper's premise.

**Setup.** As G2: Lumina-mGPT-7B-768 @755e7e40, bf16, 768², window 64, W=3, D=3, CFG 3.0, image top-k 2000, T=1,
authors' code unmodified (KangJialiang/SJD-PAC @4fbc099), Colab L4.
- Prompts: 192 PartiPrompts rows, `random.Random(20261119).sample` from the rows not in G1/G2's 96, in ascending
  index order. Seeds 20001+i for i = 0..191.
- Four shards a–d of 48 images (items 48k..48k+47). A refused Colab allocation is queueing, not a failure. A failed
  shard may be rerun once with the same items and seeds; images are deduplicated by index (first copy kept).
- An optional 2-image GPU instrument diagnostic (items 0–1, seeds 95001+i) may run before the shards. It is never
  analysed.

**Instrument.** G2's wrapper and 63 fields, plus:
- 63–67 (V1e): keep the real s_0, redraw 8 ordered pairs (s_1, s_2) without replacement from q∖s_0 (own generator),
  and record the mean T*_rest and its bands;
- 68: m_1 = Σ(p_1 − q_1)_+;
- 69: V1e mean of E*.

**Strata** (primary rounds = all but each image's first):
- recycled = field 28 = 1;
- residual root = field 28 = 0 and not a uniform pad.

Forced rounds with a_0 = 1 stay in with T_rest = 0.

**Co-primary A.** D = μ_recycled − μ_residual_root of T_rest. Stratum ratio means; one paired influence value per image
(an empty stratum contributes zero); Student t with n−1 df, two-sided. 99.9% CI reported.
**Co-primary B.** 2-df image-clustered Hotelling on (μ_recycled, μ_residual_root) → F(2, n−2).
**Gate.** α 0.001 each, single look, family-wise ≤ 0.002.
- PASS: A or B at p ≤ 0.001.
- Otherwise NOT CONFIRMED, with the D interval. There is no KILL; G2's pooled bound stands.

**Secondary C (prespecified, not in the gate).** Acceptance excess E_t = (1−a_0)[(a_1 − (1−m_1)) + (1−a_1)(a_2 −
(1−m_2))]. It is null-zero under H0′ and under the flag-marginal premise. Reported pooled and by stratum, with its p.

**Validity (all required).**
- G2's V1a–V1d and V3.
- V1e: |t| < 4 for T*_rest in each stratum, for D* and for E*; Hotelling p > 0.001.
- V2:
  - ≥ 80,000 primary rounds;
  - ≥ 90% of 192 images ok and ≥ 43 per shard;
  - both strata present in every ok image;
  - handoff exact in every non-first round;
  - no NaN in any contrast (T_rest and E included);
  - |Σp−1| and |Σq−1| < 1e-5;
  - records = sampler calls; no record errors;
  - no V1e-untestable round with a_0 < 1.
- If any check fails: INVALID. Fix the instrument and rerun once; the gate is unchanged.

**Selftest (CPU, gated).** G2's (i)–(v), plus:
- (ii-b) E[T_rest | s_0] = 0, its bands and E[E | s_0] = 0 by exact enumeration for every eligible s_0 (float64
  < 1e-10), with truncated and disjoint supports;
- V1e and E* |t| < 4 in the null Monte Carlo;
- the defect toy with a_c0 ∈ (0.25, 0.75), where each stratum's T_rest and E and D itself are checked against exact
  enumeration (|z| < 4), with |D_exact| > 4 SE as a positive control.

**Predictions registered before G3** (not used for α):
- D < 0, with recycled < 0 < residual root ([…]);
- E < 0 in both strata ([…]);
- the exact-null sub-stratum null on T, T_s0, T_rest and E.

**Report-only:**
- exact-null sub-stratum (residual root after a previous round with acc_len 1 and k* ∈ {1, 2}; […]): T, T_s0,
  T_rest, E;
- stratum means of T_rest and T_s0 (T_s0 strata are not null-zero);
- pooled T_rest (G2's co-primary) and its bands;
- U, S, T strata, mechanism, duplicates (recycled), a_0 = 1 count.

**What a PASS means.** State-conditional: given the root state, the code's siblings 1–2 are not the recorded proposal,
and this moves the gated rule's first-token law measurably on the real model. It is not an output-level bias claim. The
released sampler's output-level number stays U and the pooled T_rest bound from G2.

**Power and compute.**
- Power from G2's per-image SD (noncentral t, α 0.001): 88% at 0.6× the G2 effect and 67% at 0.5×.
- About 192 × 110–130 s ≈ 6–7 L4-h ≈ 12–14 CU, including setup. The cap is 25 CU, including any rerun […].

**Limitations.**
- Cluster-asymptotic t and F tails.
- Coin and draft generators share a seed; their independence is assumed.
- Float32 sampler arithmetic: identity error 1.1e-7 in the selftest; epsilon ≤ 3e-19.
- Only the first token of each round is tested.
