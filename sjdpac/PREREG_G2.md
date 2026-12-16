# SJD-PAC G2 preregistration (frozen before any G2 data; AI-prepared, 2026-11-18)
Design reviewed […]. Frozen files are hashed in `FREEZE_G2.sha256`. Code: `g2_run.py` (generation, per-round records,
contrasts), `analyze_g2.py` (this gate, exactly).

**Question.** SJD-PAC's verifier is exact only if each round's root siblings are drawn without replacement from the
proposal it is given. The paper's losslessness claim rests on this premise (its Thm 2 is RSD Thm 3.1). In the code
(KangJialiang/SJD-PAC @4fbc099, scheduler L186–220) the next round's siblings are a kept old draft plus draws from
the previous round's residual, while the proposal recorded for them is the previous round's target. Do these siblings
violate the premise measurably on the real model? The test compares the gated (exact multi-draft) rule's committed
first-token law with the target law at the paper's settings.

**Setup.** As G1: Lumina-mGPT-7B-768 @755e7e40, bf16, 768², window 64, W=3, D=3, CFG 3.0, image top-k 2000, T=1,
authors' code unmodified, Colab L4. Prompts are the frozen `prompts_g1.json` set (96 PartiPrompts).
- Look 1: items 48–95, seeds 1+i. These were never run in G1.
- Look 2: only if look 1 gives no PASS. Items 0–47 with new seeds 10001+i. Look 2 pools all 96 images.

**Instrument.** The sampler is wrapped without settrace:
- before the call, the sampler's own preprocessing lines run on clones of its inputs (shadow);
- the coin generator's state is saved, and the coins are replayed after the call;
- a settrace frame check runs on the first 25 rounds of every image.

Each round t gets one 60-field record (`g2_run.py` header).

**Per-round contrasts** (`g2_run.contrasts`):
- f(y) = max(log p(y), −30), where p is the root target before the call.
- G_t = Σ_k gated_t(k) f(s_k) + P(all rejected)·E_R[f]. This is the gated rule's expected f, with coins and residual
  draw integrated out and siblings as realised.
- T_t = G_t − E_p[f], split into T_s0 + T_rest:
  - T_s0 = a_0 f(s_0) + (1−a_0)·E_{p_1}[f] − E_p[f];
  - T_rest = T_t − T_s0.
- Both parts have conditional mean exactly 0 if the siblings follow the recorded proposal. On chain-origin rounds
  sibling 0 is marginally correct, so the signal is expected in T_rest, which has much lower variance ([…]).
- Band versions use the indicators of rank bands {mode, ranks 2–10, 11–100} under p.

**Primary rounds:** every round except each image's first (the initial drafts come from `randint` with replacement).

**Co-primary 1.** μ = Σ_i Σ_t T_rest / Σ_i R_i. Image-clustered ratio estimator, Student t with n−1 df, two-sided.
**Co-primary 2.** Image-clustered Hotelling T² on the three band contrasts of T_rest → F(3, n−3).

**Validity (all required before the gate is read).**
- V1a: the coin replay reproduces the sampler's (acc_len, acc_row) in every round, and the full acceptance map plus
  p, q at the tree tokens equal the sampler frame in every frame-checked round.
- V1b: commit calibration of the code's commits against the code-rule closed form (4 categories, each |z| < 4).
- V1c: realised-vs-integrated calibration, image-clustered |t| < 4, for each of:
  - f of the committed token against the code rule (C_t);
  - f of the gated token (first passing root coin, else the code's residual draw) against G_t;
  - each band indicator for both.
- V1d: in-situ null control. Each round, 8 sibling triples are redrawn without replacement from the recorded q
  (separate generator), and T* and T*_rest are recomputed on the real (p, q). Requirements: |t| < 4 for both means,
  and band Hotelling p > 0.001.
- V2:
  - ≥ 20,000 primary rounds per look; ≥ 90% of images ok;
  - no NaN in any contrast (residual terms enter only when P(all rejected) > 0);
  - |Σp − 1| and |Σq − 1| < 1e-5 in every round;
  - records equal sampler calls, and no record errors.
- V3: step compression in [4.0, 5.3].
- If any check fails: INVALID. Fix the instrument and rerun that look once. The gate is unchanged.

**Gate.** α = 0.001 per co-primary per look; the family-wise rate is at most 0.004.
- PASS: co-primary 1 p ≤ 0.001 OR co-primary 2 p ≤ 0.001.
- Look 1 without PASS → look 2. KILL is decided only at look 2.
- KILL (look 2): no PASS AND the 95% CI of μ (T_rest) lies within ±0.002 nats/round. This is a mean claim only;
  band equivalence is not claimed.
- Otherwise INCONCLUSIVE, with the CI reported as the bound.

**Report-only** (no decision rests on these):
- U = C_t − E_p[f]: the released sampler's total first-token bias against the target (= T + S). U can cancel.
- T (full) and T_s0;
- S (G1 replication);
- strata:
  - recycled sibling 0 (labelled: not a null-zero stratum; it conditions on the previous coin);
  - residual-drawn root;
  - uniform pad;
  - image root;
  - first rounds;
- handoff rate;
- mechanism rate (s_1, s_2 where the previous residual row is positive);
- duplicate-sibling rounds;
- per-half sign; nats per image.

**What a PASS means.** The drafts the code hands its verifier violate the premise under which the verifier is exact,
measurably on the real model at the paper's settings: the exact multi-draft rule, run on those drafts, does not return
the target law of the first token. Combined with G1, both code defects are measured on the real model. The released
sampler's own bias against the target is U, reported separately. Only the first token of each round is tested.
**What a KILL means.** The recycled-sibling effect on the first token is below 0.002 nats per round. The defect stays
proof-level.

**Compute.** One L4 VM per look. Expected 48 images × ~80–100 s plus about 3 min setup ≈ 1.3 h, about 2–3 CU. The
script caps itself at 2.5 h. Both looks stay well under 25 CU.

**Limitations, fixed in advance.**
- Student and Hotelling tails are approximate for unequal cluster sizes.
- The coin and draft generators are seeded identically; their independence is assumed ([…]).
- No bf16 agreement check against teacher-forced logits.
- The scheduler's 1e-20 residual epsilon is part of the code as run.

**Amendment 1 (2026-11-19, after look 1 ran; instrument only).**
- Look 1 (`results/g2_gpu_1.*`, 48/48 images) was INVALID on V1a: the frame check matched in 1,192 of 1,200 rounds.
  The coin replay itself reproduced the sampler's return in every round.
- Cause, found by a two-image GPU diagnostic (LOOK "diag": items 0–1, seeds 90001+i, outside both looks; frame
  check on every round; `results/g2_gpu_diag_nanequal.*`):
  - In every round the acceptance maps were identical. The second diagnostic (`results/g2_gpu_diag.*`, NaN-aware
    check) found 1,005/1,005 rounds exact, with finite p and q bitwise equal.
  - Every failing round had NaN at some tree token: the sampler's own 0/0 residual rows at forced point-mass
    positions such as newlines. `torch.equal` treats NaN ≠ NaN.
- Fix: V1a compares NaN-aware, with NaN positions required to coincide and finite entries required to be bitwise
  equal. Fields 60–62 record acceptance-map differences, the max finite |Δp| and |Δq|, and NaN-position mismatches.
  The shadow also now clones the whole input and slices it as the sampler does; this is harmless.
- A second diagnostic with the fixed check, plus the CPU point-mass selftest (now frame-checked), confirm the fix
  before the rerun.
- The analyzer's report-only stratum loop crashed on an empty stratum; it now skips strata with fewer than 3 images.
  It also reads 60- or 63-field records.
- **Disclosure:** the invalid run's co-primary values were printed before the crash and were seen. Co-primary 1 was
  +0.00006 nats/round (SE 0.0022, p 0.98) and co-primary 2 p = 0.65 (`results/g2_look1_invalid_analysis.txt`).
- As preregistered, look 1 is rerun once with the fixed instrument (same items and seeds), and its rerun is the look.
  The question, records' meaning, statistics, α and gate are unchanged. Frozen hashes are updated in
  `FREEZE_G2.sha256`.
