# SJD-PAC G1 preregistration (frozen before any G1 data; AI-prepared, 2026-11-18)
Design reviewed […]. Frozen files are hashed in
`FREEZE_G1.sha256`. Code: `g1_run.py` (generation + per-round records), `analyze_g1.py` (this gate, exactly).

**Question.** Does SJD-PAC's longest-path selection rule (KangJialiang/SJD-PAC @4fbc099, scheduler L158–176) commit a
different law of the first token than the gated rule (first accepted sibling), on the code's own draft trees, at the
paper's settings on its own model? This is a rule-versus-rule contrast. It does not by itself measure bias against the
AR target, because recycled siblings (the second defect) mean the gated rule is not exact on these trees either.

**Setup.** Lumina-mGPT-7B-768 @755e7e40, bf16, 768², window 64, tree W=3 D=3, CFG 3.0, image top-k 2000, T=1,
authors' code unmodified. Pins and stubs as in […] (G0). Prompts: 96 PartiPrompts frozen in
`prompts_g1.json` (google-research/parti @5a65797, rule `random.Random(20261118).sample(range(1632), 96)`), seed 1+i.
Main set: items 0–47 (shards a, b). One extension allowed: items 48–95 (shards c, d).

**Per round t** (every call of the sampler), from its own tensors:
- node acceptance probabilities a_k (sibling k given the earlier ones rejected), h_k (sibling k has an accepted
  child), code_t(k) and gated_t(k) in closed form, and Δ_t(k) = code_t(k) − gated_t(k);
- f_t(y) = max(log p0_t(y), −30), where p0_t is the code's processed root law read before the call.

**Co-primary 1.** μ = Σ_i X_i / Σ_i R_i, with X_i = Σ_t S_t over image i, S_t = Σ_k Δ_t(k) f_t(s_k), and R_i = rounds.
Image-clustered SE from X_i − μ R_i, Student t with n−1 df, two-sided.
**Co-primary 2.** Signed mass shift per round in root-probability rank bands: mode, ranks 2–10, 11–100 (the fourth
band, 101–2000, is linearly dependent). Image-clustered Hotelling T² → F(3, n−3).

**Validity (all required before the gate is read).**
- V1: commit calibration of the code's realised commits against code_t (4 categories, each |z| < 4); node
  calibration of realised coins against a_k (each |z| < 4); score-weighted calibration |t| < 4; paired common-coin
  D_t = f(code commit) − f(gated commit) minus S_t, cluster |t| < 4.
- V2: at least 20,000 rounds per look and no NaN in any record.
- V3: step compression (generated tokens / forwards) in [4.0, 5.3].
- If any check fails: INVALID; fix the instrument and rerun the failed shard once. The gate is unchanged.

**Gate.** α = 0.001 per co-primary per look (two co-primaries × two looks, about 0.004 family-wise).
- PASS: co-primary 1 p ≤ 0.001 OR co-primary 2 p ≤ 0.001 (at look 1, 48 images; or look 2, 96 images).
- Look 1 without PASS → run the extension (look 2). KILL is decided only at the final look.
- KILL (look 2): no PASS AND mean per-tree TV(code_t, gated_t) ≤ 0.005 AND the 95% CI of μ lies within ±0.002 nats/round
  AND co-primary 2 p > 0.05.
- Otherwise INCONCLUSIVE.

**Report-only** (no decision rests on these):
- μ restricted to image-root rounds, and to clean-root rounds (sibling 0 freshly drawn);
- μ per shard;
- mean per-tree TV;
- expected accepted length per round under both rules;
- duplicate-sibling rounds;
- tensor dtypes;
- nats per image.

**What a PASS means.** The paper's "rigorously lossless" selection rule changes the committed-token law on the real
model at its own settings, relative to the exact multi-draft rule. It does not quantify bias against the target.
**What a KILL means.** At these settings, the rule effect is bounded below 0.005 per round by the TV bound. The defect
stays proof-level.

**Compute.** Two L4 VMs in parallel (shards a, b), each capped at 2.5 h by the script; expected ≈ 45 min each,
about 3 CU in total. The extension, if needed, costs the same. Both looks together stay under 25 CU.
**Limitations, fixed in advance.**
- The acceptance coins and the tree draws come from generators seeded identically; their independence is assumed,
  and V1 would show a gross violation.
- No bf16 agreement check against teacher-forced logits: both rules use the code's own p.
- The second defect is not measured here.

**Amendment 1 (2026-11-18, before any G1 data; instrument only).** Shard a's first run produced no data: every image
went out of memory. The cause was the settrace capture keeping each round's full `p`/`q` alive ([…],
diagnosis). The tracer now keeps only small CPU copies, and the frozen hashes are updated in `FREEZE_G1.sha256`.
The question, records, statistics and gate are unchanged.
