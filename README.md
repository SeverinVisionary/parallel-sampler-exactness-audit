# Exact in Proof, Not in Code: audit records and code

Records and code behind the paper *Exact in Proof, Not in Code: Auditing Lossless Parallel Samplers for
Autoregressive Image Generation* (Hanyu Yang, 2026). The paper points here for its proofs (`appendix/`), code locations,
the Tier 0 toy designs and full results, the Tier 1 diagnostics, attempt histories and compute.

```bash
./reproduce.sh              # checksums, then the nine Tier 1 analyses re-derived from the run logs (~1 min)
./reproduce.sh --upstream   # also fetch the audited upstream files at their pinned commits and check hashes
./negative_control.sh       # a tampered run log must make reproduce.sh fail
```

Requirements: Python 3 with numpy 2 or later for the analyses (the expected outputs print numpy 2 scalar reprs). The Tier 0 toys need torch 2.5.1 and transformers 4.47.1.
The GPU runs are documented, not re-run: each needs a 24 GB (L4) or 40 GB (A100) GPU and the model weights.

## Upstream code

No audited sampler is copied into this repository. `fetch_upstream.sh` downloads each file listed in
`upstream.tsv` from GitHub at its pinned commit, checks its sha256, and writes it where the harnesses read it.
The Tier 1 run scripts clone the same commits themselves. Two adaptations are the exception. `shadow()` and `replay()` in
`sjdpac/g2_run.py` to `g4_run.py` adapt SJD-PAC's preprocessing and acceptance-coin lines (Apache-2.0).
`s2t()` in `exactness_audit/pure1/pure1_run.py` and `pure2_run.py` adapts about ten lines of PURE's
`sampling_logits2tokens` (MIT). `NOTICE` gives both.
The prompt list `sjdpac/prompts_g1.json` holds 96 PartiPrompts (Apache-2.0, also in `NOTICE`).

| Sampler | Repository | Commit |
|---|---|---|
| SJD | tyshiwo1/Accelerating-T2I-AR-with-SJD | `b389cfb2` |
| SJD-PAC | KangJialiang/SJD-PAC | `4fbc099` |
| PURE | nonwhy/PURE | `2c6ae901` |
| SCD (MC, GS, Janus-Pro, Cosmos) | junhyukso/SCD | `7322379d` |
| Lumina-mGPT-2.0 | Alpha-VLLM/Lumina-mGPT-2.0 | `0a54b9e0` |
| SimpleAR | orangeesea/SimpleAR | `10a046a8` |

## Code locations at the pinned commits

| Sampler | File and lines | What is there |
|---|---|---|
| SJD | `scheduler/jacobi_iteration_lumina_mgpt.py` L134-315 | `SpeculativeSampler`. L218-229 re-run the residual through the full processor list with a hand-rebuilt prefix. |
| SJD | `scheduler/logit_processor_3dim.py` | `MultiTokensVLLogitsProcessor`, `MultiTokensInterleavedTopKLogitsWarper` |
| SJD | `test_emu3.py`, `test_llamagen.py` | the other two model paths (LlamaGen top-p in the residual processor list) |
| SJD-PAC | `scheduler/sjd_pac_iteration_lumina_mgpt.py` L116-222, L432-489 (sha256 `aefde379...4441`) | L152-156 without-replacement correction; L208 residual sibling draw (ignores `self.generator`); L209-214 accepted tokens kept; L216-220 `p[first_sibling]` recorded as proposal; L924 outer-loop handoff (`input_token_scores = additional_scores`). When the full window is accepted (`acc_len = L_t`) the new root is drawn unverified from the uniform pad. |
| PURE | `pure/test_pure_jacobi.py` L31, L40 | T = 0.9, `speculative_jacobi` |
| PURE | `pure/utils/jacobi_iteration_pure.py` L134-315 | identical to SJD `b389cfb2`; main call L106-108, residual L226-229 |
| PURE | `pure/utils/logit_processor_3dim.py` L65, L202 | admits tokens 4-8195 only (`inference_solver.py` L157 admits 4-8195 and 65536-73727); `.mean()` slab-averaged entropy top-k |
| SCD-MC | `lumina1/scheduler/jacobi_iteration_lumina_mgpt_SCDMC.py` L134-398 (sha256 `898e00b4...`) | L293 stores `draft_prob`; L318 commented `#break`; handoff L1213-1245 → L461-512 → L689-781 |
| SCD Janus-Pro | `janus_pro/scheduler/jacobi_iteration_lumina_mgpt.py` | `_call_maximal` L334-417; L391 stores `draft_prob` |
| SCD Cosmos | `cosmos/cosmos1/models/autoregressive/sjd/speculative_sampler.py`, `model.py` L540-660 | `next_draft_probs = advanced_probs[:, m:]`; +1e-10 residual floor; flag-off `advanced_tokens` |
| SCD-GS | `lumina1/scheduler/jacobi_iteration_lumina_mgpt_GS.py` L36-53, L168-349, L1193-1195 | Gumbel coupling |
| Lumina-mGPT-2.0 | `lumina_mgpt/scripts/sample.sh` | `--cfg 4.0 --top_k 4096 --temperature 1.0 --speculative_jacobi` |
| Lumina-mGPT-2.0 | `lumina_mgpt/generate_examples/sjds.py`; `lumina_mgpt/generate_examples/jacobi_utils_static.py` L346-377, L981-985 | `SpeculativeSampler`, `get_reject_sampling_logits`; `create_logits_processor` |
| Lumina-mGPT-2.0 | `lumina_mgpt/generate_examples/logit_processor_3dim_static.py` | `TopnsigmaLogitsWarper3d`, `get_statistics_with_invalid_values`, `get_topnsigma_mask` |
| Lumina-mGPT-2.0 | `inference_solver.py` L514-548 | serial path |
| SimpleAR | `generate.py`; `simpar/model/language_model/sjd2_scheduler.py` | `SJD2Scheduler(jacobi_window_len=1, is_sjd2=False)`; `perform_sjd` |

Copies in the same lineage, read but not run: ARsample (`1a2dfb9`, `Lumina-mGPT/lumina_mgpt/jacobi_iteration.py`,
also `SJD/` and `zipar_iteration.py`), GSD (`4f08624`, `scheduler/jacobi_iteration_lumina_mgpt{,_sjd}.py`),
RealSR-R1 (`2da1e83`, a copy of PURE's Jacobi file), and Task-Transfer-VICL-VLMs (`21c07e5f`) and
Basha206/Lumina-mGPT-2.0 (`08cb35ea`), whose `sjds.py` is byte-identical to Lumina-mGPT-2.0's.

The top-n-sigma note in the paper rests on `get_statistics_with_invalid_values` in
`logit_processor_3dim_static.py`. It writes in place into a view made by `expand_as`, which zeroes the mean of the
valid logits, so the spread it computes is their RMS. The check ran under PyTorch 2.5.1. The repository pins
2.3.1, where this was not tested.

## Tier 0: exact-law toys on CPU (`exactness_audit/tier0/`)

Each harness runs the upstream sampler class unmodified (any shim is stated in its docstring) on a small synthetic target whose exact committed law is
known, and compares the empirical law with it. Exploratory, not preregistered. `run_all.sh OUTDIR` regenerates
the SJD, SCD-MC (code, break, fix), SCD-MC Janus-Pro, Cosmos, SCD-GS code-arm, PURE, Lumina-mGPT-2.0, SimpleAR and
SJD-PAC records into OUTDIR for comparison with the shipped ones (1-2 CPU-hours; torch 2.5.1, transformers 4.47.1).
The SCD-MC replicates and the other SCD-GS rows were run by hand with the arguments stored in each record.

| Sampler | Harness | Record |
|---|---|---|
| SJD, T = 1 and T = 0.7 | `tier0_sjd.py` | `tier0_sjd_N100k.jsonl` |
| SCD-MC: code, `#break` restored, L293 fix | `tier0_scdmc.py`, `tier0_scdmc_T.py` | `tier0_scdmc_N200k.jsonl`, `tier0_scdmc_replicates.jsonl` |
| SCD-MC Janus-Pro port | `tier0_scdmc_janus.py` | `tier0_scdmc_janus.jsonl` |
| SCD Cosmos port | `tier0_cosmos.py` | `tier0_cosmos.jsonl` |
| SCD-GS | `tier0_scdgs.py` | `tier0_scdgs.jsonl` |
| PURE: static and slab top-k, T = 1 and 0.9, fixes | `tier0_pure.py`, `tier0_pure_mfix.py` | `tier0_pure.jsonl`, `tier0_pure_mfix.jsonl` |
| Lumina-mGPT-2.0: code and fix, broad and sharp rows | `tier0_lmg2.py` | `tier0_lmg2.jsonl` |
| SimpleAR SJD2 (window > 1) | `tier0_simplear.py` | `tier0_simplear.jsonl` |
| SJD-PAC defect 1, synthetic trees | `sjdpac/sjd_original_check.py` (+ `sjdpac/sjd_enum.py`, exact enumeration) | `sjdpac/results/original_check_N200000.txt` |

## Tier 1: preregistered real-model runs

Each run's plan (`PREREG_*.md`), run script and analyzer were hashed into `FREEZE_*.sha256` before launch, and the
runs used Colab GPUs.
Each run log holds one `RESULT_IMG` line per image with the per-round records compressed inside it, and the
analyzer reads only those lines. `RUN_STATUS_*.json` records the outcome of each shard.

| Run | Question | Shards (images) | Analysis |
|---|---|---|---|
| SJD-PAC G1 | defect 1 (longest-branch selection) on Lumina-mGPT 7B | `g1_gpu_a`, `g1_gpu_b` (48) | `results/g1_look1_analysis.txt` |
| SJD-PAC G2 | defect 2 (siblings drawn from the residual, recorded against p), first test; INCONCLUSIVE | `g2_gpu_1`, `g2_gpu_2` (96) | `g2_look1_analysis.txt`, `g2_look2_analysis.txt` |
| SJD-PAC G3 | defect 2, confirmatory, stratified by root kind | `g3_gpu_a`-`d` (192) | `g3_analysis.txt` |
| SJD-PAC G4 | fix positive control for defect 2 | `g4_gpu_a`-`c` (144) | `g4_analysis.txt` |
| SCD1 | SCD-MC code arm against the L293 fix arm; NOT CONFIRMED | code `scd1_gpu_a`, `b` (96); fix `scd1_gpu_f` (48) | `exactness_audit/scd1/results/scd1_analysis.txt` |
| PURE1 | out-of-support tokens on BSD100 inputs, serial arm | `pure1_gpu_s` (8, A100) | `exactness_audit/pure1/results/pure1_analysis.txt` |

**PURE2** (`exactness_audit/pure2/`) is an exploratory demonstration, not preregistered: two A100 images run with
the serial path's token mask in the Jacobi path, recorded in `results/pure2_gpu_m.json` (upper-range content tokens
1970/4096 and 2024/4096; the shipped mask allows none).

**Attempts that are not in the results.**

- G2: a first look-1 run was INVALID because `torch.equal` treats NaN as unequal in the replay check
  (`g2_gpu_1_invalid.*`, `g2_look1_invalid_analysis.txt`). It was rerun.
- G3: shard b lost its client connection after 3 images (`g3_gpu_b_fail1.*`) and was rerun with the same items.
- G4: shard c was refused an L4 22 times before it ran (`g4_gpu_c_refused*`). No attempt failed after it started.
- SCD1: attempt 1 of shard a lost its connection after 30 of 48 images (`scd1_gpu_a.attempt1.*`). The analyzer
  ran once on it with b and f and returned INVALID (`scd1_analysis_INVALID_a_fail1.txt`), which printed both arms'
  pooled estimates. The decision to exclude attempt 1 as superseded was made before shard a was rerun (48/48).
  A diagnostic shard (`scd1_gpu_diag.*`) ran at 80 s/image and was not analysed.
- G1, G2: CPU smoke runs, GPU diagnostic shards and one G1 shard that ran out of memory before the freeze are not
  included.
- PURE1: the plan went through three versions (v1, v2 not frozen) before v3 was frozen for the serial arm.
  Diagnostic attempt 1 was stopped after about 11 minutes because writing through `os.fdopen(os.dup(1))`
  bypassed the Colab stdout relay (`pure1_gpu_diag.attempt1.log`). Diagnostic attempt 2 (`pure1_gpu_diag.*`)
  completed 2/2 images and was never analysed.

## Compute

| Run | GPU | Compute units (CU) |
|---|---|---|
| G4 | L4 | about 9.5 |
| SCD1 | L4, about 4.6 h | about 7.7 (cap 14) |
| PURE1 | A100 | about 15.1 (3.6 diagnostics at 6.84 CU/h, 11.5 arm s over about 1.68 h) |
| PURE2 | A100, 754 s wall | about 1.4 |
| G1 | L4, about 3.8 h | about 6-7 |
| G2 | L4, about 4.8 h | about 8 |
| G3 | L4, about 7.2 h | about 12 |

G4, SCD1, PURE1 and PURE2 used about 33.7 of a 36-CU allocation. G1-G3 ran outside it. L4 figures are estimates
at about 1.7 CU per L4-hour and A100 figures at 6.84 CU/h, because the Colab command-line client does not report
CU. Hours are session time, including setup, so they run about 10% above the wall times in the logs.

## Preregistrations and frozen files

- **Published redacted.** The six `PREREG_*.md` are the frozen plans with reviewer identities, internal file names
  and internal approvals removed. Each removal is marked `[…]` and listed in `PREREG_REDACTIONS.md`. Because of
  these removals the copies no longer match the sha256 in `FREEZE_*.sha256`. The unredacted files are kept and can
  be checked against those hashes on request. The freeze dates rest on a private commit history, and no run log
  records a plan hash, so nothing in this repository by itself dates a plan before its data.
- **Run scripts and analyzers.** The shipped files differ from their frozen hashes by the run-once guard line
  (switched to `"DONE"` after each run), a two-line Apache-2.0 notice in `sjdpac/g2_run.py` to `g4_run.py`, and
  seven comments shortened to drop internal review attributions. Their match to the frozen versions was checked
  privately and cannot be checked from this repository.
- **Not included.** `FREEZE_G2.sha256` and `FREEZE_G3.sha256` also hash design-review briefs and syntheses, which
  are not published. Neither are internal notes that some docstrings and `RUN_STATUS_*.json` notes name (for example
  `COLAB_RUNS.md`, `EXACTNESS_CONDITIONS.md`, `g0_smoke.py`). Docstrings marked "AI-prepared" were drafted with AI
  assistance.
- **Internal names.** Frozen code mentions the project's internal folder (`research/q38_deadline_admission/`) and
  label (Q38) in messages and docstrings. Three failed-launch logs had a local tool path replaced by `<local>`.

## Proofs (`appendix/`)

| File | Holds |
|---|---|
| `appendix/appendix.pdf` | Definitions 1-3, Lemma 4, Proposition 5, Remark 6 and Lemma 8 restated with the paper's numbers; their proofs; the PURE1 bound $0.001^{1/8} \ge 0.42169$; the Lumina-mGPT-2.0 top-$n\sigma$ note (RMS spread, support 558 to 590 under a +10 shift, checked on PyTorch 2.5.1) |
| `appendix/appendix.tex`, `appendix/macros.tex` | LaTeX source; `tectonic -X compile appendix.tex` rebuilds the PDF |

## Not claimed

- Tier 0 toys show what each sampler does on a small synthetic target. They do not measure effect sizes on real
  images.
- Tier 1 tests use fixed prompts, one model each, and one GPU type. A null result is a null at the stated
  detection limits, not a proof that the code path is exact.
- The code locations are at the pinned commits only. Later commits in these repositories were not audited.
- PURE2 is exploratory. The G1-G4 freeze of run scripts and analyzers was checked privately, and the plans are
  public only in redacted form.

## Licence

Code: MIT (`LICENSE`). Records and documents: CC BY 4.0 (`LICENSE-DATA`). The adapted SJD-PAC lines and the
PartiPrompts list: Apache-2.0 (`LICENSE-APACHE`, `NOTICE`). The adapted PURE lines: MIT, with PURE's notice in `NOTICE`. Cite with `CITATION.cff`.
