# PURE Tier 1 preregistration, v3 (AI-prepared, 2026-11-21; freezes when FREEZE_PURE1.sha256 is written)
This is part of the exactness audit. The […] adopted a gated real-model
PURE arm of about 10 CU or less, inside the […] 36 CU cap. PURE's paper results come from the serial path, so
nothing here is a claim about PURE's reported numbers.

## History
- **v1** (per-round contrast against a replayed serial row): the light review […] said DO NOT FREEZE. The reviewer's first CRITICAL, verified, exposed **defect M**:
  - PURE's vocabulary holds 16,384 image tokens in two ranges, 4–8195 and 65536–73727. These are the LlamaGen
    codebook, mapped by `bpe2img`; `text_tokenizer.json` has 16,384 `IMGIMG` entries.
  - The serial processor (`inference_solver.py` L157, `MultiModalLogitsProcessor`) admits both ranges.
  - The Jacobi path's processor (`utils/logit_processor_3dim.py` L65) admits only 4–8195.
- **v2** (an output martingale with the serial row replayed on Jacobi logits): DO NOT FREEZE […].
  - The replay used the Jacobi CFG branch rather than serial CFG.
  - Two runtime blockers.
  - An unjustified scoring window and normal tail.
- **v3** drops every replay and uses only what M implies.

## Code fact (read, not measured; scoped per review round 3)
On the shipped Jacobi path, every image-content slot at offset ≥ 16 from the generated `<img_start>` gets
probability exactly 0 for every token in 65536–73727. A round commits at most L = 16 tokens, so any round that
commits such a slot already has the start token in its committed prefix. Its rows are then in the image phase, where
the VL mask applies. Slots closer to the start can sit in the same slab as a drafted start token and be processed
unmasked, so they are excluded. The mechanism:
- The target rows are masked to −inf there (`logit_processor_3dim.py` L65–71, L124–128).
- Random drafts can fall in that range (`img_vocab` is all 16,384 image tokens, L885), but they are accepted only if
  r < p̃(d)/q(d) = 0, which never holds.
- The resample row (`(p̃ − q)₊`, re-run through the same masked list) and the non-Jacobi steps use the same mask.

The diagnostic (2 images, `results/pure1_gpu_diag.log`) emitted 4,096 content tokens per image, all in 4–8195. That
is consistent with the code fact.

## Question
The event E for an output sequence: a well-formed 512² frame (start, two size headers, 64 rows of 64 content tokens
plus EOL, then end; `pure1_run.py: frame`), with at least one content token in 65536–73727 at offset ≥ 16 from the
start. Under the Jacobi path P(E) = 0. Does the serial path, the paper's path, produce E? If any serial image does,
the output laws differ, and TV(serial, Jacobi) ≥ P_serial(E) > 0. This is an output-level statement, with no state
conditioning and no mixture loophole.

## Design
- Arm **s** only, 8 images: items 0–7 of BSD100 LR×4 (HF eugenesiow/BSD100 @7a20e0a3), ordered by
  `random.Random(20261122)`, bicubic to 512², seeds 52001+i.
- Model: PURE-7B (nonwhy/PURE @089bab71), bf16, A100, transformers 4.47.1.
- Generation follows README "Simple Inference": `generate`, max_gen_len 8192, CFG 0.8, text top-k 1, T 0.9.
- E is evaluated from the final sequence (`frame`: `hi_ge16 ≥ 1`); `hi_total` is report-only.
- Report-only: a recorder appended last to the final processor list logs m_hi = P(65536–73727) at each image
  position.

## Primary
k is the number of the 8 images with E.
- **PASS:** k ≥ 1. The shipped accelerated path's output law differs from the serial law. Report a 99.9% lower bound
  on the mean of P_serial(E) over the 8 fixed inputs; the draws are independent but possibly heterogeneous, so the
  bound is α/8 for k = 1 and Clopper–Pearson for k ≥ 2 (Mattner & Tasto 2014, Thm 1.2 and Rem 1.8).
- **NOT CONFIRMED:** k = 0, with the upper bound 1 − α^(1/8) = 0.5783.

## Validity
- All 8 images ok and complete: an end-of-image token, and 4,096 content tokens (both ranges counted).
- One attempt per image is used. A failed image may be rerun once with the same seed, in a second log; attempts are
  archived and never mixed. The analyzer takes the logs in attempt order and drops off-manifest records. It refuses:
  - an item name that differs from that log's own item list;
  - an image ok in two attempts;
  - a log without RESULT_JSON.

## Review round 3 ([…] DO NOT FREEZE): dispositions
- CRITICAL, scope the zero-probability claim: adopted (offset ≥ 16, well-formed frame, content slots only).
- MAJOR, bound over heterogeneous inputs: adopted (α/n at k = 1; k = 0 upper bound reported).
- MAJOR, provenance: adopted (item identity, retry rule and completeness enforced, checked on a synthetic log).
- MINOR, recorder alignment and dtype: the recorder is report-only, and the primary does not use it.

Frozen after these fixes without a fourth review round. Every finding was concrete and is implemented as stated.

## Report-only
- The per-image upper fraction N_hi / 4,096.
- Σ m_hi and the recorder's count, as a consistency check on N_hi.
- The mean serial top-k.
- R and K are not tested on the real model here. Their Tier 0 results stand.

## Compute
About 5 min per image on an A100, from the paper's 257 s serial figure plus the recorder, plus about 3 min of setup:
about 45 min at about 6.84 CU/h ≈ 5 CU. Spent on PURE1 so far is ≈ 3.6 CU, so PURE totals ≈ 9 CU and the GPU phase
≈ 26 of 36 CU.
