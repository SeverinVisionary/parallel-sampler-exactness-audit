"""Tier 0 (CPU) for original SJD (tyshiwo1/Accelerating-T2I-AR-with-SJD @b389cfb2, Lumina-mGPT scheduler).

Verbatim code under test (pinned evidence copies, sha256-checked):
  - class SpeculativeSampler, jacobi_iteration_lumina_mgpt.py L134-315
  - MultiTokensVLLogitsProcessor and MultiTokensInterleavedTopKLogitsWarper, logit_processor_3dim.py
    (the repo's real Lumina processor list: position-aware row/EOI forcing + interleaved top-k)
  - transformers 4.47.1 (the repo's environment.yaml pin) TemperatureLogitsWarper, appended after the user list
    exactly as GenerationMixin._get_logits_processor does when temperature != 1.

The suspicion under test: the sampler re-runs the residual log(p - q)+ through the full processor list with a
hand-rebuilt prefix. Position forcing and top-k are idempotent on a residual whose support lies inside the
target's, so they should be harmless; a temperature warper is not (it maps the residual to (p - q)+^(1/T)).

Toy image: prompt [0, <img_start>, h-token, w-token] with h = w = 2 latent rows/cols, so the 7 generated tokens are
  img img EOL img img EOL EOI.
The four image tokens follow a Markov chain over {4, 5, 6, 100} (Dirichlet(1) rows, start row for the first);
image_top_k = 3 truncates each row to its top three tokens, so top-k bites on the target.
Model logits at Jacobi slot k depend only on the last image token in (committed + inputs[1..k]).
Random drafts are one-hot over {4, 5, 6, 7, 100}, as in the repo's random-token initialisation.

Arms:
  t1     released config (temperature 1.0: processor list = [VL, top-k])          expected exact
  t07    temperature 0.7 (list = [VL, top-k, Temperature(0.7)])                   predicted biased

Test: chi-square of the four committed image tokens (and a check that EOL/EOI land where forced) against the
exact law softmax(processors(logits)). A one-step exact check of the residual law is printed as well.

usage: python tier0_sjd.py ARM N [seed=0] [L=4]
"""
import contextlib, hashlib, io, json, math, os, sys
import torch
import torch.nn.functional as F
from torch import nn
from transformers.generation.logits_process import LogitsProcessorList, TemperatureLogitsWarper

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "evidence_SJD_b389cfb2_jacobi_iteration_lumina_mgpt.py")
PRC = os.path.join(HERE, "evidence_SJD_b389cfb2_logit_processor_3dim.py")
assert hashlib.sha256(open(SRC, "rb").read()).hexdigest() == "133c57bd7e946748c51dc7b7f9f4bee20717effb6725d21a4aa6b12bd6867d29"
assert hashlib.sha256(open(PRC, "rb").read()).hexdigest() == "cabc0240351f6393191875d1647cfcfef1ba8a94ea9a38ec25412978931656b9"

lines = open(SRC).read().split("\n")
cls = lines[133:315]                                       # L134-315
assert cls[0].startswith("class SpeculativeSampler") and "return first_misaligned_token_inds, resampled_target_tokens" in cls[-1]
ns = {"torch": torch, "F": F, "nn": nn}
exec(compile("\n".join(cls) + "\n", "SJD_b389cfb2_L134-315", "exec"), ns)
SpeculativeSampler = ns["SpeculativeSampler"]
pns = {}
exec(compile(open(PRC).read(), "SJD_b389cfb2_logit_processor_3dim", "exec"), pns)

V = 8900
START, END, EOL = 8197, 8196, 8803
HW = 8804 + 1                                              # h_grids = w_grids = 1 -> 2x2 latent
SUPPORT = [4, 5, 6, 100]
DRAFT = [4, 5, 6, 7, 100]
PROMPT = [0, START, HW, HW]
NGEN = 7                                                   # img img EOL img img EOL EOI
IMG_POS = [0, 1, 3, 4]

with contextlib.redirect_stdout(io.StringIO()):
    VL = pns["MultiTokensVLLogitsProcessor"](image_start_token_id=START, image_end_token_id=END,
                                             image_next_line_token_id=EOL, patch_size=32, voc_size=V)
TOPK = pns["MultiTokensInterleavedTopKLogitsWarper"](image_top_k=3, text_top_k=10,
                                                     image_start_token_id=START, image_end_token_id=END)


def proc_list(arm):
    pl = LogitsProcessorList([VL, TOPK])
    if arm == "t07":
        pl.append(TemperatureLogitsWarper(0.7))
    elif arm != "t1":
        raise SystemExit("arm?")
    return pl


def reset_vl():
    VL.image_start_token_id_index = None                    # fresh image: same state as a new processor
    VL.h_latent_dim = VL.w_latent_dim = None


def raw_logits(P, ctx_tokens):
    """Model logits for the next token after ctx_tokens: Markov in the last image token (start row if none)."""
    last = next((t for t in reversed(ctx_tokens) if t in SUPPORT), None)
    row = P[len(SUPPORT)] if last is None else P[SUPPORT.index(last)]
    z = torch.full((V,), -30.0, dtype=torch.double)
    z[SUPPORT] = row.log()
    z[EOL] = math.log(0.05); z[END] = math.log(0.05); z[7] = math.log(0.01)   # suppressed unless forced
    return z


def target_row(P, arm, committed):
    """Exact target law of the next token given committed tokens (one slot through the processor list)."""
    with contextlib.redirect_stdout(io.StringIO()):
        reset_vl()
        s = proc_list(arm)(torch.tensor([committed]), raw_logits(P, committed).view(1, 1, V))
    return F.softmax(s.view(V), -1)


def run(arm, N, seed=0, L=4):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    P = torch.distributions.Dirichlet(torch.ones(len(SUPPORT))).sample((len(SUPPORT) + 1,)).double()
    pl = proc_list(arm)
    smp = SpeculativeSampler(generator=gen, reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
                             reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
                             sampling_last_draft_token=torch.zeros((1,), dtype=torch.long))
    counts = {}
    bad_struct = 0
    rounds = 0
    sink = io.StringIO()
    for _ in range(N):
        with contextlib.redirect_stdout(sink):
            reset_vl()
            committed = list(PROMPT)
            # prefill round: one token from the target (output_token_num == 1, no sampler)
            s = pl(torch.tensor([committed]), raw_logits(P, committed).view(1, 1, V))
            committed.append(int(torch.multinomial(F.softmax(s.view(V), -1), 1, generator=gen)))
            add_t = add_s = None
            while len(committed) < len(PROMPT) + NGEN:
                n_add = 0 if add_t is None else add_t.shape[1]
                k = max(L - 1 - n_add, 0)
                rnd = torch.tensor([DRAFT])[:, torch.randint(0, len(DRAFT), (k,), generator=gen)]
                rs = torch.zeros(1, k, V, dtype=torch.double).scatter(-1, rnd.unsqueeze(-1), 1.0)
                drafts = rnd if add_t is None else torch.cat([add_t[:, :L - 1], rnd], 1)
                dscores = rs if add_s is None else torch.cat([add_s[:, :L - 1], rs], 1)
                inp = torch.cat([torch.tensor([[committed[-1]]]), drafts], 1)           # [1, L]
                in_scores = torch.cat([torch.zeros(1, 1, V, dtype=torch.double), dscores], 1)
                ctx = committed + inp[0, 1:].tolist()
                logits = torch.stack([raw_logits(P, ctx[:len(committed) + j]) for j in range(L)]).unsqueeze(0)
                scores = pl(torch.tensor([committed]), logits)                          # sampling_logits2tokens
                probs = F.softmax(scores, -1)
                nt = torch.multinomial(probs.view(L, V), 1, generator=gen).view(1, L)
                m_list, nt2, ns2 = smp(draft_tokens=inp, advanced_tokens=nt, draft_prob=in_scores,
                                       advanced_prob=probs, logits_processor=pl, logits_warper=None,
                                       all_collected_input_ids=torch.tensor([committed]))
                m = min(m_list)
                committed += nt2[0, :m].tolist()
                add_t, add_s = (nt2[:, m:], ns2[:, m:]) if m < L else (None, None)
                rounds += 1
        g = committed[len(PROMPT):len(PROMPT) + NGEN]
        if g[2] != EOL or g[5] != EOL or g[6] != END:
            bad_struct += 1
        key = tuple(g[i] for i in IMG_POS)
        counts[key] = counts.get(key, 0) + 1
    # exact law of the four image tokens
    law = {}
    def rec(committed, pos, pr, key):
        if pos == NGEN:
            law[key] = law.get(key, 0.0) + pr
            return
        row = target_row(P, arm, committed)
        if pos in IMG_POS:
            for t in SUPPORT:
                if row[t] > 0:
                    rec(committed + [t], pos + 1, pr * float(row[t]), key + (t,))
        else:
            forced = EOL if pos in (2, 5) else END
            assert float(row[forced]) == 1.0
            rec(committed + [forced], pos + 1, pr, key)
    rec(list(PROMPT), 0, 1.0, ())
    off_support = sum(c for k, c in counts.items() if k not in law)
    chi2 = sum((counts.get(k, 0) - N * q) ** 2 / (N * q) for k, q in law.items())
    df = len(law) - 1
    z_wh = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    p = 0.5 * math.erfc(z_wh / math.sqrt(2))
    tv = 0.5 * (sum(abs(counts.get(k, 0) / N - q) for k, q in law.items()) + off_support / N)
    out = {"arm": arm, "N": N, "seed": seed, "L": L, "rounds": rounds, "cells": len(law), "chi2": round(chi2, 1),
           "df": df, "p": p, "tv_hat": round(tv, 5), "off_support": off_support, "bad_structure": bad_struct}
    print(json.dumps(out), flush=True)
    return out


def one_step_residual(arm, seed=0):
    """Exact one-step check: the sampler's residual law vs (p - q)+ normalised, one rejection."""
    torch.manual_seed(seed)
    P = torch.distributions.Dirichlet(torch.ones(len(SUPPORT))).sample((len(SUPPORT) + 1,)).double()
    committed = list(PROMPT) + [4]
    p = target_row(P, arm, committed)
    q = torch.zeros(V, dtype=torch.double); q[int(p.argmax())] = 1.0                    # one-hot random draft, rejected
    smp = SpeculativeSampler(generator=torch.Generator().manual_seed(1),
                             reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
                             reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
                             sampling_last_draft_token=torch.zeros((1,), dtype=torch.long))
    smp.generator = None
    pos_delta = smp.get_reject_sampling_logits(p, q).view(1, 1, V)
    with contextlib.redirect_stdout(io.StringIO()):
        reset_vl()
        pl = proc_list(arm)
        code = F.softmax(pl(torch.tensor([committed]), pos_delta).view(V), -1)
    want = (p - q).clamp(min=0); want = want / want.sum()
    return {"arm": arm, "one_step_tv_code_vs_claimed": round(0.5 * float((code - want).abs().sum()), 6)}


if __name__ == "__main__":
    a = sys.argv[1:]
    print(json.dumps(one_step_residual(a[0])), flush=True)
    run(a[0], int(a[1]), *[int(x) for x in a[2:]])
