"""Tier 0 (CPU) for SCD's Cosmos port (junhyukso/SCD @7322379d, cosmos/cosmos1/models/autoregressive), AI-prepared
2026-11-24; exploratory, not preregistered.

Executed verbatim from pinned evidence copies (sha256 asserted):
  CosmosSpeculativeSampler   sjd/speculative_sampler.py (whole file)
  sample_top_p_all_positions utils/sampling.py (extracted by name with multinomial_sample_one_no_sync)
The driver reproduces model.py L540-660 (evidence copy of those lines kept next to this file):
  drafts = carried accepted_tokens[:, m:] (scores advanced_probs[:, m:]) + one-hot random drafts, L in total;
  model input = [last committed, drafts[:-1]], draft scores = [0, scores[:-1]];
  advanced_probs = top-p rows of every input position (sample_top_p_all_positions) or plain softmax;
  commit accepted_tokens[:, :m] with m = first mismatch position.
Toy target: a Markov chain over V tokens, logits = log P[x_{t-1}], T = 1; with top-p the target row is the verbatim
top-p row of P[x_{t-1}] (the serial path `sample_top_p` uses the same mask rule).

Arms: mc (shipped: --sjd_maximal_coupling), nomc (flag off), and l293 (positive control: mc with the draft row
stored for carries equal to their draft, SCD-MC's Lumina/Janus bug), each with top_p in {none, 0.8}.
Test: chi-square of the first T committed tokens against the exact law of the (top-p) chain, and the count of
committed tokens outside the target's support.

usage: python tier0_cosmos.py ARM TOPP N [V=4] [L=4] [T=4] [seed=0]     ARM mc|nomc|l293, TOPP none|0.8
"""
import hashlib, json, math, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SMP = os.path.join(HERE, "evidence_SCD_7322379d_cosmos_speculative_sampler.py")
SAM = os.path.join(HERE, "evidence_SCD_7322379d_cosmos_sampling.py")
SHA = {SMP: "b5d91aa4a37b5bb2383b888c17d1563becee0542a1537cbf331f9bf53f02ddf4",
       SAM: "fc8b8ad1c36a5a3086216ac5f80df38d12c8b8a6dd280ccbe07c1c70e2d2839b"}
for p, h in SHA.items():
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == h, p
ns = {}
exec(compile(open(SMP).read(), "SCD_cosmos_speculative_sampler", "exec"), ns)
import ast
_src = open(SAM).read()                     # module imports the Transformer; extract the two functions by name
_fn = [ast.get_source_segment(_src, n) for n in ast.parse(_src).body
       if isinstance(n, ast.FunctionDef) and n.name in ("multinomial_sample_one_no_sync", "sample_top_p_all_positions")]
assert len(_fn) == 2
sns = {"torch": torch, "Optional": None, "Tuple": None}
exec(compile("from typing import Optional, Tuple\n" + "\n\n".join(_fn), "SCD_cosmos_sampling[extract]", "exec"), sns)
Sampler, topp_all = ns["CosmosSpeculativeSampler"], sns["sample_top_p_all_positions"]


def target_rows(P, top_p):
    logits = torch.log(P).unsqueeze(0)                                   # [1, V, V]: row k = next-token law after k
    if top_p is None:
        return torch.softmax(logits, -1)[0]
    _, pr = topp_all(logits, temperature=1.0, top_p=top_p, return_probs=True)
    return pr[0]


def run(arm, topp, N, V=4, L=4, T=4, seed=0):
    top_p = None if topp == "none" else float(topp)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    P = torch.distributions.Dirichlet(3.0 * torch.ones(V)).sample((V,))   # flat enough that top-p 0.8 keeps 2-3 tokens
    P = P / P.sum(-1, keepdim=True)
    R = target_rows(P, top_p)                                            # exact per-step target rows
    smp = Sampler(generator=gen)
    counts = torch.zeros(V ** T, dtype=torch.long)
    rounds = off = 0
    for _ in range(N):
        seq = [0]
        nd_t = nd_p = None
        while len(seq) < T + 1:
            parts_t, parts_p, reuse = [], [], 0
            if nd_t is not None and nd_t.shape[1] > 0:
                reuse = min(nd_t.shape[1], L)
                parts_t.append(nd_t[:, :reuse]); parts_p.append(nd_p[:, :reuse])
            k = L - reuse
            if k > 0:
                rt = torch.randint(0, V, (1, k))
                parts_t.append(rt); parts_p.append(torch.zeros(1, k, V).scatter(-1, rt.unsqueeze(-1), 1.0))
            dt, dp = torch.cat(parts_t, 1), torch.cat(parts_p, 1)
            dt = torch.cat([torch.tensor([[seq[-1]]]), dt[:, :-1]], 1)
            dp = torch.cat([torch.zeros_like(dp[:, :1]), dp[:, :-1]], 1)
            logits = torch.log(P[dt[0]]).unsqueeze(0)                    # the toy "model": [1, L, V]
            if top_p is not None:
                adv_t, adv_p = topp_all(logits, temperature=1.0, top_p=top_p, return_probs=True)
            else:
                adv_p = torch.softmax(logits, -1)
                adv_t = torch.multinomial(adv_p.view(-1, V), 1).view(adv_p.shape[:-1])
            mm, acc, _ = smp(draft_tokens=dt, advanced_tokens=adv_t, draft_prob=dp, advanced_prob=adv_p,
                             maximal_coupling=(arm in ("mc", "l293")))
            m = mm[0]
            for t in acc[0, :m].tolist():
                off += int(R[seq[-1], t] == 0)
                seq.append(t)
            if adv_t.shape[1] > m:
                nd_t, nd_p = acc[:, m:], adv_p[:, m:]
                if arm == "l293":       # positive control: SCD-MC's L293 (draft row stored where the carry equals the draft)
                    same = (acc[:, m:-1] == dt[:, m + 1:]).unsqueeze(-1)
                    nd_p = nd_p.clone(); nd_p[:, :-1] = torch.where(same, dp[:, m + 1:], nd_p[:, :-1])
            else:
                nd_t = nd_p = None
            rounds += 1
        idx = 0
        for t in seq[1:T + 1]:
            idx = idx * V + t
        counts[idx] += 1
    law = torch.zeros(V ** T, dtype=torch.double)
    for idx in range(V ** T):
        s, r = [], idx
        for _ in range(T):
            s.append(r % V); r //= V
        pr, prev = 1.0, 0
        for t in s[::-1]:
            pr *= float(R[prev, t]); prev = t
        law[idx] = pr
    keep = law > 0
    E = law[keep] * N
    chi2 = float(((counts[keep].double() - E) ** 2 / E).sum())
    df = int(keep.sum()) - 1
    z = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    out = {"arm": arm, "top_p": topp, "N": N, "V": V, "L": L, "T": T, "seed": seed, "rounds": rounds,
           "cells": int(keep.sum()), "chi2": round(chi2, 1), "df": df, "p": 0.5 * math.erfc(z / math.sqrt(2)),
           "tv_hat": round(0.5 * float((counts.double() / N - law).abs().sum()), 5),
           "off_support_committed": off, "zero_law_cells_hit": int(counts[~keep].sum()),
           "floor_bound_per_position_V64000": 64000 * 1e-10}
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1], int(a[2]), *[int(x) for x in a[3:]])
