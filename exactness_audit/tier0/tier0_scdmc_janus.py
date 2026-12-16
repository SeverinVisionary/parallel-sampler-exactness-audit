"""Tier 0 (CPU) for SCD maximal coupling, Janus-Pro port (junhyukso/SCD @7322379d,
janus_pro/scheduler/jacobi_iteration_lumina_mgpt.py; AI-prepared 2026-11-24, exploratory). Derived from
tier0_scdmc.py (Lumina port); same driver. The Janus pipeline calls SpeculativeSampler._call_maximal (L334-417) when
--coupling_mode maximal; it is executed verbatim (gsd_size=1 as shipped: the GSD window is computed but unused).
Arms: code (verbatim) and fix (L391 stores advanced_prob[b, target_token_index, :]).

--- original docstring ---
Tier 0 (CPU) for SCD maximal coupling (junhyukso/SCD @7322379d, lumina1/scheduler/jacobi_iteration_lumina_mgpt_SCDMC.py).

The class SpeculativeSampler (L134-398) is executed verbatim from the pinned evidence copy. A minimal driver
reproduces the generation loop's handoff:
- model input = [last committed, recycled drafts, one-hot random drafts];
- draft scores = [recycled scores (unmatched_next_scores), one-hot];
- commit next_tokens[:m];
- carry next_tokens[m:] with their scores as the next round's drafts (L1213-1245, L461-512, L689-781).

The target is a toy Markov chain over V tokens: p(x_t | x_{t-1}) = P[x_{t-1}].

Arms (identical driver, only the sampler differs):
  code   verbatim __call__ (no break: maximal coupling of every post-rejection position)
  sjd    the same lines with the commented `#break` (L318) active, i.e. original SJD (expected exact)
  fix    verbatim except L293 stores advanced_prob (the coupled token's marginal law) instead of draft_prob

The test is a chi-square of the first T committed tokens against the exact Markov law, plus per-cell z for the
largest cell.

usage: python tier0_scdmc_janus.py ARM N [V=3] [L=4] [T=4] [seed=0]
"""
import hashlib, math, os, sys, json
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "evidence_SCD_7322379d_janus_jacobi_iteration_lumina_mgpt.py")
SHA = "7343c2e4e5990bd2fd2017c06fa2de5876cc9a817fca471c0269a4d6c6a2781e"
assert hashlib.sha256(open(SRC, "rb").read()).hexdigest() == SHA
lines = open(SRC).read().split("\n")
C0 = 129                                               # L129-417: class SpeculativeSampler incl. _call_maximal
cls = lines[C0 - 1:417]
assert cls[0].startswith("class SpeculativeSampler") and "return first_misaligned_token_inds" in cls[-1]
L391 = "                    resampled_target_scores[b, target_token_index, :] = draft_prob[b, draft_token_index, :]"
assert cls[391 - C0] == L391 and "def _call_maximal" in cls[334 - C0]


def build(arm):
    c = list(cls)
    if arm == "fix":
        c[391 - C0] = L391.replace("draft_prob[b, draft_token_index, :]", "advanced_prob[b, target_token_index, :]")
    elif arm != "code":
        raise SystemExit("arm?")
    ns = {"torch": torch, "F": F, "nn": nn}
    exec(compile("\n".join(c) + "\n", f"SCD_janus_7322379d_L129-417[{arm}]", "exec"), ns)
    return ns["SpeculativeSampler"]


def run(arm, N, V=3, L=4, T=4, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    P = torch.distributions.Dirichlet(torch.ones(V)).sample((V,)).double()   # Markov table, full support
    P = P / P.sum(-1, keepdim=True)
    S = build(arm)
    smp = S(generator=gen, reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
            reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
            sampling_last_draft_token=torch.zeros((1,), dtype=torch.long))
    counts = torch.zeros(V ** T, dtype=torch.long)
    rounds = 0
    for _ in range(N):
        committed = [0]                                     # start token 0
        add_t, add_s = None, None                           # carried drafts and their scores
        while len(committed) < T + 1:
            n_add = 0 if add_t is None else add_t.shape[1]
            k = max(L - 1 - n_add, 0)
            rnd = torch.randint(0, V, (1, k))
            rs = torch.zeros(1, k, V, dtype=torch.double).scatter(-1, rnd.unsqueeze(-1), 1.0)
            drafts = rnd if add_t is None else torch.cat([add_t[:, :L - 1], rnd], 1)
            dscores = rs if add_s is None else torch.cat([add_s[:, :L - 1], rs], 1)
            inp = torch.cat([torch.tensor([[committed[-1]]]), drafts], 1)          # [1, L]
            in_scores = torch.cat([torch.zeros(1, 1, V, dtype=torch.double), dscores], 1)
            adv_prob = P[inp[0]].unsqueeze(0).clone()                                # p(. | input token at k)
            adv_tok = torch.multinomial(adv_prob[0], 1, generator=gen).T              # as sampling_logits2tokens
            m_list, nt, ns_ = smp._call_maximal(draft_tokens=inp, advanced_tokens=adv_tok, draft_prob=in_scores,
                                  advanced_prob=adv_prob, draft_logits=in_scores.clamp_min(1e-30).log(),
                                  advanced_logits=adv_prob.log(), gsd_size=1, logits_processor=None,
                                  logits_warper=None, all_collected_input_ids=torch.tensor([committed]))
            m = min(m_list)
            committed += nt[0, :m].tolist()
            add_t, add_s = (nt[:, m:], ns_[:, m:]) if m < L else (None, None)
            if add_t is not None and add_t.shape[1] == 0:
                add_t, add_s = None, None
            rounds += 1
        x = committed[1:T + 1]
        idx = 0
        for t in x:
            idx = idx * V + t
        counts[idx] += 1
    # exact target law
    law = torch.zeros(V ** T, dtype=torch.double)
    for idx in range(V ** T):
        seq, r = [], idx
        for _ in range(T):
            seq.append(r % V); r //= V
        seq = seq[::-1]
        pr, prev = 1.0, 0
        for t in seq:
            pr *= float(P[prev, t]); prev = t
        law[idx] = pr
    E = law * N
    chi2 = float(((counts.double() - E) ** 2 / E).sum())
    df = V ** T - 1
    z_wh = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))       # Wilson-Hilferty
    p = 0.5 * math.erfc(z_wh / math.sqrt(2))
    zc = (counts.double() - E) / torch.sqrt(E * (1 - law))
    tv = 0.5 * float((counts.double() / N - law).abs().sum())
    out = {"arm": arm, "N": N, "V": V, "L": L, "T": T, "seed": seed, "rounds": rounds, "chi2": round(chi2, 1),
           "df": df, "p": p, "max_abs_cell_z": round(float(zc.abs().max()), 2), "tv_hat": round(tv, 5)}
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], int(a[1]), *[int(x) for x in a[2:]])
