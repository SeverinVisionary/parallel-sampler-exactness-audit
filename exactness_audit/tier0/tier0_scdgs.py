"""Tier 0 (CPU) for SCD Gumbel coupling (junhyukso/SCD @7322379d, lumina1/scheduler/jacobi_iteration_lumina_mgpt_GS.py).

Verbatim code under test (pinned evidence copy, sha256-checked):
  - _sample_from_probs_with_global_rand (L36-53): target tokens by Gumbel-max on a persistent uniform table
  - class SpeculativeSampler (L168-349): SJD acceptance with the break active
  - the table shift after each Jacobi round (L1193-1195), and no shift after a prefill round (L1193 guard)

Driver: as tier0_scdmc.py (toy Markov target, model input = [last committed, carried drafts, one-hot random
drafts], commit next_tokens[:m], carry the rest with their scores), plus the generation loop's prefill round
(output_token_num == 1) for the first token and a fresh table per image (L1096). The table width is the toy
vocabulary (the code slices random_table[..., :vocab_size]); its depth is 64, as in the code.

Arms:
  code      verbatim                                                     expected exact (analysis in TIER0_SJD_SCDGS.md)
  noshift   the L1194-1195 shift removed (noise rows never advance)      positive control, predicted biased

usage: python tier0_scdgs.py ARM N [V=3] [L=4] [T=4] [seed=0]
"""
import hashlib, json, math, os, sys
import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "evidence_SCD_7322379d_jacobi_iteration_lumina_mgpt_GS.py")
assert hashlib.sha256(open(SRC, "rb").read()).hexdigest() == "ac1828978239fb0259f285fce7075d35f71f92ddb51b579938d969178d676310"
lines = open(SRC).read().split("\n")
fn = lines[35:53]                                           # L36-53
cls = lines[167:349]                                        # L168-349
shift = lines[1192:1195]                                    # L1193-1195
assert fn[0].startswith("def _sample_from_probs_with_global_rand") and "return token_id" in fn[-1]
assert cls[0].startswith("class SpeculativeSampler") and "return first_misaligned_token_inds" in cls[-1]
assert "if not (output_token_num <= 1):" in shift[0] and "random_table[:,64-num_matched_tokens:,:]" in shift[2]
ns = {"torch": torch, "F": F, "nn": nn}
exec(compile("\n".join(fn) + "\n" + "\n".join(cls) + "\n", "SCD_GS_7322379d", "exec"), ns)
sample_g = ns["_sample_from_probs_with_global_rand"]
SpeculativeSampler = ns["SpeculativeSampler"]


class Holder:                                               # stands in for `self` in the shift lines
    pass


def make_shift(W, arm):
    body = "\n".join(l[16:] for l in shift).replace("65536", str(W))
    if arm == "noshift":
        body = "pass"
    elif arm != "code":
        raise SystemExit("arm?")
    src = "def _shift(self, num_matched_tokens, output_token_num, device):\n" + "\n".join("    " + l for l in body.split("\n"))
    g = {"torch": torch}
    exec(compile(src, "SCD_GS_7322379d_L1193-1195", "exec"), g)
    return g["_shift"]


def run(arm, N, V=3, L=4, T=4, seed=0):
    torch.manual_seed(seed)                                 # the table uses the global RNG (unseeded in the code)
    gen = torch.Generator().manual_seed(1000 + seed)
    P = torch.distributions.Dirichlet(torch.ones(V)).sample((V,)).double()
    P = P / P.sum(-1, keepdim=True)
    smp = SpeculativeSampler(generator=gen, reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
                             reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
                             sampling_last_draft_token=torch.zeros((1,), dtype=torch.long))
    shift_fn = make_shift(V, arm)
    self = Holder()
    counts = torch.zeros(V ** T, dtype=torch.long)
    rounds = 0
    for _ in range(N):
        self.random_table = torch.rand([1, 64, V])          # L1096, per generation
        committed = [0]
        # prefill round (output_token_num == 1): one token, Gumbel row 0, no shift
        pr = P[committed[-1]].view(1, 1, V)
        committed.append(sample_g(pr, self.random_table, batch_idx=0, step_idx=0, vocab_size=V))
        shift_fn(self, 1, 1, "cpu")
        add_t = add_s = None
        while len(committed) < T + 1:
            n_add = 0 if add_t is None else add_t.shape[1]
            k = max(L - 1 - n_add, 0)
            rnd = torch.randint(0, V, (1, k), generator=gen)
            rs = torch.zeros(1, k, V, dtype=torch.double).scatter(-1, rnd.unsqueeze(-1), 1.0)
            drafts = rnd if add_t is None else torch.cat([add_t[:, :L - 1], rnd], 1)
            dscores = rs if add_s is None else torch.cat([add_s[:, :L - 1], rs], 1)
            inp = torch.cat([torch.tensor([[committed[-1]]]), drafts], 1)
            in_scores = torch.cat([torch.zeros(1, 1, V, dtype=torch.double), dscores], 1)
            probs = P[inp[0]].unsqueeze(0).clone()                                      # [1, L, V]
            nt = torch.tensor([[sample_g(probs, self.random_table, batch_idx=0, step_idx=s, vocab_size=V)
                                for s in range(L)]])                                    # sampling_logits2tokens
            m_list, nt2, ns2 = smp(draft_tokens=inp, advanced_tokens=nt, draft_prob=in_scores,
                                   advanced_prob=probs, logits_processor=None, logits_warper=None,
                                   all_collected_input_ids=torch.tensor([committed]))
            m = min(m_list)
            shift_fn(self, m, L, "cpu")
            committed += nt2[0, :m].tolist()
            add_t, add_s = (nt2[:, m:], ns2[:, m:]) if m < L else (None, None)
            if add_t is not None and add_t.shape[1] == 0:
                add_t = add_s = None
            rounds += 1
        idx = 0
        for t in committed[1:T + 1]:
            idx = idx * V + t
        counts[idx] += 1
    law = torch.zeros(V ** T, dtype=torch.double)
    for idx in range(V ** T):
        seq, r = [], idx
        for _ in range(T):
            seq.append(r % V); r //= V
        pr_, prev = 1.0, 0
        for t in seq[::-1]:
            pr_ *= float(P[prev, t]); prev = t
        law[idx] = pr_
    E = law * N
    chi2 = float(((counts.double() - E) ** 2 / E).sum())
    df = V ** T - 1
    z_wh = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    p = 0.5 * math.erfc(z_wh / math.sqrt(2))
    tv = 0.5 * float((counts.double() / N - law).abs().sum())
    out = {"arm": arm, "N": N, "V": V, "L": L, "T": T, "seed": seed, "rounds": rounds, "chi2": round(chi2, 1),
           "df": df, "p": p, "tv_hat": round(tv, 5)}
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], int(a[1]), *[int(x) for x in a[2:]])
