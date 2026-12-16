"""Tier 0 (CPU): the per-round contrast planned for SCD-MC's real-model test, on tier0_scdmc.py's toy.

Per round, the first tested draft d (input index 1) carries a recorded proposal q (draft_prob row 1); the target at
slot 0 is p. With f(y) = log p(y), a = min(1, p(d)/q(d)) and R = (p - q)+ normalised,
    T = a f(d) + (1 - a) E_R[f] - E_p[f]
is the closed-form deviation of the committed first token's E[f] from the target's, given (p, q, d). If d follows q
given the history, E[T | history] = 0 exactly. Rounds whose d is a one-hot random draft give T = 0 identically.
The in-situ control T* redraws d from q (own generator) and must have mean 0 in every arm.

Strata by where d came from in the previous round: coupled-accepted carry (A), residual carry (Rz), random (0).
A and Rz are reported, but they condition on the previous coin, so they are not null-zero strata. The pooled carried
mean is the test.

usage: python tier0_scdmc_T.py ARM N [V L seed]
"""
import json, math, sys
import torch
from tier0_scdmc import build


def run(arm, N, V=3, L=4, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    cgen = torch.Generator().manual_seed(5000 + seed)
    P = torch.distributions.Dirichlet(torch.ones(V)).sample((V,)).double()
    P = P / P.sum(-1, keepdim=True)
    S = build(arm)
    smp = S(generator=gen, reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
            reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
            sampling_last_draft_token=torch.zeros((1,), dtype=torch.long))
    rows = {"A": [], "Rz": [], "0": []}
    ctrl = []

    def contrast(p, q, d):
        f = torch.log(p.clamp_min(1e-300))
        a = min(1.0, float(p[d] / q[d])) if q[d] > 0 else 1.0
        R = (p - q).clamp_min(0)
        ER = float((R * f).sum() / R.sum()) if R.sum() > 0 else 0.0
        return a * float(f[d]) + (1 - a) * ER - float((p * f).sum())

    for _ in range(N):
        committed = [0]
        add_t = add_s = add_src = None
        for _r in range(12):                                     # a few rounds per sequence
            n_add = 0 if add_t is None else add_t.shape[1]
            k = max(L - 1 - n_add, 0)
            rnd = torch.randint(0, V, (1, k))
            rs = torch.zeros(1, k, V, dtype=torch.double).scatter(-1, rnd.unsqueeze(-1), 1.0)
            drafts = rnd if add_t is None else torch.cat([add_t[:, :L - 1], rnd], 1)
            dscores = rs if add_s is None else torch.cat([add_s[:, :L - 1], rs], 1)
            src = (["0"] * k) if add_src is None else (add_src[:L - 1] + ["0"] * k)
            inp = torch.cat([torch.tensor([[committed[-1]]]), drafts], 1)
            in_scores = torch.cat([torch.zeros(1, 1, V, dtype=torch.double), dscores], 1)
            adv_prob = P[inp[0]].unsqueeze(0).clone()
            adv_tok = torch.multinomial(adv_prob[0], 1, generator=gen).T
            p0, q1, d1 = adv_prob[0, 0], in_scores[0, 1], int(inp[0, 1])
            rows[src[0]].append(contrast(p0, q1, d1))
            if src[0] != "0":
                dstar = int(torch.multinomial(q1, 1, generator=cgen))
                ctrl.append(contrast(p0, q1, dstar))
            m_list, nt, ns_ = smp(draft_tokens=inp, advanced_tokens=adv_tok, draft_prob=in_scores,
                                  advanced_prob=adv_prob, logits_processor=None, logits_warper=None,
                                  all_collected_input_ids=torch.tensor([committed]))
            m = min(m_list)
            # where each carried token came from: input index i >= m+1 was evaluated after the first rejection;
            # nt[0, j] for j >= m is the token at target index j; it is a coupled-accepted draft if it equals the
            # draft at input j+1 and its stored score is that draft's row, else a residual/target draw
            carried = []
            for j in range(m, L):
                if j + 1 < L and int(nt[0, j]) == int(inp[0, j + 1]) and torch.equal(ns_[0, j], in_scores[0, j + 1]) \
                        and not torch.equal(ns_[0, j], adv_prob[0, j]):
                    carried.append("A")
                else:
                    carried.append("Rz")
            committed += nt[0, :m].tolist()
            add_t, add_s, add_src = (nt[:, m:], ns_[:, m:], carried) if m < L else (None, None, None)
            if add_t is not None and add_t.shape[1] == 0:
                add_t = add_s = add_src = None

    def ms(x):
        n = len(x)
        if n < 2:
            return [None, None, n]
        m = sum(x) / n
        sd = (sum((v - m) ** 2 for v in x) / (n - 1)) ** 0.5
        return [round(m, 6), round(m / (sd / n ** 0.5), 2), n]

    pooled = rows["A"] + rows["Rz"]
    out = {"arm": arm, "N": N, "V": V, "L": L, "seed": seed, "pooled_carried_T": ms(pooled), "A": ms(rows["A"]),
           "Rz": ms(rows["Rz"]), "random_max_abs": max([abs(x) for x in rows["0"]] or [0]), "ctrl": ms(ctrl)}
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], int(a[1]), *[int(x) for x in a[2:]])
