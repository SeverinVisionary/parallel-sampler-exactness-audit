"""Tier 0 (CPU) for SimpleAR's SJD scheduler (orangeesea/SimpleAR @10a046a8, simpar/model/language_model/
sjd2_scheduler.py), AI-prepared 2026-11-24; exploratory, not preregistered.

As shipped, generate.py builds SJD2Scheduler(jacobi_window_len=1, is_sjd2=False): window_len <= 1, so every step
commits one token from p and perform_sjd is never called (dormant). This toy measures what perform_sjd does when the
window is > 1, on the committed slot-0 token of one round. Code run verbatim (sha256 asserted): perform_sjd,
get_acc_criterion_mask, get_reject_sampling_logits, multinomial_token_sample.

Defects read from the code:
  A  acceptance: acc = (r < min(1, p(d)/q(d))) OR (d == t), with t ~ p sampled independently: over-accepts d.
  F  residual: Lumina-mGPT-2.0's rule (q clamped at 0.99; residual replaced by p unless sum (p - q)+ + 1e-7 > 1).
  (Carried drafts: next round's q is the target row p of the slot, while the carried token is the draft when
   criterion > 0.5, else the target token: not measured here.)

Exact law of the slot-0 commit given draft d with row q:
  P(accept) = a + (1 - a) p(d),  a = min(1, p(d)/q(d));  rejected -> y ~ R(p, q) (verbatim residual row).
Arms: code (A + F), fixA (F only), fix (neither: the SJD rule). Draft cases: rnd (one-hot uniform draft, the
first-visit init) and near (carried draft, q = softmax of perturbed logits, d ~ q).

usage: python tier0_simplear.py [N=100000] [V=200] [seed=0]
"""
import hashlib, json, math, os, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "evidence_SimpleAR_10a046a8_sjd2_scheduler.py")
assert hashlib.sha256(open(SRC, "rb").read()).hexdigest() == "364958e9a1bbc9dfc8d226a8aca68ae3a44dfcc246ec020025ea26af43f76755"
ns = {"__name__": "SimpleAR_sjd2_scheduler"}
exec(compile(open(SRC).read(), "SimpleAR_10a046a8_sjd2_scheduler", "exec"), ns)
resid = ns["get_reject_sampling_logits"]


def code_law(p, q, arm):
    """Exact law of the committed slot-0 token, summing over d ~ q."""
    V = p.shape[0]
    out = torch.zeros(V, dtype=torch.double)
    for d in torch.nonzero(q > 0).flatten().tolist():
        qrow = q if not ONEHOT[0] else torch.nn.functional.one_hot(torch.tensor(d), V).double()
        w = (1.0 / V) if ONEHOT[0] else float(q[d])
        a = min(1.0, float(p[d]) / max(float(qrow[d]), 1e-7))
        acc = a + (1 - a) * float(p[d]) if arm == "code" else a
        if arm == "fix":
            r = (p - qrow).clamp(min=0); R = r / r.sum() if r.sum() > 0 else p
        else:
            R = torch.softmax(resid(p.float().unsqueeze(0), qrow.float().unsqueeze(0))[0].double(), -1)
        out += w * (1 - acc) * R
        out[d] += w * acc
    return out


ONEHOT = [False]


def mc(p, q, N, gen):
    """Verbatim SJD2Scheduler.perform_sjd on a 2-slot round; returns counts of the committed slot-0 token."""
    V = p.shape[0]
    S = ns["SJD2Scheduler"](vocab_tensors=torch.arange(V), jacobi_window_len=3, num_sampling_steps=20, is_sjd2=False)
    counts = torch.zeros(V, dtype=torch.long)
    P2 = p.float().view(1, 1, V).expand(1, 2, V).contiguous()
    for _ in range(N):
        if ONEHOT[0]:
            d = torch.randint(0, V, (1, 2), generator=gen)
            Q = torch.nn.functional.one_hot(d, V).float()
        else:
            d = torch.multinomial(q.float(), 2, replacement=True, generator=gen).view(1, 2)
            Q = q.float().view(1, 1, V).expand(1, 2, V).contiguous()
        t = torch.multinomial(p.float(), 2, replacement=True, generator=gen).view(1, 2)
        _, rej = S.perform_sjd(draft_prob=Q, draft_tokens=d, target_tokens=t, target_prob=P2)
        counts[int(rej[0, 0])] += 1
    return counts


def chi2_p(counts, law, N):
    keep = law * N > 5
    E = law[keep] * N
    obs = counts[keep].double()
    rest_o, rest_e = float(counts[~keep].sum()), float((law[~keep] * N).sum())
    chi2 = float(((obs - E) ** 2 / E).sum()) + ((rest_o - rest_e) ** 2 / rest_e if rest_e > 5 else 0.0)
    df = int(keep.sum()) - (0 if rest_e > 5 else 1)
    z = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return round(chi2, 1), df, 0.5 * math.erfc(z / math.sqrt(2))


def main(N=100000, V=200, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for row, slope in (("broad", 0.01), ("sharp", 0.05)):
        z = -slope * torch.arange(V, dtype=torch.double) * 4.0
        z = z[torch.randperm(V, generator=g)]
        p = torch.softmax(z, -1)
        for case in ("rnd", "near"):
            ONEHOT[0] = case == "rnd"
            q = torch.softmax(z + 0.3 * torch.randn(V, generator=g, dtype=torch.double), -1)
            rec = {"row": row, "case": case, "V": V, "seed": seed}
            for arm in ("code", "fixA", "fix"):
                law = code_law(p, q, arm)
                rec[f"tv_{arm}_vs_p"] = round(0.5 * float((law - p).abs().sum()), 6)
                if arm == "code":
                    codelaw = law
            cnt = mc(p, q, N, g)
            rec["mc_vs_code"] = chi2_p(cnt, codelaw, N)
            rec["mc_vs_p"] = chi2_p(cnt, p, N)
            rec["N"] = N
            print(json.dumps(rec), flush=True)
            out.append(rec)
    return out


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(*a)
