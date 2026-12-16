"""Run the AUTHORS' SJDPACSpeculativeSampler (KangJialiang/SJD-PAC @4fbc099,
scheduler/sjd_pac_iteration_lumina_mgpt.py L116-222 and L432-489, executed verbatim from the
pinned evidence copy) on synthetic draft/target tensors and compare the law of the first
committed token with (a) the target and (b) the exact-port prediction (sjd_enum.py).

Only shim: torch.multinomial inside the sampler gets +1e-12 on its input, because the toy
vocabulary can leave fewer than tree_width non-zero residual entries (never the case at V=8192).
It does not touch the acceptance/selection lines 158-176.

usage: python sjd_original_check.py [N=100000]
"""
import hashlib, os, sys, math
from fractions import Fraction as F
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "upstream", "sjd_pac_iteration_lumina_mgpt_4fbc099.py")  # fetch_upstream.sh
sys.path.insert(0, HERE)
lines = open(SRC).read().split("\n")
print("source sha256", hashlib.sha256(open(SRC, "rb").read()).hexdigest())
code = "\n".join(lines[115:222]) + "\n\n" + "\n".join(lines[431:489]) + "\n"

class TorchProxy:
    def __getattr__(self, k): return getattr(torch, k)
    @staticmethod
    def multinomial(x, n, **kw): return torch.multinomial(x + 1e-12, n, **kw)
ns = {"torch": TorchProxy()}
exec(compile(code, "sjd_pac_4fbc099_L116-222_L432-489", "exec"), ns)
Sampler, setup = ns["SJDPACSpeculativeSampler"], ns["setup_speculative_tree_buffers"]

V = 8
def vec(fr): return torch.tensor([float(x) for x in fr] + [0.0] * (V - len(fr)), dtype=torch.float32)

def simulate(W, D, Lt, qcols, pfn, N):
    nl, nlay, L = W ** (D - 1), D - 1, Lt + 1
    s = Sampler(); setup(s, W, D, "cpu")
    stride = [W ** (nlay - 1 - c) for c in range(nlay)]
    digit = [[(b // stride[c]) % W for c in range(nlay)] for b in range(nl)]
    qt = [vec(q) for q in qcols]
    dprob = torch.zeros(1, L, V); dprob[0, 0, 4] = 1.0
    for c in range(Lt): dprob[0, c + 1] = qt[c]
    cache, counts, lens = {}, [0] * len(qcols[0]), 0
    for _ in range(N):
        T = tuple(tuple(torch.multinomial(qt[c], W if c < nlay else 1).tolist()) for c in range(Lt))
        if T not in cache:
            d = [[(T[c][digit[b][c]] if c < nlay else (T[c][0] if b == 0 else -1)) for c in range(Lt)] for b in range(nl)]
            adv = torch.zeros(nl, L, V); adv[:, L - 1, 4] = 1.0
            for b in range(nl):
                for c in range(Lt): adv[b, c] = vec(pfn(c, [max(x, 0) for x in d[b][:c]]))
            dt = torch.zeros(nl, L, dtype=torch.long); dt[:, 1:] = torch.tensor(d)
            cache[T] = (dt, adv)
        dt, adv = cache[T]
        acc1, row, st, _ = s(dt.clone(), dprob.clone(), adv.clone())
        y = dt[row, 1].item() if acc1 > 1 else st.flatten()[0].item()
        counts[y] += 1; lens += acc1 - 1
    return [c / N for c in counts], lens / N

a, b, c = 0, 1, 2
g0 = [F(1,2), F(3,10), F(1,5)]; t0 = [F(3,10), F(3,10), F(2,5)]; g1 = [F(2,5), F(2,5), F(1,5)]
t1 = {a: [F(1,10), F(1,10), F(4,5)], b: [F(2,5), F(2,5), F(1,5)], c: [F(1,2), F(3,10), F(1,5)]}
g2 = [F(1,3)] * 3
def pfn_full(col, pre):
    if col == 0: return t0
    if col == 1: return t1[pre[0]]
    return [F(1,5), F(1,5), F(3,5)]
def pfn_d2(col, pre): return t0 if col == 0 else [F(1,5), F(1,5), F(3,5)]
def pfn_same(col, pre): return t0 if col == 0 else (g1 if col == 1 else [F(1,5), F(1,5), F(3,5)])

# W=3 D=3 (repo default tree), V=4, full support: early siblings' children nearly always reject
h0 = [F(2,5), F(3,10), F(1,5), F(1,10)]; u0 = [F(1,10), F(1,5), F(3,10), F(2,5)]
h1 = [F(9,20), F(3,10), F(1,5), F(1,20)]
u1 = {0: [F(1,50), F(1,50), F(1,50), F(47,50)], 1: [F(1,50), F(1,50), F(1,50), F(47,50)],
      2: [F(9,20), F(3,10), F(1,5), F(1,20)], 3: [F(1,4)] * 4}
h2 = [F(17,20), F(1,20), F(1,20), F(1,20)]
def pfn_w3(col, pre):
    if col == 0: return u0
    if col == 1: return u1[pre[0]]
    return [F(1,20), F(17,20), F(1,20), F(1,20)]

if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    torch.manual_seed(20261117); torch.set_num_threads(1)
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        from sjd_enum import run, tv
    cases = [("W=2 D=3 V=3 full-support", 2, 3, 3, [g0, g1, g2], pfn_full, t0),
             ("W=3 D=3 V=4 full-support (repo default tree)", 3, 3, 3, [h0, h1, h2], pfn_w3, u0),
             ("W=3 D=3 V=3 (all tokens drafted; port predicts exact)", 3, 3, 3, [g0, g1, g2], pfn_full, t0),
             ("control W=2 D=2 (one tree layer)", 2, 2, 2, [g0, g2], pfn_d2, t0),
             ("control W=2 D=3, child target == child draft", 2, 3, 3, [g0, g1, g2], pfn_same, t0)]
    for name, W, D, Lt, qc, pfn, t0 in cases:
        emp, mlen = simulate(W, D, Lt, qc, pfn, N)
        z_tgt = [(e - float(x)) / math.sqrt(float(x) * (1 - float(x)) / N) for e, x in zip(emp, t0)]
        tv_emp = sum(abs(e - float(x)) for e, x in zip(emp, t0)) / 2
        print(f"\n{name}  N={N}")
        print("  target        ", [f"{float(x):.4f}" for x in t0])
        print("  authors' code ", [f"{e:.4f}" for e in emp], f" TV(code,target) = {tv_emp:.4f}  mean accepted len {mlen:.3f}")
        print("  z vs target   ", [f"{z:+.2f}" for z in z_tgt], flush=True)
        if "V=4" in name: continue   # exact Fraction port too slow at W=3, V=4 full support
        pred = run(W, D, Lt, qc, pfn); pred = [pred.get(t, F(0)) for t in range(len(t0))]
        gat = run(W, D, Lt, qc, pfn, gated=True); gat = [gat.get(t, F(0)) for t in range(len(t0))]
        se = [math.sqrt(float(x) * (1 - float(x)) / N) for x in pred]
        z_pred = [(e - float(x)) / s_ if s_ > 0 else 0.0 for e, x, s_ in zip(emp, pred, se)]
        print("  exact port    ", [f"{float(x):.4f}" for x in pred], " TV(port,target) =", tv(dict(enumerate(pred)), t0))
        print("  gated port    ", [f"{float(x):.4f}" for x in gat], " TV(gated,target) =", tv(dict(enumerate(gat)), t0))
        print("  z vs port     ", [f"{z:+.2f}" for z in z_pred], flush=True)
