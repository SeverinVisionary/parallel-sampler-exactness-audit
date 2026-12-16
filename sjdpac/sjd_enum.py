"""Exact enumeration of SJDPACSpeculativeSampler.__call__ (commit 4fbc099, lines 140-222),
pure Python / Fractions. Rows = leaves (W**(D-1)), cols = L_t positions after the committed root.
Tree cols 0..D-2 (W siblings each, tokens shared across parents, drawn w/o replacement from the
per-column draft dist q_c); col D-1.. = chain (row 0 only)."""
from fractions import Fraction as F
from itertools import permutations, product
import sys

def norm(v):
    s = sum(v)
    return None if s == 0 else [x / s for x in v]          # None == NaN row

def run(W, D, Lt, qcols, pfn, gated=False):
    """qcols[c]: draft dist of column c. pfn(c, prefix_tokens)-> target dist for col c.
    Returns exact law of Y1 (first committed token after the root)."""
    V = len(qcols[0]); nl = W ** (D - 1); nlay = D - 1
    stride = [W ** (nlay - 1 - c) for c in range(nlay)]
    digit = [[(b // stride[c]) % W for c in range(nlay)] for b in range(nl)]
    head = [[(b // stride[c]) * stride[c] for c in range(nlay)] for b in range(nl)]
    last_sib = [[(b // (stride[c] * W)) * stride[c] * W + stride[c] * W - 1 for c in range(nlay)] for b in range(nl)]
    law = {}
    def wo_repl(q, n):                                      # ordered n-tuples w/o replacement
        out = []
        for tup in permutations(range(V), n):
            pr = F(1); rem = F(1); ok = True
            for t in tup:
                if q[t] == 0 or rem == 0: ok = False; break
                pr *= q[t] / rem; rem -= q[t]
            if ok: out.append((tup, pr))
        return out
    tree_draws = [wo_repl(qcols[c], W) for c in range(nlay)]
    chain_draws = [[((t,), qcols[c][t]) for t in range(V) if qcols[c][t] > 0] for c in range(nlay, Lt)]
    for combo in product(*tree_draws, *chain_draws):
        pr_tok = F(1)
        for _, pr in combo: pr_tok *= pr
        T = [c[0] for c in combo]
        d = [[(T[c][digit[b][c]] if c < nlay else (T[c][0] if b == 0 else -1)) for c in range(Lt)] for b in range(nl)]
        # lines 148-156: p, q; zero earlier siblings' tokens, renormalise
        p = [[list(pfn(c, [x for x in d[b][:c]])) for c in range(Lt)] for b in range(nl)]
        q = [[list(qcols[c]) for c in range(Lt)] for b in range(nl)]
        for b in range(nl):
            for c in range(nlay):
                if digit[b][c] >= 1:
                    for j in range(1, digit[b][c] + 1):
                        q[b][c][d[b - j * stride[c]][c]] = F(0)
                    q[b][c] = norm(q[b][c])
        # lines 158-165: residual targets for later siblings, k = 1..W-1
        for k in range(1, W):
            for b in range(nl):
                for c in range(nlay):
                    if digit[b][c] == k:
                        pb, qb = p[b - stride[c]][c], q[b - stride[c]][c]
                        p[b][c] = None if (pb is None or qb is None) else norm([max(x - y, F(0)) for x, y in zip(pb, qb)])
        # lines 167-174: acceptance prob per rnd-node (rnd shared via node_group_heads; rows>=1 col D-1 -> inf)
        nodes = {}
        for b in range(nl):
            for c in range(Lt):
                if c < nlay: key = (head[b][c], c)
                else: key = (b, c)
                if c == nlay and b >= 1: a = F(0)
                elif p[b][c] is None or q[b][c] is None: a = F(0)          # NaN compare -> False
                else:
                    t = max(d[b][c], 0); pt, qt = p[b][c][t], q[b][c][t]
                    a = (F(1) if pt > 0 else F(0)) if qt == 0 else min(F(1), pt / qt)
                nodes[key] = a
        keys = [k for k in nodes if 0 < nodes[k] < 1]
        for bits in product([0, 1], repeat=len(keys)):
            pr = pr_tok; acc = {k: (nodes[k] == 1) for k in nodes}
            for k, bt in zip(keys, bits):
                pr *= nodes[k] if bt else 1 - nodes[k]; acc[k] = bool(bt)
            if pr == 0: continue
            amap = [[acc[(head[b][c], c) if c < nlay else (b, c)] for c in range(Lt)] for b in range(nl)]
            if gated:   # theorem's rule: a sibling counts only if all earlier siblings (same parent) rejected
                for b in range(nl):
                    for c in range(nlay):
                        if any(amap[b - j * stride[c]][c] for j in range(1, digit[b][c] + 1)) and amap[b][c]:
                            amap[b][c] = None
                amap = [[bool(x) for x in r] for r in amap]
            lens = []
            for b in range(nl):                              # cummin().sum()
                n = 0
                for c in range(Lt):
                    if not amap[b][c]: break
                    n += 1
                lens.append(n)
            acc_len = max(lens); acc_row = lens.index(acc_len)   # torch.max: first maximal index
            if acc_len >= 1:
                law[d[acc_row][0]] = law.get(d[acc_row][0], F(0)) + pr
            else:                                            # lines 181-208, col 0: residual of last sibling
                rr = last_sib[acc_row][0]
                res = [max(x - y, F(0)) for x, y in zip(p[rr][0], q[rr][0])]
                s = sum(res)
                if s == 0: res, s = [F(1)] + [F(0)] * (V - 1), F(1)   # the +1e-20 on index 0
                for t in range(V):
                    if res[t]: law[t] = law.get(t, F(0)) + pr * res[t] / s
    return law

def tv(law, p): return sum(abs(law.get(t, F(0)) - p[t]) for t in range(len(p))) / 2
def show(name, law, p0):
    assert sum(law.values()) == 1
    print(f"{name}: law(Y1)={[str(law.get(t, F(0))) for t in range(len(p0))]} target={[str(x) for x in p0]} TV={tv(law, p0)}")

a, b, c = 0, 1, 2
# --- toy: W=2, D=3, chain col always rejects
q0 = [F(3,4), F(1,4), F(0)]; p0 = [F(1,2), F(1,2), F(0)]; q1 = [F(1,2), F(1,2), F(0)]
p1 = {a: [F(0), F(0), F(1)], b: [F(3,5), F(2,5), F(0)]}
def mk(p2):
    def pfn(col, pre):
        if col == 0: return p0
        if col == 1: return p1.get(pre[0], [F(1,3)]*3)
        return p2
    return pfn
q2 = [F(1), F(0), F(0)]
show("toy, code rule, chain rejects ", run(2, 3, 3, [q0, q1, q2], mk([F(0), F(1), F(0)])), p0)
show("toy, code rule, chain accepts ", run(2, 3, 3, [q0, q1, q2], mk([F(1), F(0), F(0)])), p0)
show("toy, GATED rule (theorem)     ", run(2, 3, 3, [q0, q1, q2], mk([F(0), F(1), F(0)]), gated=True), p0)
# --- control: D=2 (single tree layer) -> code rule is exact
def pfnD2(col, pre): return p0 if col == 0 else [F(0), F(1), F(0)]
show("D=2 W=2 control, code rule     ", run(2, 2, 2, [q0, q2], pfnD2), p0)
# --- control: children independent of parent and p1==q1 -> exact
def pfn_same(col, pre): return p0 if col == 0 else (q1 if col == 1 else [F(0), F(1), F(0)])
show("p1==q1 control, code rule      ", run(2, 3, 3, [q0, q1, q2], pfn_same), p0)
# --- full-support example (no zeros / NaNs anywhere)
g0 = [F(1,2), F(3,10), F(1,5)]; t0 = [F(3,10), F(3,10), F(2,5)]; g1 = [F(2,5), F(2,5), F(1,5)]
t1 = {a: [F(1,10), F(1,10), F(4,5)], b: [F(2,5), F(2,5), F(1,5)], c: [F(1,2), F(3,10), F(1,5)]}
g2 = [F(1,3)]*3
def pfn_full(col, pre):
    if col == 0: return t0
    if col == 1: return t1[pre[0]]
    return [F(1,5), F(1,5), F(3,5)]
show("full-support, code rule        ", run(2, 3, 3, [g0, g1, g2], pfn_full), t0)
show("full-support, GATED rule       ", run(2, 3, 3, [g0, g1, g2], pfn_full, gated=True), t0)
show("full-support W=3 D=3 (default) ", run(3, 3, 3, [g0, g1, g2], pfn_full), t0)
show("full-support W=3 D=3 GATED     ", run(3, 3, 3, [g0, g1, g2], pfn_full, gated=True), t0)
