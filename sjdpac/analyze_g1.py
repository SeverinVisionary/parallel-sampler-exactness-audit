#!/usr/bin/env python3
"""G1 gate evaluation exactly as in PREREG_G1.md. Pure Python + numpy.
usage: analyze_g1.py LOOK results/g1_a.log results/g1_b.log [...]      LOOK = 1 (48 images) or 2 (96 images)
Reads RESULT_IMG lines (one per image), decodes the per-round records written by g1_run.py, and prints the
validity checks, the primary ratio estimate with image-clustered Student-t inference, the secondary rank-band test,
and the verdict. Also: analyze_g1.py selftest (synthetic data; checks the estimator's null and power)."""
import base64, itertools, json, math, sys, zlib
import numpy as np

NREC = 29
FLOOR = -30.0          # score f(y) = max(log p0(y), -30)
ALPHA = 0.001          # per co-primary, per look (two co-primaries x two looks)
DELTA = 0.002          # KILL margin on the primary, nats per round
TV_KILL = 0.005        # KILL needs mean per-tree TV(code, gated) <= this (a true upper bound on per-round bias)
BANDS = [(0, 1), (1, 10), (10, 100), (100, 2000)]  # root-probability rank r (0 = mode); r >= 2000 is outside top-k


# ---------------------------------------------------------------- Student t and F tails (no scipy)
def betacf(a, b, x):
    m, eps, fpmin = 300, 3e-14, 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > fpmin else fpmin)
    h = d
    for k in range(1, m + 1):
        k2 = 2 * k
        aa = k * (b - k) * x / ((qam + k2) * (a + k2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > fpmin else fpmin)
        c = 1 + aa / c if abs(c) > fpmin else 1 + aa / fpmin
        h *= d * c
        aa = -(a + k) * (qab + k) * x / ((a + k2) * (qap + k2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > fpmin else fpmin)
        c = 1 + aa / c if abs(c) > fpmin else 1 + aa / fpmin
        de = d * c; h *= de
        if abs(de - 1) < eps:
            break
    return h


def betai(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    return bt * betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - bt * betacf(b, a, 1 - x) / b


def t_two_sided_p(t, df):
    return betai(df / 2, 0.5, df / (df + t * t))


def f_upper_p(F, d1, d2):
    return betai(d2 / 2, d1 / 2, d2 / (d2 + d1 * F))


def t_quantile_two_sided(p, df):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_two_sided_p(mid, df) > p: lo = mid
        else: hi = mid
    return hi


# ---------------------------------------------------------------- closed form (same as g1_run.laws)
def laws(a, h):
    W = len(a)
    code = [0.0] * W
    for A in itertools.product((0, 1), repeat=W):
        pa = 1.0
        for k in range(W):
            pa *= a[k] if A[k] else 1 - a[k]
        if pa == 0 or not any(A):
            continue
        acc = [k for k in range(W) if A[k]]
        for H in itertools.product((0, 1), repeat=len(acc)):
            ph = 1.0
            for k, x in zip(acc, H):
                ph *= h[k] if x else 1 - h[k]
            wc = [k for k, x in zip(acc, H) if x]
            code[wc[0] if wc else acc[0]] += pa * ph
    gated, rej = [], 1.0
    for k in range(W):
        gated.append(rej * a[k]); rej *= 1 - a[k]
    return code, gated, rej


def round_terms(r):
    """r: one record. Returns dict of per-round quantities."""
    a, h, lp, p0 = list(r[0:3]), list(r[3:6]), r[6:9], r[9:12]
    a1_00, extra, kstar, acc_len, ranks = r[12], r[13], int(r[14]), r[15], r[16:19]
    code, gated, rej = laws(a, h)
    d = [c - g for c, g in zip(code, gated)]
    f = [max(float(x), FLOOR) for x in lp]
    S = sum(dk * fk for dk, fk in zip(d, f))
    band = [[0.0] * len(BANDS) for _ in range(3)]
    shift = [0.0] * len(BANDS)
    for k in range(3):
        for j, (lo, hi) in enumerate(BANDS):
            if lo <= ranks[k] < hi:
                shift[j] += d[k]
    # calibration: realised commit indicator minus closed-form probability, 4 categories (-1 = residual)
    probs = [rej] + code
    ind = [0.0] * 4
    ind[kstar + 1] = 1.0
    cal = [i - p for i, p in zip(ind, probs)]
    # score-weighted calibration (f of the committed sibling; residual branch contributes 0 to both)
    fw = sum((ind[k + 1] - code[k]) * f[k] for k in range(3))
    realised = [int(x) for x in r[19:22]]
    acc_first = next((k for k in range(3) if realised[k]), -1)
    fy = lambda k: f[k] if k >= 0 else 0.0      # residual branch scores 0 in both rules (it cancels)
    D = fy(kstar) - fy(acc_first)
    node = [realised[k] - a[k] for k in range(3)]
    nodev = [a[k] * (1 - a[k]) for k in range(3)]
    sib = [int(x) for x in r[22:25]]
    p_two_code = 1 - math.prod(1 - a[k] * h[k] for k in range(3))
    e_code = (1 - rej) + p_two_code + a[0] * a1_00 * extra
    e_gated = (1 - rej) + sum(g * hk for g, hk in zip(gated, h)) + a[0] * a1_00 * extra
    return dict(S=S, shift=shift, cal=cal, calp=probs, fw=fw, tv=0.5 * sum(abs(x) for x in d), nonzero=any(abs(x) > 1e-12 for x in d),
                e_code=e_code, e_gated=e_gated, acc_len=acc_len, offsupport=sum(1 for x in p0 if x <= 0),
                D=D, node=node, nodev=nodev, dup=len(set(sib)) < 3, recycled=r[28])


def decode(img):
    arr = np.frombuffer(zlib.decompress(base64.b64decode(img["recs"])), dtype=np.float32).reshape(-1, NREC)
    return arr.astype(np.float64)


def root_kinds(img, recs):
    """Token at each round's root position: 'image' (4..8195), 'newline' (8803), 'other'; None if unknown."""
    ids, pl = img.get("ids"), img.get("prompt_len")
    if not ids or pl is None:
        return [None] * len(recs), None
    pos, kinds = pl, []
    for r in recs:
        t = ids[pos] if pos < len(ids) else None
        kinds.append(None if t is None else "image" if 4 <= t <= 8195 else "newline" if t == 8803 else "other")
        pos += int(r[15]) + 1
    return kinds, pos - pl


def ratio_test(X, R):
    X, R = np.asarray(X, float), np.asarray(R, float)
    n = len(X)
    mu = X.sum() / R.sum()
    e = X - mu * R
    se = math.sqrt(n / (n - 1) * (e ** 2).sum()) / R.sum()
    t = mu / se if se > 0 else float("nan")
    return mu, se, t, t_two_sided_p(abs(t), n - 1) if se > 0 else float("nan"), n


def band_test(Y, R):
    """Joint test that the mean signed mass shift per round is 0 in the first three rank bands (the fourth is
    minus their sum plus the residual-free constraint, so it is not independent). Image-clustered Hotelling T^2."""
    Y, R = np.asarray(Y, float)[:, :3], np.asarray(R, float)
    n = len(R)
    mu = Y.sum(0) / R.sum()
    E = Y - np.outer(R, mu)
    cov = n / (n - 1) * (E.T @ E) / R.sum() ** 2
    try:
        T2 = float(mu @ np.linalg.solve(cov, mu))
    except np.linalg.LinAlgError:
        return mu, float("nan"), float("nan")
    p_ = 3
    F = (n - p_) / (p_ * (n - 1)) * T2
    return mu, T2, f_upper_p(F, p_, n - p_)


def analyse(look, images):
    ok = [im for im in images if im.get("ok")]
    print(f"images: {len(images)} read, {len(ok)} ok (look {look}: expected {48 * look})")
    keys = ("X", "R", "Xi", "Ri", "Xc", "Rc", "Xd", "Y", "FW", "TV")
    agg = {k: [] for k in keys}
    cal = np.zeros(4); calv = np.zeros(4); node = np.zeros(3); nodev = np.zeros(3)
    nz = ec = eg = al = 0.0; nan = off = dup = 0; comp_fwd = comp_tok = 0; len_check = []; shard_sign = {}
    dtypes = set()
    for im in ok:
        recs = decode(im)
        if not np.isfinite(recs).all():
            nan += 1
        dtypes.add(str(im.get("dtype")))
        kinds, committed = root_kinds(im, recs)
        if committed is not None:
            len_check.append(committed - (len(im["ids"]) - im["prompt_len"]))
        v = dict(X=0.0, R=0, Xi=0.0, Ri=0, Xc=0.0, Rc=0, Xd=0.0, FW=0.0, TV=0.0)
        y = np.zeros(len(BANDS))
        for r, kd in zip(recs, kinds):
            q = round_terms(r)
            v["X"] += q["S"]; v["R"] += 1; v["Xd"] += q["D"]; v["FW"] += q["fw"]; v["TV"] += q["tv"]
            y += q["shift"]
            if kd == "image":
                v["Xi"] += q["S"]; v["Ri"] += 1
            if q["recycled"] == 0:
                v["Xc"] += q["S"]; v["Rc"] += 1
            cal += q["cal"]; calv += np.array(q["calp"]) * (1 - np.array(q["calp"]))
            node += q["node"]; nodev += q["nodev"]
            nz += q["nonzero"]; ec += q["e_code"]; eg += q["e_gated"]; al += q["acc_len"]; off += q["offsupport"]; dup += q["dup"]
        for k in ("X", "R", "Xi", "Ri", "Xc", "Rc", "Xd", "FW", "TV"):
            agg[k].append(v[k])
        agg["Y"].append(y)
        comp_fwd += im["forwards"]; comp_tok += im["tokens"] - (im.get("prompt_len") or 0)
        sh = "a" if im["i"] < 24 else "b" if im["i"] < 48 else "c" if im["i"] < 72 else "d"
        shard_sign.setdefault(sh, [0.0, 0])
        shard_sign[sh][0] += v["X"]; shard_sign[sh][1] += v["R"]
    R = np.asarray(agg["R"], float); n_rounds = int(R.sum())
    print(f"rounds: {n_rounds}; image-root rounds: {int(sum(agg['Ri']))}; clean-root (fresh sibling 0) rounds: {int(sum(agg['Rc']))}")
    print(f"NaN images: {nan}; off-support siblings: {off}; rounds with duplicate siblings: {dup}; dtypes: {sorted(dtypes)}")
    if len_check:
        print(f"committed-length check (sum of acc_len+1 minus generated tokens, per image): min {min(len_check)}, max {max(len_check)}")
    # ---- validity (all must pass before the gate is read)
    zc = cal / np.sqrt(np.maximum(calv, 1e-12))
    zn = node / np.sqrt(np.maximum(nodev, 1e-12))
    _, _, t_fw, _, _ = ratio_test(agg["FW"], R)
    dS = np.asarray(agg["Xd"]) - np.asarray(agg["X"])
    _, _, t_dS, _, _ = ratio_test(dS, R)
    compression = comp_tok / comp_fwd if comp_fwd else float("nan")
    v1 = bool(np.all(np.abs(zc) < 4) and np.all(np.abs(zn) < 4) and abs(t_fw) < 4 and abs(t_dS) < 4)
    v2 = n_rounds >= 20000 * look and nan == 0
    v3 = 4.0 <= compression <= 5.3
    print(f"V1 commit calibration z (residual, s0, s1, s2) {np.round(zc, 2).tolist()}; node calibration z {np.round(zn, 2).tolist()};")
    print(f"   score-weighted t {t_fw:+.2f}; paired common-coin D minus S, t {t_dS:+.2f} -> {'ok' if v1 else 'FAIL'}")
    print(f"V2 rounds >= {20000 * look} and no NaN -> {'ok' if v2 else 'FAIL'}")
    print(f"V3 step compression {compression:.3f} in [4.0, 5.3] -> {'ok' if v3 else 'FAIL'}")
    valid = v1 and v2 and v3
    # ---- co-primary 1: ratio estimate of S per round, image-clustered t
    mu, se, t, p, n = ratio_test(agg["X"], R)
    tq = t_quantile_two_sided(0.05, n - 1)
    lo, hi = mu - tq * se, mu + tq * se
    print(f"\nCO-PRIMARY 1  mean S per round = {mu:+.6f} nats (SE {se:.6f}, t = {t:+.2f}, df {n - 1}, p = {p:.3g}); 95% CI [{lo:+.6f}, {hi:+.6f}]")
    print(f"              = {mu * n_rounds / max(1, len(ok)):+.3f} nats per image")
    # ---- co-primary 2: rank-band signed mass shift, image-clustered Hotelling
    mub, T2, pb = band_test(agg["Y"], R)
    print(f"CO-PRIMARY 2  signed mass shift per round, rank bands mode / 2-10 / 11-100: {np.round(mub, 6).tolist()}; "
          f"T2 = {T2:.2f}, p = {pb:.3g}")
    # ---- reports
    for name, xk, rk in (("image-root rounds", "Xi", "Ri"), ("clean-root rounds", "Xc", "Rc")):
        if sum(agg[rk]) > 0:
            m, s_, tt, pp, _ = ratio_test(agg[xk], agg[rk])
            print(f"report: {name}: {m:+.6f} (SE {s_:.6f}, t {tt:+.2f})")
    tv_mean = float(np.sum(agg["TV"]) / n_rounds)
    print(f"report: mean per-tree TV(code, gated) = {tv_mean:.5f} (upper bound on per-round bias); rounds with any difference {nz / n_rounds:.3f}")
    print(f"report: expected accepted per round, code {ec / n_rounds:.4f} vs gated {eg / n_rounds:.4f} (+{100 * (ec - eg) / max(1e-9, eg):.2f}%); realised {al / n_rounds:.4f}")
    print("report: per-shard mean S", {k: round(v[0] / max(1, v[1]), 6) for k, v in sorted(shard_sign.items())})
    # ---- gate
    passed = (p <= ALPHA) or (pb <= ALPHA)
    if not valid:
        verdict = "INVALID (a validity check failed; the question is not answered)"
    elif passed:
        verdict = "PASS (" + " and ".join(x for x, c in (("co-primary 1", p <= ALPHA), ("co-primary 2", pb <= ALPHA)) if c) + ")"
    elif look == 1:
        verdict = "CONTINUE to look 2 (no PASS at look 1; KILL is decided only at the final look)"
    elif tv_mean <= TV_KILL and lo >= -DELTA and hi <= DELTA and pb > 0.05:
        verdict = "KILL"
    else:
        verdict = "INCONCLUSIVE"
    print("\nVERDICT:", verdict)
    return verdict


def selftest():
    """Synthetic records: (1) H0-like — sibling scores independent of Delta sign: t should look null;
    (2) H1-like — code favours likelier siblings: t large."""
    rng = np.random.default_rng(0)

    def fake(n_img, bias):
        ims = []
        for i in range(n_img):
            recs = []
            for _ in range(500):
                a = rng.uniform(0, 1, 3); h = rng.uniform(0, 1, 3)
                lp = np.log(rng.dirichlet(np.ones(3) * 0.5) + 1e-9)
                if bias:  # make siblings with accepted children likelier (the predicted direction)
                    lp = np.log(np.clip(h / h.sum(), 1e-9, 1))
                else:
                    lp = rng.permutation(lp)
                p0 = np.exp(lp)
                recs.append(list(a) + list(h) + list(lp) + list(p0) + [0.5, 1.0, -1, 0, 1, 50, 500] + [0, 0, 0] + [1, 2, 3] + [0.3, 0.3, 0.3] + [-1])
            arr = np.asarray(recs, np.float32)
            ims.append({"ok": True, "recs": base64.b64encode(zlib.compress(arr.tobytes())).decode(), "forwards": 100,
                        "tokens": 465})
        return ims

    for bias in (False, True):
        X, R = [], []
        for im in fake(48, bias):
            recs = decode(im)
            X.append(sum(round_terms(r)["S"] for r in recs)); R.append(len(recs))
        print("selftest bias" if bias else "selftest null", "t = %+.2f" % ratio_test(X, R)[2])


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest(); sys.exit(0)
    look = int(sys.argv[1])
    imgs = []
    for f in sys.argv[2:]:
        for line in open(f):
            if line.startswith("RESULT_IMG "):
                imgs.append(json.loads(line[len("RESULT_IMG "):]))
    analyse(look, imgs)
