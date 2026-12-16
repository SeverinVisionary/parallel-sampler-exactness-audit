#!/usr/bin/env python3
"""Analyse PURE1 logs: per-image sums of the per-round contrast T (and T_K), image-clustered ratio means with Student
t (n - 1 df), emitted out-of-serial-support events, validity counts. usage: analyze_pure1.py LOG [LOG ...]"""
import base64, json, math, sys, zlib
import numpy as np

NREC = 30
F = dict(T=0, TK=1, onehot=2, a=3, Epi=4, fy=5, out=6, offy=7, supp_p=8, supp_pi=9, sp=10, sq=11, L=12, m=13, tv=14,
         rank=15, piy=16, pd=17, qd=18, lists=19, mhi=20, vhi=21, nhi=22, ncomm=23, TS=24, tvS=25, y=26, rawrank=27,
         suppS=28, offyS=29)
MANIFEST = {"s": ("serial", range(0, 8), lambda i: 52001 + i)}     # v3


def cp_lower(k, n, alpha=0.001):
    """One-sided Clopper-Pearson lower bound for a binomial proportion (k of n), level 1 - alpha."""
    if k == 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(200):                 # P(X >= k | p) = alpha, bisection on p
        mid = (lo + hi) / 2
        tail = sum(math.comb(n, j) * mid ** j * (1 - mid) ** (n - j) for j in range(k, n + 1))
        lo, hi = (mid, hi) if tail < alpha else (lo, mid)
    return lo


def primary_v3(ok, expected_n):
    """PREREG v3 primary: serial images whose well-formed frame has >= 1 token in 65536..73727 at a content slot at
    offset >= 16 from the generated image start. Bound on the mean event probability over the 8 fixed inputs
    (independent, possibly heterogeneous draws): k = 1 -> alpha / n; k >= 2 -> Clopper-Pearson; k = 0 -> upper
    bound 1 - alpha^(1/n) (Mattner & Tasto 2014, Thm 1.2 / Rem 1.8)."""
    alpha = 0.001
    good = [r for r in ok if r.get("frame", {}).get("ok") and r["frame"]["content"] == 4096
            and r["frame"]["content_in_range"] == 4096]
    if len(good) != expected_n or len(ok) != expected_n:
        print(f"  PRIMARY: INVALID ({len(good)} well-formed of {len(ok)} ok, {expected_n} required)")
        return
    k = sum(1 for r in good if r["frame"]["hi_ge16"] >= 1)
    n = len(good)
    print(f"  PRIMARY: {k}/{n} serial images have an upper-range token at a content slot >= 16 after image start; "
          "per-image upper counts (>=16 / total): " + ", ".join(f"{r['frame']['hi_ge16']}/{r['frame']['hi_total']}" for r in good))
    if k == 0:
        print(f"  verdict NOT CONFIRMED; P_serial(event) <= {1 - alpha ** (1 / n):.7f} (99.9%)")
        return
    lb = alpha / n if k == 1 else cp_lower(k, n, alpha)
    print(f"  verdict PASS: the shipped Jacobi path's output law differs from the serial law; "
          f"TV >= mean P_serial(event) >= {lb:.6g} (99.9% lower bound over the {n} inputs)")


def t_sf(t, df):
    """Two-sided Student-t p-value (regularized incomplete beta via continued fraction)."""
    x = df / (df + t * t)
    a, b = df / 2, 0.5

    def betacf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1 - qab * x / qap
        d = 1 / d if abs(d) > 1e-300 else 1e300
        h = d
        for m in range(1, 300):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d; d = 1 / d if abs(d) > 1e-300 else 1e300
            c = 1 + aa / c if abs(c) > 1e-300 else 1e300
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d; d = 1 / d if abs(d) > 1e-300 else 1e300
            c = 1 + aa / c if abs(c) > 1e-300 else 1e300
            de = d * c; h *= de
            if abs(de - 1) < 1e-12:
                break
        return h
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    ib = math.exp(lb) * betacf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - math.exp(lb) * betacf(b, a, 1 - x) / b
    return ib


def ratio(X, R):
    X, R = np.asarray(X, float), np.asarray(R, float)
    n = len(X); m = X.sum() / R.sum()
    e = (X - m * R) / R.sum()
    se = math.sqrt(n / (n - 1) * (e ** 2).sum())
    if se == 0:
        return m, 0.0, (0.0 if m == 0 else float("inf")), (1.0 if m == 0 else 0.0), n
    t = m / se
    p = 1.0 if t == 0 else t_sf(abs(t), n - 1)
    return m, se, t, p, n


def load(paths):
    """Paths in attempt order (first attempt, then at most one rerun log). Keeps only manifest records (arm, item,
    seed) whose item name equals that log's own RESULT_JSON item list; a later log may only supply images that were
    not ok earlier (retry rule); an image ok in two logs, or a log without RESULT_JSON, is an error."""
    ok_keys = {(arm, i, sd(i)) for arm, rng, sd in MANIFEST.values() for i in rng}
    imgs = {}
    for p in paths:
        lines = open(p).read().splitlines()
        js = [json.loads(l[12:]) for l in lines if l.startswith("RESULT_JSON ")]
        assert js, f"{p}: no RESULT_JSON (incomplete log)"
        items = js[-1].get("items") or []
        for line in lines:
            if line.startswith("RESULT_IMG "):
                r = json.loads(line[11:])
                k = (r["arm"], r["i"], r["seed"])
                if k not in ok_keys:
                    continue
                assert r["i"] < len(items) and r.get("item") == items[r["i"]], f"{p}: item identity mismatch at {k}"
                if k in imgs and imgs[k].get("ok"):
                    assert not r.get("ok"), f"{p}: image {k} ok in two attempts"
                    continue
                imgs[k] = r
    return imgs


def main(paths):
    imgs = load(paths)
    by_arm = {}
    for (arm, i, s), r in sorted(imgs.items()):
        by_arm.setdefault(arm, []).append(r)
    for arm, rs in by_arm.items():
        ok = [r for r in rs if r.get("ok")]
        print(f"== arm {arm}: {len(ok)}/{len(rs)} images ok")
        if arm == "serial":
            primary_v3(ok, len(MANIFEST["s"][1]))
            for r in ok:
                v = r["serial_sum_var"]
                print(f"  i {r['i']:3d} s {r['s']:6.0f} positions {r['serial_positions']} hi_tok {r['image_tokens_hi']} "
                      f"(recorder n_hi {r['serial_n_hi']}) sum m_hi {r['serial_sum_mhi']:.1f} "
                      f"D_hi {r['serial_n_hi'] - r['serial_sum_mhi']:+.1f} (report-only) mean k {r['serial_mean_k']:.0f}")
            continue
        XT, XK, R, OUT, EV, S1, S2, TV = [], [], [], [], [], [], [], []
        bad = 0
        for r in ok:
            a = np.frombuffer(zlib.decompress(base64.b64decode(r["recs"])), dtype=np.float32).reshape(-1, NREC).astype(float)
            bad += int(r["record_errors"] > 0 or r["rounds"] != r["calls"])
            XT.append(a[:, F["T"]].sum()); XK.append(a[:, F["TK"]].sum()); R.append(len(a))
            OUT.append(a[:, F["out"]].sum()); EV.append(a[:, F["offy"]].sum()); TV.append(a[:, F["tv"]].mean())
            S1.append(np.abs(a[:, F["sp"]] - 1).max()); S2.append(np.abs(a[:, F["sq"]] - 1).max())
            print(f"  i {r['i']:3d} s {r['s']:6.0f} rounds {len(a):5d} sumT {XT[-1]:+8.3f} sumTK {XK[-1]:+8.3f} "
                  f"out_mass {OUT[-1]:.4f} events {int(EV[-1])} mean TV(p~,pi) {TV[-1]:.4f} peak {r.get('peak_mem_gb')} GB "
                  f"img_tok {r.get('image_tokens')} eoss {r.get('has_eoss')}")
        if arm == "serial":
            D = [r["serial_n_hi"] - r["serial_sum_mhi"] for r in ok]
            Vv = [r["serial_sum_var"] for r in ok]
            for r, d_, v in zip(ok, D, Vv):
                print(f"  i {r['i']:3d} s {r['s']:6.0f} positions {r['serial_positions']} n_hi {r['serial_n_hi']} "
                      f"sum m_hi {r['serial_sum_mhi']:.1f} D_hi {d_:+.1f} z {d_ / math.sqrt(v) if v > 0 else float('nan'):+.2f} "
                      f"mean k {r['serial_mean_k']:.0f} img_tok {r.get('image_tokens')} hi_tok {r.get('image_tokens_hi')}")
            Z = sum(D) / math.sqrt(sum(Vv)) if sum(Vv) > 0 else float("nan")
            print(f"  pooled D_hi {sum(D):+.1f}, martingale z {Z:+.2f} (null: serial path is exact for its own law)")
            continue
        D = []; Vv = []
        for r in ok:
            a = np.frombuffer(zlib.decompress(base64.b64decode(r["recs"])), dtype=np.float32).reshape(-1, NREC).astype(float)
            D.append(a[:, F["nhi"]].sum() - a[:, F["mhi"]].sum()); Vv.append(a[:, F["vhi"]].sum())
            print(f"  i {r['i']:3d} committed {a[:, F['ncomm']].sum():.0f} n_hi {a[:, F['nhi']].sum():.0f} "
                  f"sum m_hi {a[:, F['mhi']].sum():.1f} D_hi {D[-1]:+.1f} z {D[-1] / math.sqrt(Vv[-1]) if Vv[-1] > 0 else float('nan'):+.2f} "
                  f"mean TV(p~,pi_S) {a[:, F['tvS']].mean():.4f} slot0 off-supp(pi_S) events {a[:, F['offyS']].sum():.0f}")
        Z = sum(D) / math.sqrt(sum(Vv)) if sum(Vv) > 0 else float("nan")
        print(f"  pooled D_hi {sum(D):+.1f}, martingale z {Z:+.2f}")
        if len(ok) >= 2:
            XS = [np.frombuffer(zlib.decompress(base64.b64decode(r["recs"])), dtype=np.float32).reshape(-1, NREC)
                  .astype(float)[:, F["TS"]].sum() for r in ok]
            for name, X in (("T_J (Jacobi replay)", XT), ("T_K", XK), ("T_S (serial row)", XS)):
                m, se, t, p, n = ratio(X, R)
                from statistics import NormalDist
                print(f"  pooled {name}/round {m:+.5f} se {se:.5f} t {t:+.2f} p {p:.3g} n {n} (report-only)")
            print(f"  per-image sum T: mean {np.mean(XT):+.3f} sd {np.std(XT, ddof=1):.3f}")
        print(f"  out-of-support: expected events {sum(OUT):.3f}, observed {int(sum(EV))}; record/call mismatches {bad}; "
              f"max |sum p~ - 1| {max(S1 or [0]):.2e}, max |sum q - 1| {max(S2 or [0]):.2e}")


if __name__ == "__main__":
    main(sys.argv[1:])
