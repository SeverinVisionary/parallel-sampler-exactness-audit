#!/usr/bin/env python3
"""G4 gate evaluation exactly as in PREREG_G4.md (fix positive control; G3's analyzer with an equivalence gate and the
fix checks). G3 docstring follows: G3 gate evaluation exactly as in PREREG_G3.md. Pure Python + numpy; per-round contrasts come from g3_run.py
(one implementation, also used by its selftest). G2's validity checks plus V1e; primary = the signed stratum
contrast D of T_rest (recycled minus residual root), image-paired.
usage: analyze_g4.py results/g4_gpu_a.log results/g4_gpu_b.log results/g4_gpu_c.log
"""
import base64, json, math, sys, zlib
import numpy as np

from analyze_g1 import ratio_test, band_test, root_kinds, t_quantile_two_sided
from g4_run import NREC, FLOOR, laws, contrasts, band_of, N_G4 as N_G3, ROWS, LOOKS
from analyze_g1 import t_two_sided_p, f_upper_p

ALPHA = 0.001          # per co-primary (A: D, B: 2-df Hotelling), single look: family-wise <= 0.002
VMAX = 4.0             # validity: every calibration / control statistic |z| or |t| below this
MARGIN_D = 0.0096      # half of G3's D (-0.0192)
MARGIN_E_REC = 0.0097  # half of G3's E in the recycled stratum (-0.0193, G3 data at n = 144: dry run)
MARGIN_E_RES = 0.0393  # half of G3's E in the residual-root stratum (-0.0785)


def decode(img):
    arr = np.frombuffer(zlib.decompress(base64.b64decode(img["recs"])), dtype=np.float32)
    arr = arr.reshape(img["rounds"], -1)
    assert arr.shape[1] == NREC, arr.shape
    return arr.astype(np.float64)


CAL = ["code_f", "gated_f", "code_b0", "code_b1", "code_b2", "gated_b0", "gated_b1", "gated_b2"]


def cal_terms(r, c):
    out = [max(FLOOR, r[38]) - c["C"], max(FLOOR, r[43]) - (c["T"] + r[29])]
    out += [float(band_of(int(r[39])) == b) - (c[f"U{b}"] + r[31 + b]) for b in range(3)]
    out += [float(band_of(int(r[44])) == b) - (c[f"T{b}"] + r[31 + b]) for b in range(3)]
    return out


def paired(Xa, Ra, Xb, Rb):
    """Image-clustered ratio means of two strata and their paired influence values (per image). Images with no round
    in a stratum contribute zero numerator and count there."""
    Xa, Ra, Xb, Rb = (np.asarray(v, float) for v in (Xa, Ra, Xb, Rb))
    ma, mb = Xa.sum() / Ra.sum(), Xb.sum() / Rb.sum()
    ea, eb = (Xa - ma * Ra) / Ra.sum(), (Xb - mb * Rb) / Rb.sum()
    return ma, mb, ea, eb


def d_test(Xa, Ra, Xb, Rb):
    """D = mu_a - mu_b, delta-method SE from the paired influence values, Student t with n - 1 df, two-sided."""
    ma, mb, ea, eb = paired(Xa, Ra, Xb, Rb)
    n = len(ea)
    e = ea - eb
    se = math.sqrt(n / (n - 1) * (e ** 2).sum())
    t = (ma - mb) / se
    return ma - mb, se, t, t_two_sided_p(abs(t), n - 1), n, ma, mb


def strata_hotelling(Xa, Ra, Xb, Rb):
    """2-df image-clustered Hotelling on (mu_a, mu_b) -> F(2, n - 2)."""
    ma, mb, ea, eb = paired(Xa, Ra, Xb, Rb)
    n = len(ea)
    E = np.vstack([ea, eb]).T
    C = n / (n - 1) * E.T @ E
    mu = np.array([ma, mb])
    T2 = float(mu @ np.linalg.solve(C, mu))
    F = (n - 2) / (2 * (n - 1)) * T2
    return T2, f_upper_p(F, 2, n - 2)


def stratum_t(X, R):
    keep = [j for j, r in enumerate(R) if r > 0]
    return ratio_test([X[j] for j in keep], [R[j] for j in keep])


def analyse(images):
    # custody (review finding 6): keep only images whose index, prompt row and seed match the G4 design (rejects
    # diagnostic images and anything else) before first-copy deduplication by index
    bad_custody = [im.get("i") for im in images if not (isinstance(im.get("i"), int) and 0 <= im["i"] < N_G3
                   and im.get("row") == ROWS[im["i"]] and im.get("seed") == 30001 + im["i"])]
    print(f"custody: {len(bad_custody)} records rejected (index, row or seed not in the design): {bad_custody[:10]}")
    images = [im for im in images if isinstance(im.get("i"), int) and 0 <= im["i"] < N_G3
              and im.get("row") == ROWS[im["i"]] and im.get("seed") == 30001 + im["i"]]
    seen, uniq = set(), []
    for im in images:                                       # a shard rerun replaces nothing: first copy of each image
        if im["i"] not in seen:
            seen.add(im["i"]); uniq.append(im)
    ok = [im for im in uniq if im.get("ok")]
    print(f"images: {len(images)} read, {len(uniq)} unique, {len(ok)} ok (expected {N_G3})")
    strata = ("all", "first", "recycled", "residual_root", "pad", "image_root")
    per = []
    cal_cat = np.zeros(4); cal_catv = np.zeros(4)
    cnt = dict(replay_bad=0, frame_checked=0, frame_ok=0, handoff_n=0, handoff_ok=0, ctrl_skipped=0, ctrl2_skipped=0,
               nan=0, dup=0, dup_rec=0, small_rmass=0, norm_bad=0, mech_n=0, mech_both=0, calls_mismatch=0,
               record_errors=0, a0_one=0, v1e_untestable=0, exact_null=0,
               fix_cols=0, fix_left=0, fix_bad=0, fix_off=0, col1_left=0, col1_redrawn=0)
    comp_fwd = comp_tok = 0
    dtypes = set()
    for im in ok:
        recs = decode(im)
        kinds, _ = root_kinds(im, recs)
        d = {k: [0.0, 0] for k in strata}
        d.update(U=0.0, S=0.0, s0=0.0, rest=0.0, Yrest=np.zeros(3), ctl=0.0, ctlR=0, Yctl=np.zeros(3), ctl_rest=0.0,
                 cal=np.zeros(len(CAL)), i=im["i"])
        for k in ("recycled", "residual_root", "exact_null"):   # T_rest, its V1e control, E by stratum
            d["rest_" + k] = [0.0, 0]; d["c2_" + k] = [0.0, 0]; d["s0_" + k] = [0.0, 0]; d["E_" + k] = [0.0, 0]
            d["T_" + k] = [0.0, 0]
        d["E"] = 0.0; d["Ec"] = 0.0; d["EcR"] = 0
        prev = None
        cnt["calls_mismatch"] += im.get("calls") != len(recs)
        cnt["record_errors"] += im.get("record_errors", 0)
        for r, kd in zip(recs, kinds):
            c = contrasts(r)
            first = r[42] == -1
            cnt["fix_cols"] += int(r[70]); cnt["fix_left"] += int(r[71])
            cnt["fix_bad"] += int(r[70] + r[71]) != max(0, int(r[72]) - int(r[15]) - 1)   # every residual column seen
            cnt["fix_off"] += r[73] == -2
            cnt["col1_left"] += r[73] == 0; cnt["col1_redrawn"] += r[73] == 1
            cnt["replay_bad"] += r[41] != 1
            if r[46] != -1:
                cnt["frame_checked"] += 1; cnt["frame_ok"] += r[46] == 1
            if not first:
                cnt["handoff_n"] += 1; cnt["handoff_ok"] += r[42] == 1
            cnt["dup"] += len(set(int(x) for x in r[22:25])) < 3
            cnt["small_rmass"] += (c["rej"] > 1e-6) and (r[45] < 1e-12)
            cnt["norm_bad"] += abs(r[51] - 1) > 1e-5 or abs(r[52] - 1) > 1e-5
            if r[59] != -1:
                cnt["mech_n"] += 1; cnt["mech_both"] += r[59] == 2
            vals = ([c["T"], c["U"], c["T0"], c["T1"], c["T2"], c["T_rest"], c["T_s0"], c["E"]]
                    + [c[f"T_rest_{b}"] for b in range(3)])
            pr, prev = prev, r
            if not all(math.isfinite(x) for x in vals):
                cnt["nan"] += 1
                continue
            code, _, rej = laws(list(r[0:3]), list(r[3:6]))
            probs = np.array([rej] + code)
            ind = np.zeros(4); ind[int(r[14]) + 1] = 1
            cal_cat += ind - probs; cal_catv += probs * (1 - probs)
            d["cal"] += np.array(cal_terms(r, c))
            if first:
                d["first"][0] += c["T"]; d["first"][1] += 1
                continue
            d["all"][0] += c["T"]; d["all"][1] += 1
            d["U"] += c["U"]; d["S"] += c["S"]; d["s0"] += c["T_s0"]; d["rest"] += c["T_rest"]
            d["Yrest"] += np.array([c[f"T_rest_{b}"] for b in range(3)])
            d["E"] += c["E"]
            cnt["a0_one"] += r[0] >= 1.0
            st = "recycled" if r[28] == 1 else "residual_root" if (r[28] == 0 and r[40] == 0) else None
            for name, cond in (("recycled", st == "recycled"), ("residual_root", st == "residual_root"),
                               ("pad", r[40] == 1), ("image_root", kd == "image")):
                if cond:
                    d[name][0] += c["T"]; d[name][1] += 1
            # exact-null sub-stratum: residual root after a previous round with acc_len 1 and
            # k* in {1, 2}; there the code's residual row equals the recorded q (report-only negative control)
            if st == "residual_root" and pr is not None and pr[15] == 1 and pr[14] in (1, 2):
                cnt["exact_null"] += 1
                for key, val in (("rest_", c["T_rest"]), ("s0_", c["T_s0"]), ("E_", c["E"]), ("T_", c["T"])):
                    d[key + "exact_null"][0] += val; d[key + "exact_null"][1] += 1
            if st is not None:
                d["E_" + st][0] += c["E"]; d["E_" + st][1] += 1
                cnt["dup_rec"] += (st == "recycled") and len(set(int(x) for x in r[22:25])) < 3
                d["rest_" + st][0] += c["T_rest"]; d["rest_" + st][1] += 1
                d["s0_" + st][0] += c["T_s0"]; d["s0_" + st][1] += 1
                if r[63] == 0:
                    cnt["ctrl2_skipped"] += 1
                    cnt["v1e_untestable"] += r[0] < 1.0
                elif math.isfinite(r[64]) and math.isfinite(r[69]):
                    d["c2_" + st][0] += r[64]; d["c2_" + st][1] += 1
                    d["Ec"] += r[69]; d["EcR"] += 1
                else:
                    cnt["nan"] += 1
            if r[53] == 0:
                cnt["ctrl_skipped"] += 1
            elif all(math.isfinite(x) for x in r[54:59]):
                d["ctl"] += r[54]; d["ctlR"] += 1; d["Yctl"] += np.array(r[55:58]); d["ctl_rest"] += r[58]
            else:
                cnt["nan"] += 1
        per.append(d)
        comp_fwd += im["forwards"]; comp_tok += im["tokens"] - (im.get("prompt_len") or 0)
        dtypes.add(str(im.get("dtype")))
    R = np.array([d["all"][1] for d in per], float)
    Rall = R + np.array([d["first"][1] for d in per])
    n_rounds = int(R.sum())
    print(f"rounds (primary, first rounds excluded): {n_rounds}; dtypes {sorted(dtypes)}; counts {cnt}")
    col = lambda key, j: [d[key][j] for d in per]
    # ---- validity
    zc = cal_cat / np.sqrt(np.maximum(cal_catv, 1e-12))
    tcal = [ratio_test([d["cal"][j] for d in per], Rall)[2] for j in range(len(CAL))]
    Rc = np.array([d["ctlR"] for d in per], float)
    mc, sc, tc, pc, _ = ratio_test([d["ctl"] for d in per], Rc)
    mcr, scr, tcr, _, _ = ratio_test([d["ctl_rest"] for d in per], Rc)
    _, T2c, pbc = band_test([d["Yctl"] for d in per], Rc)
    c2 = [stratum_t(col("c2_" + k, 0), col("c2_" + k, 1)) for k in ("recycled", "residual_root")]
    Dc, Dcse, Dct, Dcp, _, _, _ = d_test(col("c2_recycled", 0), col("c2_recycled", 1), col("c2_residual_root", 0),
                                         col("c2_residual_root", 1))
    T2c2, pc2 = strata_hotelling(col("c2_recycled", 0), col("c2_recycled", 1), col("c2_residual_root", 0),
                                 col("c2_residual_root", 1))
    v1a = cnt["replay_bad"] == 0 and cnt["frame_checked"] > 0 and cnt["frame_ok"] == cnt["frame_checked"]
    v1b = bool(np.all(np.abs(zc) < VMAX))
    v1c = all(abs(t) < VMAX for t in tcal)
    v1d = abs(tc) < VMAX and abs(tcr) < VMAX and pbc > ALPHA
    mEc, sEc, tEc, _, _ = ratio_test([d["Ec"] for d in per], [d["EcR"] for d in per])
    v1e = all(abs(x[2]) < VMAX for x in c2) and abs(Dct) < VMAX and pc2 > ALPHA and abs(tEc) < VMAX
    compression = comp_tok / comp_fwd if comp_fwd else float("nan")
    shard_ok = {k: sum(1 for im in ok if im["i"] // 48 == j) for j, k in enumerate("abc")}
    both = all(d["rest_recycled"][1] > 0 and d["rest_residual_root"][1] > 0 for d in per)
    v4 = cnt["fix_bad"] == 0 and cnt["fix_off"] == 0 and cnt["fix_cols"] > 0
    v2 = (n_rounds >= 60000 and cnt["nan"] == 0 and len(ok) >= 0.9 * N_G3 and min(shard_ok.values()) >= 43
          and cnt["norm_bad"] == 0 and cnt["calls_mismatch"] == 0 and cnt["record_errors"] == 0
          and cnt["handoff_ok"] == cnt["handoff_n"] and both and cnt["v1e_untestable"] == 0)
    v3 = 4.0 <= compression <= 5.3
    print(f"V1a replay exact in every round, frame check {cnt['frame_ok']}/{cnt['frame_checked']} -> {'ok' if v1a else 'FAIL'}")
    print(f"V1b commit calibration z (residual, s0, s1, s2) {np.round(zc, 2).tolist()} -> {'ok' if v1b else 'FAIL'}")
    print(f"V1c f/band calibration cluster t {dict(zip(CAL, np.round(tcal, 2).tolist()))} -> {'ok' if v1c else 'FAIL'}")
    print(f"V1d in-situ control: mean T* {mc:+.6f} (SE {sc:.6f}, t {tc:+.2f}); T*_rest {mcr:+.6f} (SE {scr:.6f}, "
          f"t {tcr:+.2f}); bands T2 {T2c:.2f}, p {pbc:.3g} -> {'ok' if v1d else 'FAIL'}")
    print(f"V1e per-stratum control (s_0 kept): T*_rest recycled {c2[0][0]:+.6f} (t {c2[0][2]:+.2f}), residual root "
          f"{c2[1][0]:+.6f} (t {c2[1][2]:+.2f}); D* {Dc:+.6f} (SE {Dcse:.6f}, t {Dct:+.2f}); Hotelling T2 {T2c2:.2f}, "
          f"p {pc2:.3g}; E* {mEc:+.6f} (t {tEc:+.2f}) -> {'ok' if v1e else 'FAIL'}")
    print(f"V2 rounds >= 60000, no NaN contrast, >= 90% of {N_G3} images ok and >= 43 per shard {shard_ok}, both strata in "
          f"every image ({both}), sum p and sum q within 1e-5, records = sampler calls, no record errors, handoff exact, "
          f"no untestable V1e round with a_0 < 1 ({cnt['v1e_untestable']}) -> {'ok' if v2 else 'FAIL'}")
    print(f"V3 step compression {compression:.3f} in [4.0, 5.3] -> {'ok' if v3 else 'FAIL'}")
    print(f"V4 fix applied in every round to every residual column: columns redrawn {cnt['fix_cols']}, left (fewer than W-1 entries besides s_0) {cnt['fix_left']}; rounds where redrawn + left != max(0, L_t - acc_len - 1): {cnt['fix_bad']}; rounds with the fix off {cnt['fix_off']}; next-root column redrawn {cnt['col1_redrawn']}, left {cnt['col1_left']} (left roots are V1e-untestable next round, covered by V2) -> {'ok' if v4 else 'FAIL'}")
    valid = v1a and v1b and v1c and v1d and v1e and v2 and v3 and v4
    # ---- equivalence gate (PREREG_G4.md): 90% two-sided t intervals inside the margins, all required
    tq = t_quantile_two_sided(0.10, len(per) - 1)
    tq3 = t_quantile_two_sided(0.001, len(per) - 1)
    D, se, t, p, n, ma, mb = d_test(col("rest_recycled", 0), col("rest_recycled", 1), col("rest_residual_root", 0),
                                    col("rest_residual_root", 1))
    res = {"P1 D": (D, se, MARGIN_D)}
    for k, mg in (("recycled", MARGIN_E_REC), ("residual_root", MARGIN_E_RES)):
        m_, s_, t_, p_, _ = stratum_t(col("E_" + k, 0), col("E_" + k, 1))
        res["P2 E " + k] = (m_, s_, mg)
    ok_all, effect = True, False
    print()
    for name, (m_, s_, mg) in res.items():
        lo, hi = m_ - tq * s_, m_ + tq * s_
        ok = -mg < lo and hi < mg
        ok_all &= ok
        # a measured residual effect: the point estimate outside the margin, or 0 outside the 99.9% interval
        eff = abs(m_) >= mg or abs(m_) > tq3 * s_
        effect |= eff and not ok
        print(f"{name}: {m_:+.6f} (SE {s_:.6f}); 90% CI [{lo:+.6f}, {hi:+.6f}] inside +-{mg} -> {'yes' if ok else 'NO'}"
              f"{'' if ok else (' (measured residual effect)' if eff else ' (imprecise)')}")
    print("     (G3 under the code: D -0.0192; E recycled -0.0193 and residual root -0.0785 at n = 144, dry run)")
    print(f"report: D two-sided t test against 0: t {t:+.2f}, p {p:.3g}")
    for k, g3m, g3s in (("recycled", -0.008374, 0.001743), ("residual_root", 0.009509, 0.002435)):
        m_, s_, t_, p_, _ = stratum_t(col("rest_" + k, 0), col("rest_" + k, 1))
        print(f"report: T_rest, {k}: {m_:+.6f} (SE {s_:.6f}, t {t_:+.2f}, 90% CI [{m_ - tq * s_:+.6f}, {m_ + tq * s_:+.6f}]); "
              f"G4 - G3 (first 144 G3 images) {m_ - g3m:+.6f}, z {(m_ - g3m) / math.hypot(s_, g3s):+.2f}")
        m_, s_, t_, _, _ = stratum_t(col("s0_" + k, 0), col("s0_" + k, 1))
        print(f"report: T_s0, {k} (not a null-zero stratum): {m_:+.6f} (SE {s_:.6f}, t {t_:+.2f})")
    mE, sE, tE, pE, _ = ratio_test([d["E"] for d in per], R)
    print(f"report: E pooled: {mE:+.6f} (SE {sE:.6f}, t {tE:+.2f})")
    T2s, ps = strata_hotelling(col("rest_recycled", 0), col("rest_recycled", 1), col("rest_residual_root", 0),
                               col("rest_residual_root", 1))
    print(f"report: 2-df Hotelling on the stratum means of T_rest: T2 {T2s:.2f}, p {ps:.3g}")
    zg = (D - (-0.019217)) / math.hypot(se, 0.002376)
    print(f"report: D, G4 (fix) minus G3 (code): {D + 0.019217:+.6f}, z {zg:+.2f}")
    m_, s_, t_, p_, _ = ratio_test([d["rest"] for d in per], R)
    print(f"report: pooled T_rest: {m_:+.6f} (SE {s_:.6f}, t {t_:+.2f}, p {p_:.3g})")
    for key, label in (("U", "U = fixed sampler's committed first token vs target"), ("S", "S = code vs gated (defect 1, untouched by the fix; expected to replicate)"),
                       ("s0", "T_s0 (sibling-0 part)")):
        m_, s_, t_, p_, _ = ratio_test([d[key] for d in per], R)
        print(f"report: {label}: {m_:+.6f} (SE {s_:.6f}, t {t_:+.2f}, p {p_:.3g})")
    print(f"report: handoff ok {cnt['handoff_ok']}/{cnt['handoff_n']}; a_0 = 1 rounds {cnt['a0_one']}; duplicate-sibling "
          f"rounds {cnt['dup']} ({cnt['dup_rec']} recycled)")
    if not valid:
        verdict = "INVALID (a validity check failed; the question is not answered)"
    elif ok_all:
        verdict = ("PASS (on G4's own trajectories, D and E in both strata are equivalent to 0 under the fix: the "
                   "instrument's defect-2 signal goes away when the mechanism is fixed)")
    elif effect:
        verdict = "FAIL (a measured residual effect under the fix: the audit expansion stops, the instrument is investigated)"
    else:
        verdict = "NOT ESTABLISHED (imprecise: an interval crosses its margin without a measured residual effect)"
    print("\nVERDICT:", verdict)
    return verdict


if __name__ == "__main__":
    imgs = []
    for f in sys.argv[1:]:
        for line in open(f):
            if line.startswith("RESULT_IMG "):
                imgs.append(json.loads(line[len("RESULT_IMG "):]))
    analyse(imgs)
