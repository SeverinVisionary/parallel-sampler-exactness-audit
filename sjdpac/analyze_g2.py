#!/usr/bin/env python3
"""G2 gate evaluation exactly as in PREREG_G2.md. Pure Python + numpy; per-round contrasts come from g2_run.py
(one implementation, also used by its selftest).
usage: analyze_g2.py LOOK results/g2_gpu_1.log [results/g2_gpu_2.log]   LOOK = 1 (48 images) or 2 (all 96 pooled)
"""
import base64, json, math, sys, zlib
import numpy as np

from analyze_g1 import ratio_test, band_test, root_kinds, t_quantile_two_sided
from g2_run import NREC, FLOOR, laws, contrasts, band_of

ALPHA = 0.001          # per co-primary, per look (2 x 2 tests: family-wise <= 0.004)
DELTA = 0.002          # KILL margin on co-primary 1 (mean of T_rest), nats per round
VMAX = 4.0             # validity: every calibration / control statistic |z| or |t| below this


def decode(img):
    arr = np.frombuffer(zlib.decompress(base64.b64decode(img["recs"])), dtype=np.float32)
    arr = arr.reshape(img["rounds"], -1)        # 60 fields before amendment 1, NREC after
    assert arr.shape[1] in (60, NREC), arr.shape
    return arr.astype(np.float64)


CAL = ["code_f", "gated_f", "code_b0", "code_b1", "code_b2", "gated_b0", "gated_b1", "gated_b2"]


def cal_terms(r, c):
    out = [max(FLOOR, r[38]) - c["C"], max(FLOOR, r[43]) - (c["T"] + r[29])]
    out += [float(band_of(int(r[39])) == b) - (c[f"U{b}"] + r[31 + b]) for b in range(3)]
    out += [float(band_of(int(r[44])) == b) - (c[f"T{b}"] + r[31 + b]) for b in range(3)]
    return out


def analyse(look, images):
    ok = [im for im in images if im.get("ok")]
    print(f"images: {len(images)} read, {len(ok)} ok (look {look}: expected {48 * look})")
    strata = ("all", "first", "recycled", "residual_root", "pad", "image_root")
    per = []            # one dict per image
    cal_cat = np.zeros(4); cal_catv = np.zeros(4)
    cnt = dict(replay_bad=0, frame_checked=0, frame_ok=0, handoff_n=0, handoff_ok=0, ctrl_skipped=0, nan=0,
               dup=0, small_rmass=0, norm_bad=0, mech_n=0, mech_both=0, calls_mismatch=0, record_errors=0)
    comp_fwd = comp_tok = 0
    dtypes = set()
    for im in ok:
        recs = decode(im)
        kinds, _ = root_kinds(im, recs)
        d = {k: [0.0, 0] for k in strata}
        d.update(YT=np.zeros(3), U=0.0, S=0.0, s0=0.0, rest=0.0, Yrest=np.zeros(3), ctl=0.0, ctlR=0, Yctl=np.zeros(3),
                 ctl_rest=0.0, cal=np.zeros(len(CAL)), i=im["i"])
        cnt["calls_mismatch"] += im.get("calls") != len(recs)
        cnt["record_errors"] += im.get("record_errors", 0)
        for r, kd in zip(recs, kinds):
            c = contrasts(r)
            first = r[42] == -1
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
            vals = [c["T"], c["U"], c["T0"], c["T1"], c["T2"]]
            if not all(math.isfinite(x) for x in vals):
                cnt["nan"] += 1
                continue
            # commit calibration (code rule; all rounds)
            code, _, rej = laws(list(r[0:3]), list(r[3:6]))
            probs = np.array([rej] + code)
            ind = np.zeros(4); ind[int(r[14]) + 1] = 1
            cal_cat += ind - probs; cal_catv += probs * (1 - probs)
            d["cal"] += np.array(cal_terms(r, c))
            if first:
                d["first"][0] += c["T"]; d["first"][1] += 1
                continue                    # primary excludes each image's first round (initial drafts)
            d["all"][0] += c["T"]; d["all"][1] += 1
            d["YT"] += np.array([c["T0"], c["T1"], c["T2"]])
            d["U"] += c["U"]; d["S"] += c["S"]; d["s0"] += c["T_s0"]; d["rest"] += c["T_rest"]
            d["Yrest"] += np.array([c[f"T_rest_{b}"] for b in range(3)])
            for name, cond in (("recycled", r[28] == 1), ("residual_root", r[28] == 0 and r[40] == 0),
                               ("pad", r[40] == 1), ("image_root", kd == "image")):
                if cond:
                    d[name][0] += c["T"]; d[name][1] += 1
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
    X = np.array([d["rest"] for d in per])                 # co-primary 1: T_rest
    Rall = R + np.array([d["first"][1] for d in per])
    n_rounds = int(R.sum())
    print(f"rounds (primary, first rounds excluded): {n_rounds}; dtypes {sorted(dtypes)}; counts {cnt}")
    # ---- validity
    zc = cal_cat / np.sqrt(np.maximum(cal_catv, 1e-12))
    tcal = [ratio_test([d["cal"][j] for d in per], Rall)[2] for j in range(len(CAL))]
    Rc = np.array([d["ctlR"] for d in per], float)
    mc, sc, tc, pc, _ = ratio_test([d["ctl"] for d in per], Rc)
    mcr, scr, tcr, _, _ = ratio_test([d["ctl_rest"] for d in per], Rc)
    _, T2c, pbc = band_test([d["Yctl"] for d in per], Rc)
    v1a = cnt["replay_bad"] == 0 and cnt["frame_checked"] > 0 and cnt["frame_ok"] == cnt["frame_checked"]
    v1b = bool(np.all(np.abs(zc) < VMAX))
    v1c = all(abs(t) < VMAX for t in tcal)
    v1d = abs(tc) < VMAX and abs(tcr) < VMAX and pbc > ALPHA
    compression = comp_tok / comp_fwd if comp_fwd else float("nan")
    v2 = (n_rounds >= 20000 * look and cnt["nan"] == 0 and len(ok) >= 0.9 * 48 * look and cnt["norm_bad"] == 0
          and cnt["calls_mismatch"] == 0 and cnt["record_errors"] == 0)
    v3 = 4.0 <= compression <= 5.3
    print(f"V1a replay exact in every round, frame check {cnt['frame_ok']}/{cnt['frame_checked']} -> {'ok' if v1a else 'FAIL'}")
    print(f"V1b commit calibration z (residual, s0, s1, s2) {np.round(zc, 2).tolist()} -> {'ok' if v1b else 'FAIL'}")
    print(f"V1c f/band calibration cluster t {dict(zip(CAL, np.round(tcal, 2).tolist()))} -> {'ok' if v1c else 'FAIL'}")
    print(f"V1d in-situ control: mean T* {mc:+.6f} (SE {sc:.6f}, t {tc:+.2f}); T*_rest {mcr:+.6f} (SE {scr:.6f}, "
          f"t {tcr:+.2f}); bands T2 {T2c:.2f}, p {pbc:.3g} -> {'ok' if v1d else 'FAIL'}")
    print(f"V2 rounds >= {20000 * look}, no NaN contrast, >= 90% images ok, sum p and sum q within 1e-5, records = "
          f"sampler calls, no record errors -> {'ok' if v2 else 'FAIL'}")
    print(f"V3 step compression {compression:.3f} in [4.0, 5.3] -> {'ok' if v3 else 'FAIL'}")
    valid = v1a and v1b and v1c and v1d and v2 and v3
    # ---- co-primaries
    mu, se, t, p, n = ratio_test(X, R)
    tq = t_quantile_two_sided(0.05, n - 1)
    lo, hi = mu - tq * se, mu + tq * se
    print(f"\nCO-PRIMARY 1  mean T_rest per round = {mu:+.6f} nats (SE {se:.6f}, t = {t:+.2f}, df {n - 1}, p = {p:.3g}); "
          f"95% CI [{lo:+.6f}, {hi:+.6f}]; = {mu * n_rounds / max(1, len(per)):+.3f} nats per image")
    mub, T2, pb = band_test([d["Yrest"] for d in per], R)
    print(f"CO-PRIMARY 2  T_rest in rank bands mode / 2-10 / 11-100: {np.round(mub, 6).tolist()}; T2 = {T2:.2f}, p = {pb:.3g}")
    # ---- reports
    for name in ("first", "recycled", "residual_root", "pad", "image_root"):
        Xs, Rs = [d[name][0] for d in per], [d[name][1] for d in per]
        keep = [j for j, x in enumerate(Rs) if x > 0]
        if len(keep) >= 3:
            m_, s_, t_, _, n_ = ratio_test([Xs[j] for j in keep], [Rs[j] for j in keep])
            print(f"report: T (full), {name} rounds ({int(sum(Rs))}, {n_} images): {m_:+.6f} (SE {s_:.6f}, t {t_:+.2f})")
    for key, label in (("U", "U = code rule vs target (the released sampler)"), ("S", "S = code vs gated (G1 replication)"),
                       ("s0", "T_s0 (sibling-0 part)")):
        m_, s_, t_, p_, _ = ratio_test([d[key] for d in per], R)
        print(f"report: {label}: {m_:+.6f} (SE {s_:.6f}, t {t_:+.2f}, p {p_:.3g})")
    halves = {}
    for d in per:
        h = "first half of the look" if d["i"] % 48 < 24 else "second half"
        halves.setdefault(h, [0.0, 0]); halves[h][0] += d["rest"]; halves[h][1] += d["all"][1]
    m_, s_, t_, p_, _ = ratio_test([d["all"][0] for d in per], R)
    print(f"report: T (full) = T_s0 + T_rest: {m_:+.6f} (SE {s_:.6f}, t {t_:+.2f}, p {p_:.3g})")
    print(f"report: mechanism, rounds with both s_1, s_2 where the previous residual row is positive: "
          f"{cnt['mech_both']}/{cnt['mech_n']}")
    print("report: mean T_rest by half", {k: round(v[0] / max(1, v[1]), 6) for k, v in halves.items()})
    print(f"report: handoff ok {cnt['handoff_ok']}/{cnt['handoff_n']}; control skipped {cnt['ctrl_skipped']}; "
          f"duplicate-sibling rounds {cnt['dup']}; rounds with residual mass < 1e-12 and P(reject all) > 1e-6: {cnt['small_rmass']}")
    # ---- gate
    passed = (p <= ALPHA) or (pb <= ALPHA)
    if not valid:
        verdict = "INVALID (a validity check failed; the question is not answered)"
    elif passed:
        verdict = "PASS (" + " and ".join(x for x, c in (("co-primary 1", p <= ALPHA), ("co-primary 2", pb <= ALPHA)) if c) + ")"
    elif look == 1:
        verdict = "CONTINUE to look 2 (no PASS at look 1; KILL is decided only at the final look)"
    elif lo >= -DELTA and hi <= DELTA:
        verdict = "KILL (mean claim only: |mu_T_rest| < %.3f nats/round with 95%% confidence)" % DELTA
    else:
        verdict = "INCONCLUSIVE"
    print("\nVERDICT:", verdict)
    return verdict


if __name__ == "__main__":
    look = int(sys.argv[1])
    imgs = []
    for f in sys.argv[2:]:
        for line in open(f):
            if line.startswith("RESULT_IMG "):
                imgs.append(json.loads(line[len("RESULT_IMG "):]))
    analyse(look, imgs)
