#!/usr/bin/env python3
"""SCD1 gate exactly as in PREREG_SCD1.md. usage: analyze_scd1.py results/scd1_gpu_a.log results/scd1_gpu_b.log
results/scd1_gpu_f.log   (pure python + numpy; record layout from scd1_run.py)"""
import base64, json, math, os, sys, zlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sjdpac"))
from analyze_g1 import ratio_test, t_quantile_two_sided, t_two_sided_p
from analyze_g3 import d_test
from scd1_run import NREC, LOOKS

ALPHA = 0.001
VMAX = 4.0


def decode(im):
    a = np.frombuffer(zlib.decompress(base64.b64decode(im["recs"])), dtype=np.float32).reshape(im["rounds"], -1)
    assert a.shape[1] == NREC, a.shape
    return a.astype(np.float64)


def custody(images):
    keep = []
    for im in images:
        i, arm = im.get("i"), im.get("arm")
        shard = {"code": ("a" if isinstance(i, int) and i < 48 else "b"), "fix": "f"}.get(arm)
        if shard is None or not isinstance(i, int) or i not in LOOKS[shard][0] or im.get("seed") != LOOKS[shard][1](i):
            continue
        keep.append(im)
    seen, uniq = set(), []
    for im in sorted(keep, key=lambda x: not x.get("ok")):   # an ok copy is preferred, then file order
        k = (im["arm"], im["i"])
        if k not in seen:
            seen.add(k); uniq.append(im)
    return uniq, len(images) - len(keep)


def arm_stats(ims, label, shards):
    ok = [im for im in ims if im.get("ok")]
    per, cnt = [], dict(calls_mismatch=0, record_errors=0, hand_bad=0, onehot_bad=0, norm_bad=0, carried=0, A=0, nan=0,
                        qd_zero=0, ctrl_missing=0, image_short=0)
    ctl_x, ctl_r = [], []
    for im in ok:
        a = decode(im)
        cnt["calls_mismatch"] += im.get("calls") != len(a)
        cnt["record_errors"] += im.get("record_errors", 0)
        car = (a[:, 2] == 1) | (a[:, 2] == 2)
        cnt["carried"] += int(car.sum()); cnt["A"] += int((a[:, 2] == 1).sum())
        cnt["hand_bad"] += int((car & (a[:, 4] != 1)).sum())
        cnt["onehot_bad"] += int(((a[:, 3] == 1) & (np.abs(a[:, 0]) >= 1e-4)).sum())
        cnt["norm_bad"] += int(((np.abs(a[:, 7] - 1) > 1e-3) | (np.abs(a[:, 8] - 1) > 1e-3)).sum())
        cnt["nan"] += int((~np.isfinite(a[car, 0])).sum())
        fin = car & np.isfinite(a[:, 1])
        cnt["qd_zero"] += int((car & (a[:, 10] <= 0)).sum())
        cnt["ctrl_missing"] += int((car & (a[:, 3] == 0) & ~np.isfinite(a[:, 1])).sum())
        cnt["image_short"] += int(im.get("image_tokens", 0) < 48 * 48 or not im.get("has_eoss"))
        per.append({"T": a[car, 0].sum(), "n": int(car.sum()), "TA": a[a[:, 2] == 1, 0].sum(), "nA": int((a[:, 2] == 1).sum()),
                    "TR": a[a[:, 2] == 2, 0].sum(), "nR": int((a[:, 2] == 2).sum()), "m": a[:, 5].mean(),
                    "U": (a[car, 13] - a[car, 12]).sum()})
        ctl_x.append(a[fin, 1].sum()); ctl_r.append(int(fin.sum()))
    m, se, t, p, n = ratio_test([d["T"] for d in per], [d["n"] for d in per])
    mc, sc, tc, _, _ = ratio_test(ctl_x, ctl_r)
    per_shard = {s: sum(1 for im in ok if im["i"] in LOOKS[s][0]) for s in shards}
    valid = (len(ok) >= 0.9 * 48 * len(shards) and min(per_shard.values()) >= 43 and cnt["calls_mismatch"] == 0
             and cnt["record_errors"] == 0 and cnt["hand_bad"] == 0 and cnt["onehot_bad"] == 0 and abs(tc) < VMAX
             and cnt["norm_bad"] == 0 and cnt["nan"] == 0 and cnt["qd_zero"] == 0 and cnt["ctrl_missing"] == 0
             and cnt["image_short"] == 0 and math.isfinite(t) and (label == "fix" or cnt["carried"] >= 20000))
    print(f"[{label}] images ok {len(ok)} per shard {per_shard}; counts {cnt}")
    print(f"[{label}] control T* {mc:+.6f} (SE {sc:.6f}, t {tc:+.2f}); validity -> {'ok' if valid else 'FAIL'}")
    tq = t_quantile_two_sided(ALPHA, n - 1)
    print(f"[{label}] pooled carried T {m:+.6f} nats/round (SE {se:.6f}, t {t:+.2f}, df {n - 1}, p {p:.3g}); "
          f"99.9% CI [{m - tq * se:+.6f}, {m + tq * se:+.6f}]")
    for key, nk, name in (("TA", "nA", "coupled-accepted carries"), ("TR", "nR", "residual/target carries")):
        X = [d[key] for d in per if d[nk] > 0]; R = [d[nk] for d in per if d[nk] > 0]
        if len(X) >= 3:
            m_, s_, t_, _, _ = ratio_test(X, R)
            print(f"[{label}] report: T, {name} (not null-zero): {m_:+.6f} (SE {s_:.6f}, t {t_:+.2f}, {sum(R)} rounds)")
    mu, su, tu, _, _ = ratio_test([d["U"] for d in per], [d["n"] for d in per])
    print(f"[{label}] report: realised f(y) - E_p f over carried rounds {mu:+.6f} (SE {su:.6f}, t {tu:+.2f}); "
          f"mean committed per round {np.mean([d['m'] for d in per]):.3f}")
    by_i = {im["i"]: d for im, d in zip(ok, per)}
    return dict(valid=valid, m=m, se=se, t=t, p=p, n=n, tq=tq, by_i=by_i)


def analyse(images):
    uniq, rej = custody(images)
    print(f"custody: {rej} records rejected; {len(uniq)} unique images")
    code = arm_stats([im for im in uniq if im["arm"] == "code"], "code", ("a", "b"))
    fix = None
    if any(im["arm"] == "fix" for im in uniq):
        fix = arm_stats([im for im in uniq if im["arm"] == "fix"], "fix", ("f",))
    if not code["valid"]:
        verdict = "INVALID (code arm validity failed)"
    elif code["p"] <= ALPHA:
        verdict = "PASS (the code arm's carried drafts do not follow their recorded proposal on the real model; state-conditional)"
    else:
        verdict = "NOT CONFIRMED"
    print("\nPRIMARY VERDICT:", verdict)
    if fix is not None:
        if not (code["valid"] and code["p"] <= ALPHA):
            att = "not evaluated (requires a valid primary PASS)"
        elif not fix["valid"]:
            att = "fix arm INVALID"
        else:
            items = sorted(set(code["by_i"]) & set(fix["by_i"]))       # matched prompts (items 0-47)
            ca, fa = [code["by_i"][i] for i in items], [fix["by_i"][i] for i in items]
            D, se, t, p, n, mc, mf = d_test([d["T"] for d in ca], [d["n"] for d in ca], [d["T"] for d in fa],
                                            [d["n"] for d in fa])
            tq90 = t_quantile_two_sided(0.10, fix["n"] - 1)
            margin = 0.5 * abs(code["m"])
            lo, hi = fix["m"] - tq90 * fix["se"], fix["m"] + tq90 * fix["se"]
            ok = p <= ALPHA and -margin < lo and hi < margin
            att = (f"matched prompts {n}: code {mc:+.6f} vs fix {mf:+.6f}, paired difference {D:+.6f} (SE {se:.6f}, t {t:+.2f}, "
                   f"p {p:.3g}); fix 90% CI [{lo:+.6f}, {hi:+.6f}] inside +-{margin:.6f} (half the code arm's estimate): "
                   f"{-margin < lo and hi < margin} -> attribution to L293 {'SUPPORTED' if ok else 'NOT ESTABLISHED'}")
        print("SECONDARY (attribution):", att)
    return verdict


if __name__ == "__main__":
    imgs = []
    for f in sys.argv[1:]:
        for line in open(f):
            if line.startswith("RESULT_IMG "):
                imgs.append(json.loads(line[len("RESULT_IMG "):]))
    analyse(imgs)
