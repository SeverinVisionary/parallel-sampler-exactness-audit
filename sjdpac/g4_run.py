#!/usr/bin/env python3
# Contains lines adapted by Hanyu Yang (2026) from SJD-PAC (Apache-2.0), scheduler/sjd_pac_iteration_lumina_mgpt.py
# at 4fbc099: shadow() from L148-163, replay() from L167-185. See NOTICE and LICENSE-APACHE.
"""Q38 SJD-PAC G4: fix positive control for the second defect (PREREG_G4.md). G3's instrument with one change in the
live handoff: after every sampler call, siblings 1..W-1 of every returned residual column are redrawn without
replacement from that column's recorded proposal with sibling 0 removed (own generator; fields 70-71). Under the fix
H0' holds by construction, so D, both stratum T_rest and E must vanish; S (defect 1) is untouched.

G3 docstring follows. Q38 SJD-PAC G3: confirmatory stratified test of the second defect (siblings 1-2 against the recorded proposal,
within root strata), on Lumina-mGPT-7B-768 (PREREG_G3.md). G2's instrument (g2_run.py) plus a per-stratum null
control (fields 63-67) and fresh prompts/seeds. Runs on a fresh Colab VM via `colab run`. Output: one
`RESULT_IMG {...}` line per finished image and one final `RESULT_JSON {...}` line.

  python g4_run.py cpu            code path + selftest (G3's, plus (vi) the fix toy)
  python g4_run.py gpu SHARD      SHARD a|b|c: items 48k..48k+47 of the 144 G4 prompts, seeds 30001+i

The authors' code is unmodified (pins as in g0_smoke.py / g1_run.py). The sampler call is wrapped without settrace
(G1's settrace + per-round gc tripled the runtime): before the call, a shadow copy of the sampler's own
preprocessing lines runs on clones of its inputs, using the sampler's index buffers; the coin generator's state is
saved and the coins are replayed after the call. The selftest checks the shadow against the sampler's frame exactly.
Per round: G1's 29 fields plus E_p[f], E_R[f], band masses of p and R, the committed first token and flags (42 floats).
Run-once: RUN_STATUS is flipped to DONE after the results are committed; a DONE script exits immediately.
"""
RUN_STATUS = "DONE"

import base64, gc, hashlib, itertools, json, math, os, shutil, signal, subprocess, sys, time, traceback, zlib

T0 = time.time()
MODE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
LOOK = sys.argv[2] if len(sys.argv) > 2 else None
OUT = {"mode": MODE, "look": LOOK, "stages": {}, "errors": [], "images": []}
SJDPAC_SHA = "4fbc099"
SJD_SHA = "b389cfb2b6aa228efab32190f98bc13c3fd4b8e6"
SCHED_SHA256 = "aefde379e207fdfa89dcca96786ebc5ab24da214f1664ded1fb846f02d7b4441"
SJD_ITEMPROC_SHA256 = "9e34a52531bdb166a42f4537966c32487f835b478834546a06fe5d0b23786801"
MODEL_ID, MODEL_REV = "Alpha-VLLM/Lumina-mGPT-7B-768", "755e7e40530a8edf4eea6078cbc484d2bfda091f"
PARTI_SHA = "5a657978134374ce28973948331b319adef164bd"
PARTI_SHA256 = "fab29e41bb512a169b56acab4cf2a41dcb675e285df2efcde6640c7dd3c440eb"
ROWS = [1343, 417, 702, 152, 93, 1541, 37, 461, 780, 647, 1013, 1440, 867, 1437, 338, 445, 1386, 7, 469, 1113, 109,
        757, 12, 426, 564, 728, 1522, 197, 1167, 1061, 799, 295, 439, 1194, 474, 219, 1011, 874, 442, 104, 952, 369,
        1147, 523, 1272, 313, 822, 769, 1585, 1473, 732, 117, 129, 1474, 605, 700, 1221, 1391, 1222, 771, 1319, 1360,
        319, 815, 1529, 552, 1435, 689, 1283, 1575, 226, 1507, 402, 1155, 565, 888, 965, 302, 1148, 309, 134, 1514,
        1247, 494, 774, 955, 847, 1095, 58, 569, 807, 190, 1047, 387, 116, 706]      # G1/G2's 96 (excluded)
# G3: random.Random(20261119).sample(rows not in ROWS_G2, 192), asserted in fetch_code
ROWS_G2 = ROWS
ROWS = [1051, 1537, 1126, 1557, 1329, 476, 45, 556, 1234, 1508, 971, 793, 121, 601, 1325, 110, 1477, 1450, 397, 1578,
        619, 60, 1321, 1063, 1106, 721, 654, 1225, 1203, 128, 14, 508, 496, 1044, 136, 363, 688, 850, 6, 1513, 123, 303,
        1168, 684, 464, 453, 1253, 579, 193, 937, 963, 1328, 490, 1142, 660, 92, 1586, 1441, 1330, 487, 770, 51, 187,
        213, 1024, 385, 905, 1378, 883, 113, 1062, 1249, 1568, 1430, 595, 162, 1280, 535, 1296, 392, 1467, 1050, 1017,
        899, 491, 941, 1083, 349, 28, 743, 143, 1599, 1054, 277, 1504, 1173, 990, 340, 640, 1345, 1131, 1301, 929, 1448,
        1097, 1068, 900, 578, 980, 1045, 1546, 1550, 675, 1245, 1323, 701, 690, 894, 1357, 1124, 498, 503, 865, 1257,
        1324, 1166, 682, 88, 1090, 676, 621, 631, 1355, 1306, 94, 1494, 131, 398, 1210, 346, 205, 837, 1115, 299, 1135,
        1038, 747, 836, 5, 520, 218, 158, 997, 149, 1254, 1071, 1223, 1479, 378, 832, 862, 1136, 1298, 707, 258, 468,
        120, 229, 384, 215, 1579, 695, 1589, 1417, 1055, 1365, 1144, 31, 1512, 1489, 56, 1340, 1358, 1258, 519, 1428,
        1505, 1627, 23, 946, 1382, 484]
N_G3 = 192
# G4: random.Random(20261120).sample(rows not in ROWS_G2 or ROWS_G3, 144), asserted in fetch_code
ROWS_G3 = ROWS
ROWS = [1098, 1455, 1288, 953, 729, 531, 343, 1028, 266, 1043, 331, 314, 764, 541, 1159, 909, 818, 386, 1451, 1364,
        741, 227, 141, 288, 855, 1432, 989, 911, 781, 933, 908, 40, 1366, 1464, 597, 873, 572, 1072, 1228, 144, 1036,
        111, 1528, 1289, 1300, 783, 1189, 1138, 1187, 944, 671, 992, 1594, 915, 10, 1431, 97, 1281, 761, 507, 1442, 421,
        165, 380, 813, 703, 831, 1057, 323, 62, 118, 1238, 638, 46, 680, 189, 431, 35, 201, 155, 678, 926, 598, 1553,
        772, 140, 880, 1374, 138, 334, 298, 79, 898, 22, 542, 411, 1353, 34, 1347, 948, 742, 1327, 1248, 1005, 1393,
        806, 797, 1454, 1150, 91, 262, 1342, 253, 910, 974, 1104, 602, 820, 399, 147, 1543, 1219, 1601, 1033, 712, 1613,
        1392, 863, 692, 1361, 1592, 1079, 1065, 744, 1015, 437, 590, 775, 84, 856, 1570, 415, 1622, 47]
N_G4 = 144
LOOKS = {k: (range(48 * j, 48 * j + 48), lambda i: 30001 + i) for j, k in enumerate("abc")}
LOOKS["diag"] = (range(0, 2), lambda i: 96001 + i)          # instrument diagnostic only, never analysed
FLOOR = -30.0
ROOT = "/content/sjdpac" if os.path.isdir("/content") else os.path.abspath("sjdpac_run")
TEMPLATE = "Generate an image of 768x768 according to the following prompt:\n"
SETTINGS = dict(max_num_new_tokens=64, tree_width=3, tree_depth=3, guidance_scale=3.0, image_top_k=2000,
                text_top_k=10, target_size=768)
# per-round record (float32), 29 fields:
#   0-2 a_k | 3-5 h_k | 6-8 log p0(s_k) (floor -69) | 9-11 p0(s_k) | 12 a1 of row 0 | 13 expected chain extra |
#   14 k_star (code's committed sibling, -1 = residual) | 15 acc_len | 16-18 rank of s_k under p0 (0 = mode) |
#   19-21 realised acceptance of sibling k's node (the code's own coin) | 22-24 sibling token ids |
#   25-27 q_root(s_k) as passed in draft_prob | 28 sibling 0 recycled flag (from the previous round: -1 unknown)
# G2 additions:
#   29 E_p[f] | 30 E_R[f] (R = residual after all W root siblings) | 31-33 p mass in bands (rank 0, 1-9, 10-99) |
#   34-36 R mass in the same bands | 37 committed first token id | 38 log p(y1) (floor -69) | 39 rank of y1 |
#   40 root siblings from the uniform pad (previous round; -1 unknown) | 41 replay ok (coins reproduce the return) |
#   42 handoff ok (siblings and recorded q equal what the previous round returned; -1 first round) |
#   43 log p(y_gated) (floor -69; y_gated = first root sibling whose replayed coin passed, else the code's residual
#   draw) | 44 rank of y_gated | 45 residual mass before normalisation, sum (p_2 - q_2)_+ |
#   46 full acceptance map equals the sampler frame (-1 not checked; checked on the first FRAME_ROUNDS rounds) |
#   47 E_{p_1}[f] (p_1 = residual after sibling 0) | 48-50 p_1 band masses | 51 sum p | 52 sum of the recorded q |
#   in-situ control (CTRL_K sibling triples redrawn without replacement from the recorded q, own generator):
#   53 draws used (0 if q has < W positive entries) | 54-58 their mean T*, T*_b0, T*_b1, T*_b2, T*_rest |
#   59 mechanism: how many of s_1, s_2 lie where the previous round's residual row is positive (-1 unknown/pad) |
#   60-62 frame-checked rounds only (-1 otherwise): acceptance-map entries that differ | max |dp| | max |dq| at the
#   tree tokens over entries finite on both sides, plus 1000 per NaN-position mismatch (amendment 1)
# G3 additions, per-stratum null control (V1e): the real s_0 kept, CTRL2_K pairs (s_1, s_2) redrawn without replacement
# from the recorded q with s_0 removed (own generator):
#   63 draws used (0 if q has < W - 1 positive entries besides s_0) | 64-67 their mean T*_rest, T*_rest_b0, _b1, _b2
#   68 m_1 = sum (p_1 - q_1)_+ (sibling-1 residual mass; field 45 is m_2) | 69 V1e mean of the acceptance excess E*
# G4 additions (the fix, applied to the returned tensors before the next round sees them):
#   70 returned residual columns whose siblings 1..W-1 were redrawn | 71 such columns left as returned (fewer than W-1
#   positive entries besides sibling 0 in the recorded proposal) | 72 L_t (the sampler's window minus one) |
#   73 column 1 (the next root): 1 redrawn, 0 left, -1 not a residual column (res_len <= 1)
# with f(y) = max(log p(y), -30), p = the root target before the call
NREC = 74
FRAME_ROUNDS = 25
CTRL_K = 8
CTRL2_K = 8


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def emit():
    OUT["wall_s"] = round(time.time() - T0, 1)
    print("RESULT_JSON " + json.dumps(OUT), flush=True)


def on_alarm(*_):
    OUT["errors"].append("wall cap hit")
    emit()
    os._exit(3)


def sh(cmd):
    log("$", cmd)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cmd} -> {r.returncode}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
    return r.stdout


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def stage(name):
    def deco(fn):
        def run(*a, **k):
            t = time.time()
            log("stage", name)
            try:
                r = fn(*a, **k)
                OUT["stages"][name] = {"ok": True, "s": round(time.time() - t, 1)}
                return r
            except Exception:
                OUT["stages"][name] = {"ok": False, "s": round(time.time() - t, 1)}
                OUT["errors"].append(f"{name}: {traceback.format_exc()[-2500:]}")
                emit()
                sys.exit(2)
        return run
    return deco


# ---------------------------------------------------------------- closed form (pure python, float64)
def node_acc(p, q):
    """Acceptance probability of a node under the code's test p > q * U, U ~ Uniform[0,1).
    NaN anywhere makes the comparison False (reject), as in IEEE arithmetic on the GPU."""
    if math.isnan(p) or math.isnan(q):
        return 0.0
    if q <= 0:
        return 1.0 if p > 0 else 0.0
    return min(1.0, p / q)


def laws(a, h):
    """P(code rule commits sibling k), P(gated rule commits sibling k), k = 0..W-1, and P(residual)."""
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
            with_child = [k for k, x in zip(acc, H) if x]
            code[with_child[0] if with_child else acc[0]] += pa * ph
    gated, rej = [], 1.0
    for k in range(W):
        gated.append(rej * a[k])
        rej *= 1 - a[k]
    return code, gated, rej


def expected_len(a, h, a1_00, extra):
    """Expected accepted draft tokens in the round (excluding the bonus/resampled token), code vs gated."""
    W = len(a)
    code, gated, rej = laws(a, h)
    p_any = 1 - rej
    p_two_code = 1.0
    for k in range(W):
        p_two_code *= 1 - a[k] * h[k]
    p_two_code = 1 - p_two_code
    p_row0 = a[0] * a1_00
    e_code = p_any + p_two_code + p_row0 * extra
    e_gated = p_any + sum(g * hk for g, hk in zip(gated, h)) + p_row0 * extra
    return e_code, e_gated


def round_record(W, D, p_root_sib, ranks, sib_ids, q_root_sib, recycled, loc, ret):
    """From the sampler's locals at return, the closed-form inputs of one round."""
    pt, qt = loc["pt"], loc["qt"]          # p, q gathered at the tree tokens, already on CPU (see install_wrapper)
    rows, ncol = pt.shape
    assert D == 3 and rows == W * W, (D, rows)
    a = [node_acc(pt[k * W, 0].item(), qt[k * W, 0].item()) for k in range(W)]
    a1 = [node_acc(pt[b, 1].item(), qt[b, 1].item()) for b in range(rows)]
    h = []
    for k in range(W):
        z = 1.0
        for c in range(W):
            z *= 1 - a1[k * W + c]
        h.append(1 - z)
    extra, run = 0.0, 1.0
    for i in range(2, ncol):
        run *= node_acc(pt[0, i].item(), qt[0, i].item())
        extra += run
    acc_len, acc_row = int(ret[0]) - 1, int(ret[1])
    k_star = acc_row // W if acc_len >= 1 else -1
    lp = [max(-69.0, math.log(max(x, 1e-30))) for x in p_root_sib]
    am = loc["acceptance_map"]
    realised = [float(bool(am[k * W, 0])) for k in range(W)]
    return (a + h + lp + list(p_root_sib) + [a1[0], extra, float(k_star), float(acc_len)] + [float(x) for x in ranks]
            + realised + [float(x) for x in sib_ids] + list(q_root_sib) + [float(recycled)])


def band_of(rank):
    """Rank band under p (0 = mode): 0 = mode, 1 = ranks 2-10, 2 = ranks 11-100, -1 = beyond."""
    return 0 if rank == 0 else 1 if 1 <= rank <= 9 else 2 if 10 <= rank <= 99 else -1


def contrasts(r):
    """Per-round contrasts from one record (PREREG_G2.md). T = gated rule vs target, U = code rule vs target,
    S = code vs gated (G1), for f and for the three band indicators; C = the code rule's expected f (calibration).
    The residual terms enter only when P(all root siblings rejected) > 0 (they can be NaN when it is 0)."""
    a, h = list(r[0:3]), list(r[3:6])
    code, gated, rej = laws(a, h)
    f = [max(FLOOR, x) for x in r[6:9]]
    bands = [band_of(int(x)) for x in r[16:19]]
    res = rej > 0
    G = sum(g * x for g, x in zip(gated, f)) + (rej * r[30] if res else 0.0)
    C = sum(c * x for c, x in zip(code, f)) + (rej * r[30] if res else 0.0)
    out = {"T": G - r[29], "U": C - r[29], "S": C - G, "C": C, "rej": rej}
    # split T = T_s0 + T_rest: T_s0 = a_0 f(s_0) + (1 - a_0) E_{p_1}[f] - E_p[f] is mean-zero under the null by itself
    r0 = 1 - a[0]
    out["T_s0"] = a[0] * f[0] + (r0 * r[47] if r0 > 0 else 0.0) - r[29]
    out["T_rest"] = out["T"] - out["T_s0"]
    # acceptance excess of siblings 1-2: E[a_k(s_k)] = 1 - m_k under the null given s_0 (and s_1)
    out["E"] = (r0 * ((a[1] - (1 - r[68])) + (1 - a[1]) * (a[2] - (1 - r[45]))) if r0 > 0 else 0.0)
    for b in range(3):
        Gb = sum(g for g, x in zip(gated, bands) if x == b) + (rej * r[34 + b] if res else 0.0)
        Cb = sum(c for c, x in zip(code, bands) if x == b) + (rej * r[34 + b] if res else 0.0)
        out[f"T{b}"], out[f"U{b}"] = Gb - r[31 + b], Cb - r[31 + b]
        out[f"T_s0_{b}"] = a[0] * (bands[0] == b) + (r0 * r[48 + b] if r0 > 0 else 0.0) - r[31 + b]
        out[f"T_rest_{b}"] = out[f"T{b}"] - out[f"T_s0_{b}"]
    return out


def calibration(recs, cs):
    """Realised-vs-predicted t statistics (plain, per round): f and band indicators of the token the code committed
    (y1) against the code rule's integrated law, and of the gated token (first passing root coin, else the code's
    residual draw) against the gated rule's. Each must be |t| < 4 (V1c)."""
    out = {}
    def t_of(xs):
        n = len(xs); m = sum(xs) / n
        sd = (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5
        return m / max(1e-12, sd / n ** 0.5)
    out["code_f"] = t_of([max(FLOOR, r[38]) - c["C"] for r, c in zip(recs, cs)])
    out["gated_f"] = t_of([max(FLOOR, r[43]) - (c["T"] + r[29]) for r, c in zip(recs, cs)])
    for b in range(3):
        out[f"code_b{b}"] = t_of([float(band_of(int(r[39])) == b) - (c[f"U{b}"] + r[31 + b]) for r, c in zip(recs, cs)])
        out[f"gated_b{b}"] = t_of([float(band_of(int(r[44])) == b) - (c[f"T{b}"] + r[31 + b]) for r, c in zip(recs, cs)])
    return out


def control_record(r, a, lp, rk, ext, ex2=None):
    """Record r with the root siblings replaced by one in-situ control draw (a_k, log p, ranks, root extras).
    G4 amendment (review finding 2): a full-triple draw also replaces sibling 0, so its residual-after-sibling-0
    terms (fields 47-50) come from the draw (ex2); V1e keeps sibling 0 and passes no ex2."""
    c = list(r)
    c[0:3], c[6:9], c[16:19], c[30], c[34:37] = a, lp, rk, ext[1], ext[5:8]
    if ex2 is not None:
        c[47:51] = ex2[0:4]
    return c


def shadow(self, draft_tokens, draft_prob, advanced_prob):
    """The sampler's own preprocessing lines (scheduler L140-163) on clones of its inputs: p, q, d_tkns exactly as the
    sampler holds them just before its coin draw. The inputs are not modified."""
    _, L, V = advanced_prob.shape
    # clone the whole input, then slice as the sampler does: same strides, so the same reduction kernels and
    # bitwise-equal sums on the GPU (a contiguous clone of the slice differed in 8 of 1,200 frame-checked rounds)
    p = advanced_prob.clone()[:, self.advanced_token_index_selector(1):self.advanced_token_index_selector(L)]
    q = draft_prob[:, self.draft_token_index_selector(1):self.draft_token_index_selector(L)].repeat(p.shape[0], 1, 1)
    d_tkns = draft_tokens[:, self.draft_token_index_selector(1):self.draft_token_index_selector(L)]
    parent_tkn = d_tkns[self.p_idx, self.c_idx]
    q[self.b_idx, self.c_idx, parent_tkn] = 0
    q_child = q[self.u_b_idx, self.u_c_idx]
    q_child.div_(q_child.sum(dim=-1, keepdim=True))
    q[self.u_b_idx, self.u_c_idx] = q_child
    for curr_b, curr_c, prev_b in zip(self.seq_curr_b, self.seq_curr_c, self.seq_prev_b):
        p_prev = p[prev_b, curr_c]
        q_prev = q[prev_b, curr_c]
        p_curr = p_prev.sub_(q_prev).clamp_min_(0)
        p_curr.div_(p_curr.sum(dim=-1, keepdim=True))
        p[curr_b, curr_c] = p_curr
    return p, q, d_tkns, L - 1


def replay(self, p, q, d_tkns, L_t, gen_state):
    """The sampler's coin lines (L167-185) with its generator restored to the pre-call state: acceptance map,
    (acc_len, acc_row) and rej_vector as the sampler computed them."""
    import torch
    g = torch.Generator(device=d_tkns.device)
    g.set_state(gen_state)
    rnd = torch.rand(d_tkns.shape, device=d_tkns.device, generator=g)
    rnd[:, : self.tree_depth - 1] = rnd.gather(0, self.node_group_heads)
    rnd[1:, self.tree_depth - 1] = torch.inf
    tkn_id = d_tkns.clamp_min(0).unsqueeze(-1)
    p_tkn = p.gather(-1, tkn_id).squeeze(-1)
    q_tkn = q.gather(-1, tkn_id).squeeze(-1).mul_(rnd)
    acceptance_map = p_tkn > q_tkn
    accepted_lengths = acceptance_map.cummin(dim=1).values.sum(dim=1)
    acc_len, acc_row = torch.max(accepted_lengths, dim=0)
    acc_len, acc_row = acc_len.item(), acc_row.item()
    target_cols = torch.arange(acc_len, L_t, device=d_tkns.device)
    target_rows = torch.where(target_cols < self.tree_depth, acc_row, 0)
    rej_vector = ~acceptance_map[target_rows, target_cols]
    return acceptance_map, rej_vector, acc_len, acc_row


def root_extras(self, p, q, advanced_prob, eps=1e-20):
    """E_p[f], E_R[f], band masses of p and R (8 values), the residual mass before normalisation, the root target p
    and the rank of every token under p (0 = mode; ties share the smaller rank)."""
    import torch
    stride = self.tree_width ** (self.tree_depth - 2)
    last = (self.tree_width - 1) * stride
    p0 = advanced_prob[0, self.advanced_token_index_selector(1)].double()
    V = p0.shape[0]
    f = p0.log().clamp_min(FLOOR)
    R = (p[last, 0] - q[last, 0]).clamp_min(0)       # the code's res_p when every root sibling is rejected (L198)
    rmass = R.double().sum()
    R[0] += eps
    R = R.double()
    R = R / R.sum()
    rank = V - torch.searchsorted(p0.sort().values, p0, right=True)    # tokens with strictly larger p
    masks = [rank == 0, (rank >= 1) & (rank <= 9), (rank >= 10) & (rank <= 99)]
    p1 = p[stride, 0].double()                       # residual after sibling 0 (sampler loop, L158-163)
    vals = torch.stack([(p0 * f).sum(), (R * f).sum()] + [p0[m].sum() for m in masks] + [R[m].sum() for m in masks]
                       + [rmass, (p1 * f).sum()] + [p1[m].sum() for m in masks] + [p0.sum()])
    vals = vals.cpu().tolist()
    return vals[:8], vals[8], vals[9:14], p0, rank


def root_fields(self, p, q, sib, p0, rank):
    """a_k, log p(s_k) (floor -69) and rank of s_k for root siblings sib, from shadow tensors p, q."""
    stride = self.tree_width ** (self.tree_depth - 2)
    idx = [k * stride for k in range(self.tree_width)]
    pk = p[idx, 0].gather(-1, sib.clamp_min(0).unsqueeze(-1)).squeeze(-1).double().cpu().tolist()
    qk = q[idx, 0].gather(-1, sib.clamp_min(0).unsqueeze(-1)).squeeze(-1).double().cpu().tolist()
    a = [node_acc(x, y) for x, y in zip(pk, qk)]
    lp = [max(-69.0, math.log(max(x, 1e-30))) for x in p0[sib.clamp_min(0)].cpu().tolist()]
    return a, lp, [float(x) for x in rank[sib.clamp_min(0)].cpu().tolist()]


def apply_fix(r, W, gen):
    """G4 fix (in place on the returned tensors): for every returned residual column j = 1..res_len-1 (the next
    round's depth j-1), keep sibling 0 as the code drew it and redraw siblings 1..W-1 without replacement from the
    recorded proposal r[3][0, j] with sibling 0 removed. Column 0 (the committed token) and uniform-pad columns
    (j >= res_len) are left as returned. Returns [columns redrawn, columns left (too few positive entries), L_t,
    column-1 status (1 redrawn, 0 left, -1 not a residual column)]."""
    import torch
    toks, rp = r[2], r[3]
    L_t = toks.shape[1] - 1
    res_len = L_t - (int(r[0]) - 1)
    done = left = 0
    col1 = -1.0
    for j in range(1, res_len):
        qr = rp[0, j].double().clone()
        qr[toks[0, j].clamp_min(0)] = 0
        if int((qr > 0).sum()) < W - 1:
            left += 1
            col1 = 0.0 if j == 1 else col1
            continue
        col1 = 1.0 if j == 1 else col1
        dr = torch.multinomial(qr / qr.sum(), W - 1, replacement=False, generator=gen)
        toks[1:, j] = dr.to(toks.dtype)
        done += 1
    return [float(done), float(left), float(L_t), col1]


def install_wrapper(sched, store):
    """Wrap SJDPACSpeculativeSampler.__call__ without changing its lines; append one record per round to store.
    store may hold 'ctrl_gen' (generator for the in-situ control draw) and 'frame_left' (rounds still to be
    checked against the sampler frame by settrace)."""
    import torch
    orig = sched.SJDPACSpeculativeSampler.__call__
    orig = getattr(orig, "__g2_orig__", orig)        # never wrap a wrapper
    code_obj = orig.__code__

    def wrapped(self, draft_tokens, draft_prob, advanced_prob):
        store["calls"] = store.get("calls", 0) + 1
        W, D = self.tree_width, self.tree_depth
        stride = W ** (D - 2)
        rows = draft_tokens.shape[0]
        sib = draft_tokens[::stride, 1].clone()                                     # rows 0, W, 2W: sibling tokens
        root = advanced_prob[0, 0]
        vals = root[sib.clamp_min(0)]
        p_root_sib = vals.double().cpu().tolist()
        ranks = (root.unsqueeze(0) > vals.unsqueeze(1)).sum(1).cpu().tolist()
        q_root_sib = draft_prob[0, 1, sib.clamp_min(0)].double().cpu().tolist()
        sib_ids = sib.cpu().tolist()
        if "dtype" not in store:
            store["dtype"] = [str(advanced_prob.dtype), str(draft_prob.dtype)]
        prev = store.get("prev")
        handoff = -1.0
        if prev is not None:
            handoff = float(torch.equal(prev[0], sib) and torch.equal(prev[1], draft_prob[0, 1]))
        gen_state = self.generator.get_state()
        with torch.no_grad():
            p, q, d_tkns, L_t = shadow(self, draft_tokens, draft_prob, advanced_prob)
            extras, rmass, extras2, p0, rank = root_extras(self, p, q, advanced_prob)
            qrow = draft_prob[0, 1].double()
            ctrl_draws = []
            if int((qrow > 0).sum()) >= W:                                          # in-situ control (own generator)
                for _ in range(store.get("ctrl_k", CTRL_K)):
                    cs = torch.multinomial(qrow / qrow.sum(), W, replacement=False, generator=store["ctrl_gen"])
                    dt_c = draft_tokens.clone()
                    dt_c[:, 1] = cs[torch.arange(rows, device=cs.device) // stride].to(dt_c.dtype)
                    pc, qc, _, _ = shadow(self, dt_c, draft_prob, advanced_prob)
                    ext_c, _, ex2_c, _, _ = root_extras(self, pc, qc, advanced_prob)
                    ctrl_draws.append(root_fields(self, pc, qc, cs, p0, rank) + (ext_c, ex2_c))
                    del pc, qc, dt_c
            m1 = float((p[stride, 0].double() - q[stride, 0].double()).clamp_min(0).sum())   # field 68
            ctrl2_draws = []                                                        # V1e: s_0 kept, (s_1, s_2) redrawn
            s0 = sib[0:1].clamp_min(0)
            qrest = qrow.clone()
            qrest[s0] = 0
            if int((qrest > 0).sum()) >= W - 1:
                for _ in range(store.get("ctrl2_k", CTRL2_K)):
                    c2 = torch.multinomial(qrest / qrest.sum(), W - 1, replacement=False, generator=store["ctrl2_gen"])
                    cs = torch.cat([sib[0:1], c2.to(sib.dtype)])
                    dt_c = draft_tokens.clone()
                    dt_c[:, 1] = cs[torch.arange(rows, device=cs.device) // stride].to(dt_c.dtype)
                    pc, qc, _, _ = shadow(self, dt_c, draft_prob, advanced_prob)
                    ext_c, rm_c, _, _, _ = root_extras(self, pc, qc, advanced_prob)
                    ctrl2_draws.append(root_fields(self, pc, qc, cs, p0, rank) + (ext_c, rm_c))
                    del pc, qc, dt_c
            qsum = float(qrow.sum().item())
            prev_pq = store.get("prev_pq")
            mech = -1.0
            if prev_pq is not None and store.get("next_pad") == 0.0:
                mech = float(sum(bool(prev_pq[0][int(x)] - prev_pq[1][int(x)] > 0) for x in sib_ids[1:]))
        frame = {}
        if store.get("frame_left", 0) > 0:                                          # exact frame check (subset)
            store["frame_left"] -= 1

            def local(fr, event, arg):
                if event == "return":
                    fl = fr.f_locals
                    frame["am"] = fl["acceptance_map"].detach().cpu().clone()
                    frame["pq"] = (fl["p"].gather(-1, fl["d_tkns"].clamp_min(0).unsqueeze(-1)).cpu(),
                                   fl["q"].gather(-1, fl["d_tkns"].clamp_min(0).unsqueeze(-1)).cpu())
                    del fl
                    fr.f_trace = None
                return None if event == "return" else local

            def glob(fr, event, arg):
                if fr.f_code is code_obj:
                    fr.f_trace_lines = False
                    return local
                return None

            prv = sys.gettrace()
            sys.settrace(glob)
            try:
                r = orig(self, draft_tokens, draft_prob, advanced_prob)
            finally:
                sys.settrace(prv)
                gc.collect()
        else:
            r = orig(self, draft_tokens, draft_prob, advanced_prob)
        fixinfo = [0.0, 0.0, float(draft_tokens.shape[1] - 1), -2.0]          # -2: fix off
        if store.get("fix"):
            fixinfo = apply_fix(r, W, store["fix_gen"])
        try:
            with torch.no_grad():
                am, rv, acc_len, acc_row = replay(self, p, q, d_tkns, L_t, gen_state)
                q[1:, D - 1] = 0                                                    # as the sampler does at L194
                dd = d_tkns.clamp_min(0).unsqueeze(-1)
                box = {"pt": p.gather(-1, dd).squeeze(-1).double().cpu(),
                       "qt": q.gather(-1, dd).squeeze(-1).double().cpu(),
                       "acceptance_map": am.cpu(), "rej_vector": rv.cpu()}
                frame_ok, frame_diag = -1.0, [-1.0, -1.0, -1.0]
                if frame:
                    # NaN-aware: NaN entries (0/0 residual rows at forced point-mass positions, in the sampler too)
                    # count as equal when both sides are NaN at the same place (amendment 1)
                    fp, fq = frame["pq"][0].squeeze(-1).double(), frame["pq"][1].squeeze(-1).double()

                    def same(x, y):
                        nx, ny = torch.isnan(x), torch.isnan(y)
                        return bool(torch.equal(nx, ny)) and bool(torch.equal(x[~nx], y[~ny]))

                    def gap(x, y):
                        both = ~torch.isnan(x) & ~torch.isnan(y)
                        d = float((x[both] - y[both]).abs().max()) if bool(both.any()) else 0.0
                        return d + 1000.0 * float((torch.isnan(x) != torch.isnan(y)).sum())

                    frame_ok = float(torch.equal(frame["am"], box["acceptance_map"]) and same(fp, box["pt"])
                                     and same(fq, box["qt"]))
                    frame_diag = [float((frame["am"] != box["acceptance_map"]).sum()), gap(fp, box["pt"]),
                                  gap(fq, box["qt"])]
                ret_len, ret_row = int(r[0]) - 1, int(r[1])
                resid_tok = int(r[2][0, 0])
                y1 = sib_ids[ret_row // stride] if ret_len >= 1 else resid_tok
                passed = [k for k in range(W) if bool(am[k * stride, 0])]
                yg = sib_ids[passed[0]] if passed else resid_tok
                if passed and ret_len < 1:
                    raise RuntimeError("a root coin passed but the code committed the residual")
                lg = lambda y: max(-69.0, math.log(max(p0[y].item(), 1e-30)))
                rec = round_record(W, D, p_root_sib, ranks, sib_ids, q_root_sib, store.get("next_recycled", -1),
                                   box, r)
                rec += extras + [float(y1), lg(y1), float(rank[y1].item()), store.get("next_pad", -1.0),
                                 float(acc_len == ret_len and acc_row == ret_row), handoff,
                                 lg(yg), float(rank[yg].item()), rmass, frame_ok] + extras2 + [qsum]
                rec += [float(len(ctrl_draws))] + [float("nan")] * 5 + [mech] + frame_diag
                rec += [float(len(ctrl2_draws))] + [float("nan")] * 4 + [m1, float("nan")]
                rec += fixinfo
                if ctrl_draws:
                    cc = [contrasts(control_record(rec, *x)) for x in ctrl_draws]
                    rec[54:59] = [sum(c[k] for c in cc) / len(cc) for k in ("T", "T0", "T1", "T2", "T_rest")]
                if ctrl2_draws:
                    # s_0 is unchanged, so a_0, f(s_0), E_p[f] and E_{p_1}[f] (fields 29, 47-50) are the real round's
                    cc = []
                    for x in ctrl2_draws:
                        cr = control_record(rec, *x[:4])
                        cr[45] = x[4]                                               # the control's own m_2
                        cc.append(contrasts(cr))
                    rec[64:68] = [sum(c[k] for c in cc) / len(cc) for k in ("T_rest", "T_rest_0", "T_rest_1", "T_rest_2")]
                    rec[69] = sum(c["E"] for c in cc) / len(cc)
                assert len(rec) == NREC, len(rec)
                store["recs"].append(rec)
                store["next_recycled"] = float(not bool(rv[1])) if rv.numel() > 1 else -1.0
                store["next_pad"] = float(L_t - ret_len <= 1)
                # the residual row the next root siblings are drawn from (scheduler L186-198), for field 59
                store["prev_pq"] = None
                if rv.numel() > 1:
                    col = acc_len + 1
                    row = acc_row if col < D else 0
                    if 1 < D - acc_len - 1 and bool(rv[1]):
                        row = int(self.last_siblings[row, col])
                    store["prev_pq"] = (p[row, col].clone(), q[row, col].clone())
                store["prev"] = (r[2][:, 1].clone(), r[3][0, 1].clone())
                if store.get("frame_check") is not None:
                    store["frame_check"].append(box)
        except Exception:
            store["errors"] += 1
            if store["errors"] <= 3:
                OUT["errors"].append("round_record: " + traceback.format_exc()[-1500:])
        del p, q, d_tkns
        return r

    wrapped.__g2_orig__ = orig
    sched.SJDPACSpeculativeSampler.__call__ = wrapped
    return orig


def pack(recs):
    import numpy as np
    arr = np.asarray(recs, dtype=np.float32).reshape(-1, NREC)
    return base64.b64encode(zlib.compress(arr.tobytes(), 9)).decode()


# ---------------------------------------------------------------- environment and code (as in g0_smoke.py)
@stage("env")
def env():
    import platform
    OUT["python"] = platform.python_version()
    OUT["disk_free_gb"] = round(shutil.disk_usage("/").free / 1e9, 1)
    try:
        OUT["nvidia_smi"] = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").strip()
    except Exception:
        OUT["nvidia_smi"] = None
    if MODE == "gpu":
        assert OUT["nvidia_smi"] and "L4" in OUT["nvidia_smi"], f"expected an L4, got {OUT['nvidia_smi']}"


@stage("install")
def install():
    sh(f"{sys.executable} -m pip install -q 'transformers==4.47.1' 'accelerate==1.2.1' 'huggingface_hub<1.0' "
       "absl-py einops pyyaml sentencepiece")
    OUT["versions"] = sh(f"{sys.executable} -c \"import torch, transformers, huggingface_hub as h; "
                         "print(torch.__version__, torch.version.cuda, transformers.__version__, h.__version__)\"").strip()


@stage("fetch_code")
def fetch_code():
    for d in (ROOT, ROOT + "_sjd"):
        if os.path.exists(d):
            shutil.rmtree(d)
    sh(f"git clone -q https://github.com/KangJialiang/SJD-PAC {ROOT} && cd {ROOT} && git checkout -q {SJDPAC_SHA}")
    assert sha256(f"{ROOT}/scheduler/sjd_pac_iteration_lumina_mgpt.py") == SCHED_SHA256, "scheduler hash mismatch"
    sjd = ROOT + "_sjd"
    sh(f"git clone -q https://github.com/tyshiwo1/Accelerating-T2I-AR-with-SJD {sjd} && cd {sjd} && git checkout -q {SJD_SHA}")
    assert sha256(f"{sjd}/lumina_mgpt/data/item_processor.py") == SJD_ITEMPROC_SHA256, "SJD item_processor hash mismatch"
    for d in ("lumina_mgpt/data", "xllmx/data"):
        assert not os.path.exists(f"{ROOT}/{d}")
        shutil.copytree(f"{sjd}/{d}", f"{ROOT}/{d}")
    tsv = f"{ROOT}_parti.tsv"
    sh(f"curl -sL -o {tsv} https://raw.githubusercontent.com/google-research/parti/{PARTI_SHA}/PartiPrompts.tsv")
    assert sha256(tsv) == PARTI_SHA256, "PartiPrompts hash mismatch"
    import csv
    rows = list(csv.DictReader(open(tsv, encoding="utf8"), delimiter="\t"))
    import random
    assert random.Random(20261118).sample(range(len(rows)), 96) == ROWS_G2, "G1/G2 prompt sample mismatch"
    pool = [r for r in range(len(rows)) if r not in set(ROWS_G2)]
    assert random.Random(20261119).sample(pool, N_G3) == ROWS_G3, "G3 prompt sample mismatch"
    pool4 = [r for r in range(len(rows)) if r not in set(ROWS_G2) | set(ROWS_G3)]
    assert random.Random(20261120).sample(pool4, N_G4) == ROWS, "G4 prompt sample mismatch"
    OUT["code"] = {"sjdpac": SJDPAC_SHA, "sjd": SJD_SHA, "scheduler_sha256": SCHED_SHA256, "parti": PARTI_SHA}
    return [rows[r]["Prompt"] for r in ROWS]


@stage("fetch_tokenizer")
def fetch_tokenizer():
    from huggingface_hub import snapshot_download
    d = snapshot_download(MODEL_ID, revision=MODEL_REV, allow_patterns=["*.json"])
    tdir = f"{ROOT}/ckpts/chameleon/tokenizer"
    os.makedirs(tdir, exist_ok=True)
    shutil.copy(f"{d}/tokenizer.json", f"{tdir}/text_tokenizer.json")
    OUT["tokenizer_json_sha256"] = sha256(f"{tdir}/text_tokenizer.json")
    return d


def import_stack():
    os.chdir(ROOT)
    for p in (f"{ROOT}/lumina_mgpt", ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    import model.chameleon_vae_ori as cvo

    class StubImageTokenizer:  # VQGAN not needed: no image is encoded or decoded
        def __init__(self, *a, **k):
            pass

        def img_tokens_from_pil(self, *a, **k):
            raise RuntimeError("image encoding disabled")

        def pil_from_img_toks(self, *a, **k):
            return None

    cvo.ImageTokenizer = StubImageTokenizer
    import scheduler.sjd_pac_iteration_lumina_mgpt as sched
    from inference_solver import FlexARInferenceSolver
    return sched, FlexARInferenceSolver


# ---------------------------------------------------------------- selftest: closed form vs the authors' sampler
@stage("selftest")
def selftest():
    """CPU, synthetic trees through the verbatim sampler (PREREG_G2.md, selftest):
    (i) shadow + coin replay equal the sampler's frame tensors exactly, also with duplicate siblings, -1 pads and
        truncated supports; the in-run frame check (field 46) agrees;
    (ii) control identity: siblings drawn without replacement from the recorded q give E[T] = E[T_s0] = 0 (and the
         band versions) by exact enumeration over sibling triples (float64 to 1e-10; float32 to 1e-5);
    (iii) the same by Monte Carlo through the sampler, with commit calibration, f/band calibration (code and gated)
          and the in-situ control (|t| < 4), including truncated/disjoint supports; calibration also with
          duplicate (with-replacement) siblings, where T itself is not null;
    (iv) defect toy with a known answer: round 1 rejects every root sibling, so round 2's root siblings are, as the
         code produces them, a mixture of [old child draft, residual draws] and [residual draws]; E[T] in round 2 is
         enumerated exactly and the Monte Carlo mean through the sampler must agree (|z| < 4); G3: also E[T_rest]
         within each stratum (recycled / residual root) against its exact value, and the V1e control per stratum;
    (ii-b) G3: E[T_rest | s_0] = 0 for every s_0 by exact enumeration when (s_1, s_2) follow q without s_0."""
    import torch
    sched, _ = import_stack()
    W, D, L = 3, 3, 7
    rows, stride = W ** (D - 1), W ** (D - 2)
    ST = OUT.setdefault("selftest", {})

    def dirichlet(V, alpha, n):
        return torch.distributions.Dirichlet(torch.full((V,), float(alpha))).sample((n,))

    def trunc(x, zeros):
        if zeros:
            x = x.clone()
            x[torch.randperm(x.shape[0])[:zeros]] = 0
            x = x / x.sum()
        return x

    def make(V, alpha, zeros=0, qzeros=0):
        root_p = trunc(dirichlet(V, alpha, 1)[0], zeros)
        child_p, chain_p = dirichlet(V, alpha, W), dirichlet(V, alpha, L)
        adv = torch.zeros(rows, L, V)
        for b in range(rows):
            adv[b, 0], adv[b, 1], adv[b, 2:] = root_p, child_p[b // W], chain_p[2:]
        dprob = torch.zeros(1, L, V)
        dprob[0, 1:] = dirichlet(V, alpha, L - 1)
        dprob[0, 1] = trunc(dprob[0, 1], qzeros)
        return adv, dprob

    def tree(V, sib, pads=False):
        child, chain = torch.randperm(V)[:W], torch.randint(0, V, (L - D,))
        if pads:
            chain[-2:] = -1
        dt = torch.full((rows, L), -1, dtype=torch.long)
        dt[:, 0] = 5
        for b in range(rows):
            dt[b, 1], dt[b, 2] = sib[b // W], child[b % W]
        dt[0, 3:] = chain
        return dt

    def scheme(q):   # W siblings drawn sequentially without replacement from q
        qq, out = q.double().clone(), []
        for _ in range(W):
            s = int(torch.multinomial(qq / qq.sum(), 1).item())
            out.append(s)
            qq[s] = 0
        return torch.tensor(out)

    def sampler(seed):
        s = sched.SJDPACSpeculativeSampler(generator=torch.Generator().manual_seed(seed))
        sched.setup_speculative_tree_buffers(s, W, D, "cpu")
        return s

    def tstat(xs):
        xs = [x for x in xs if math.isfinite(x)]
        n = len(xs)
        m = sum(xs) / n
        sd = (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5
        return m, m / max(1e-12, sd / n ** 0.5), sd / n ** 0.5

    def install(seed, **extra):
        sched.SJDPACSpeculativeSampler.__call__ = orig
        store = {"recs": [], "errors": 0, "ctrl_gen": torch.Generator().manual_seed(seed), "ctrl_k": 2,
                 "ctrl2_gen": torch.Generator().manual_seed(seed + 5000), "ctrl2_k": 2, **extra}
        install_wrapper(sched, store)
        return store

    torch.manual_seed(20261119)
    orig = sched.SJDPACSpeculativeSampler.__call__
    code_obj = orig.__code__

    # (i) shadow + replay == the sampler's frame at return
    store = install(1, frame_check=[])
    frames = []

    def local(frame, event, arg):
        if event == "return":
            fl = frame.f_locals
            dd = fl["d_tkns"].clamp_min(0).unsqueeze(-1)
            frames.append({"pt": fl["p"].gather(-1, dd).squeeze(-1).double(),
                           "qt": fl["q"].gather(-1, dd).squeeze(-1).double(),
                           "acceptance_map": fl["acceptance_map"].clone(), "rej_vector": fl["rej_vector"].clone()})
        return local

    def glob(frame, event, arg):
        return local if frame.f_code is code_obj else None

    mism = 0
    for trial in range(8):
        V = 40
        s = sampler(100 + trial)
        for _ in range(40):
            adv, dprob = make(V, [0.3, 1.0, 3.0][trial % 3], zeros=5 * (trial >= 3), qzeros=8 * (trial >= 5))
            sib = (scheme(dprob[0, 1]) if trial % 2 else torch.randint(0, V, (W,)) if trial >= 6
                   else torch.randperm(V)[:W])                    # trials 6-7: duplicates possible
            sys.settrace(glob)
            try:
                s(tree(V, sib, pads=trial >= 4), dprob, adv)
            finally:
                sys.settrace(None)
            fr, bx = frames[-1], store["frame_check"][-1]
            mism += sum(not torch.equal(fr[k], bx[k]) for k in fr)
    replay_bad = sum(1 for r in store["recs"] if r[41] != 1.0)
    ST["frame_check"] = {"calls": len(frames), "tensor_mismatches": mism, "replay_bad": replay_bad,
                         "record_errors": store["errors"], "records": len(store["recs"])}
    assert (len(frames) == 320 and mism == 0 and replay_bad == 0 and store["errors"] == 0
            and len(store["recs"]) == 320), ST["frame_check"]
    store = install(2, frame_left=30)                # the in-run frame check (field 46)
    s = sampler(150)
    for _ in range(40):
        adv, dprob = make(40, 1.0)
        s(tree(40, scheme(dprob[0, 1])), dprob, adv)
    f46 = [r[46] for r in store["recs"]]
    ST["frame_check"]["in_run"] = {"checked": sum(x != -1 for x in f46), "ok": sum(x == 1 for x in f46),
                                   "record_errors": store["errors"]}
    assert f46[:30] == [1.0] * 30 and f46[30:] == [-1.0] * 10 and store["errors"] == 0, ST["frame_check"]
    sched.SJDPACSpeculativeSampler.__call__ = orig

    # (ii) exact control identity by enumeration over sibling triples
    V = 10
    s = sampler(7)
    keys = ("T", "T0", "T1", "T2", "T_s0", "T_s0_0", "T_s0_1", "T_s0_2")
    worst, worst32, worst_eps, power = 0.0, 0.0, 0.0, []

    def enum_record(dt, dprob, adv, trip, eps=1e-20):
        p, q, d_tkns, _ = shadow(s, dt, dprob, adv)
        ext, rm, ext2, p0, rank = root_extras(s, p, q, adv, eps)
        rec = [0.0] * NREC
        a, lp, rk = root_fields(s, p, q, torch.tensor(trip), p0, rank)
        rec[0:3], rec[6:9], rec[16:19], rec[29:37], rec[47:52] = a, lp, rk, ext, ext2
        rec[45], rec[68] = rm, float((p[stride, 0].double() - q[stride, 0].double()).clamp_min(0).sum())
        return rec

    for trial in range(8):
        adv, dprob = make(V, [0.5, 1.0, 2.0, 0.5][trial % 4], zeros=3, qzeros=2 * (trial % 2))
        if trial < 4:                     # float64: the identity itself; float32 (as on the GPU): rounding only
            adv, dprob = adv.double(), dprob.double()       # renormalised: the identity assumes sum p = sum q = 1
            adv = adv / adv.sum(-1, keepdim=True)
            dprob[0, 1:] = dprob[0, 1:] / dprob[0, 1:].sum(-1, keepdim=True)
        dt0 = tree(V, torch.arange(W))
        for law_name in ("q", "p", "q_eps"):   # 'q' = the null without the code's 1e-20 residual epsilon (must be 0);
            # 'q_eps' = the null with it, as the code runs (reported: its size); 'p' = siblings from the target (!= 0)
            if law_name == "p" and trial >= 4:
                continue
            law = adv[0, 0].double() if law_name == "p" else dprob[0, 1].double()
            eps = 1e-20 if law_name == "q_eps" or trial >= 4 else 0.0
            tot = [0.0] * len(keys)
            for trip in itertools.permutations(range(V), W):
                qq, pi = law.clone(), 1.0
                for x in trip:
                    if qq[x] <= 0:
                        pi = 0.0
                        break
                    pi *= (qq[x] / qq.sum()).item()
                    qq[x] = 0
                if pi == 0.0:
                    continue
                dt = dt0.clone()
                for b in range(rows):
                    dt[b, 1] = trip[b // W]
                c = contrasts(enum_record(dt, dprob, adv, trip, eps))
                for j, key in enumerate(keys):
                    tot[j] += pi * c[key]
            if law_name == "q_eps":
                worst_eps = max(worst_eps, max(abs(x) for x in tot))
            elif law_name == "q":
                if trial < 4:
                    worst = max(worst, max(abs(x) for x in tot))
                else:
                    worst32 = max(worst32, max(abs(x) for x in tot))
            else:
                power.append([round(x, 5) for x in tot[:4]])
    ST["control_exact_max_abs_f64"] = worst
    ST["control_exact_max_abs_f32"] = worst32
    ST["control_exact_max_abs_with_code_eps"] = worst_eps
    ST["siblings_from_target_E_T"] = power
    assert worst < 1e-10 and worst32 < 1e-5 and worst_eps < 1e-5, f"control identity fails: {worst}, {worst32}, {worst_eps}"

    # (ii-b) G3: the per-s_0 identity behind the stratified test. For every s_0 with q(s_0) > 0, (s_1, s_2) drawn
    # without replacement from q with s_0 removed give E[T_rest | s_0] = 0 (and the band versions), by exact
    # enumeration (float64 < 1e-10), also with truncated/disjoint supports, s_0 outside q's support and p(s_0) = 0
    keys2 = ("T_rest", "T_rest_0", "T_rest_1", "T_rest_2", "E")
    worst_s0, n_s0 = 0.0, 0
    for trial in range(6):
        adv, dprob = make(V, [0.5, 1.0, 2.0][trial % 3], zeros=3 * (trial >= 2), qzeros=3 * (trial >= 4))
        adv, dprob = adv.double(), dprob.double()
        adv = adv / adv.sum(-1, keepdim=True)
        dprob[0, 1:] = dprob[0, 1:] / dprob[0, 1:].sum(-1, keepdim=True)
        dt0 = tree(V, torch.arange(W))
        qv = dprob[0, 1]
        for s0 in range(V):
            qq0 = qv.clone(); qq0[s0] = 0
            if int((qq0 > 0).sum()) < W - 1:
                continue
            tot = [0.0] * len(keys2)
            for pair in itertools.permutations([x for x in range(V) if x != s0], W - 1):
                qq, pi = qq0.clone(), 1.0
                for x in pair:
                    if qq[x] <= 0:
                        pi = 0.0
                        break
                    pi *= (qq[x] / qq.sum()).item()
                    qq[x] = 0
                if pi == 0.0:
                    continue
                trip = (s0,) + pair
                dt = dt0.clone()
                for b_ in range(rows):
                    dt[b_, 1] = trip[b_ // W]
                c = contrasts(enum_record(dt, dprob, adv, trip, 0.0))
                for j, key in enumerate(keys2):
                    tot[j] += pi * c[key]
            worst_s0 = max(worst_s0, max(abs(x) for x in tot))
            n_s0 += 1
    ST["per_s0_identity"] = {"max_abs_f64": worst_s0, "s0_cases": n_s0}
    assert worst_s0 < 1e-10 and n_s0 >= 40, ST["per_s0_identity"]

    # (iii) Monte Carlo through the verbatim sampler, with calibration and the in-situ control
    mc = []
    configs = [(1.0, 0, 0, "null"), (0.3, 5, 0, "null"), (3.0, 0, 0, "null"), (1.0, 10, 12, "null"),
               (1.0, 0, 0, "dup")]
    for trial, (alpha, zeros, qzeros, kind) in enumerate(configs):
        V = 40
        store = install(3 + trial)
        s = sampler(300 + trial)
        adv, dprob = make(V, alpha, zeros, qzeros)
        for _ in range(1500):
            sib = scheme(dprob[0, 1]) if kind == "null" else torch.multinomial(dprob[0, 1], W, replacement=True)
            s(tree(V, sib), dprob, adv)
        sched.SJDPACSpeculativeSampler.__call__ = orig
        recs = store["recs"]
        cs = [contrasts(r) for r in recs]
        _, tT, _ = tstat([c["T"] for c in cs])
        _, t1, _ = tstat([c["T_s0"] for c in cs])
        _, tctl, _ = tstat([r[54] for r in recs])
        _, tctl2, _ = tstat([r[64] for r in recs])
        _, tE, _ = tstat([c["E"] for c in cs])
        _, tE2, _ = tstat([r[69] for r in recs])
        cal = calibration(recs, cs)
        zc = []
        for cat in range(-1, W):
            obs, exp, var = 0.0, 0.0, 0.0
            for r in recs:
                code, _, rej = laws(list(r[0:3]), list(r[3:6]))
                pr = rej if cat == -1 else code[cat]
                obs += float(int(r[14]) == cat)
                exp += pr
                var += pr * (1 - pr)
            zc.append(round((obs - exp) / max(1e-9, var ** 0.5), 2))
        bad = sum(1 for r in recs if r[41] != 1.0)
        mc.append({"alpha": alpha, "zeros": zeros, "qzeros": qzeros, "kind": kind, "t_T": round(tT, 2),
                   "t_T_s0": round(t1, 2), "t_ctrl": round(tctl, 2), "t_ctrl2": round(tctl2, 2), "t_E": round(tE, 2), "t_E_ctrl2": round(tE2, 2), "t_cal": {k: round(v, 2) for k, v in cal.items()},
                   "z_commit": zc, "replay_bad": bad, "record_errors": store["errors"], "records": len(recs)})
        ok = (max(abs(x) for x in cal.values()) < 4 and max(abs(z) for z in zc) < 4 and abs(tctl) < 4 and abs(tctl2) < 4 and abs(tE2) < 4 and bad == 0
              and store["errors"] == 0 and len(recs) == 1500)
        if kind == "null":
            ok = ok and abs(tT) < 4 and abs(t1) < 4 and abs(tE) < 4
        assert ok, mc[-1]
    ST["control_mc"] = mc

    # (v) point-mass root (forced newline): p = q = delta_x and s_0 = x; residual rows are 0/0 = NaN in the sampler,
    # P(all rejected) = 0, so every contrast must be finite and T = 0 exactly
    V = 40
    store = install(11, frame_left=20)
    s = sampler(500)
    pm = []
    for _ in range(20):
        adv, dprob = make(V, 1.0)
        x = int(torch.randint(0, V, (1,)))
        adv[:, 0] = 0
        adv[:, 0, x] = 1
        dprob[0, 1] = 0
        dprob[0, 1, x] = 1
        s(tree(V, torch.tensor([x, (x + 1) % V, (x + 2) % V])), dprob, adv)
        c = contrasts(store["recs"][-1])
        pm.append(max(abs(c[k]) for k in ("T", "T_s0", "T_rest", "T0", "T1", "T2", "U")))
    sched.SJDPACSpeculativeSampler.__call__ = orig
    f46 = [r[46] for r in store["recs"]]
    ST["point_mass"] = {"max_abs_contrast": max(pm), "records": len(store["recs"]), "record_errors": store["errors"],
                        "frame_ok": sum(x == 1 for x in f46)}
    assert (max(pm) == 0.0 and len(store["recs"]) == 20 and store["errors"] == 0 and f46 == [1.0] * 20), ST["point_mass"]

    # (iv) defect toy with an exactly enumerated answer
    # torch.multinomial without replacement fills missing draws with zero-probability tokens (lowest index first)
    # when a residual row has fewer than W positive entries; the instance is redrawn until both residual rows have
    # at least W + 1, so the enumeration below is the code's exact law
    V = 10
    s = sampler(400)
    for _ in range(200):
        adv, dprob = make(V, 1.0)
        sib1 = torch.randperm(V)[:W]
        root_p = adv[0, 0].clone()
        root_p[sib1] = 0
        root_p = root_p / root_p.sum()                # every round-1 root sibling has p = 0: all rejected surely
        adv[:, 0] = root_p
        dt1 = tree(V, sib1)
        c0 = int(dt1[0, 2])                           # child 0 of sibling 0: the old draft at the next position
        p, q, d1, _ = shadow(s, dt1, dprob, adv)
        q[1:, D - 1] = 0
        a_c0 = node_acc(p[0, 1, c0].item(), q[0, 1, c0].item())
        rb = int(s.last_siblings[0, 1])
        Ra0, Rb0 = (p[0, 1] - q[0, 1]).clamp_min(0), (p[rb, 1] - q[rb, 1]).clamp_min(0)
        if int((Ra0 > 0).sum()) > W and int((Rb0 > 0).sum()) > W and 0.25 < a_c0 < 0.75:
            break
    Ra = Ra0.clone(); Ra[0] += 1e-20; Ra = Ra.double() / Ra.double().sum()
    Rb = Rb0.clone(); Rb[0] += 1e-20; Rb = Rb.double() / Rb.double().sum()
    q2 = p[0, 1].clone()                              # recorded proposal for round 2 (first-sibling row, L216-220)
    mix = dirichlet(V, 1.0, 1)[0]
    p2 = 0.5 * adv[0, 1] + 0.5 * mix                  # round-2 root target (differs from the recorded q)
    adv2 = adv.clone()
    adv2[:, 0] = p2
    dprob2 = dprob.clone()
    dprob2[0, 1] = q2

    def wor(law, first=None):
        """Ordered triples (prob) as torch.multinomial(law, W) draws them; first = a fixed sibling 0, then W-1 draws."""
        n = W - (first is not None)
        for trip in itertools.permutations(range(V), n):
            qq, pi = law.clone(), 1.0
            for x in trip:
                if qq[x] <= 0:
                    pi = 0.0
                    break
                pi *= (qq[x] / qq.sum()).item()
                qq[x] = 0
            if pi > 0:
                yield ((first,) + trip if first is not None else trip), pi

    s2 = sampler(401)
    exact = 0.0
    ex_rest = {}                                     # G3: exact E[T_rest] within each stratum (1 recycled, 0 residual)
    for flag, weight, gen in ((1, a_c0, wor(Ra, c0)), (0, 1 - a_c0, wor(Rb))):
        if weight <= 0:
            continue
        er = ee = 0.0
        for trip, pi in gen:
            dt2 = tree(V, torch.tensor(trip))
            c = contrasts(enum_record(dt2, dprob2, adv2, trip))
            exact += weight * pi * c["T"]
            er += pi * c["T_rest"]; ee += pi * c["E"]
        ex_rest[flag] = er; ex_rest[flag + 10] = ee
    store = install(9)
    T2, by = [], {0: [], 1: []}
    ctl2, byE = {0: [], 1: []}, {0: [], 1: []}
    for _ in range(3000):
        store.pop("prev", None)
        r1 = s(dt1.clone(), dprob, adv)
        assert int(r1[0]) == 1 and torch.equal(r1[3][0, 1], q2), "toy round 1 not as constructed"
        s2(tree(V, r1[2][:, 1]), dprob2, adv2)
        rec2 = store["recs"][-1]
        c = contrasts(rec2)
        T2.append(c["T"])
        flag = int(rec2[28])
        assert flag in (0, 1), "toy stratum flag unknown"
        by[flag].append(c["T_rest"])
        byE[flag].append(c["E"])
        ctl2[flag].append(rec2[64])
    sched.SJDPACSpeculativeSampler.__call__ = orig
    m, t, se = tstat(T2)
    z = (m - exact) / max(1e-12, se)
    ST["defect_toy"] = {"exact_E_T": round(exact, 6), "mc_mean_T": round(m, 6), "mc_se": round(se, 6),
                        "z_vs_exact": round(z, 2), "a_c0": round(a_c0, 4), "n": len(T2),
                        "record_errors": store["errors"]}
    strat = {}
    for flag in (0, 1):
        mm, _, ss = tstat(by[flag])
        _, tc2, _ = tstat(ctl2[flag])
        mE, _, sE = tstat(byE[flag])
        strat[flag] = {"n": len(by[flag]), "exact_E_T_rest": round(ex_rest[flag], 6), "mc": round(mm, 6),
                       "se": round(ss, 6), "z_vs_exact": round((mm - ex_rest[flag]) / max(1e-12, ss), 2),
                       "t_ctrl2": round(tc2, 2), "exact_E_E": round(ex_rest[flag + 10], 6),
                       "z_E_vs_exact": round((mE - ex_rest[flag + 10]) / max(1e-12, sE), 2)}
    # D = recycled minus residual root, against its exact value (independent strata draws: SEs add in quadrature)
    sD = math.hypot(strat[1]["se"], strat[0]["se"])
    exD = ex_rest[1] - ex_rest[0]
    strat["D"] = {"exact": round(exD, 6), "mc": round(strat[1]["mc"] - strat[0]["mc"], 6), "se": round(sD, 6),
                  "z_vs_exact": round((strat[1]["mc"] - strat[0]["mc"] - exD) / max(1e-12, sD), 2)}
    ST["defect_toy"]["by_stratum"] = strat
    assert abs(z) < 4 and store["errors"] == 0 and abs(exact) > 4 * se, ST["defect_toy"]
    assert all(abs(strat[f]["z_vs_exact"]) < 4 and abs(strat[f]["z_E_vs_exact"]) < 4 and abs(strat[f]["t_ctrl2"]) < 4
               and strat[f]["n"] > 300 for f in (0, 1)), strat
    assert abs(strat["D"]["z_vs_exact"]) < 4 and abs(exD) > 4 * sD, strat          # positive control on D itself

    # (vi) G4 fix toy: the same two-round instance with the fix applied to round 1's returned tensors. Sibling 0 stays
    # the code's (c0 if its old coin passed, else the first residual draw); siblings 1-2 follow q2 without s_0, so
    # E[T_rest] and E[E] are exactly 0 in each stratum (float32 inputs: < 1e-6; in this instance the recycled stratum
    # is identically 0, as in G3's toy, so the residual-root stratum carries the test). Also: the fixed pairs follow that law (chi-square), every
    # returned residual column is redrawn, siblings are distinct, and the live handoff carries the fixed siblings.
    def wor_ex(law, first):
        for pair in itertools.permutations(range(V), W - 1):
            qq, pi = law.double().clone(), 1.0
            qq[first] = 0
            for x in pair:
                if qq[x] <= 0:
                    pi = 0.0
                    break
                pi *= (qq[x] / qq.sum()).item()
                qq[x] = 0
            if pi > 0:
                yield (first,) + pair, pi

    fx = {}
    for flag in (1, 0):
        s0law = {c0: 1.0} if flag == 1 else {x: float(Rb[x]) for x in range(V) if Rb[x] > 0}
        er = ee = tot = 0.0
        for s0, w0 in s0law.items():
            for trip, pi in wor_ex(q2, s0):
                c = contrasts(enum_record(tree(V, torch.tensor(trip)), dprob2, adv2, trip))
                er += w0 * pi * c["T_rest"]; ee += w0 * pi * c["E"]; tot += w0 * pi
        fx[flag] = (er, ee, tot)
    store = install(13, fix=True, fix_gen=torch.Generator().manual_seed(17))
    byF, byFE, pairs, fixcols, hand = {0: [], 1: []}, {0: [], 1: []}, {}, [], []
    for _ in range(3000):
        store.pop("prev", None)
        r1 = s(dt1.clone(), dprob, adv)
        assert int(r1[0]) == 1 and torch.equal(r1[3][0, 1], q2), "fix toy round 1 not as constructed"
        s2(tree(V, r1[2][:, 1]), dprob2, adv2)
        rec1, rec2 = store["recs"][-2], store["recs"][-1]
        fixcols.append(rec1[70] + 100 * rec1[71])
        hand.append(rec2[42])
        flag = int(rec2[28])
        c = contrasts(rec2)
        byF[flag].append(c["T_rest"]); byFE[flag].append(c["E"])
        sib = tuple(int(x) for x in rec2[22:25])
        assert len(set(sib)) == W, ("fixed siblings not distinct", sib)
        if flag == 1:
            assert sib[0] == c0
            pairs[sib[1:]] = pairs.get(sib[1:], 0) + 1
    sched.SJDPACSpeculativeSampler.__call__ = orig
    assert store["errors"] == 0, "fix toy record errors"
    # matched RNG: the fix changes only rows 1..W-1 of columns 1..res_len-1 of the returned tokens
    pres_bad = 0
    for k in range(200):
        g = torch.Generator().manual_seed(4000 + k)
        sA = sampler(402); sA.generator = g
        rA = orig(sA, dt1.clone(), dprob, adv)
        rB = (rA[0], rA[1], rA[2].clone(), rA[3].clone())
        info = apply_fix(rB, W, torch.Generator().manual_seed(9000 + k))
        res_len = (rA[2].shape[1] - 1) - (int(rA[0]) - 1)
        mask = torch.zeros_like(rA[2], dtype=torch.bool)
        mask[1:, 1:res_len] = True
        pres_bad += int(not (torch.equal(rA[2][~mask], rB[2][~mask]) and torch.equal(rA[3], rB[3])
                             and info[0] + info[1] == res_len - 1))
    # impossible fixed pairs (q2 = 0, or equal to s_0) and the residual-root pair law given its most frequent s_0
    allt = []
    store = install(14, fix=True, fix_gen=torch.Generator().manual_seed(18))
    for _ in range(3000):
        store.pop("prev", None)
        r1 = s(dt1.clone(), dprob, adv)
        s2(tree(V, r1[2][:, 1]), dprob2, adv2)
        rec2 = store["recs"][-1]
        allt.append((int(rec2[28]), tuple(int(x) for x in rec2[22:25])))
    sched.SJDPACSpeculativeSampler.__call__ = orig
    impossible = sum(1 for _, t in allt if any(float(q2[x]) <= 0 for x in t[1:]) or t[0] in t[1:])
    res0 = [t for f_, t in allt if f_ == 0]
    top = max(set(t[0] for t in res0), key=lambda x: sum(1 for t in res0 if t[0] == x))
    cnt0 = {}
    for t in res0:
        if t[0] == top:
            cnt0[t[1:]] = cnt0.get(t[1:], 0) + 1
    law0 = {trip[1:]: pi for trip, pi in wor_ex(q2, top)}
    n0 = sum(cnt0.values())
    big0 = [k for k, v in law0.items() if v * n0 >= 5]
    cells0 = [(cnt0.get(k, 0), law0[k] * n0) for k in big0] + [(n0 - sum(cnt0.get(k, 0) for k in big0),
                                                                 n0 * (1 - sum(law0[k] for k in big0)))]
    cells0 = [(o, e) for o, e in cells0 if e > 0]
    chi0 = sum((o - e) ** 2 / e for o, e in cells0)
    df0 = len(cells0) - 1
    z0 = ((chi0 / df0) ** (1 / 3) - (1 - 2 / (9 * df0))) / math.sqrt(2 / (9 * df0))
    p0chi = 0.5 * math.erfc(z0 / math.sqrt(2))
    law1 = {trip[1:]: pi for trip, pi in wor_ex(q2, c0)}
    n1 = sum(pairs.values())
    big = [k for k, v in law1.items() if v * n1 >= 5]
    obs = [pairs.get(k, 0) for k in big] + [n1 - sum(pairs.get(k, 0) for k in big)]
    exp_ = [law1[k] * n1 for k in big] + [n1 * (1 - sum(law1[k] for k in big))]
    cells = [(o, e) for o, e in zip(obs, exp_) if e > 0]
    chi2 = sum((o - e) ** 2 / e for o, e in cells)
    dfc = len(cells) - 1
    zwh = ((chi2 / dfc) ** (1 / 3) - (1 - 2 / (9 * dfc))) / math.sqrt(2 / (9 * dfc))
    pchi = 0.5 * math.erfc(zwh / math.sqrt(2))
    fxs = {"exact_T_rest": {f: fx[f][0] for f in (0, 1)}, "exact_E": {f: fx[f][1] for f in (0, 1)},
           "exact_mass": {f: fx[f][2] for f in (0, 1)}, "pairs_chi2": round(chi2, 2), "pairs_df": dfc, "pairs_p": pchi,
           "fixed_columns": sorted(set(fixcols)), "handoff_ok": sum(h == 1 for h in hand), "n": len(hand),
           "record_errors": store["errors"], "preservation_bad": pres_bad, "impossible_pairs": impossible,
           "residual_root_pairs": {"s0": top, "n": n0, "chi2": round(chi0, 2), "df": df0, "p": p0chi}}
    for f in (0, 1):
        mm, tt, ss = tstat(byF[f])
        mE, tE, sE = tstat(byFE[f])
        fxs[f"mc_{f}"] = {"n": len(byF[f]), "T_rest": round(mm, 6), "t": round(tt, 2), "E": round(mE, 6), "tE": round(tE, 2)}
    ST["fix_toy"] = fxs
    # float32 toy inputs (as G3's f32 control identity, 1.1e-7 per term): exact zero to 1e-6
    assert all(abs(fx[f][0]) < 1e-6 and abs(fx[f][1]) < 1e-6 and abs(fx[f][2] - 1) < 1e-9 for f in (0, 1)), fxs
    assert all(abs(fxs[f"mc_{f}"]["t"]) < 4 and abs(fxs[f"mc_{f}"]["tE"]) < 4 and fxs[f"mc_{f}"]["n"] > 300
               for f in (0, 1)), fxs
    assert pchi > 0.001 and fxs["fixed_columns"] == [5.0] and fxs["handoff_ok"] == 3000, fxs
    assert pres_bad == 0 and impossible == 0 and n0 > 100 and p0chi > 0.001 and store["errors"] == 0, fxs
    log("selftest", ST)


@stage("fetch_weights")
def fetch_weights():
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL_ID, revision=MODEL_REV)


@stage("load")
def load(model_dir):
    import torch
    sched, FlexARInferenceSolver = import_stack()
    solver = FlexARInferenceSolver(model_path=model_dir, precision="bf16", target_size=768, device="cuda:0",
                                   tokenizer=model_dir)
    solver.item_processor.decode_image = lambda tokens: None
    S = SETTINGS
    solver = sched.renew_pipeline_sampler(
        solver, jacobi_loop_interval_l=1, jacobi_loop_interval_r=(768 // 16) ** 2 + 768 // 16 - 10,
        max_num_new_tokens=S["max_num_new_tokens"], tree_width=S["tree_width"], tree_depth=S["tree_depth"],
        guidance_scale=S["guidance_scale"], seed=1, do_cfg=True, image_top_k=S["image_top_k"],
        text_top_k=S["text_top_k"])
    store = {"recs": [], "errors": 0}
    install_wrapper(sched, store)
    fwd = [0]
    solver.model.register_forward_pre_hook(lambda *a: fwd.__setitem__(0, fwd[0] + 1))
    cap = {}
    orig_gen = solver.model.generate

    def gen(*a, **k):
        cap["prompt_len"] = int(a[0].shape[1])
        r = orig_gen(*a, **k)
        cap["ids"] = r[0].tolist()
        return r

    solver.model.generate = gen
    OUT["load_mem_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
    return solver, store, fwd, cap


def run_image(i, prompt, solver, store, fwd, cap):
    import torch
    t = time.time()
    seed = LOOKS[LOOK][1](i)
    rec = {"i": i, "row": ROWS[i], "seed": seed}
    try:
        solver.model.seed = seed
        store["recs"] = []; store["errors"] = 0; store["calls"] = 0; fwd[0] = 0; cap.clear()
        for k in ("next_recycled", "next_pad", "prev", "prev_pq"):
            store.pop(k, None)
        store["ctrl_gen"] = torch.Generator(device="cuda").manual_seed(770000 + seed)
        store["ctrl2_gen"] = torch.Generator(device="cuda").manual_seed(880000 + seed)
        store["fix"] = True
        store["fix_gen"] = torch.Generator(device="cuda").manual_seed(990000 + seed)
        store["frame_left"] = FRAME_ROUNDS if LOOK != "diag" else 10 ** 6
        torch.cuda.reset_peak_memory_stats()
        solver.generate(images=[], qas=[[TEMPLATE + prompt, None]], max_gen_len=8192, temperature=1.0,
                        logits_processor=solver.create_logits_processor(cfg=SETTINGS["guidance_scale"],
                                                                        image_top_k=SETTINGS["image_top_k"]))
        ids = cap["ids"]
        rec.update(ok=True, s=round(time.time() - t, 1), forwards=fwd[0], rounds=len(store["recs"]), calls=store["calls"],
                   record_errors=store["errors"], tokens=len(ids), has_eoss=8196 in ids,
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), recs=pack(store["recs"]), ids=ids, prompt_len=cap.get("prompt_len"), dtype=store.get("dtype"))
    except Exception:
        rec.update(ok=False, s=round(time.time() - t, 1))
        OUT["errors"].append(f"image {i}: {traceback.format_exc()[-2000:]}")
    print("RESULT_IMG " + json.dumps(rec), flush=True)
    OUT["images"].append({k: v for k, v in rec.items() if k not in ("recs", "ids")})
    log("image", i, {k: v for k, v in rec.items() if k not in ("recs", "ids")})


def main():
    if RUN_STATUS == "DONE":
        print("run-once guard: DONE; results committed in research/q38_deadline_admission/sjdpac/results/ (g4_*). Not re-running.")
        return
    print("run-once guard: OK to run", flush=True)
    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(900 if MODE == "cpu" else 9000)
    env(); install(); prompts = fetch_code(); d = fetch_tokenizer(); selftest()
    if MODE == "gpu":
        assert LOOK in LOOKS, LOOK
        d = fetch_weights()
        solver, store, fwd, cap = load(d)
        for i in LOOKS[LOOK][0]:
            run_image(i, prompts[i], solver, store, fwd, cap)
    emit()


if __name__ == "__main__":
    main()
