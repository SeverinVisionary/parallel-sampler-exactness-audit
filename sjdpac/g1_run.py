#!/usr/bin/env python3
"""Q38 SJD-PAC G1: per-round selection bias on Lumina-mGPT-7B-768 (PREREG_G1.md). Runs on a fresh Colab VM via
`colab run`. Output: one `RESULT_IMG {...}` line per finished image and one final `RESULT_JSON {...}` line.

  python g1_run.py cpu            code path + selftest of the closed form against the authors' sampler (no model)
  python g1_run.py gpu SHARD      SHARD in a|b (main set, 24 images each) or c|d (the one allowed extension)

The authors' code is unmodified (pins as in g0_smoke.py). The sampler call is wrapped: before the call the root
target probabilities of the three first-layer siblings are read; at the call's return its local tensors p, q, d_tkns
are read with sys.settrace (no line of the sampler changes; only small CPU copies are kept, then gc runs). From them every round's node acceptance probabilities
are computed exactly, and stored compactly per round (17 float32), so the analysis can be redone from inputs.
Run-once: RUN_STATUS is flipped to DONE after the results are committed; a DONE script exits immediately.
"""
RUN_STATUS = "DONE"  # 2026-11-18: look 1 PASS, results committed

import base64, gc, hashlib, itertools, json, math, os, shutil, signal, subprocess, sys, time, traceback, zlib

T0 = time.time()
MODE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
SHARD = sys.argv[2] if len(sys.argv) > 2 else None
OUT = {"mode": MODE, "shard": SHARD, "stages": {}, "errors": [], "images": []}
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
        1247, 494, 774, 955, 847, 1095, 58, 569, 807, 190, 1047, 387, 116, 706]
SHARDS = {"a": range(0, 24), "b": range(24, 48), "c": range(48, 72), "d": range(72, 96)}
ROOT = "/content/sjdpac" if os.path.isdir("/content") else os.path.abspath("sjdpac_run")
TEMPLATE = "Generate an image of 768x768 according to the following prompt:\n"
SETTINGS = dict(max_num_new_tokens=64, tree_width=3, tree_depth=3, guidance_scale=3.0, image_top_k=2000,
                text_top_k=10, target_size=768)
# per-round record (float32), 29 fields:
#   0-2 a_k | 3-5 h_k | 6-8 log p0(s_k) (floor -69) | 9-11 p0(s_k) | 12 a1 of row 0 | 13 expected chain extra |
#   14 k_star (code's committed sibling, -1 = residual) | 15 acc_len | 16-18 rank of s_k under p0 (0 = mode) |
#   19-21 realised acceptance of sibling k's node (the code's own coin) | 22-24 sibling token ids |
#   25-27 q_root(s_k) as passed in draft_prob | 28 sibling 0 recycled flag (from the previous round: -1 unknown)
NREC = 29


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


def install_wrapper(sched, store):
    """Wrap SJDPACSpeculativeSampler.__call__ without changing its lines; append one record per round to store."""
    orig = sched.SJDPACSpeculativeSampler.__call__
    code_obj = orig.__code__

    def wrapped(self, draft_tokens, draft_prob, advanced_prob):
        sib = draft_tokens[:: self.tree_width ** (self.tree_depth - 2), 1].clone()   # rows 0, W, 2W: sibling tokens
        root = advanced_prob[0, 0]
        vals = root[sib.clamp_min(0)]
        p_root_sib = vals.double().cpu().tolist()                                    # before the call mutates it
        ranks = (root.unsqueeze(0) > vals.unsqueeze(1)).sum(1).cpu().tolist()
        q_root_sib = draft_prob[0, 1, sib.clamp_min(0)].double().cpu().tolist()
        sib_ids = sib.cpu().tolist()
        if "dtype" not in store:
            store["dtype"] = [str(advanced_prob.dtype), str(draft_prob.dtype)]
        box = {}

        def local(frame, event, arg):
            if event == "return":
                # copy only small CPU values: holding p, q (~0.15 GB each) leaked them every round on the L4
                # (G1 shard a OOM; results/g1_diag.log), so nothing from the frame is kept past this point
                fl = frame.f_locals
                dd = fl["d_tkns"].clamp_min(0).unsqueeze(-1)
                box["pt"] = fl["p"].gather(-1, dd).squeeze(-1).double().cpu()
                box["qt"] = fl["q"].gather(-1, dd).squeeze(-1).double().cpu()
                box["acceptance_map"] = fl["acceptance_map"].detach().cpu().clone()
                box["rej_vector"] = fl["rej_vector"].detach().cpu().clone()
                del fl, dd
                frame.f_trace = None
                return None
            return local

        def glob(frame, event, arg):
            if frame.f_code is code_obj:
                frame.f_trace_lines = False   # only the return event is needed; line events made it 3.2x slower
                return local
            return None

        prev = sys.gettrace()
        sys.settrace(glob)
        try:
            r = orig(self, draft_tokens, draft_prob, advanced_prob)
        finally:
            sys.settrace(prev)
            if advanced_prob.is_cuda:   # GPU only: a per-call collect pushed the 32k-call CPU selftest past its cap
                gc.collect()
        try:
            store["recs"].append(round_record(self.tree_width, self.tree_depth, p_root_sib, ranks, sib_ids,
                                              q_root_sib, store.get("next_recycled", -1), box, r))
            rv = box["rej_vector"]
            store["next_recycled"] = float(not bool(rv[1])) if rv.numel() > 1 else -1.0
        except Exception:
            store["errors"] += 1
            if store["errors"] <= 3:
                OUT["errors"].append("round_record: " + traceback.format_exc()[-1500:])
        return r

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
    assert random.Random(20261118).sample(range(len(rows)), 96) == ROWS, "prompt sample mismatch"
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
    """Synthetic trees through the verbatim sampler (CPU): the realised commit frequencies of the code must match
    the closed form code law, and the mean accepted length its closed form (|z| < 4 everywhere)."""
    import torch
    sched, _ = import_stack()
    W, D, L, V = 3, 3, 7, 40
    rows = W ** (D - 1)
    worst = 0.0
    for trial in range(8):
        g = torch.Generator().manual_seed(1000 + trial)
        dir_ = lambda n, alpha: torch.distributions.Dirichlet(torch.full((V,), alpha)).sample((n,))
        torch.manual_seed(1000 + trial)
        alpha = [0.3, 1.0, 3.0][trial % 3]
        sib = torch.randperm(V, generator=g)[:W] + 0
        child = torch.randperm(V, generator=g)[:W] + 0
        chain = torch.randint(0, V, (L - D,), generator=g)
        dt = torch.full((rows, L), -1, dtype=torch.long)
        dt[:, 0] = 5
        for b in range(rows):
            dt[b, 1], dt[b, 2] = sib[b // W], child[b % W]
        dt[0, 3:] = chain
        root_p = dir_(1, alpha)[0]
        child_p = dir_(W, alpha)          # law of col 2 given sibling k
        chain_p = dir_(L, alpha)
        adv = torch.zeros(rows, L, V)
        for b in range(rows):
            adv[b, 0] = root_p
            adv[b, 1] = child_p[b // W]
            adv[b, 2:] = chain_p[2:]
        dprob = torch.zeros(1, L, V)
        dprob[0, 1:] = dir_(L - 1, alpha)
        if trial >= 3:  # adversarial: proposal favours sibling 0, target favours 1 and 2, only sibling 1 has likely children
            rp = 0.4 * root_p; rp[sib] += 0.2
            cp = 0.9 * child_p[1]; cp[child] += 0.1 / W                      # sibling 1: children accepted sometimes
            c0 = child_p[0].clone(); c0[child] = 0; c0 = c0 / c0.sum()         # sibling 0: impossible children
            for b in range(rows):
                adv[b, 0] = rp
                if b // W == 1:
                    adv[b, 1] = cp
                if b // W == 0:
                    adv[b, 1] = c0
            dq = 0.2 * dprob[0, 1]; dq[sib[0]] += 0.6; dq[sib[1]] += 0.1; dq[sib[2]] += 0.1
            dprob[0, 1] = dq
        s = sched.SJDPACSpeculativeSampler()
        sched.setup_speculative_tree_buffers(s, W, D, "cpu")
        store = {"recs": [], "errors": 0}
        orig = install_wrapper(sched, store)
        N = 4000
        cnt = [0] * (W + 1)
        lens = 0.0
        accn = [0.0] * W
        for _ in range(N):
            r = s(dt.clone(), dprob.clone(), adv.clone() + (1e-12 if trial < 3 else 0.0))
            rec = store["recs"][-1]
            cnt[int(rec[14]) + 1] += 1
            assert len(rec) == NREC
            lens += rec[15]
            for k in range(W):
                accn[k] += rec[19 + k]
        sched.SJDPACSpeculativeSampler.__call__ = orig
        rec = store["recs"][-1]
        a, h, a1_00, extra = rec[0:3], rec[3:6], rec[12], rec[13]
        code, gated, rej = laws(a, h)
        e_code, _ = expected_len(a, h, a1_00, extra)
        probs = [rej] + code
        zs = [(cnt[j] - N * pr) / max(1e-9, (N * pr * (1 - pr)) ** 0.5) for j, pr in enumerate(probs)]
        all_lens = [x[15] for x in store["recs"]]
        m = sum(all_lens) / N
        sd = (sum((x - m) ** 2 for x in all_lens) / (N - 1)) ** 0.5
        zl = (m - e_code) / max(1e-9, sd / N ** 0.5)
        za = [(accn[k] - N * a[k]) / max(1e-9, (N * a[k] * (1 - a[k])) ** 0.5) for k in range(W)]
        worst = max(worst, max(abs(z) for z in zs), abs(zl), max(abs(z) for z in za))
        OUT.setdefault("selftest", []).append({"alpha": alpha, "z_commit": [round(z, 2) for z in zs],
                                               "z_len": round(zl, 2), "z_node": [round(z, 2) for z in za], "tv_code_gated": round(0.5 * sum(abs(c - g) for c, g in zip(code, gated)), 4),
                                               "record_errors": store["errors"]})
    assert worst < 4, f"closed form disagrees with the sampler (max |z| = {worst:.2f})"
    OUT["selftest_max_abs_z"] = round(worst, 2)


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
    rec = {"i": i, "row": ROWS[i], "seed": 1 + i}
    try:
        solver.model.seed = 1 + i
        store["recs"] = []; store["errors"] = 0; store.pop("next_recycled", None); fwd[0] = 0; cap.clear()
        torch.cuda.reset_peak_memory_stats()
        solver.generate(images=[], qas=[[TEMPLATE + prompt, None]], max_gen_len=8192, temperature=1.0,
                        logits_processor=solver.create_logits_processor(cfg=SETTINGS["guidance_scale"],
                                                                        image_top_k=SETTINGS["image_top_k"]))
        ids = cap["ids"]
        rec.update(ok=True, s=round(time.time() - t, 1), forwards=fwd[0], rounds=len(store["recs"]),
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
        print("run-once guard: DONE; results committed in research/q38_deadline_admission/sjdpac/results/. Not re-running.")
        return
    print("run-once guard: OK to run", flush=True)
    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(900 if MODE == "cpu" else 9000)
    env(); install(); prompts = fetch_code(); d = fetch_tokenizer(); selftest()
    if MODE == "gpu":
        assert SHARD in SHARDS, SHARD
        d = fetch_weights()
        solver, store, fwd, cap = load(d)
        for i in SHARDS[SHARD]:
            run_image(i, prompts[i], solver, store, fwd, cap)
    emit()


if __name__ == "__main__":
    main()
