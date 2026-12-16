#!/usr/bin/env python3
"""Exactness audit, SCD maximal coupling Tier 1 (PREREG_SCD1.md): per-round first-token contrast on Lumina-mGPT-7B-768
with the released SCD-MC sampler (junhyukso/SCD @7322379d, lumina1/scheduler/jacobi_iteration_lumina_mgpt_SCDMC.py,
unmodified) and, in shard f, the one-line fix (L293 stores advanced_prob). Runs on a fresh Colab VM via `colab run`.

  python scd1_run.py cpu            code path + selftest (toy driver through the wrapper, all three arms)
  python scd1_run.py gpu SHARD      a|b: code arm, items 48k..48k+47, seeds 40001+i; f: fix arm, items 0..47,
                                    seeds 41001+i; diag: 2 images (never analysed)

Per sampler call (one Jacobi round) the wrapper records, before the call, the target row p of slot 0, the recorded
proposal q of input index 1 and the draft d there, and computes in closed form
    T = a f(d) + (1 - a) E_R[f] - E_p[f],   f = max(log p, -30), a = min(1, p(d)/q(d)), R = (p - q)+,
which has conditional mean 0 whenever d follows q given the history. One-hot q (random drafts) gives T = 0 exactly.
The in-situ control T* redraws d from q (own generator). Output: RESULT_IMG lines and one RESULT_JSON line.
Run-once: RUN_STATUS is flipped to DONE after the results are committed; a DONE script exits immediately.
"""
RUN_STATUS = "DONE"

import base64, hashlib, json, math, os, random, shutil, signal, subprocess, sys, time, traceback, zlib

T0 = time.time()
MODE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
LOOK = sys.argv[2] if len(sys.argv) > 2 else None
OUT = {"mode": MODE, "look": LOOK, "stages": {}, "errors": [], "images": []}
SCD_SHA = "7322379df906785094bd35aa2006791ba9acc8b0"
SCHED = "lumina1/scheduler/jacobi_iteration_lumina_mgpt_SCDMC.py"
SCHED_SHA256 = "898e00b45813a54d5c8a686c5563738f02c005a68a75b22797f36d39ee33d513"
L293 = "                    resampled_target_scores[b, target_token_index, :] = draft_prob[b, draft_token_index, :]\n"
L293_FIX = "                    resampled_target_scores[b, target_token_index, :] = advanced_prob[b, target_token_index, :]\n"
MODEL_ID, MODEL_REV = "Alpha-VLLM/Lumina-mGPT-7B-768", "755e7e40530a8edf4eea6078cbc484d2bfda091f"
PARTI_SHA = "5a657978134374ce28973948331b319adef164bd"
PARTI_SHA256 = "fab29e41bb512a169b56acab4cf2a41dcb675e285df2efcde6640c7dd3c440eb"
PRIOR_SEEDS = (20261118, 20261119, 20261120)      # G1/G2 (96), G3 (192), G4 (144): their rows are excluded
PRIOR_N = (96, 192, 144)
SAMPLE_SEED, N_ITEMS = 20261121, 96
LOOKS = {"a": (range(0, 48), lambda i: 40001 + i, "code"), "b": (range(48, 96), lambda i: 40001 + i, "code"),
         "f": (range(0, 48), lambda i: 41001 + i, "fix"), "diag": (range(0, 2), lambda i: 97001 + i, "code")}
FLOOR = -30.0
CTRL_K = 8
ROOT = "/content/scd" if os.path.isdir("/content") else os.path.abspath("scd_run")
TEMPLATE = "Generate an image of 768x768 according to the following prompt:\n"
SETTINGS = dict(jacobi_loop_interval_l=3, jacobi_loop_interval_r=(768 // 16) ** 2 + 768 // 16 - 10,
                max_num_new_tokens=32, guidance_scale=3.0, multi_token_init_scheme="random", do_cfg=True,
                image_top_k=2000, text_top_k=10, prefix_token_sampler_scheme="speculative_jacobi")  # test_SCD_MC.py
# per-round record (float32), NREC fields:
#   0 T | 1 mean T* over the control draws (nan if none) | 2 source of d: 0 random/one-hot, 1 coupled-accepted carry,
#   2 residual/target carry, -1 first round | 3 q one-hot | 4 handoff ok (d and q equal the previous return's first
#   carried token and its stored row; -1 no carry) | 5 committed count m | 6 L | 7 sum p | 8 sum q | 9 p(d) | 10 q(d) |
#   11 a | 12 E_p[f] | 13 f(y), y = committed first token | 14 returned carried positions that are coupled-accepted |
#   15 returned carried positions | 16 control draws used
# (T, T* and field 10 use the recorded q normalised; field 8 is the raw sum)
NREC = 17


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


# ---------------------------------------------------------------- the contrast (float64)
def contrast(p, q, d):
    """T and its parts for target row p, proposal row q, draft d (torch float64 vectors)."""
    import torch
    f = torch.log(p.clamp_min(1e-300)).clamp_min(FLOOR)
    Ep = float((p * f).sum())
    qd, pd = float(q[d]), float(p[d])
    a = min(1.0, pd / qd) if qd > 0 else 1.0
    R = (p - q).clamp_min(0)
    rs = float(R.sum())
    ER = float((R * f).sum()) / rs if rs > 0 else 0.0
    return a * float(f[d]) + (1 - a) * ER - Ep, a, Ep, pd, qd, f


def install_wrapper(sched, store):
    """Wrap SpeculativeSampler.__call__ (lines unchanged); append one record per call to store['recs']."""
    import torch
    cls = sched.SpeculativeSampler
    orig = getattr(cls.__call__, "__orig__", cls.__call__)

    def wrapped(self, draft_tokens, advanced_tokens, draft_prob, advanced_prob, **kw):
        store["calls"] = store.get("calls", 0) + 1
        B, L = draft_tokens.shape
        assert B == 1 and L >= 2 and advanced_prob.shape[:2] == (1, L) and draft_prob.shape[:2] == (1, L), \
            (draft_tokens.shape, advanced_prob.shape, draft_prob.shape)
        # a step that bypassed the sampler (prefill / width-one) since the last call breaks the carry chain
        fw = store.get("fwd")
        if fw is not None:
            if store.get("fwd_last") is not None and fw[0] - store["fwd_last"] != 1:
                store["prev"] = None; store["seen_call"] = False
            store["fwd_last"] = fw[0]
        if "dtype" not in store:
            store["dtype"] = [str(advanced_prob.dtype), str(draft_prob.dtype)]
        try:
            with torch.no_grad():
                p = advanced_prob[0, 0].double()
                q = draft_prob[0, 1].double()
                q = q / q.sum()                       # the recorded proposal, normalised as the control uses it
                d = int(draft_tokens[0, 1])
                T, a, Ep, pd, qd, f = contrast(p, q, d)
                onehot = float(int((q > 0).sum()) == 1)
                ctrl = []
                if onehot == 0.0 and qd > 0:
                    for _ in range(store.get("ctrl_k", CTRL_K)):
                        ds = int(torch.multinomial(q, 1, generator=store["ctrl_gen"]))
                        ctrl.append(contrast(p, q, ds)[0])
                prev = store.get("prev")
                hand, src = -1.0, -1.0
                if prev is not None:
                    src = prev[2]
                    hand = float(d == prev[0] and torch.equal(draft_prob[0, 1], prev[1]))
                elif store.get("seen_call"):
                    src = 0.0
                pre = (T, a, Ep, pd, qd, onehot, ctrl, hand, src, float(p.sum()), float(draft_prob[0, 1].double().sum()), f)
        except Exception:
            pre = None
            store["errors"] += 1
            if store["errors"] <= 3:
                OUT["errors"].append("pre: " + traceback.format_exc()[-1500:])
        r = orig(self, draft_tokens, advanced_tokens, draft_prob, advanced_prob, **kw)
        try:
            with torch.no_grad():
                m_list, nt, ns = r
                m = min(m_list)
                carried = []
                for j in range(m, L):          # returned target index j; its draft was input j + 1
                    acc = (j + 1 < L and int(nt[0, j]) == int(draft_tokens[0, j + 1])
                           and torch.equal(ns[0, j], draft_prob[0, j + 1])
                           and not torch.equal(ns[0, j], advanced_prob[0, j]))
                    carried.append(1.0 if acc else 2.0)
                store["prev"] = (int(nt[0, m]), ns[0, m].clone(), carried[0]) if m < L else None
                store["seen_call"] = True
                if pre is not None:
                    T, a, Ep, pd, qd, onehot, ctrl, hand, src, sp, sq, f = pre
                    y = int(nt[0, 0])
                    rec = [T, (sum(ctrl) / len(ctrl)) if ctrl else float("nan"), src, onehot, hand, float(m),
                           float(L), sp, sq, pd, qd, a, Ep, float(f[y]), float(sum(c == 1.0 for c in carried)),
                           float(len(carried)), float(len(ctrl))]
                    assert len(rec) == NREC
                    store["recs"].append(rec)
        except Exception:
            store["errors"] += 1
            if store["errors"] <= 3:
                OUT["errors"].append("post: " + traceback.format_exc()[-1500:])
        return r

    wrapped.__orig__ = orig
    cls.__call__ = wrapped
    return orig


def pack(recs):
    import numpy as np
    arr = np.asarray(recs, dtype=np.float32).reshape(-1, NREC)
    return base64.b64encode(zlib.compress(arr.tobytes(), 9)).decode()


# ---------------------------------------------------------------- environment and code
@stage("env")
def env():
    import platform
    OUT["python"] = platform.python_version()
    try:
        OUT["nvidia_smi"] = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").strip()
    except Exception:
        OUT["nvidia_smi"] = None
    if MODE == "gpu":
        assert OUT["nvidia_smi"] and "L4" in OUT["nvidia_smi"], f"expected an L4, got {OUT['nvidia_smi']}"


@stage("install")
def install():
    if os.environ.get("SCD1_LOCAL_NO_INSTALL") == "1" and MODE == "cpu":   # local selftest only (needs torch alone)
        return
    sh(f"{sys.executable} -m pip install -q 'transformers==4.48.1' 'accelerate==1.2.1' 'huggingface_hub<1.0' "
       "absl-py einops pyyaml sentencepiece pillow")
    OUT["versions"] = sh(f"{sys.executable} -c \"import torch, transformers, huggingface_hub as h; "
                         "print(torch.__version__, torch.version.cuda, transformers.__version__, h.__version__)\"").strip()


def arm():
    return LOOKS[LOOK][2] if LOOK in LOOKS else "code"


@stage("fetch_code")
def fetch_code():
    if os.path.exists(ROOT):
        shutil.rmtree(ROOT)
    sh(f"git clone -q https://github.com/junhyukso/SCD {ROOT} && cd {ROOT} && git checkout -q {SCD_SHA}")
    path = f"{ROOT}/{SCHED}"
    assert sha256(path) == SCHED_SHA256, "SCD-MC scheduler hash mismatch"
    if arm() == "fix":
        # L293 is the live __call__'s accept branch; L369 is the same text in the unused duplicate __call__max
        src = open(path).read().split("\n")
        assert src[292] + "\n" == L293 and src[368] + "\n" == L293, "L293/L369 not as pinned"
        assert src[247] == "    def __call__(" and src[323] == "    def __call__max(", "method layout not as pinned"
        new = list(src); new[292] = L293_FIX.rstrip("\n")
        assert sum(a != b for a, b in zip(src, new)) == 1
        open(path, "w").write("\n".join(new))
        OUT["fix_sha256"] = sha256(path)
    tsv = f"{ROOT}_parti.tsv"
    sh(f"curl -sL -o {tsv} https://raw.githubusercontent.com/google-research/parti/{PARTI_SHA}/PartiPrompts.tsv")
    assert sha256(tsv) == PARTI_SHA256, "PartiPrompts hash mismatch"
    import csv
    rows = list(csv.DictReader(open(tsv, encoding="utf8"), delimiter="\t"))
    used = set()
    g12 = random.Random(PRIOR_SEEDS[0]).sample(range(len(rows)), PRIOR_N[0])
    used |= set(g12)
    g3 = random.Random(PRIOR_SEEDS[1]).sample([r for r in range(len(rows)) if r not in used], PRIOR_N[1])
    used |= set(g3)
    g4 = random.Random(PRIOR_SEEDS[2]).sample([r for r in range(len(rows)) if r not in used], PRIOR_N[2])
    used |= set(g4)
    mine = random.Random(SAMPLE_SEED).sample([r for r in range(len(rows)) if r not in used], N_ITEMS)
    OUT["rows"] = mine
    OUT["code"] = {"scd": SCD_SHA, "scheduler_sha256": SCHED_SHA256, "arm": arm(), "parti": PARTI_SHA}
    return [rows[r]["Prompt"] for r in mine]


@stage("fetch_tokenizer")
def fetch_tokenizer():
    from huggingface_hub import snapshot_download
    d = snapshot_download(MODEL_ID, revision=MODEL_REV, allow_patterns=["*.json"])
    tdir = f"{ROOT}/lumina1/ckpts/chameleon/tokenizer"
    os.makedirs(tdir, exist_ok=True)
    shutil.copy(f"{d}/tokenizer.json", f"{tdir}/text_tokenizer.json")
    OUT["tokenizer_json_sha256"] = sha256(f"{tdir}/text_tokenizer.json")
    return d


def import_stack():
    os.chdir(f"{ROOT}/lumina1")
    for p in (f"{ROOT}/lumina1/lumina_mgpt", f"{ROOT}/lumina1"):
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
    import scheduler.jacobi_iteration_lumina_mgpt_SCDMC as sched
    from inference_solver import FlexARInferenceSolver
    return sched, FlexARInferenceSolver


# ---------------------------------------------------------------- selftest: toy driver through the wrapper
@stage("selftest")
def selftest():
    """CPU. The released sampler class (and its sjd/fix variants, built from the same file) on tier0_scdmc.py's toy
    Markov target, driven through the wrapper: (i) one-hot rounds give T = 0 (to float32 rounding, < 1e-6); (ii) the in-situ control T* is
    null in every arm; (iii) the handoff check holds in every carried round; (iv) the code arm's pooled carried T is
    nonzero (positive control, |t| > 5) while sjd and fix are null (|t| < 4); (v) the source label the wrapper carries
    into the next round equals the one recomputed from the returned tensors (a consistency check, not ground truth)."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    path = f"{ROOT}/{SCHED}"
    lines = open(path).read().split("\n")
    cls_lines = lines[133:398]
    assert cls_lines[0].startswith("class SpeculativeSampler")
    ST = OUT.setdefault("selftest", {})

    class Holder:
        pass

    def build(variant):
        c = list(cls_lines)
        if variant == "sjd":
            assert c[318 - 134] == "                    #break"
            c[318 - 134] = "                    break"
        elif variant == "fix":
            c[293 - 134] = L293_FIX.rstrip("\n")
        elif variant == "code" and arm() == "fix":          # the clone is patched in the fix arm: restore L293
            c[293 - 134] = L293.rstrip("\n")
        ns = {"torch": torch, "F": F, "nn": nn}
        exec(compile("\n".join(c) + "\n", f"SCDMC[{variant}]", "exec"), ns)
        h = Holder()
        h.SpeculativeSampler = ns["SpeculativeSampler"]
        return h

    torch.manual_seed(20261121)
    V, L = 4, 8
    P = torch.distributions.Dirichlet(torch.ones(V)).sample((V,)).double()
    res = {}
    for variant in ("code", "sjd", "fix"):
        h = build(variant)
        store = {"recs": [], "errors": 0, "ctrl_gen": torch.Generator().manual_seed(7), "ctrl_k": 2}
        install_wrapper(h, store)
        gen = torch.Generator().manual_seed(11)
        smp = h.SpeculativeSampler(generator=gen, reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
                                   reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
                                   sampling_last_draft_token=torch.zeros((1,), dtype=torch.long))
        truth_bad = 0
        for _ in range(4000):
            store.pop("prev", None); store.pop("seen_call", None)
            committed = [0]
            add_t = add_s = None
            truth = None
            for _r in range(10):
                n_add = 0 if add_t is None else add_t.shape[1]
                k = max(L - 1 - n_add, 0)
                rnd = torch.randint(0, V, (1, k))
                rs = torch.zeros(1, k, V, dtype=torch.double).scatter(-1, rnd.unsqueeze(-1), 1.0)
                drafts = rnd if add_t is None else torch.cat([add_t[:, :L - 1], rnd], 1)
                dscores = rs if add_s is None else torch.cat([add_s[:, :L - 1], rs], 1)
                inp = torch.cat([torch.tensor([[committed[-1]]]), drafts], 1)
                in_scores = torch.cat([torch.zeros(1, 1, V, dtype=torch.double), dscores], 1)
                adv = P[inp[0]].unsqueeze(0).clone()
                adv_tok = torch.multinomial(adv[0], 1, generator=gen).T
                m_list, nt, ns_ = smp(draft_tokens=inp, advanced_tokens=adv_tok, draft_prob=in_scores,
                                      advanced_prob=adv, logits_processor=None, logits_warper=None,
                                      all_collected_input_ids=torch.tensor([committed]))
                rec = store["recs"][-1]
                if truth is not None and rec[2] != truth:
                    truth_bad += 1
                m = min(m_list)
                # ground truth for the next round's d: coupled-accepted iff the code kept the draft at input m + 1
                # after a post-rejection coupling test, i.e. the returned token is that draft and m + 1 > first
                # rejection; in the toy the stored row then equals the draft row (code) or p (fix, sjd: no coupling)
                truth = None
                if m < L:
                    same = m + 1 < L and int(nt[0, m]) == int(inp[0, m + 1])
                    truth = 1.0 if (same and variant == "code" and torch.equal(ns_[0, m], in_scores[0, m + 1])
                                    and not torch.equal(ns_[0, m], adv[0, m])) else 2.0
                committed += nt[0, :m].tolist()
                add_t, add_s = (nt[:, m:], ns_[:, m:]) if m < L else (None, None)
        recs = store["recs"]
        carried = [r for r in recs if r[2] in (1.0, 2.0)]
        onehot_max = max([abs(r[0]) for r in recs if r[3] == 1.0] or [0.0])
        hand_bad = sum(1 for r in carried if r[4] != 1.0)

        def tst(xs):
            n = len(xs); mu = sum(xs) / n
            sd = (sum((x - mu) ** 2 for x in xs) / (n - 1)) ** 0.5
            return round(mu, 6), round(mu / (sd / n ** 0.5), 2), n
        res[variant] = {"T_carried": tst([r[0] for r in carried]),
                        "ctrl": tst([r[1] for r in carried if math.isfinite(r[1])]),
                        "onehot_max_abs_T": onehot_max, "handoff_bad": hand_bad, "label_mismatch": truth_bad,
                        "errors": store["errors"], "A_rounds": sum(1 for r in carried if r[2] == 1.0)}
    ST["toy"] = res
    log("selftest", ST)
    # records are float32, so one-hot T is zero to rounding
    assert all(res[v]["onehot_max_abs_T"] < 1e-6 and res[v]["handoff_bad"] == 0 and res[v]["errors"] == 0
               and res[v]["label_mismatch"] == 0 and abs(res[v]["ctrl"][1]) < 4 for v in res), res
    assert abs(res["code"]["T_carried"][1]) > 5 and res["code"]["A_rounds"] > 100, res
    assert abs(res["sjd"]["T_carried"][1]) < 4 and abs(res["fix"]["T_carried"][1]) < 4, res


@stage("fetch_weights")
def fetch_weights():
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL_ID, revision=MODEL_REV)


@stage("load")
def load(model_dir):
    import torch
    sched, FlexARInferenceSolver = import_stack()
    solver = FlexARInferenceSolver(model_path=model_dir, precision="bf16", target_size=768, device="cuda:0")
    solver.item_processor.decode_image = lambda tokens: None
    solver = sched.renew_pipeline_sampler(solver, seed=None, **SETTINGS)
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
    rec = {"i": i, "seed": seed, "arm": arm()}
    try:
        random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)   # random drafts: global RNG
        solver.model.seed = seed
        store["recs"] = []; store["errors"] = 0; store["calls"] = 0; fwd[0] = 0; cap.clear()
        store.pop("prev", None); store.pop("seen_call", None); store.pop("fwd_last", None)
        store["fwd"] = fwd
        store["ctrl_gen"] = torch.Generator(device="cuda").manual_seed(660000 + seed)
        torch.cuda.reset_peak_memory_stats()
        solver.generate(images=[], qas=[[TEMPLATE + prompt, None]], max_gen_len=8192, temperature=1.0,
                        logits_processor=solver.create_logits_processor(cfg=SETTINGS["guidance_scale"],
                                                                        image_top_k=SETTINGS["image_top_k"]))
        ids = cap["ids"]
        rec.update(ok=True, s=round(time.time() - t, 1), forwards=fwd[0], rounds=len(store["recs"]),
                   calls=store["calls"], record_errors=store["errors"], tokens=len(ids), has_eoss=8196 in ids,
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), recs=pack(store["recs"]),
                   prompt_len=cap.get("prompt_len"), dtype=store.get("dtype"),
                   image_tokens=sum(1 for x in ids[cap.get("prompt_len") or 0:] if 4 <= x <= 8195))
    except Exception:
        rec.update(ok=False, s=round(time.time() - t, 1))
        OUT["errors"].append(f"image {i}: {traceback.format_exc()[-2000:]}")
    print("RESULT_IMG " + json.dumps(rec), flush=True)
    OUT["images"].append({k: v for k, v in rec.items() if k != "recs"})
    log("image", i, {k: v for k, v in rec.items() if k != "recs"})


def main():
    if RUN_STATUS == "DONE":
        print("run-once guard: DONE; results committed in research/q38_deadline_admission/exactness_audit/scd1/results/. Not re-running.")
        return
    print("run-once guard: OK to run", flush=True)
    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(900 if MODE == "cpu" else 9000)
    env(); install(); prompts = fetch_code(); fetch_tokenizer(); selftest()
    if MODE == "gpu":
        assert LOOK in LOOKS, LOOK
        d = fetch_weights()
        solver, store, fwd, cap = load(d)
        for i in LOOKS[LOOK][0]:
            run_image(i, prompts[i], solver, store, fwd, cap)
    emit()


if __name__ == "__main__":
    main()
