#!/usr/bin/env python3
"""PURE2 (AI-prepared, 2026-11-23; exploratory demonstration, NOT preregistered): PURE's shipped Jacobi path with
the defect-M fix only. The Jacobi VL processor gets the serial processor's own suppress mask (image tokens 4-8195 and
65536-73727, inference_solver.py L157); everything else is the shipped test_pure_jacobi.py configuration (R and K
left in place). Same 2 items and seeds as PURE1's diag shard (shipped code: 0 upper-range tokens, 480-487 s/image,
1510/1595 forwards). Reports per image: upper-range content tokens, frame validity, wall time, forwards, tokens.
Derived from ../pure1/pure1_run.py (frozen); the contrast machinery below is unused here.

--- original PURE1 docstring ---
Exactness audit, PURE Tier 1 (real model): per-round first-token contrast of PURE's shipped speculative Jacobi path
(nonwhy/PURE @2c6ae901, pure/test_pure_jacobi.py settings: T 0.9, CFG 0.8, text top-k 1, L 16, random init) against
PURE's serial target row, plus emitted tokens outside the serial support. Runs on a fresh Colab VM via `colab run`.

  python pure1_run.py cpu            code path + selftest (Tier 0 toy through the wrapper, code and fix arms)
  python pure1_run.py gpu SHARD      SHARD in LOOKS (diag: 2 images, never analysed)

Per sampler call (one Jacobi round), from the tensors the pipeline hands the sampler and the post-CFG logits it
processed, the wrapper computes:
  p~  the code's slot-0 target (advanced_prob row 0: slab-processed, so PURE's top-k uses the slab-mean entropy)
  pi  the serial target: the same slot-0 logits through deep copies of the same processor/warper lists, one slot
      with its own prefix (what PURE's serial decoder does)
  R   the code's resample row: get_reject_sampling_logits(p~, q) re-run through the lists (as the sampler does)
  T   = a f(d) + (1 - a) E_R[f] - E_pi[f],  a = min(1, p~(d)/q(d)),  f = max(log pi, -30)
If the round were exact (C1-C3 of ../theory/EXACTNESS_CONDITIONS.md), E[T | state] = 0 given d ~ q. Random drafts
(one-hot q) do NOT make T vanish here, because p~ != pi and R != (p~ - q)+.
  T_K  the same with R replaced by (p~ - q)+ / Z (isolates the slab top-k, defect K)
  out  the code law's mass outside supp(pi), and the event "committed slot-0 token outside supp(pi)"
Fix arm: slot targets processed one slot at a time with their own prefix, and the residual not re-processed
(the sampler is handed no processor lists). Its T is null by construction if the instrument is right.
Run-once: RUN_STATUS is flipped to DONE after the results are committed; a DONE script exits immediately.
"""
RUN_STATUS = "DONE"

import base64, copy, hashlib, io, json, math, os, random, shutil, signal, subprocess, sys, tarfile, threading, time
import traceback, zlib

T0 = time.time()
MODE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
LOOK = sys.argv[2] if len(sys.argv) > 2 else None
OUT = {"mode": MODE, "look": LOOK, "stages": {}, "errors": [], "images": []}
REAL = sys.stdout   # the stream `colab run` relays (a kernel stream, not fd 1); PURE's per-call prints are muted
                    # by swapping sys.stdout around the pipeline, so our lines keep going here
PURE_SHA = "2c6ae90102167af87f38569bc45693268ca391cb"
SCHED = "pure/utils/jacobi_iteration_pure.py"
SCHED_SHA256 = "17ebc1efb269e33e0e124414d54283661bc8689548dbb17432ec75d4805c4be0"
PROC = "pure/utils/logit_processor_3dim.py"
PROC_SHA256 = "e29346cf0d7d1ed52e95ea599a5c53e2df0dfb5561907222e604f48c649fce4d"
MODEL_ID, MODEL_REV = "nonwhy/PURE", "089bab71791ebf55b21432330c018b48200a2f28"
VQ_REPO, VQ_FILE = "FoundationVision/LlamaGen", "vq_ds8_c2i.pt"
DATA_REPO, DATA_REV, DATA_FILE = "eugenesiow/BSD100", "7a20e0a3c51c5e5153a4416c8606a1476565fa74", "data/BSD100_LR_x4.tar.gz"
SAMPLE_SEED, N_ITEMS = 20261122, 100
LOOKS = {"m": (range(0, 2), lambda i: 98001 + i, "mfix")}   # PURE1 diag's items and seeds
FLOOR = -30.0
ROOT = "/content/pure" if os.path.isdir("/content") else os.path.abspath("pure_run")
Q1 = "Perceive the degradation level, understand the image content, and restore the high-quality image. <|image|>"
TARGET, TEMP, CFG, LMAX = 512, 0.9, 0.8, 16
SETTINGS = dict(jacobi_loop_interval_l=3, jacobi_loop_interval_r=(TARGET // 8) ** 2 + TARGET // 8 - 10,
                max_num_new_tokens=LMAX, guidance_scale=CFG, seed=None, multi_token_init_scheme="random",
                do_cfg=True, text_top_k=1, prefix_token_sampler_scheme="speculative_jacobi")   # test_pure_jacobi.py
# per-round record (float32), NREC fields:
#   0 T | 1 T_K | 2 q one-hot | 3 a | 4 E_pi[f] | 5 f(y), y = committed slot-0 token | 6 code-law mass outside
#   supp(pi) | 7 y outside supp(pi) | 8 |supp p~| | 9 |supp pi| | 10 sum p~ | 11 sum q (raw) | 12 L | 13 committed m |
#   14 TV(p~, pi) | 15 rank of y under pi (-1 outside) | 16 pi(y) | 17 p~(d) | 18 q(d) | 19 lists replayed (0 none)
#   serial reference (PURE's serial processors: both image-token ranges, per-row entropy top-k, temperature), on the
#   same post-CFG logits; -1 when not available (selftest):
#   20 sum over the round's committed tokens of m_hi = pi_S(65536..73727) | 21 sum of m_hi (1 - m_hi) |
#   22 committed tokens in 65536..73727 | 23 committed tokens | 24 T_S (T against pi_S at slot 0) |
#   25 TV(p~, pi_S) at slot 0 | 26 y | 27 rank of y under the raw post-CFG logits (pre-truncation) | 28 |supp pi_S| |
#   29 committed slot-0 token outside supp(pi_S)
NREC = 30
HI0, HI1 = 65536, 73727 + 1


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, file=REAL, flush=True)


def emit():
    OUT["wall_s"] = round(time.time() - T0, 1)
    print("RESULT_JSON " + json.dumps(OUT), file=REAL, flush=True)


def on_alarm(*_):
    OUT["errors"].append("wall cap hit")
    emit()
    os._exit(3)


def heartbeat():
    while True:
        time.sleep(60)
        log("heartbeat")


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


def arm():
    return LOOKS[LOOK][2] if LOOK in LOOKS else "code"


# ---------------------------------------------------------------- the contrast (float64)
def replay(lp, lw, ids, scores):
    """Deep copies of the pipeline's lists applied as the pipeline applies them (processor, then warper)."""
    import torch
    s = scores
    with contextlib_quiet():
        if lp is not None:
            s = copy.deepcopy(lp)(ids, s)
        if lw is not None:
            s = copy.deepcopy(lw)(ids, s)
    return s


class contextlib_quiet:
    def __enter__(self):
        import contextlib
        self._c = contextlib.redirect_stdout(io.StringIO()); self._c.__enter__()

    def __exit__(self, *a):
        self._c.__exit__(*a)


def round_record(sampler, p_t, q_raw, d, logits0, ids, lp, lw, fix):
    """Closed-form quantities of one round before the sampler's coins are drawn (y is filled in afterwards)."""
    import torch
    import torch.nn.functional as F
    V = p_t.shape[-1]
    p = p_t.double()
    q = q_raw.double()                      # the sampler uses the raw recorded row (ratio and residual)
    pi = F.softmax(replay(lp, lw, ids, logits0.view(1, 1, -1).float()).view(-1).double(), -1)
    f = torch.log(pi.clamp_min(1e-300)).clamp_min(FLOOR)
    Epi = float((pi * f).sum())
    pd, qd = float(p[d]), float(q[d])
    a = min(1.0, pd / qd) if qd > 0 else 1.0     # sampler: accept iff r < (p(d) / q(d)).clamp(max=1)
    RK = (p - q).clamp_min(0)
    rk = float(RK.sum())
    RK = RK / rk if rk > 0 else RK
    if a >= 1.0:                                # acceptance certain: the residual is never drawn
        R = torch.zeros_like(p)
    elif fix:
        R = RK
    else:
        pos = sampler.get_reject_sampling_logits(p_t, q_raw)
        R = F.softmax(replay(lp, lw, ids, pos.view(1, 1, -1)).view(-1).double(), -1)
    T = a * float(f[d]) + (1 - a) * float((R * f).sum()) - Epi
    TK = a * float(f[d]) + (1 - a) * float((RK * f).sum()) - Epi
    off = (pi <= 0)
    out = a * float(off[d]) + (1 - a) * float(R[off].sum())
    tv = 0.5 * float((p - pi).abs().sum())
    return dict(T=T, TK=TK, onehot=float(int((q > 0).sum()) == 1), R=R, a_=a, a=a, Epi=Epi, out=out, supp_p=int((p > 0).sum()),
                supp_pi=int((pi > 0).sum()), sp=float(p.sum()), sq=float(q_raw.double().sum()), tv=tv, pd=pd, qd=qd,
                pi=pi, f=f, lists=float(lp is not None or lw is not None))


def serial_row(store, logits_row, ids):
    import torch.nn.functional as F
    SL = store["SL"]
    with contextlib_quiet():
        s = logits_row.view(1, 1, -1).float()
        for proc in SL:
            s = proc(ids, s.view(1, -1)).view(1, 1, -1)   # serial processors take [B, V] rows
    return F.softmax(s.view(-1).double(), -1)


def serial_fields(store, nl, ids, nt, m, pre, d, y):
    import torch
    if store.get("SL") is None:
        return [-1.0] * 10
    mh = mv = 0.0
    nhi = 0
    piS0 = None
    for j in range(m):
        idj = torch.cat([ids, nt[:1, :j].to(ids.device)], 1)
        piS = serial_row(store, nl[0, j], idj)
        if j == 0:
            piS0 = piS
        h = float(piS[HI0:HI1].sum())
        mh += h; mv += h * (1 - h)
        nhi += int(HI0 <= int(nt[0, j]) < HI1)
    f = torch.log(piS0.clamp_min(1e-300)).clamp_min(FLOOR)
    a, R = pre["a_"], pre["R"]
    TS = a * float(f[d]) + (1 - a) * float((R * f).sum()) - float((piS0 * f).sum())
    p = store["p0"]
    tvS = 0.5 * float((p - piS0).abs().sum())
    raw = nl[0, 0].float()
    rank_raw = float(int((raw > raw[y]).sum()))
    return [mh, mv, float(nhi), float(m), TS, tvS, float(y), rank_raw, float(int((piS0 > 0).sum())), float(piS0[y] <= 0)]


def install_wrapper(sched, store):
    """Wrap sampling_logits2tokens (stash the post-CFG logits and the lists) and SpeculativeSampler.__call__ (lines
    unchanged in the code arm). In the fix arm the slab is processed one slot at a time and the sampler is handed no
    lists, so its residual is (p - q)+."""
    import torch
    import torch.nn.functional as F
    orig_s2t = getattr(sched.sampling_logits2tokens, "__orig__", sched.sampling_logits2tokens)
    fix = store["arm"] == "fix"

    def s2t(logits, all_collected_input_ids, unfinished_sequences, pad_token_id, output_token_num=1,
            logits_processor=None, logits_warper=None, do_sample=True, has_eos_stopping_criteria=True, do_cfg=False,
            guidance_scale=3., generator=None, is_force_no_cfg=False):
        nl = logits[:, -output_token_num:, :].clone()
        if do_cfg:
            c, u = nl.chunk(2, dim=0)
            nl = c if is_force_no_cfg else guidance_scale * (c - u) + u
        store["stash"] = (nl.detach(), all_collected_input_ids, logits_processor, logits_warper)
        if not (fix and output_token_num > 1):
            return orig_s2t(logits, all_collected_input_ids, unfinished_sequences, pad_token_id,
                            output_token_num=output_token_num, logits_processor=logits_processor,
                            logits_warper=logits_warper, do_sample=do_sample,
                            has_eos_stopping_criteria=has_eos_stopping_criteria, do_cfg=do_cfg,
                            guidance_scale=guidance_scale, generator=generator, is_force_no_cfg=is_force_no_cfg)
        # fix: slot j processed alone with prefix = committed + drafts 1..j (drafts from the forward's input ids)
        drafts = store["inputs"]
        assert drafts.shape[1] == output_token_num, (drafts.shape, output_token_num)
        rows = []
        for j in range(output_token_num):
            ids = torch.cat([all_collected_input_ids, drafts[:1, 1:j + 1].to(all_collected_input_ids.device)], 1)
            s = nl[:, j:j + 1, :]
            with contextlib_quiet():
                s = logits_processor(ids, s)
                if do_sample and logits_warper is not None:
                    s = logits_warper(ids, s)
            rows.append(F.softmax(s, dim=-1))
        probs = torch.cat(rows, 1)
        nt = torch.multinomial(probs.view(-1, probs.shape[-1]), 1, generator=generator).view(probs.shape[:2])
        if has_eos_stopping_criteria:
            nt = nt * unfinished_sequences + pad_token_id * (1 - unfinished_sequences)
        return nt, probs

    s2t.__orig__ = orig_s2t
    sched.sampling_logits2tokens = s2t

    cls = sched.SpeculativeSampler
    orig = getattr(cls.__call__, "__orig__", cls.__call__)

    def wrapped(self, draft_tokens, advanced_tokens, draft_prob, advanced_prob, logits_processor=None,
                logits_warper=None, all_collected_input_ids=None, **kw):
        store["calls"] = store.get("calls", 0) + 1
        B, L = draft_tokens.shape
        assert B == 1 and L >= 2 and advanced_prob.shape[:2] == (1, L) and draft_prob.shape[:2] == (1, L)
        if fix:
            logits_processor = logits_warper = None
        pre = None
        try:
            with torch.no_grad():
                nl, ids, lp, lw = store["stash"]
                assert nl.shape[1] == L, (nl.shape, L)
                d = int(draft_tokens[0, 1])
                pre = round_record(self, advanced_prob[0, 0], draft_prob[0, 1], d, nl[0, 0], ids, lp, lw, fix)
                store["p0"] = advanced_prob[0, 0].double()
        except Exception:
            store["errors"] += 1
            if store["errors"] <= 3:
                OUT["errors"].append("pre: " + traceback.format_exc()[-1500:])
        r = orig(self, draft_tokens, advanced_tokens, draft_prob, advanced_prob, logits_processor=logits_processor,
                 logits_warper=logits_warper, all_collected_input_ids=all_collected_input_ids, **kw)
        try:
            if pre is not None:
                m_list, nt, _ = r
                y = int(nt[0, 0])
                pi = pre["pi"]
                off_y = float(pi[y] <= 0)
                rank = -1.0 if off_y else float(int((pi > pi[y]).sum()))
                rec = [pre["T"], pre["TK"], pre["onehot"], pre["a"], pre["Epi"], float(pre["f"][y]), pre["out"], off_y,
                       float(pre["supp_p"]), float(pre["supp_pi"]), pre["sp"], pre["sq"], float(L), float(min(m_list)),
                       pre["tv"], rank, float(pi[y]), pre["pd"], pre["qd"], pre["lists"]]
                rec += serial_fields(store, nl, ids, nt, min(m_list), pre, d, y)
                assert len(rec) == NREC
                store["recs"].append(rec)
        except Exception:
            store["errors"] += 1
            if store["errors"] <= 3:
                OUT["errors"].append("post: " + traceback.format_exc()[-1500:])
        return r

    wrapped.__orig__ = orig
    cls.__call__ = wrapped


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
        assert OUT["nvidia_smi"] and "A100" in OUT["nvidia_smi"], f"expected an A100, got {OUT['nvidia_smi']}"


@stage("install")
def install():
    if os.environ.get("PURE1_LOCAL_NO_INSTALL") == "1" and MODE == "cpu":
        return
    sh(f"{sys.executable} -m pip install -q 'transformers==4.47.1' 'accelerate==1.2.1' 'huggingface_hub<1.0' "
       "absl-py einops pyyaml sentencepiece pillow fairscale regex h5py")
    OUT["versions"] = sh(f"{sys.executable} -c \"import torch, transformers, huggingface_hub as h; "
                         "print(torch.__version__, torch.version.cuda, transformers.__version__, h.__version__)\"").strip()


@stage("fetch_code")
def fetch_code():
    if os.path.exists(ROOT):
        shutil.rmtree(ROOT)
    sh(f"git clone -q https://github.com/nonwhy/PURE {ROOT} && cd {ROOT} && git checkout -q {PURE_SHA}")
    assert sha256(f"{ROOT}/{SCHED}") == SCHED_SHA256, "PURE Jacobi file hash mismatch"
    assert sha256(f"{ROOT}/{PROC}") == PROC_SHA256, "PURE processor file hash mismatch"
    OUT["code"] = {"pure": PURE_SHA, "sched_sha256": SCHED_SHA256, "proc_sha256": PROC_SHA256, "arm": arm()}


@stage("fetch_data")
def fetch_data():
    from huggingface_hub import hf_hub_download
    from PIL import Image
    tgz = hf_hub_download(DATA_REPO, DATA_FILE, repo_type="dataset", revision=DATA_REV)
    OUT["data_sha256"] = sha256(tgz)
    with tarfile.open(tgz) as tf:
        names = sorted(m.name for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(".png"))
        assert len(names) == N_ITEMS, len(names)
        order = random.Random(SAMPLE_SEED).sample(range(N_ITEMS), N_ITEMS)
        OUT["items"] = [names[k] for k in order]
        imgs = []
        for k in order:
            im = Image.open(io.BytesIO(tf.extractfile(names[k]).read())).convert("RGB")
            imgs.append(im.resize((TARGET, TARGET), Image.BICUBIC) if im.size != (TARGET, TARGET) else im)
    return imgs


def evidence_ns():
    """Selftest namespace: PURE's sampler (L134-315), sampling_logits2tokens (L82-133) and processors, exec'd from the
    pinned files (the module itself imports the model stack)."""
    import torch
    import torch.nn.functional as F
    from torch import nn
    lines = open(f"{ROOT}/{SCHED}").read().split("\n")
    assert lines[81].startswith("def sampling_logits2tokens") and lines[133].startswith("class SpeculativeSampler")
    ns = {"torch": torch, "F": F, "nn": nn}
    exec(compile("\n".join(lines[81:132]) + "\n\n" + "\n".join(lines[133:315]) + "\n", "PURE_sched", "exec"), ns)
    pns = {}
    exec(compile(open(f"{ROOT}/{PROC}").read(), "PURE_proc", "exec"), pns)

    class H:
        pass
    h = H(); h.SpeculativeSampler = ns["SpeculativeSampler"]; h.sampling_logits2tokens = ns["sampling_logits2tokens"]
    return h, pns


# ---------------------------------------------------------------- selftest: Tier 0 toy through the wrapper
@stage("selftest")
def selftest():
    """CPU. Tier 0's PURE toy (tier0_pure.py: 8x8 latent, broad slot 0, sharp/broad neighbours, T 0.9, L 4, random
    one-hot drafts), one round per sequence, driven through sampling_logits2tokens and the sampler with the wrapper.
    Required: the code arm's mean T has |t| > 5 and lies within 4 se of the exact expectation E[T] = 0.429699 nats
    (tier0_pure.py exact law, arm pure09, c_parity 1, seed 0: E_law[f] - E_serial[f]); the fix arm's T is 0 in every
    round (|T| < 1e-6: with one-hot drafts and p~ = pi the contrast vanishes identically); no record errors."""
    import torch
    import torch.nn.functional as F
    from transformers.generation.logits_process import LogitsProcessorList, TemperatureLogitsWarper
    h, pns = evidence_ns()
    V, START, END, EOL, HW = 8900, 8197, 8196, 8803, 8806
    SUP = torch.arange(4, 4004); NS = len(SUP)
    with contextlib_quiet():
        VL = pns["MultiTokensVLLogitsProcessor"](image_start_token_id=START, image_end_token_id=END,
                                                 image_next_line_token_id=EOL, patch_size=32, voc_size=V, device="cpu")
        ET = pns["MultiTokensInterleavedTopKLogitsWarper"](image_top_k=2000, text_top_k=1, image_start_token_id=START,
                                                         image_end_token_id=END)
    ET.current_image_size = [torch.tensor(8), torch.tensor(8)]; ET.image_entropies = []
    lp = LogitsProcessorList([VL, ET, TemperatureLogitsWarper(TEMP)])
    g = torch.Generator().manual_seed(0)
    rows = []
    for slope in (0.012, 0.0012):
        perm = torch.randperm(NS, generator=g)
        z = torch.full((V,), -1e4)
        z[SUP[perm]] = -slope * torch.arange(NS, dtype=torch.float) * 4.0
        z[SUP[perm[:3]]] += torch.tensor([3.0, 2.0, 1.5])
        rows.append(z)
    committed = [0, START, HW, HW, 5]                   # odd last token: broad slot 0
    NSELF = {"code": 1500, "fix": 300} if MODE == "cpu" else {"code": 300, "fix": 60}   # GPU VM: keep A100 time low
    res = {}
    for variant in ("code", "fix"):
        store = {"recs": [], "errors": 0, "arm": variant}
        install_wrapper(h, store)
        gen = torch.Generator().manual_seed(11)
        smp = h.SpeculativeSampler(generator=gen, reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
                                   reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
                                   sampling_last_draft_token=torch.zeros((1,), dtype=torch.long))
        for _ in range(NSELF[variant]):
            d = SUP[torch.randint(0, NS, (3,), generator=gen)]
            inp = torch.cat([torch.tensor([committed[-1]]), d]).view(1, 4)
            store["inputs"] = inp
            logits = torch.stack([rows[committed[-1] % 2]] + [rows[int(t) % 2] for t in d]).unsqueeze(0)
            with contextlib_quiet():
                VL.image_start_token_id_index = None; VL.h_latent_dim = VL.w_latent_dim = None
                nt, probs = h.sampling_logits2tokens(logits, torch.tensor([committed]), torch.ones(1, dtype=torch.long),
                                                     0, output_token_num=4, logits_processor=lp, logits_warper=None,
                                                     do_sample=True, do_cfg=False, generator=gen)
                dsc = torch.cat([torch.zeros(1, 1, V), torch.zeros(1, 3, V).scatter(-1, d.view(1, -1, 1), 1.0)], 1)
                VL.image_start_token_id_index = None; VL.h_latent_dim = VL.w_latent_dim = None
                smp(draft_tokens=inp, advanced_tokens=nt, draft_prob=dsc, advanced_prob=probs, logits_processor=lp,
                    logits_warper=None, all_collected_input_ids=torch.tensor([committed]))
        xs = [r[0] for r in store["recs"]]
        n = len(xs); mu = sum(xs) / n; sd = (sum((x - mu) ** 2 for x in xs) / (n - 1)) ** 0.5
        res[variant] = {"T": round(mu, 6), "se": sd / n ** 0.5, "max_abs_T": max(abs(x) for x in xs),
                        "t": round(mu / (sd / n ** 0.5), 2) if sd > 0 else 0.0, "n": n, "errors": store["errors"],
                        "out_mass": round(sum(r[6] for r in store["recs"]) / n, 6),
                        "TK": round(sum(r[1] for r in store["recs"]) / n, 6), "tv": round(sum(r[14] for r in store["recs"]) / n, 6)}
    OUT["selftest"] = res
    log("selftest", res)
    assert all(res[v]["errors"] == 0 and res[v]["n"] == NSELF[v] for v in res), res
    assert abs(res["code"]["t"]) > 5 and abs(res["code"]["T"] - 0.429699) < 4 * res["code"]["se"], res
    assert res["fix"]["max_abs_T"] < 1e-6, res


@stage("fetch_weights")
def fetch_weights():
    from huggingface_hub import snapshot_download, hf_hub_download
    d = snapshot_download(MODEL_ID, revision=MODEL_REV)
    vq = hf_hub_download(VQ_REPO, VQ_FILE)
    os.makedirs(f"{ROOT}/pure/tokenizer", exist_ok=True)
    shutil.copy(vq, f"{ROOT}/pure/tokenizer/{VQ_FILE}")
    OUT["vq_sha256"] = sha256(f"{ROOT}/pure/tokenizer/{VQ_FILE}")
    return d


@stage("load")
def load(model_dir):
    import torch
    os.chdir(f"{ROOT}/pure")
    for p in (f"{ROOT}/pure", f"{ROOT}/pure/utils", ROOT):
        if p not in sys.path:
            sys.path.insert(0, p)
    import inference_solver as isv
    with contextlib_quiet():
        solver = isv.FlexARInferenceSolver(model_path=model_dir, precision="bf16", target_size=TARGET)
    solver.item_processor.decode_image = lambda tokens: None
    store = {"recs": [], "errors": 0, "arm": arm(), "isv": isv}
    if arm() == "serial":
        # the paper's path: plain generate with the serial processors; a recorder appended LAST to the final list
        orig_glp = solver.model._get_logits_processor

        def glp(*a, **k):
            lst = orig_glp(*a, **k)
            lst.append(Recorder(store))
            OUT.setdefault("serial_list", [type(x).__name__ for x in lst])
            return lst
        solver.model._get_logits_processor = glp
    else:
        import jacobi_iteration_pure as sched              # imported as test_pure_jacobi.py does (utils on path)
        solver = sched.renew_pipeline_sampler(solver, **SETTINGS)
        orig_clp = solver.create_logits_processor

        def clp(*a, **k):                                   # THE FIX: serial suppress mask in the Jacobi VL processor
            lst = orig_clp(*a, **k)
            ser = serial_lists(store, solver)[0]
            n = 0
            for x in lst:
                if type(x).__name__ == "MultiTokensVLLogitsProcessor":
                    before = int((~x.suppress_token_mask).sum())
                    x.suppress_token_mask = ser.suppress_token_mask.clone()
                    OUT["mask_patch"] = {"allowed_before": before, "allowed_after": int((~x.suppress_token_mask).sum())}
                    n += 1
            assert n == 1, [type(x).__name__ for x in lst]
            OUT.setdefault("jacobi_list", [type(x).__name__ for x in lst])
            return lst
        solver.create_logits_processor = clp
    fwd = [0]

    def pre_hook(mod, args, kwargs):
        fwd[0] += 1
        ii = kwargs.get("input_ids", args[0] if args else None)
        if ii is not None:
            store["inputs"] = ii[:1].detach()
    solver.model.register_forward_pre_hook(pre_hook, with_kwargs=True)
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


class Recorder:
    """Serial arm: last processor in the final list, so its input is the sampling distribution's logits. Records, at
    every image-token position, m_hi = P(token in 65536..73727) and the support size."""
    def __init__(self, store):
        self.store = store

    def __call__(self, input_ids, scores):
        import torch
        ii = input_ids[0]
        if int((ii == 8197).sum()) == int((ii == 8196).sum()) + 1:
            pr = torch.softmax(scores[0].double(), -1)
            h = float(pr[HI0:HI1].sum())
            self.store["srec"].append((int(ii.shape[0]), h, int((pr > 0).sum())))
        return scores


def serial_lists(store, solver):
    from transformers.generation.logits_process import TemperatureLogitsWarper
    isv, ip = store["isv"], solver.item_processor
    st, en, nl_ = ip.token2id(ip.image_start_token), ip.token2id(ip.image_end_token), ip.token2id(ip.new_line_token)
    with contextlib_quiet():
        mm = isv.MultiModalLogitsProcessor(image_start_token_id=st, image_end_token_id=en, image_next_line_token_id=nl_,
                                           patch_size=32, voc_size=solver.model.config.vocab_size)
        tk = isv.InterleavedTopKLogitsWarper(image_top_k=2000, text_top_k=1, image_start_token_id=st,
                                             image_end_token_id=en)
    return [mm, tk, TemperatureLogitsWarper(TEMP)]


def frame(ids, pl):
    """The generated image frame: first <img_start> (8197) after the prompt, two size headers, then 64 rows of 64
    content tokens + one EOL (8803), then <img_end> (8196). Content slots are counted by their offset from the start
    token; the v3 event uses only content slots at offset >= 16 (every Jacobi round that commits such a slot has the
    start token in its committed prefix, so its rows are masked)."""
    g = ids[pl:]
    if 8197 not in g:
        return {"ok": False, "why": "no image start"}
    s = g.index(8197)
    body = g[s + 3:s + 3 + 64 * 65]
    ok = (len(body) == 64 * 65 and all(body[r * 65 + 64] == 8803 for r in range(64))
          and len(g) > s + 3 + 64 * 65 and g[s + 3 + 64 * 65] == 8196)
    content = [(s + 3 + r * 65 + c, body[r * 65 + c]) for r in range(64) for c in range(64)] if len(body) == 64 * 65 else []
    hi = [off for off, x in content if HI0 <= x < HI1]
    return {"ok": ok, "start_offset": s, "headers": g[s + 1:s + 3], "content": len(content),
            "content_in_range": sum(1 for _, x in content if 4 <= x <= 8195 or HI0 <= x < HI1),
            "hi_total": len(hi), "hi_ge16": sum(1 for off in hi if off - s >= 16)}


def run_image(i, img, solver, store, fwd, cap):
    import torch
    t = time.time()
    seed = LOOKS[LOOK][1](i)
    rec = {"i": i, "seed": seed, "arm": arm(), "item": OUT["items"][i]}
    try:
        random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        store["recs"] = []; store["errors"] = 0; store["calls"] = 0; fwd[0] = 0; cap.clear(); store["srec"] = []
        store["SL"] = serial_lists(store, solver) if arm() != "serial" else None
        torch.cuda.reset_peak_memory_stats()
        with contextlib_quiet():
            if arm() == "serial":              # README "Simple Inference" (the paper's path)
                solver.generate(images=[img], qas=[[Q1, None]], max_gen_len=8192, temperature=TEMP,
                                logits_processor=solver.create_logits_processor(cfg=CFG, text_top_k=1))
            else:                              # test_pure_jacobi.py
                solver.generate(images=[img], qas=[[Q1, None]], max_gen_len=11776, temperature=TEMP,
                                logits_processor=solver.create_logits_processor(cfg=CFG))
        ids = cap["ids"]
        pl = cap.get("prompt_len") or 0
        rec.update(ok=True, s=round(time.time() - t, 1), forwards=fwd[0], rounds=len(store["recs"]),
                   calls=store["calls"], record_errors=store["errors"], tokens=len(ids) - pl, has_eoss=8196 in ids[pl:],
                   peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), recs=pack(store["recs"]),
                   prompt_len=pl, image_tokens=sum(1 for x in ids[pl:] if 4 <= x <= 8195 or HI0 <= x < HI1),
                   image_tokens_hi=sum(1 for x in ids[pl:] if HI0 <= x < HI1), frame=frame(ids, pl))
        if arm() == "serial":                  # pair each recorded position with the token emitted there
            sr = [(h, int(HI0 <= ids[n] < HI1), k) for n, h, k in store["srec"] if n < len(ids)]
            rec.update(serial_positions=len(sr), serial_sum_mhi=sum(x[0] for x in sr),
                       serial_sum_var=sum(x[0] * (1 - x[0]) for x in sr), serial_n_hi=sum(x[1] for x in sr),
                       serial_mean_k=sum(x[2] for x in sr) / max(1, len(sr)))
    except Exception:
        rec.update(ok=False, s=round(time.time() - t, 1))
        OUT["errors"].append(f"image {i}: {traceback.format_exc()[-2000:]}")
    print("RESULT_IMG " + json.dumps(rec), file=REAL, flush=True)
    OUT["images"].append({k: v for k, v in rec.items() if k != "recs"})
    log("image", i, {k: v for k, v in rec.items() if k != "recs"})


def main():
    if RUN_STATUS == "DONE":
        print("run-once guard: DONE; results committed in research/q38_deadline_admission/exactness_audit/pure2/results/. Not re-running.", file=REAL)
        return
    print("run-once guard: OK to run", file=REAL, flush=True)
    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(900 if MODE == "cpu" else 2280)
    threading.Thread(target=heartbeat, daemon=True).start()
    env(); install(); fetch_code()
    if MODE == "gpu":
        assert LOOK in LOOKS, LOOK
        imgs = fetch_data()
        d = fetch_weights()
        solver, store, fwd, cap = load(d)
        for i in LOOKS[LOOK][0]:
            run_image(i, imgs[i], solver, store, fwd, cap)
    emit()


if __name__ == "__main__":
    main()
