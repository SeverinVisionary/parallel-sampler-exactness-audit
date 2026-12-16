"""Tier 0 (CPU) for Lumina-mGPT-2.0's speculative Jacobi sampler (Alpha-VLLM/Lumina-mGPT-2.0 @0a54b9e0).

The shipped script scripts/sample.sh runs generate.py with --speculative_jacobi --temperature 1.0 --top_k 4096.

Verbatim code under test (pinned evidence copies, sha256-checked; nothing else from the repo is run):
  - class SpeculativeSampler, lumina_mgpt/generate_examples/sjds.py (whole file; its one import,
    multinomial_token_sample, is taken verbatim from logit_processor_3dim_static.py)
  - MultiTokensInterleavedTopKLogitsWarper, TopnsigmaLogitsWarper3d, get_statistics_with_invalid_values,
    get_topnsigma_mask, multinomial_token_sample from lumina_mgpt/generate_examples/logit_processor_3dim_static.py
    (extracted by name with ast; the module itself imports the repo's data package, so it is not exec'd whole).
  The Jacobi pipeline's create_logits_processor (jacobi_utils_static.py L346-377) installs
  [MultiTokensVLLogitsProcessor, MultiTokensInterleavedTopKLogitsWarper, TopnsigmaLogitsWarper3d(n=1)] and the
  sampler is built with that list as its logits_processor (L981-985). The VL processor is omitted here: at an image
  position it only sets non-image logits to -inf, and the toy already gives them -1e4 (top-k removes them).
  The serial path (inference_solver.py create_logits_processor L514-548) has CFG, VL and top-k, but no top-n-sigma.

Suspects (read from the code):
  F  get_reject_sampling_logits: valid_mask = (sum (p - min(q, .99))+ + 1e-7 > 1); where it is False, i.e. whenever
     the residual has mass below 1 (p and q overlap), the residual is REPLACED by p. The rejection resample is then
     drawn from the target, not from (p - q)+.
  N  reject_sampling_single_token re-runs the (residual or p) log-probs through the processor list, so top-n-sigma
     re-truncates them with a sigma computed from the log-probs themselves.
  C  q is clamped at 0.99 inside the residual, so a one-hot draft leaves (p(d) - .99)+ at d.
  S  (not a sampler defect) the accelerated path's target has top-n-sigma, the serial path's does not.

Toy: one Jacobi step at the first image position after the prompt [0, <img_start>, h, w, c]; one draft at slot 1.
4,000 image tokens (4..4003); rank-linear logits, sharp or broad. The code's exact law of the committed token:
    law = sum_d q(d) [ a(d) e_d + (1 - a(d)) r_code(d) ],  a = min(1, p(d) / max(q(d), 1e-7)),
with r_code from the verbatim get_reject_sampling_logits and processor list. A Monte Carlo run of the verbatim
SpeculativeSampler.__call__ checks the exact computation.

Draft cases:
  rnd    q one-hot at a uniform image token (the pipeline's random init)
  near   q = the processed target of slightly perturbed logits (a carried draft: last iteration's row)
  far    q = the processed target of the other row shape
Arms: code (verbatim), fix (residual (p - q)+ / Z, no fallback, no re-processing).

usage: python tier0_lmg2.py CASE ARM [row=broad|sharp] [N=20000] [seed=0]
"""
import ast, contextlib, hashlib, io, json, math, os, sys, types
import torch
import torch.nn.functional as F
from torch import nn
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

HERE = os.path.dirname(os.path.abspath(__file__))
SJDS = os.path.join(HERE, "evidence_LMG2_0a54b9e0_sjds.py")
LP = os.path.join(HERE, "evidence_LMG2_0a54b9e0_logit_processor_3dim_static.py")
assert hashlib.sha256(open(SJDS, "rb").read()).hexdigest() == "986433d48d4cc4d076cd049da1abe66526386a263ec7f13fc94f79b99111d1a4"
assert hashlib.sha256(open(LP, "rb").read()).hexdigest() == "9aa56406286d65cecfe6da28d6eccc7dc0d0ea0cf13055168714e96df90ea1c1"

src = open(LP).read()
want = {"MultiTokensInterleavedTopKLogitsWarper", "TopnsigmaLogitsWarper3d", "get_statistics_with_invalid_values",
        "get_topnsigma_mask", "multinomial_token_sample"}
segs = [ast.get_source_segment(src, n) for n in ast.parse(src).body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in want]
assert len(segs) == len(want)
lns = {"torch": torch, "nn": nn, "F": F, "math": math, "LogitsProcessor": LogitsProcessor}
exec(compile("\n\n".join(segs) + "\n", "LMG2_0a54b9e0_logit_processor_3dim_static", "exec"), lns)
stub = types.ModuleType("logit_processor_3dim_static"); stub.multinomial_token_sample = lns["multinomial_token_sample"]
sys.modules["logit_processor_3dim_static"] = stub
sns = {"__name__": "sjds"}
exec(compile(open(SJDS).read(), "LMG2_0a54b9e0_sjds", "exec"), sns)
SpeculativeSampler = sns["SpeculativeSampler"]

V = 8900
START, END = 8197, 8196
SUP = torch.arange(4, 4004)
NS = len(SUP)
TOPK = 2048                       # shipped 4096 of 8192 image tokens; same fraction of the toy's 4000
PROMPT = [0, START, 8806, 8806]

TOPK_W = lns["MultiTokensInterleavedTopKLogitsWarper"](image_top_k=TOPK, text_top_k=10, image_start_token_id=START,
                                                     image_end_token_id=END)
NSIG_W = lns["TopnsigmaLogitsWarper3d"](n=1)
PL = LogitsProcessorList([TOPK_W, NSIG_W])          # accelerated path (Jacobi pipeline)
PL_SERIAL = LogitsProcessorList([TOPK_W])           # serial path: no top-n-sigma


def row(shape, seed, jitter=0.0):
    g = torch.Generator().manual_seed(seed)
    slope = {"sharp": 0.012, "broad": 0.0012}[shape]
    perm = torch.randperm(NS, generator=torch.Generator().manual_seed(1000 + seed))
    z = torch.full((V,), -1e4, dtype=torch.float32)
    v = -slope * torch.arange(NS, dtype=torch.float32) * 4.0
    v[:3] += torch.tensor([3.0, 2.0, 1.5])
    if jitter:
        v = v + jitter * torch.randn(NS, generator=g)
    z[SUP[perm]] = v
    return z


def procs(pl, ids, z):
    return pl(torch.tensor([ids]), z.view(1, 1, V)).view(V)


def exact(case, arm, shape, seed):
    ids = PROMPT + [4]
    z = row(shape, seed)
    p = F.softmax(procs(PL, ids, z), -1)
    p_serial = F.softmax(procs(PL_SERIAL, ids, z), -1)
    other = "sharp" if shape == "broad" else "broad"
    if case == "near":
        q = F.softmax(procs(PL, ids, row(shape, seed, jitter=0.3)), -1)
    elif case == "far":
        q = F.softmax(procs(PL, ids, row(other, seed + 7)), -1)
    smp = SpeculativeSampler(generator=None, logits_processor=PL, logits_warper=None)
    law = torch.zeros(V, dtype=torch.float64)
    fallback_mass = 0.0
    if case == "rnd":
        drafts = [(int(d), 1.0 / NS) for d in SUP]
    else:
        drafts = [(int(d), float(q[d])) for d in torch.nonzero(q > 0).flatten()]
    for d, w in drafts:
        qd = torch.zeros(V) if case == "rnd" else q.clone()
        if case == "rnd":
            qd[d] = 1.0
        a = min(1.0, float(p[d]) / max(float(qd[d]), 1e-7))
        law[d] += w * a
        if a >= 1.0:
            continue
        if arm == "fix":
            r = (p.double() - qd.double()).clamp(min=0); r = r / r.sum()
        else:
            pr = smp.get_reject_sampling_logits(p.view(1, 1, V), qd.view(1, 1, V)).view(V)
            dl = (p.double() - qd.double().clamp(max=0.99)).clamp(min=0)
            if float(dl.sum()) + 1e-7 <= 1.0:
                fallback_mass += w * (1 - a)
            with contextlib.redirect_stdout(io.StringIO()):
                r = F.softmax(procs(PL, ids, pr), -1).double()
        law += w * (1 - a) * r
    tv = lambda x, y: round(0.5 * float((x.double() - y.double()).abs().sum()), 6)
    return dict(case=case, arm=arm, row=shape, seed=seed, supp_target=int((p > 0).sum()),
                supp_serial=int((p_serial > 0).sum()), mass=round(float(law.sum()), 9),
                rejection_mass=round(float(1 - sum(w * min(1.0, float(p[d]) / max((1.0 if case == "rnd" else float(q[d])), 1e-7))
                                                for d, w in drafts)), 6),
                fallback_share_of_rejections=round(fallback_mass, 6),
                tv_code_vs_target=tv(law, p), tv_code_vs_serial=tv(law, p_serial),
                tv_target_vs_serial=tv(p, p_serial)), law, p, (None if case == "rnd" else q), ids


def mc(case, arm, N, seed, law, p, q, ids):
    gen = torch.Generator().manual_seed(7000 + seed)
    smp = SpeculativeSampler(generator=gen, logits_processor=PL, logits_warper=None)
    counts = torch.zeros(V, dtype=torch.float64)
    adv = torch.stack([p, p]).unsqueeze(0)
    for _ in range(N):
        if case == "rnd":
            d = int(SUP[torch.randint(0, NS, (1,), generator=gen)]); qd = torch.zeros(V); qd[d] = 1.0
        else:
            d = int(torch.multinomial(q, 1, generator=gen)); qd = q
        dp = torch.stack([torch.zeros(V), qd]).unsqueeze(0)
        at = torch.multinomial(adv[0], 1, generator=gen).view(1, 2)
        with contextlib.redirect_stdout(io.StringIO()):
            _, toks, _ = smp(draft_tokens=torch.tensor([[ids[-1], d]]), advanced_tokens=at, draft_prob=dp,
                             advanced_prob=adv.clone(), all_collected_input_ids=torch.tensor([ids]))
        counts[int(toks[0, 0])] += 1
    order = torch.argsort(p.double(), descending=True)
    head, rest = order[:20], order[20:]
    rest = rest[p[rest] > 0]
    cells = [[int(t)] for t in head]
    if len(rest):
        cs = torch.cumsum(p[rest].double(), 0); tot = float(cs[-1])
        cells += [c for c in (rest[(cs > tot * b / 5) & (cs <= tot * (b + 1) / 5)].tolist() for b in range(5)) if c]
    cells.append(sorted(set(range(V)) - {t for c in cells for t in c}))
    def chi(ref):
        x2, df = 0.0, -1
        for c in cells:
            e = N * float(ref[c].double().sum()); o = float(counts[c].sum())
            if e > 1e-9:
                x2 += (o - e) ** 2 / e; df += 1
            elif o > 0:
                return float("inf"), df
        return x2, df
    def pval(x2, df):
        if not math.isfinite(x2):
            return 0.0
        zz = ((x2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
        return 0.5 * math.erfc(zz / math.sqrt(2))
    xc, dc = chi(law); xt, dt = chi(p)
    return dict(N=N, chi2_vs_exact_code=round(xc, 1), df=dc, p_vs_exact_code=pval(xc, dc),
                chi2_vs_target=round(xt, 1) if math.isfinite(xt) else "inf", p_vs_target=pval(xt, dt))


if __name__ == "__main__":
    a = sys.argv[1:]
    case, arm = a[0], a[1]
    shape = a[2] if len(a) > 2 else "broad"
    N = int(a[3]) if len(a) > 3 else 20000
    seed = int(a[4]) if len(a) > 4 else 0
    out, law, p, q, ids = exact(case, arm, shape, seed)
    if N > 0 and arm == "code":
        out.update(mc(case, arm, N, seed, law, p, q, ids))
    print(json.dumps(out), flush=True)
