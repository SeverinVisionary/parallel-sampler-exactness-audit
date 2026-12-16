"""Tier 0 (CPU) for PURE (nonwhy/PURE @2c6ae901, ICCV 2025), whose Jacobi path reuses SJD's sampler.

Verbatim code under test (pinned evidence copies, sha256-checked):
  - class SpeculativeSampler, pure/utils/jacobi_iteration_pure.py L134-315 (textually identical to SJD @b389cfb2)
  - MultiTokensVLLogitsProcessor and MultiTokensInterleavedTopKLogitsWarper, pure/utils/logit_processor_3dim.py.
    PURE's top-k is entropy-dependent: k = round(1 + 1999 * sigmoid(H - 5)), with H the entropy of softmax(scores)
    averaged over EVERY slot of the multi-token call (`.mean()` at L202).
  - transformers 4.47.1 TemperatureLogitsWarper appended after the user list (temperature != 1), as
    GenerationMixin does; for transformers 4.43-4.44 the warper arrives as `logits_warper` instead, and both the
    main call (L106-108) and the residual (L226-229) apply processor-then-warper, so the math is the same.
  - The shipped script (pure/test_pure_jacobi.py) runs scheme 'speculative_jacobi' at temperature 0.9.

Two suspects:
  R  the residual (p - q)+ is re-run through the processor list: re-tempered to (p - q)+^(1/T), and re-truncated
     with a k computed from the residual's own entropy (inherited from SJD; SJD is exact at T = 1 with a static k).
  K  the main call's k is one number for the whole slab, set by the mean entropy of all L slots. Slot 0's target
     therefore depends on the drafts at slots 1..L-1, unlike PURE's serial decoder, whose k comes from the slot's
     own entropy (L = 1).

Reference: the serial law at slot 0, softmax(processors(logits_0)) with a one-slot call.

Toy: prompt [0, <img_start>, h, w] with 8x8 latent (h = w = 8806), one committed image token c, then one Jacobi
round with L = 4 random one-hot drafts (PURE's random init). Image tokens 4..4003; the model's logits at a slot
depend only on the parity of the previous token: an even token gives a sharp row (entropy ~3.5 nats), an odd one a
broad row (~6.5). Drafts are uniform over the 4000 tokens, so slots 1..3 change the slab-mean entropy and with it k.

Decomposition (exact only, not the code): tv_slab_k_only replaces the processed residual by the claimed
(p - q)+, so it isolates K.

Exact law of the committed slot-0 token under the code: enumerate d1 over all 4000 tokens and the parities of
d2, d3 (4 equally likely cases), run the verbatim processors for the target and for the residual, and mix:
    law = E[ p_jac(d1) * e_d1 + (1 - p_jac(d1)) * residual_processed(d1) ].
A Monte Carlo run through the verbatim SpeculativeSampler checks that the exact computation matches the code.

Arms (processors | temperature):
  pure09    entropy top-k | 0.9    shipped config               predicted biased (R + K)
  pure10    entropy top-k | 1.0    isolates K and the residual's entropy-k
  static09  static k=1000 | 0.9    isolates the residual re-tempering (SJD's T != 1 defect)
  static10  static k=1000 | 1.0    null control, expected exact
  fix09     entropy top-k | 0.9    FIX: per-slot k (one-slot processor call per slot) and residual (p~ - q)+ of
                                   the processed target, not re-processed; expected exact
  sfix09    static k=1000 | 0.9    FIX for SJD's T != 1 defect: residual (p~ - q)+ not re-processed; expected exact

usage: python tier0_pure.py ARM [c_parity=0|1] [N_mc=20000] [seed=0]
"""
import contextlib, hashlib, io, json, math, os, sys
import torch
import torch.nn.functional as F
from torch import nn
from transformers.generation.logits_process import LogitsProcessorList, TemperatureLogitsWarper

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "evidence_PURE_2c6ae901_jacobi_iteration_pure.py")
PRC = os.path.join(HERE, "evidence_PURE_2c6ae901_logit_processor_3dim.py")
SJD_PRC = os.path.join(HERE, "evidence_SJD_b389cfb2_logit_processor_3dim.py")
assert hashlib.sha256(open(SRC, "rb").read()).hexdigest() == "17ebc1efb269e33e0e124414d54283661bc8689548dbb17432ec75d4805c4be0"
assert hashlib.sha256(open(PRC, "rb").read()).hexdigest() == "e29346cf0d7d1ed52e95ea599a5c53e2df0dfb5561907222e604f48c649fce4d"
assert hashlib.sha256(open(SJD_PRC, "rb").read()).hexdigest() == "cabc0240351f6393191875d1647cfcfef1ba8a94ea9a38ec25412978931656b9"

lines = open(SRC).read().split("\n")
cls = lines[133:315]                                       # L134-315
assert cls[0].startswith("class SpeculativeSampler") and "return first_misaligned_token_inds, resampled_target_tokens" in cls[-1]
ns = {"torch": torch, "F": F, "nn": nn}
exec(compile("\n".join(cls) + "\n", "PURE_2c6ae901_L134-315", "exec"), ns)
SpeculativeSampler = ns["SpeculativeSampler"]
pns, sns = {}, {}
exec(compile(open(PRC).read(), "PURE_2c6ae901_logit_processor_3dim", "exec"), pns)
exec(compile(open(SJD_PRC).read(), "SJD_b389cfb2_logit_processor_3dim", "exec"), sns)

V = 8900
START, END, EOL = 8197, 8196, 8803
HW = 8804 + 2                                              # h_grids = w_grids = 2 -> 8x8 latent
SUP = torch.arange(4, 4004)
NS = len(SUP)
PROMPT = [0, START, HW, HW]
L = 4

with contextlib.redirect_stdout(io.StringIO()):
    VL = pns["MultiTokensVLLogitsProcessor"](image_start_token_id=START, image_end_token_id=END,
                                             image_next_line_token_id=EOL, patch_size=32, voc_size=V, device="cpu")
    ETOPK = pns["MultiTokensInterleavedTopKLogitsWarper"](image_top_k=2000, text_top_k=1,
                                                         image_start_token_id=START, image_end_token_id=END)
    ETOPK.current_image_size = [torch.tensor(8), torch.tensor(8)]    # set by the real run at image positions 1-2
    ETOPK.image_entropies = []
    STOPK = sns["MultiTokensInterleavedTopKLogitsWarper"](image_top_k=1000, text_top_k=1,
                                                         image_start_token_id=START, image_end_token_id=END)


IDENT = LogitsProcessorList([])              # fix: the verbatim sampler with an empty residual processor list


def proc_list(arm):
    topk = {"pure09": ETOPK, "pure10": ETOPK, "static09": STOPK, "static10": STOPK, "fix09": ETOPK, "sfix09": STOPK}[arm]
    pl = LogitsProcessorList([VL, topk])
    if arm.endswith("09"):
        pl.append(TemperatureLogitsWarper(0.9))
    return pl


def make_rows(seed):
    """Two model rows over the 4000 image tokens: sharp (even context) and broad (odd context)."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for slope in (0.012, 0.0012):                          # sharp, broad: rank-linear logits
        perm = torch.randperm(NS, generator=g)
        z = torch.full((V,), -1e4, dtype=torch.double)       # off-support: far below every tail logit
        z[SUP[perm]] = -slope * torch.arange(NS, dtype=torch.double) * 4.0
        z[SUP[perm[:3]]] += torch.tensor([3.0, 2.0, 1.5], dtype=torch.double)   # a small head
        rows.append(z)
    return rows


def entropy(z):
    p = F.softmax(z[SUP], -1)
    return float(-(p * p.log()).sum())


def run_procs(pl, committed, logits):
    with contextlib.redirect_stdout(io.StringIO()):
        VL.image_start_token_id_index = None; VL.h_latent_dim = VL.w_latent_dim = None
        return pl(torch.tensor([committed]), logits)


def exact(arm, cpar, seed):
    rows = make_rows(seed)
    pl = proc_list(arm)
    c = int(SUP[0]) + cpar                                 # token 4 (even) or 5 (odd)
    committed = PROMPT + [c]
    z0 = rows[cpar % 2]
    serial = F.softmax(run_procs(pl, committed, z0.view(1, 1, V)).view(V), -1)
    law = torch.zeros(V, dtype=torch.double)
    law_rc = torch.zeros(V, dtype=torch.double)            # decomposition: residual as claimed, (p - q)+ unprocessed
    smp = SpeculativeSampler(generator=None, reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
                             reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
                             sampling_last_draft_token=torch.zeros((1,), dtype=torch.long))
    ks = []
    for p1 in (0, 1):
        for p2 in (0, 1):
            for p3 in (0, 1):
                logits = torch.stack([z0, rows[p1], rows[p2], rows[p3]]).unsqueeze(0)
                if arm == "fix09":                                                # per-slot k: slot 0 alone
                    pj = F.softmax(run_procs(pl, committed, z0.view(1, 1, V)), -1)[0, 0]
                else:
                    pj = F.softmax(run_procs(pl, committed, logits), -1)[0, 0]      # slot 0 target in the slab
                ks.append(int((pj > 0).sum()))
                d1s = SUP[(SUP % 2) == p1]
                w = 1.0 / NS / 4                                                  # P(d1) * P(par2, par3)
                acc = pj[d1s]
                law[d1s] += w * acc
                law_rc[d1s] += w * acc
                for d, a in zip(d1s.tolist(), acc.tolist()):
                    if a >= 1.0:
                        continue
                    q = torch.zeros(V, dtype=torch.double); q[d] = 1.0
                    if arm in ("fix09", "sfix09"):                                # residual not re-processed
                        r = (pj - q).clamp(min=0); r = r / r.sum()
                    else:
                        pos = smp.get_reject_sampling_logits(pj, q).view(1, 1, V)
                        r = F.softmax(run_procs(pl, committed, pos).view(V), -1)
                    law += w * (1 - a) * r
                    rc = (pj - q).clamp(min=0); law_rc += w * (1 - a) * rc / rc.sum()
    tv = 0.5 * float((law - serial).abs().sum())
    return dict(arm=arm, c_parity=cpar, seed=seed, H_sharp=round(entropy(rows[0]), 3), H_broad=round(entropy(rows[1]), 3),
                k_serial=int((serial > 0).sum()), k_slab=sorted(set(ks)), mass=round(float(law.sum()), 9),
                tv_code_vs_serial=round(tv, 6),
                tv_slab_k_only=round(0.5 * float((law_rc - serial).abs().sum()), 6)), law, serial, rows, pl, committed


def mc(arm, cpar, N, seed, law, serial, rows, pl, committed):
    """Verbatim SpeculativeSampler, one Jacobi round; slot-0 committed token frequencies vs the exact law."""
    gen = torch.Generator().manual_seed(5000 + seed)
    smp = SpeculativeSampler(generator=gen, reject_sampling_relative_ids=-torch.ones(1, dtype=torch.long),
                             reject_sampling_draft_token_logits=torch.zeros((1, V), dtype=torch.long),
                             sampling_last_draft_token=torch.zeros((1,), dtype=torch.long))
    counts = torch.zeros(V, dtype=torch.double)
    for _ in range(N):
        d = SUP[torch.randint(0, NS, (L - 1,), generator=gen)]
        inp = torch.cat([torch.tensor([committed[-1]]), d]).view(1, L)
        dsc = torch.cat([torch.zeros(1, 1, V, dtype=torch.double),
                         torch.zeros(1, L - 1, V, dtype=torch.double).scatter(-1, d.view(1, -1, 1), 1.0)], 1)
        logits = torch.stack([rows[committed[-1] % 2]] + [rows[int(t) % 2] for t in d]).unsqueeze(0)
        if arm == "fix09":                     # per-slot k: one-slot call per slot with its own prefix
            pre = committed + d.tolist()
            probs = torch.stack([F.softmax(run_procs(pl, pre[:len(committed) + i], logits[:, i:i + 1]), -1)[0, 0]
                                 for i in range(L)]).unsqueeze(0)
        else:
            probs = F.softmax(run_procs(pl, committed, logits), -1)
        nt = torch.multinomial(probs.view(L, V), 1, generator=gen).view(1, L)
        with contextlib.redirect_stdout(io.StringIO()):
            VL.image_start_token_id_index = None; VL.h_latent_dim = VL.w_latent_dim = None
            _, nt2, _ = smp(draft_tokens=inp, advanced_tokens=nt, draft_prob=dsc, advanced_prob=probs,
                            logits_processor=(IDENT if arm in ("fix09", "sfix09") else pl), logits_warper=None,
                            all_collected_input_ids=torch.tensor([committed]))
        counts[int(nt2[0, 0])] += 1
    # cells: the serial law's 20 most likely tokens one by one, the rest in 10 equal-mass bins by serial rank
    order = torch.argsort(serial, descending=True)
    head, rest = order[:20], order[20:]
    rest = rest[serial[rest] > 0]
    cs = torch.cumsum(serial[rest], 0); tot = float(cs[-1])
    cells = [[int(t)] for t in head] + [rest[(cs > tot * b / 10) & (cs <= tot * (b + 1) / 10)].tolist() for b in range(10)]
    cells.append(sorted(set(range(V)) - {int(t) for cell in cells for t in cell}))            # outside serial support
    def chi(ref):
        x2, df = 0.0, -1
        for cell in cells:
            e = N * float(ref[cell].sum()); o = float(counts[cell].sum())
            if e > 0:
                x2 += (o - e) ** 2 / e; df += 1
            elif o > 0:
                return float("inf"), df
        return x2, df
    def pval(x2, df):
        if not math.isfinite(x2):
            return 0.0
        z = ((x2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
        return 0.5 * math.erfc(z / math.sqrt(2))
    xc, dc = chi(law); xs, ds = chi(serial)
    return dict(N=N, chi2_vs_exact_code=round(xc, 1), df=dc, p_vs_exact_code=pval(xc, dc),
                chi2_vs_serial=round(xs, 1) if math.isfinite(xs) else "inf", p_vs_serial=pval(xs, ds))


if __name__ == "__main__":
    a = sys.argv[1:]
    arm = a[0]; cpar = int(a[1]) if len(a) > 1 else 0
    N = int(a[2]) if len(a) > 2 else 20000; seed = int(a[3]) if len(a) > 3 else 0
    out, law, serial, rows, pl, committed = exact(arm, cpar, seed)
    if N > 0:
        out.update(mc(arm, cpar, N, seed, law, serial, rows, pl, committed))
    print(json.dumps(out), flush=True)
