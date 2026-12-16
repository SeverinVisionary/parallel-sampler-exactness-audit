#!/usr/bin/env python3
"""Tier 0 CPU check of the fix for PURE defect M (AI-prepared, 2026-11-23; exploratory, not preregistered).

Defect M: PURE's Jacobi processor MultiTokensVLLogitsProcessor (utils/logit_processor_3dim.py L65) admits image
tokens 4-8195 only; the serial MultiModalLogitsProcessor (inference_solver.py L157) admits 4-8195 and 65536-73727.
Fix: give the Jacobi processor the serial processor's own suppress mask (one attribute; nothing else changes).

Check, on the verbatim classes (evidence copies, sha256 asserted; the serial class is extracted by name and its
hard-coded device "cuda" is replaced by "cpu"):
  for every position of a 512^2 frame (64 rows x (64 content + EOL), then <img_end>), and for slabs of L = 16 slots
  starting at every committed length, the set of finite logits at each slot under
    shipped Jacobi VL  vs  serial MM at the same prefix length  (expected: differ by exactly 65536-73727 on content)
    patched Jacobi VL  vs  serial MM                             (expected: identical at every slot)
Writes one JSON line to tier0_pure_mfix.jsonl.
"""
import ast, hashlib, json, math, os, sys
import torch
from transformers.generation.logits_process import LogitsProcessor, LogitsWarper

HERE = os.path.dirname(os.path.abspath(__file__))
PRC = os.path.join(HERE, "evidence_PURE_2c6ae901_logit_processor_3dim.py")
SOL = os.path.join(HERE, "evidence_PURE_2c6ae901_inference_solver.py")
SHA = {PRC: "e29346cf0d7d1ed52e95ea599a5c53e2df0dfb5561907222e604f48c649fce4d",
       SOL: "efb31d458e035ffc5660b029eb035db2b879ddf83034eb054d05a9868998d0df"}
for p, h in SHA.items():
    assert hashlib.sha256(open(p, "rb").read()).hexdigest() == h, p

V = 73728                      # smallest vocabulary holding both ranges (upper range ends at 73727)
START, END, EOL = 8197, 8196, 8803
GRID = 8804 + 16               # 512 / 32 = 16 grids -> 64 latent rows and columns
W, H, L = 64, 64, 16
HI = torch.arange(65536, 73728)


def quiet(fn):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn()


pns = {}
exec(compile(open(PRC).read(), "PURE_proc", "exec"), pns)
src = open(SOL).read()
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "MultiModalLogitsProcessor")
cls_src = ast.get_source_segment(src, cls)
n_cuda = cls_src.count('"cuda"')
sns = {"torch": torch, "math": math, "LogitsProcessor": LogitsProcessor, "LogitsWarper": LogitsWarper}
exec(compile(cls_src.replace('"cuda"', '"cpu"'), "PURE_serial_MM", "exec"), sns)


def make():
    kw = dict(image_start_token_id=START, image_end_token_id=END, image_next_line_token_id=EOL, patch_size=32, voc_size=V)
    jac = quiet(lambda: pns["MultiTokensVLLogitsProcessor"](device="cpu", **kw))
    ser = quiet(lambda: sns["MultiModalLogitsProcessor"](**kw))
    return jac, ser


jac0, ser0 = make()
jfix, _ = make()
jfix.suppress_token_mask = ser0.suppress_token_mask.clone()      # THE FIX
def reset(pr):
    """Per-image state the processors cache; cleared so each call sees only its own prefix."""
    pr.image_start_token_id_index = None; pr.h_latent_dim = pr.w_latent_dim = None
    return pr


allowed = lambda m: (~m).nonzero().flatten()
res = {"vocab": V, "serial_class_cuda_literals_replaced": n_cuda,
       "allowed_shipped": int((~jac0.suppress_token_mask).sum()), "allowed_serial": int((~ser0.suppress_token_mask).sum()),
       "shipped_minus_serial": int((~jac0.suppress_token_mask & ser0.suppress_token_mask).sum()),
       "serial_minus_shipped_is_upper_range": bool(torch.equal(allowed(~jac0.suppress_token_mask | ser0.suppress_token_mask), HI))}

frame = [START, GRID, GRID] + sum([[5] * W + [EOL] for _ in range(H)], [])   # content values do not matter here
prompt = [0, 1, 2]
N = len(frame) - 3 + 1         # next-token positions inside the frame: W*H content + H EOL + 1 <img_end>
g = torch.Generator().manual_seed(0)
stats = {"positions": 0, "slab_slots": 0, "ship_eq_serial": 0, "ship_diff_is_upper": 0, "fix_eq_serial": 0,
         "forced_positions": 0, "fix_neq": []}
fin = lambda s: torch.isfinite(s) & (s > torch.finfo(s.dtype).min)


def serial_set(t):
    """Serial MM at prefix length t (tokens after the two size headers); returns the finite mask of its row."""
    ids = torch.tensor([prompt + frame[:3 + t]])
    ser = reset(ser0)
    s = torch.randn(1, V, generator=g)
    return fin(quiet(lambda: ser(ids, s.clone()))[0])


ser_cache = {}                 # rolling window: serial sets for prefix lengths t .. t + L - 1
for t in range(0, N):          # committed length after the headers
    for u in range(t, min(t + L, N)):
        if u not in ser_cache:
            ser_cache[u] = serial_set(u)
    ser_cache.pop(t - 1, None)
    if t % 500 == 0:
        print('progress', t, N, file=sys.stderr, flush=True)
    ids = torch.tensor([prompt + frame[:3 + t]])
    Ls = min(L, N - t)
    s = torch.randn(1, Ls, V, generator=g)
    jac, jf = reset(jac0), reset(jfix)
    a = fin(quiet(lambda: jac(ids, s.clone()))[0])
    b = fin(quiet(lambda: jf(ids, s.clone()))[0])
    for i in range(Ls):
        r = ser_cache[t + i]
        stats["slab_slots"] += 1
        if i == 0:
            stats["positions"] += 1
        forced = int(r.sum()) == 1
        stats["forced_positions"] += int(forced and i == 0)
        stats["ship_eq_serial"] += int(torch.equal(a[i], r))
        diff = r & ~a[i]
        stats["ship_diff_is_upper"] += int(torch.equal(diff.nonzero().flatten(), HI) and not (a[i] & ~r).any())
        ok = torch.equal(b[i], r)
        stats["fix_eq_serial"] += int(ok)
        if not ok and len(stats["fix_neq"]) < 5:
            stats["fix_neq"].append((t, i, int(b[i].sum()), int(r.sum())))
res.update(stats)
res["pass"] = (res["serial_minus_shipped_is_upper_range"] and res["shipped_minus_serial"] == 0
               and res["fix_eq_serial"] == res["slab_slots"]
               and res["ship_diff_is_upper"] == res["slab_slots"] - res["ship_eq_serial"])
print(json.dumps(res))
with open(os.path.join(HERE, "tier0_pure_mfix.jsonl"), "a") as f:
    f.write(json.dumps(res) + "\n")
sys.exit(0 if res["pass"] else 1)
