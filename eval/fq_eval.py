"""Fake-quant quality check on the GPU: load MLX BF16 Qwen3.5-0.8B, replace weights with the dequantized
tensors of a forge export (layer_NN / layer_NN_mixer / lm_head .safetensors), and compute the same KL-512 /
top-1 / PPL metrics as quality.py eval against the BF16 reference.

    python eval/fq_eval.py <bf16 model dir> <export dir> <ref dir> <out json> [parts=mlp,mixer,head]
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from safetensors.numpy import load_file

src, exp, ref_dir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
parts = set((sys.argv[5] if len(sys.argv) > 5 else "mlp,mixer,head").split(","))


def deq(t, k):
    s = t[f"{k}.scale"].astype(np.float32).reshape(-1, 1)
    if f"{k}.int8" in t:
        return t[f"{k}.int8"].astype(np.float32) * s
    if f"{k}.weight" in t:
        return t[f"{k}.weight"].astype(np.float32)
    lut, idx = t[f"{k}.lut"].astype(np.float32), t[f"{k}.idx"].astype(np.int64)
    cd = lut.shape[1]
    w = lut[idx]                                     # (Cout/cd, Cin, cd)
    return w.transpose(0, 2, 1).reshape(-1, idx.shape[1]) * s


model, _ = load(src)
lm = model.language_model
P = "language_model.model.layers.{}.{}.weight"
new = []
for f in sorted(exp.glob("layer_*.safetensors")):
    i = int(f.stem.split("_")[1])
    mixer = f.stem.endswith("_mixer")
    if ("mixer" if mixer else "mlp") not in parts:
        continue
    t = load_file(str(f))
    keys = sorted({k.rsplit(".", 1)[0] for k in t})
    for k in keys:
        name = k if mixer else f"mlp.{k}_proj"
        new.append((P.format(i, name), mx.array(deq(t, k)).astype(mx.bfloat16)))
model.load_weights(new, strict=False)
head = None
if "head" in parts and (exp / "lm_head.safetensors").exists():
    head = mx.array(deq(load_file(str(exp / "lm_head.safetensors")), "lm_head")).astype(mx.bfloat16)
print(f"replaced {len(new)} matrices, head {'quantized' if head is not None else 'bf16'}", flush=True)


def logits(seq):
    ids = mx.array(seq[:-1])[None]
    if head is None:
        z = model(ids)
    else:
        z = lm.model(ids) @ head.T
    return np.array(z[0].astype(mx.float32))


def partition_metrics(z, ref_ids, ref_lp, targets):
    z = np.asarray(z, dtype=np.float64)
    z -= z.max(axis=1, keepdims=True)
    lpq = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    rows = np.arange(len(z))
    qk = lpq[rows[:, None], ref_ids]
    pp = np.asarray(ref_lp, dtype=np.float64)
    p = np.exp(pp)
    pt = np.maximum(1 - p.sum(axis=1), 1e-12)
    qt = np.maximum(1 - np.exp(qk).sum(axis=1), 1e-12)
    kl = (p * (pp - qk)).sum(axis=1) + pt * (np.log(pt) - np.log(qt))
    return kl, np.argmax(z, axis=1) == ref_ids[:, 0], -lpq[rows, targets]


tr = np.load(ref_dir / "trace.npz")
lengths = tr["lengths"].astype(int)
starts = np.r_[0, np.cumsum(lengths)[:-1]]
r = np.load(ref_dir / "ref.npz")
kls, agr, nlls, off = [], [], [], 0
for s0, n0 in zip(starts, lengths):
    s = tr["ids"][s0:s0 + n0].astype(np.int64)
    n = len(s) - 1
    kl, a, nll = partition_metrics(logits(s), r["ids"][off:off + n], r["lp"][off:off + n], s[1:])
    kls.append(kl); agr.append(a); nlls.append(nll); off += n
kl, agr, nll = np.concatenate(kls), np.concatenate(agr), np.concatenate(nlls)
res = {"export": str(exp), "parts": sorted(parts), "positions": len(kl), "mean_kl": float(kl.mean()),
       "p99_kl": float(np.quantile(kl, .99)), "top1_agree": float(agr.mean()), "ppl": float(np.exp(nll.mean())),
       "ref_ppl": float(np.exp(r["nll"].astype(np.float64).mean()))}
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res))
