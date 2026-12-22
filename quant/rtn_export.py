"""Plain (no GPTQ, no rotation) export of a small Qwen3.5 checkpoint in the layout anemll-forge's
coreai/qwen38_coreai_build.py reads via qwen38_ane_model.layer_quant / Head:

  layer_NN.safetensors   gate/up/down as INT8 per output channel (symmetric, round to nearest), metadata basis=none
  lm_head.safetensors    tied embedding as LUT8 per tensor (256 centroids, 1-D k-means) + per-row scale

In int8 mode mixers (DeltaNet / attention projections) are not exported: the builder then takes them dense from the checkpoint.

    python quant/rtn_export.py <hf model dir> <export dir> [int8 | lut4]

lut4 also exports the mixers and a 4-bit head. This is the baseline without GPTQ; the recipe used is quant/gptq.sh.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

model, out = Path(sys.argv[1]), Path(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "int8"      # int8: MLP INT8, head LUT8 | lut4: MLP + mixers + head LUT4
MIXERS = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
          "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
out.mkdir(parents=True, exist_ok=True)
cfg = json.loads((model / "config.json").read_text())
tc = cfg.get("text_config", cfg)
wmap = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]


def get(name):
    with safe_open(model / wmap[name], framework="pt") as f:
        return f.get_tensor(name).float()


def int8_rows(w):
    s = w.abs().amax(1).clamp_min(1e-8) / 127.0
    q = torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8)
    err = ((q.float() * s[:, None]) - w).pow(2).mean().sqrt() / w.pow(2).mean().sqrt()
    return q, s.to(torch.float16), float(err)


def lut_rows(W, k, n_sample=2_000_000, iters=25):
    """Per-tensor LUT of k centroids on rows scaled to [-1, 1] by their max |w| (per-row scale), 1-D Lloyd."""
    s = W.abs().amax(1).clamp_min(1e-8)
    X = (W / s[:, None]).numpy().astype(np.float32)
    flat = X.reshape(-1)
    sample = flat if flat.size <= n_sample else np.random.default_rng(0).choice(flat, n_sample, replace=False)
    c = np.quantile(sample, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        a = np.searchsorted((c[1:] + c[:-1]) / 2, sample)
        sums, cnt = np.bincount(a, sample, k), np.bincount(a, minlength=k)
        c = np.sort(np.where(cnt > 0, sums / np.maximum(cnt, 1), c))
    edges = (c[1:] + c[:-1]) / 2
    idx = np.empty(X.shape, np.uint8)
    for r in range(0, X.shape[0], 8192):
        idx[r:r + 8192] = np.searchsorted(edges, X[r:r + 8192])
    lut = c.astype(np.float16).reshape(k, 1)
    Wn = W.numpy()
    rec = lut[idx, 0].astype(np.float32) * s.numpy()[:, None]
    err = float(np.sqrt(((rec - Wn) ** 2).mean() / (Wn ** 2).mean()))
    return torch.from_numpy(lut), torch.from_numpy(idx), s.to(torch.float16), err


L = tc["num_hidden_layers"]
pre = "model.language_model.layers.{}.mlp.{}_proj.weight"
for i in range(L):
    t, errs = {}, []
    for m in ("gate", "up", "down"):
        W = get(pre.format(i, m))
        if MODE == "lut4":
            t[f"{m}.lut"], t[f"{m}.idx"], t[f"{m}.scale"], e = lut_rows(W, 16)
        else:
            t[f"{m}.int8"], t[f"{m}.scale"], e = int8_rows(W)
        errs.append(e)
    save_file(t, str(out / f"layer_{i:02d}.safetensors"), metadata={"basis": "none"})
    if MODE == "lut4":
        tm, merr = {}, []
        for name in MIXERS:
            key = f"model.language_model.layers.{i}.{name}.weight"
            if key in wmap:
                tm[f"{name}.lut"], tm[f"{name}.idx"], tm[f"{name}.scale"], e = lut_rows(get(key), 16)
                merr.append(e)
        save_file(tm, str(out / f"layer_{i:02d}_mixer.safetensors"), metadata={"basis": "none"})
        print(f"layer {i:02d} {MODE} mlp err {max(errs):.4f} mixer err {max(merr):.4f}", flush=True)
    else:
        print(f"layer {i:02d} mlp int8 rel-rms err {max(errs):.4f}", flush=True)

# lm_head: tied to the embedding unless the checkpoint has its own
head_key = "lm_head.weight" if "lm_head.weight" in wmap else "model.language_model.embed_tokens.weight"
W = get(head_key)                                   # (vocab, hidden)
K = 16 if MODE == "lut4" and os.environ.get("HEAD_BITS", "4") == "4" else 256
lut, idx, s, err = lut_rows(W, K, n_sample=4_000_000)
save_file({"lm_head.lut": lut, "lm_head.idx": idx, "lm_head.scale": s}, str(out / "lm_head.safetensors"),
          metadata={"basis": "none"})
print(f"lm_head from {head_key}: LUT{int(np.log2(K))} {tuple(idx.shape)}, rel-rms err {err:.4f}")
