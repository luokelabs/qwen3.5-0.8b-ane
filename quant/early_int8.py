"""Replaces the first layers of a 4-bit export by 8-bit weights (round to nearest, one scale per output row).

The first 8 layers cause about two thirds of what 4 bits lose on CMMLU (docs/results.md).

    python quant/early_int8.py <hf model dir> <4-bit export dir> <out dir> [number of layers, default 8]
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

model, src, out = map(Path, sys.argv[1:4])
n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
wmap = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
out.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.safetensors")):
    parts = f.stem.split("_")
    if parts[0] != "layer" or int(parts[1]) >= n:
        shutil.copyfile(f, out / f.name)
        continue
    with safe_open(f, framework="pt") as t:
        meta, names = t.metadata(), sorted({k.rsplit(".", 1)[0] for k in t.keys()})
    new = {}
    for k in names:
        key = f"model.language_model.layers.{int(parts[1])}." + (k if f.stem.endswith("_mixer") else f"mlp.{k}_proj") + ".weight"
        with safe_open(model / wmap[key], framework="pt") as t:
            w = t.get_tensor(key).float()
        s = (w.abs().amax(1).clamp_min(1e-8) / 127).to(torch.float16)
        new[f"{k}.int8"] = torch.round(w / s.float()[:, None]).clamp(-127, 127).to(torch.int8)
        new[f"{k}.scale"] = s
    save_file(new, str(out / f.name), metadata=meta)
    print(f.name, "int8:", ", ".join(names), meta)
