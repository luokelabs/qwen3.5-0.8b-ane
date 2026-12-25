"""Where things live. Every path can be overridden with an environment variable.

Q08_SRC     source checkpoint Qwen/Qwen3.5-0.8B-Base (bf16), scripts/download.sh
Q08_WORK    scratch space: calibration data, GPTQ export, logs
FORGE_DIR   ANEMLL Forge checkout (Core AI builder, GPTQ, Swift bridge), scripts/setup.sh

Importing this module also sets the variables Forge's own modules read (MODEL, EMBED_NPY, EXPORT_DIR and the numerics
the build was made with), so import it before any Forge module.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _p(env, default):
    return Path(os.path.expanduser(os.environ.get(env, str(default)))).resolve()


SRC_MODEL = _p("Q08_SRC", ROOT / "models/Qwen3.5-0.8B-Base")
WORK = _p("Q08_WORK", ROOT / "work")
FORGE = _p("FORGE_DIR", ROOT / "third_party/anemll-forge")
FORGE_SCRIPTS = FORGE / "scripts"
FORGE_COREAI = FORGE / "coreai"
BRIDGE = FORGE_COREAI / "swift_bridge"
GPTQ_TAG = "lut4_gptq_mix128_int8first8"          # quant/gptq.sh, then quant/early_int8.py

os.environ.setdefault("MODEL", str(SRC_MODEL))
os.environ.setdefault("EMBED_NPY", str(WORK / "embed_tokens_fp16.npy"))   # written on first use
os.environ.setdefault("EXPORT_DIR", str(WORK / "gptq/export" / GPTQ_TAG))
for _k, _v in {"SILU": "tanh", "MLP_SILU": "tanh", "GDN_SQ": "16", "GDN_SV": "64", "MLP_DS": "1",
               "KV_CACHE_DTYPE": "fp16", "MPSGRAPH_ANE_BONDED_COMPILE_MODE": "2"}.items():
    os.environ.setdefault(_k, _v)


def coreai_cache_dirs():
    """Core AI's compiled-program cache, one folder per macOS build (e.g. 26A434/python)."""
    base = Path.home() / "Library/Caches/coreai-cache"
    return sorted(p for p in base.glob("*/*") if p.is_dir()) if base.exists() else []
