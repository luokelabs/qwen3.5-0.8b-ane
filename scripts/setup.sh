#!/bin/bash
# One-time setup: Python environments, ANEMLL Forge (Core AI builder, GPTQ, Swift bridge) at the tested commit.
#   scripts/setup.sh [--gptq] [--gpu]
#     --gptq   also .venv-gptq, to quantize from the bf16 checkpoint (quant/gptq.sh)
#     --gpu    also .venv-mlx, for the MLX comparison (tidy.py gpu) and the quality evaluation (eval/)
#   env PYTHON=/path/to/python3.13 picks the interpreter; otherwise python3.13 on PATH or uv
set -euo pipefail
cd "$(dirname "$0")/.."
FORGE_URL=https://github.com/Anemll/anemll-forge.git
FORGE_COMMIT=703131ebaa8fb43180926e2fbe4480ceaa445bdf
GPTQ=0; GPU=0
for a in "$@"; do case $a in --gptq) GPTQ=1;; --gpu) GPU=1;; *) echo "unknown option $a" >&2; exit 2;; esac; done

mkvenv() {
  [ -d "$1" ] && return
  local py=${PYTHON:-$(command -v python3.13 || true)}
  if [ -n "$py" ]; then "$py" -m venv "$1"
  elif command -v uv >/dev/null; then uv venv -q --seed --python 3.13 "$1"
  else echo "Python 3.13 not found: brew install python@3.13, install uv, or set PYTHON=" >&2; exit 1; fi
  "$1/bin/pip" install -q -U pip
}
mkvenv .venv; .venv/bin/pip install -q -r requirements.txt
[ $GPTQ = 0 ] || { mkvenv .venv-gptq; .venv-gptq/bin/pip install -q -r requirements-gptq.txt; }
[ $GPU = 0 ] || { mkvenv .venv-mlx; .venv-mlx/bin/pip install -q mlx==0.32.4 mlx-lm==0.32.2 datasets==5.2.0; }

mkdir -p third_party
[ -d third_party/anemll-forge/.git ] || git clone -q "$FORGE_URL" third_party/anemll-forge
git -C third_party/anemll-forge checkout -q "$FORGE_COMMIT"
bash third_party/anemll-forge/coreai/swift_bridge/build.sh > /dev/null
echo "setup done: Forge @ ${FORGE_COMMIT:0:8}, libcoreai_bridge.dylib built"
