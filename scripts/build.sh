#!/bin/bash
# The whole chain: calibration data -> 4-bit GPTQ -> Core AI programs with tree entries -> first ANE compile -> checks.
#   scripts/build.sh [out dir]      (default models/Qwen3.5-0.8B-ANE-tree)
#   env Q08_SRC (source checkpoint), Q08_WORK (scratch, default ./work). Finished steps are skipped on a rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
P=.venv/bin/python; G=scripts/memguard.sh; W=${Q08_WORK:-work}; OUT=${1:-models/Qwen3.5-0.8B-ANE-tree}
TAG=lut4_gptq_aw_asym_mix128
mkdir -p "$W" logs

echo "== 1. calibration rows: WikiText-2 + Chinese Wikipedia"
$P quant/calib_data.py "$W/data"

echo "== 2. 4-bit GPTQ, 24 layers + head (about 11 minutes on an M6)"
[ -f "$W/gptq/export/$TAG/lm_head.safetensors" ] || $G logs/gptq quant/gptq.sh $TAG

echo "== 3. Core AI programs: 3 chunks x 8 layers + head; entries t2 t8 t12 t24 t32, prefill p64 (about a minute)"
[ -f "$OUT/manifest.json" ] || $G logs/tree_build $P export/tree_build.py "$OUT"

echo "== 4. first compile for the ANE, then compare every entry with t8"
$P fix_cache.py "$OUT"
$P check.py "$OUT"
echo "built $OUT"
