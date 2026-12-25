#!/bin/bash
# Step 1 of the weights (step 2: quant/early_int8.py): 4-bit GPTQ of Qwen3.5-0.8B-Base with ANEMLL Forge's qwen38_gptq_27b.py (sequential, layer by layer, on the GPU via MPS).
#   quant/gptq.sh [tag] [ENV=value ...]        -> <Q08_WORK>/gptq/export/<tag>/layer_NN[_mixer].safetensors, lm_head.safetensors
# MLP, mixers and head: one 16-entry LUT per matrix + a scale per output row. Attention k / v: INT8 per channel.
# AW=1 ASYM=1: each matrix targets the bf16 model's output, computed from the quantized model's input.
# Calibration: 64 WikiText + 64 Chinese Wikipedia rows. With WikiText only, Chinese collapses (KL 6.1).
set -euo pipefail
cd "$(dirname "$0")/.."; ROOT=$PWD
abs() { case $1 in /*) echo "$1";; *) echo "$ROOT/$1";; esac; }
SRC=$(abs "${Q08_SRC:-models/Qwen3.5-0.8B-Base}"); W=$(abs "${Q08_WORK:-work}"); FORGE=$(abs "${FORGE_DIR:-third_party/anemll-forge}")
TAG=${1:-lut4_gptq_aw_asym_mix128}; [ $# -gt 0 ] && shift
cd "$FORGE/scripts"
env MODEL="$SRC" WIKI="$W/data" OUT="$W/gptq" TAG="$TAG" \
  FORMAT="LUT4 per-tensor + pcs" METHOD=gptq BASIS=plain MIXER="LUT4 per-tensor + pcs" KV_FMT="INT8 per-channel" \
  HEAD="LUT4 per-tensor + pcs" BASELINE=0 AW=1 ASYM=1 NCAL=128 CAL_MIX="$W/data/zh_cal_rows.npy:64" "$@" \
  "$ROOT/.venv-gptq/bin/python" -u qwen38_gptq_27b.py
