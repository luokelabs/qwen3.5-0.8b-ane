#!/bin/bash
# Download the source checkpoint Qwen/Qwen3.5-0.8B-Base (bf16, ~1.8 GB) into ./models.
#   scripts/download.sh [--gpu]     --gpu: also luokelabs/Qwen3.5-0.8B-Base-4bit, the MLX model of the comparison
set -euo pipefail
cd "$(dirname "$0")/.."
HF=.venv/bin/hf; [ -x "$HF" ] || HF=hf
"$HF" download Qwen/Qwen3.5-0.8B-Base --local-dir models/Qwen3.5-0.8B-Base
[ "${1:-}" != "--gpu" ] || "$HF" download luokelabs/Qwen3.5-0.8B-Base-4bit --local-dir models/Qwen3.5-0.8B-Base-4bit
