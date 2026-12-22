# Results

## iPhone 17 Pro Max: cleaning up dictated text (2026-12-21)

Four English transcripts, the prompt in `examples/prompt.txt` (407–415 tokens with the transcript), 9 runs each. Ranges are
the per-sentence medians. Both sides are 4-bit: ANE = this build in Swift, GPU = `Qwen3.5-0.8B-Base-4bit` with MLX Swift.

| ms | ANE | GPU |
|---|---|---|
| plain greedy | 214–269 | 292–322 |
| draft | 171–217 | 281–316 |
| prefix cached | 101–156 | 121–191 |
| **draft + prefix cached** | **59–103** | 126–175 |

All variants give the same text, and 4 of 4 sentences are as expected on both sides. App memory with only this model on
the ANE: 0.52 GB.

Energy, unplugged, Power Profiler (battery drain converted with a 19 Wh battery, absolute values ±10–20%), a 60 s loop
of draft + prefix cached, idle power subtracted, one run each:

| | ANE | GPU |
|---|---|---|
| sentences in 60 s | 852 | 356 |
| net power | 6.9 W | 7.7 W |
| **net energy per sentence** | **0.48 J** | 1.31 J |

## Mac mini M6

Draft + prefix cached on the same four sentences: ANE 56–94 ms, GPU 66–96 ms. The gap is small on the Mac because its GPU
is about twice as fast as the phone's. One decoded token on the ANE: 5.3 ms, host work included.

Rebuilt with the scripts in this repository on 2026-12-22 (export step only, from the existing 4-bit weights): every
check in `check.py` passes, 4 of 4 sentences are as expected, draft + prefix cached 45–73 ms, 5.38 ms per token.

## Quality of the 4-bit weights against bf16 (2026-11-17)

16 × 1024 tokens each of WikiText-2 test and held-out Chinese Wikipedia; KL over the bf16 top 512 plus the tail.

| | English KL / top-1 | Chinese KL / top-1 |
|---|---|---|
| **4-bit GPTQ (this recipe)** | **0.065 / 85.6%** | **0.085 / 82.7%** |
| MLX 4-bit (affine, group 64) | 0.120 / 80.2% | 0.154 / 75.5% |
| 4-bit round to nearest (`quant/rtn_export.py ... lut4`) | 0.159 / 77.8% | 0.223 / 70.4% |

The weights were evaluated in a build with Forge's own entries or as fake-quantized weights in MLX, not through the tree
entries. Per-layer quantization SNR of this recipe: [gptq_log.json](gptq_log.json).

## Not measured

Longer or non-English dictation, other chips, sampling. Each energy loop was run once.
