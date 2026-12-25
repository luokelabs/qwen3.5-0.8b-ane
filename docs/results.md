# Results

## iPhone 17 Pro Max: cleaning up dictated text (2026-12-21)

Four English transcripts, the prompt in `examples/prompt.txt` (407–415 tokens with the transcript), 9 runs each. Ranges are
the per-sentence medians. Both sides are 4-bit: ANE = the first release (all 4-bit) in Swift, GPU = `Qwen3.5-0.8B-Base-4bit` with MLX Swift.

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
| **4-bit GPTQ (`quant/gptq.sh`)** | **0.065 / 85.6%** | **0.085 / 82.7%** |
| MLX 4-bit (affine, group 64) | 0.120 / 80.2% | 0.154 / 75.5% |
| 4-bit round to nearest (`quant/rtn_export.py ... lut4`) | 0.159 / 77.8% | 0.223 / 70.4% |

These numbers come from Forge's own entries or from fake-quantized weights in MLX; through the tree entries they are the
same (next section). Per-layer quantization SNR of the 4-bit step: [gptq_log.json](gptq_log.json).

## Public benchmarks through the ANE program (2026-12-24, Mac mini M6, `eval/public.py`)

Five entries, `kh` / `vn` / `cum` interface against the build from before 2026-12-24. Choice among A-D by the
largest logit, 5 examples; all of CMMLU test (11,582 questions) and MMLU test without the 5 questions per subject used as
examples (13,757). The MMLU numbers are therefore not comparable with published ones.

| | CMMLU | MMLU | English KL / ppl | Chinese KL / ppl |
|---|---|---|---|---|
| bf16 (MLX) | 53.9% | 47.3% | - / 13.56 | - / 27.19 |
| all 4-bit, ANE | 48.3% | 46.0% | 0.065 / 14.46 | 0.085 / 29.57 |
| **this release: first 8 layers 8-bit (`quant/early_int8.py`), ANE** | 52.5% | 45.4% | 0.047 / 14.22 | 0.057 / 28.86 |
| first release, all 4-bit, old interface, ANE | 48.3% | 46.0% | 0.065 / 14.46 | 0.085 / 29.57 |
| MLX 4-bit (affine, group 64) | 50.3% | 47.0% | 0.120 / 15.28 | 0.154 / 31.71 |

The two 4-bit builds agree on 99.3% of the answers. Against bf16 the 4-bit build loses 5.7 +- 0.9 points on CMMLU and 1.3 +- 0.8
on MMLU (95%, paired). On CMMLU it answers A 4,157 times, bf16 2,569 times. The loss comes from the
4-bit weights: the same weights on the GPU give 48.1%, against 48.3% on the ANE.

Where the CMMLU loss comes from (2026-12-25, GPU, every second question, 5,808; +- is 95%, paired against all 4-bit):

| | CMMLU | against 4-bit |
|---|---|---|
| bf16 | 54.1% | |
| all 4-bit | 47.8% | |
| layers 0-7 in bf16 | 52.1% | +4.3 +- 1.0 |
| layers 8-15 in bf16 | 48.3% | +0.5 +- 0.9 |
| layers 16-23 in bf16 | 48.2% | +0.4 +- 0.9 |
| head in bf16 | 47.9% | +0.1 +- 1.0 |
| layers 0-1 / 0-3 / 4-7 in 8-bit | 49.7 / 50.3 / 49.7% | +1.9 / +2.5 / +1.9 |
| layers 0-7 in 8-bit | 52.0% | +4.2 +- 1.1 |
| everything in 8-bit | 53.7% | +5.9 +- 1.2 |

So this release has layers 0-7 in 8-bit. That makes the build 446 MB instead of 368 MB. MMLU does not improve (-0.6 +- 0.7).

On an iPhone 17 Pro Max (2026-12-25, two alternating runs of each build, medians of 5 repeats after a warm-up), the four
example sentences take 65-67 / 55-56 / 56-57 / 115-117 ms with 4-bit weights and 71-73 / 60-61 / 60-61 / 127-129 ms with
layers 0-7 in 8-bit; app memory at the end is 606-608 and 683-685 MB.

Cleaning up text does not clearly gain from it. 80 dictated sentences we wrote with the wanted output (40 English, 40
Chinese; M6, punctuation ignored), with `examples/prompt.txt`:

| | English: as wanted | English: same as bf16 | Chinese: as wanted |
|---|---:|---:|---:|
| bf16 | 24 / 40 | - | 3 / 40 |
| 4-bit | 23 / 40 | 35 / 40 | 6 / 40 |
| layers 0-7 in 8-bit | 26 / 40 | 35 / 40 | 9 / 40 |

The Chinese numbers are low for all three because the prompt has only English examples: the base model, bf16 included,
translates most Chinese sentences into English. This prompt is for English only.

## Not measured

Longer or non-English dictation, other chips, sampling. Each energy loop was run once.
