# Qwen3.5-0.8B on the Apple Neural Engine

Scripts that turn **Qwen3.5-0.8B-Base** (Gated DeltaNet + attention) into 4-bit Core AI programs for the **Apple Neural
Engine (ANE)** of a Mac or an iPhone, plus a small Python runtime to check and time them. One call takes a *tree* of
tokens, so drafts and candidate branches are verified without restoring the recurrent state.

> Research release from Luoke Labs. No support or update guarantees.

Full write-up and results: [Voice transcription and cleanup on the iPhone ANE](https://luoke.ai/blog/iphone-asr-tidy-ane-vs-gpu?utm_source=github&utm_medium=referral)

[中文说明](README_zh.md) · Model weights: [Hugging Face](https://huggingface.co/luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE) ·
Results: [docs/results.md](docs/results.md) · Notes: [docs/engineering_notes.md](docs/engineering_notes.md) ·
Sister projects: [qwen3-asr-ane](https://github.com/luokelabs/qwen3-asr-ane), [qwen3.5-9b-ane](https://github.com/luokelabs/qwen3.5-9b-ane)

| iPhone 17 Pro Max, cleaning up a dictated sentence (4 sentences, 4-bit both sides) | ANE | GPU, MLX Swift |
|---|---|---|
| Greedy, no tricks | **214–269 ms** | 292–322 ms |
| Prompt prefix cached + transcript as draft | **59–103 ms** | 126–175 ms |
| Net energy per sentence | **≈0.48 J** | ≈1.31 J |

The converted model is 368 MB, plus a 485 MB embedding table. Download both from
[luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE](https://huggingface.co/luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE), or build them
with the steps below.

## What is in here

- `quant/calib_data.py`, `quant/gptq.sh`: calibration rows and the 4-bit GPTQ recipe (runs ANEMLL Forge's GPTQ).
  `quant/rtn_export.py` is the round-to-nearest baseline.
- `export/tree_build.py`: the model rewrite and Core AI export: tree entries `t2 t8 t12 t24 t32` and a prefill entry `p64`.
- `tree_ane.py`: the runtime (IOSurface buffers bound once, KV history and DeltaNet state on the host).
- `check.py`: compares every compiled entry with `t8`. Run it on each new chip or macOS build.
- `tidy.py`: the example above on the Mac, on the ANE or with MLX on the GPU.
- `eval/`: speed per token and per call; KL, top-1 agreement and perplexity of a quantized export against bf16.
- `scripts/`: setup, download, the full chain (`build.sh`), a memory watchdog for heavy jobs.

## Build it

Needs an Apple silicon Mac with macOS 27 (Core AI), the Xcode 27 command line tools and Python 3.13. Built and measured
on a Mac mini M6 with 32 GB. Keep 15+ GB of disk free.

```bash
git clone https://github.com/luokelabs/qwen3.5-0.8b-ane && cd qwen3.5-0.8b-ane
scripts/setup.sh --gptq          # Python environments, ANEMLL Forge at the tested commit, Swift bridge
scripts/download.sh              # Qwen/Qwen3.5-0.8B-Base
scripts/build.sh                 # data, GPTQ (~11 min on an M6), export (~1 min), ANE compile, checks
.venv/bin/python tidy.py ane     # the four example sentences
.venv/bin/python eval/speed.py
```

GPU comparison: `scripts/setup.sh --gpu`, `scripts/download.sh --gpu`, then
`.venv-mlx/bin/python tidy.py gpu models/Qwen3.5-0.8B-Base-4bit`.

Quality against bf16 (`work/data/zh` holds the Chinese rows; `quality.py prep` makes the WikiText ones):

```bash
.venv-mlx/bin/python eval/quality.py ref models/Qwen3.5-0.8B-Base work/data/zh
.venv-mlx/bin/python eval/fq_eval.py models/Qwen3.5-0.8B-Base work/gptq/export/lut4_gptq_aw_asym_mix128 work/data/zh zh.json
```

## How it works

- **Tree entries.** A call on the ANE has a fixed cost, so one call per candidate is slow. Here one call takes T rows that
  form a token tree. The ancestor matrix replaces the causal triangle in the chunked delta rule and in the attention
  mask, and the short convolution picks its three previous tokens through per-row selections. Every branch gets the
  result it would get as a plain sequence.
- **Commit inside the call.** A path from the root can be marked as committed; the call returns the recurrent state after
  that path. Everything else is exploration and leaves no trace, so a rejected draft costs nothing to undo. (On the GPU
  the DeltaNet state cannot be trimmed, so verifying a draft takes two calls.)
- **Host-owned state.** The KV history and DeltaNet states are inputs, and calls return only new rows. Caching a prompt
  prefix is a copy of the small recurrent states; KV rows stay where they are.
- **4-bit.** One 16-entry table per matrix and a scale per output row, GPTQ with 64 English + 64 Chinese rows. Calibrated
  on English only, the model falls apart on Chinese.

## Limitations

- **T = 1 and T = 16 compile but return wrong numbers on the M6 ANE.** The default sizes are exact there and on the
  iPhone 17 Pro Max. Run `check.py` on any other chip.
- **On an M3 Pro the results are right but it does not run on the ANE**: its compiler rejects the 6144-group convolution
  (limit 4096), and a call takes about 90 ms instead of 5–12 ms on the M6. Other chips are untested.
- Chains deeper than 8 rows in one tree call lose fp16 precision; the runtime splits longer ones or uses `p64`.
- KV history of 2048 rows. Greedy decoding only in the example.
- This is the base model with a few-shot prompt, tested on four English sentences. It is not a general text-cleaning model.
- Programs of 12 or more layers fail at run time (`no procedureInfo entry found`), hence 3 chunks of 8.
- Core AI loading can fail with `nilError` after macOS evicts compiled programs: `python fix_cache.py <build dir>`.

## License and credits

Code: Apache-2.0. The model is derived from [Qwen/Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base)
(Apache-2.0). The Core AI layer builder, GPTQ and Swift bridge come from
[ANEMLL Forge](https://github.com/Anemll/anemll-forge) (MIT), fetched by `scripts/setup.sh`. See [NOTICE](NOTICE).
