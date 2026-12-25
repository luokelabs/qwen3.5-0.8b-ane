# Engineering notes

## Layout of a build

```
Qwen3.5-0.8B-ANE-tree/
  chunk_L00-07.aimodel, chunk_L08-15.aimodel, chunk_L16-23.aimodel    8 layers each, entries t2 t8 t12 t32 p64
  head.aimodel                                                        final norm + LM head in 8 parts, entries t2 ... t32
  manifest.json                                                       entry sizes, KV rows, which layers are DeltaNet
```

Layers 3 and 7 of each chunk are attention, the other six are Gated DeltaNet. The embedding table is read from the
checkpoint on the host (`embed_tokens_fp16.npy`, written on first use). All inputs and outputs are listed at the top of
`export/tree_build.py`.

## One call

1. The host writes the T token embeddings, rotary tables, history mask, ancestor matrix `anc` and convolution selections
   `tsel`. Unused rows are their own root.
2. The three chunks and the head run as one plan. Buffers are bound once. The call leaves the state alone and returns what
   each row adds to it: `kh`, `vn`, `cum` per DeltaNet layer.
3. To commit the first k rows (a chain) the host adds them to the DeltaNet states, `rec = rec * exp(cum[k-1]) +
   sum_i exp(cum[k-1] - cum[i]) * kh[i]^T vn[i]`, and copies k KV rows per attention layer and the last three convolution
   rows. This can wait until the logits were read (`accept`), so accepted draft rows do not run a second time.

Builds made before 2026-12-24 took the commit path as an input (`cmask`, `clast`) and returned the new state (`rec_out`),
so accepted drafts ran again in the next call. The runtime still loads them. The idea of returning each row's share is
from Voxt (sgl-project/sglang-omni PR 5575).

The state update has to be compiled code: numpy needs 4.5 ms per call, `fold.c` makes the whole step faster than before.

The head also returns each part's maximum (`pm`) and sum of exp (`ps`), which give the log-sum-exp without reading
248K logits. To find the argmax on a phone, pick the part with the largest `pm` and scan only that part.

## Problems on the way

1. **Wrong numbers without an error.** The T = 1 and T = 16 entries compile and run on the M6 ANE but differ from every other
   size; the same T = 1 graph on the GPU is right. Nothing reports it, so `check.py` compares each entry with t8.
   Single-token steps use t2 with one padding row: 5.30 ms per token instead of 5.97 with t8, bit-identical.
2. **Deep chains.** The gate products of one delta-rule block underflow in fp16 beyond about 8 rows. On the M6, against the
   same tokens run one by one, rows 1-8 of a chain gave the same argmax 192 of 192 times, rows 9-12 94 of 96, rows 17-20
   83 of 96. Tree calls commit at most 8 rows; longer text goes through p64, which solves 8-row sub-blocks (Forge's prefill).
3. **Program size.** Chunks of 12 or more layers fail at run time with `no procedureInfo entry found`.
4. **What did not help.** KV 512 instead of 2048, and a 128-row prefill entry (time grows linearly with rows).
5. **Calibration language.** GPTQ on WikiText alone gave a KL of 6.1 on Chinese. Half English, half Chinese rows give 0.085.
6. **`nilError` at load.** macOS evicts compiled programs when the disk is low but keeps the cache entry. `fix_cache.py`
   removes the entry (key = `main.hash`) and loads again.
7. **RMSNorm and compiling ahead of time.** `coreai-build` for the Neural Engine prints `ANECCompileOffline() failed` but
   exits with 0 when a norm is written `max(max|x|, c)`. Written `max|x| + c` it compiles (tried on parts of Qwen3-ASR-1.7B).
   The export uses the second form; the value cancels out of the result. Loading the old form on the phone itself works.
8. **At most 5 entries per chunk.** With this interface, 6 entries (t2 t8 t12 t24 t32 p64) load on an iPhone 17 Pro Max
   and give the same text, but p64 takes 91-113 ms instead of 21 ms and the app uses about 450 MB more memory: most likely
   they run on the GPU. The Mac shows no difference, so check the speed on a phone. t24 was dropped.

## Draft and prefix cache (`tidy.py`)

Cleaned text mostly copies the transcript, so the tokens after the last match in the transcript are a good draft. A call
takes K known tokens as the committed chain and D draft tokens behind them, K + D ≤ 8, and settles every draft token
that matches. The output is the plain greedy output.

The fixed part of the prompt (386 tokens) is fed once; `snapshot()` copies the recurrent states and `restore()` puts them
back. KV rows below the prefix length are never overwritten, so they need no copy.

## iPhone

The same `.aimodel` files load on iOS 27. On an iPhone 17 Pro Max every entry matches t8 (largest logit difference
0.047, measured with the build from before 2026-12-24). The first load compiles all entries in 82 s, later loads take
about 1 s.

Tidying on the same phone, ms, median of 5 warm runs (Swift, prompt prefix cached), one app launch each on 2026-12-24:

| Sentence | before 2026-12-24 | new interface, all 4-bit |
|---|---|---|
| 1 | 61.7 | 65.2 |
| 2 | 62.2 | 55.2 |
| 3 | 62.0 | 55.7 |
| 4 | 110.9 | 115.3 |

Accepted drafts no longer run twice (2 and 3). Without accepted drafts a call is about 4 % slower.
The released weights (first 8 layers 8-bit) take another 8-10 %, see [results.md](results.md).
