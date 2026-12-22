# Engineering notes

## Layout of a build

```
Qwen3.5-0.8B-ANE-tree/
  chunk_L00-07.aimodel, chunk_L08-15.aimodel, chunk_L16-23.aimodel    8 layers each, entries t2 t8 t12 t24 t32 p64
  head.aimodel                                                        final norm + LM head in 8 parts, entries t2 ... t32
  manifest.json                                                       entry sizes, KV rows, which layers are DeltaNet
```

Layers 3 and 7 of each chunk are attention, the other six are Gated DeltaNet. The embedding table is read from the
checkpoint on the host (`embed_tokens_fp16.npy`, written on first use). All inputs and outputs are listed at the top of
`export/tree_build.py`.

## One call

1. The host writes the T token embeddings, rotary tables, history mask, ancestor matrix `anc`, convolution selections
   `tsel` and the commit path `cmask` / `clast`. Unused rows are their own root.
2. The three chunks and the head run as one plan. Buffers are bound once.
3. For a committed path of k rows the host copies k KV rows per attention layer, `rec_out` and the last three convolution
   rows. With nothing committed it copies nothing.

The head also returns each part's maximum (`pm`) and sum of exp (`ps`), which give the log-sum-exp without reading
248K logits. To find the argmax on a phone, pick the part with the largest `pm` and scan only that part.

## Problems on the way

1. **Wrong numbers without an error.** The T = 1 and T = 16 entries compile and run on the M6 ANE but differ from every other
   size; the same T = 1 graph on the GPU is right. Nothing reports it, so `check.py` compares each entry with t8.
   Single-token steps use t2 with one padding row: 5.30 ms per token instead of 5.97 with t8, bit-identical.
2. **Deep chains.** The gate products of one delta-rule block underflow in fp16 beyond about 8 rows. Tree calls commit at
   most 8 rows; longer text goes through p64, which solves 8-row sub-blocks (Forge's prefill).
3. **Program size.** Chunks of 12 or more layers fail at run time with `no procedureInfo entry found`.
4. **What did not help.** KV 512 instead of 2048, and a 128-row prefill entry (time grows linearly with rows).
5. **Calibration language.** GPTQ on WikiText alone gave a KL of 6.1 on Chinese. Half English, half Chinese rows give 0.085.
6. **`nilError` at load.** macOS evicts compiled programs when the disk is low but keeps the cache entry. `fix_cache.py`
   removes the entry (key = `main.hash`) and loads again.

## Draft and prefix cache (`tidy.py`)

Cleaned text mostly copies the transcript, so the tokens after the last match in the transcript are a good draft. A call
takes K known tokens as the committed chain and D draft tokens behind them, K + D ≤ 8, and settles every draft token
that matches. The output is the plain greedy output.

The fixed part of the prompt (386 tokens) is fed once; `snapshot()` copies the recurrent states and `restore()` puts them
back. KV rows below the prefix length are never overwritten, so they need no copy.

## iPhone

The same `.aimodel` files load on iOS 27. On an iPhone 17 Pro Max every entry matches t8 (largest logit difference
0.047). The first load compiles all entries in about 88 s, later loads take 77 ms.
