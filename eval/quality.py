"""Quality check for Qwen3.5-0.8B builds, in the format of ANEMLL Forge's scripts/m6_kl512_eval.py.

    prep <tokenizer dir> <ref dir> [nseq] [len]   WikiText-2 test -> trace.npz (ids, lengths)
    ref  <bf16 model dir> <ref dir>              MLX BF16 teacher forcing -> ref.npz (top-512 ids, lp, nll)
    eval <mlx model dir> <ref dir> <out dir>     same metrics as m6_kl512_eval.py for an MLX model -> summary.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np


def partition_metrics(logits, ref_ids, ref_lp, targets):
    """Copy of m6_kl512_eval.partition_metrics: FP64 log-softmax; KL over teacher top-512 + aggregate tail."""
    z = np.asarray(logits, dtype=np.float64)
    z -= z.max(axis=1, keepdims=True)
    lpq = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    rows = np.arange(len(z))
    qk = lpq[rows[:, None], ref_ids]
    pp = np.asarray(ref_lp, dtype=np.float64)
    p = np.exp(pp)
    pt = np.maximum(1 - p.sum(axis=1), 1e-12)
    qt = np.maximum(1 - np.exp(qk).sum(axis=1), 1e-12)
    kl = (p * (pp - qk)).sum(axis=1) + pt * (np.log(pt) - np.log(qt))
    return kl, np.argmax(z, axis=1) == ref_ids[:, 0], -lpq[rows, targets]


def seqs(ref_dir):
    t = np.load(Path(ref_dir) / "trace.npz")
    lengths = t["lengths"].astype(int)
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    return [t["ids"][s:s + n].astype(np.int64) for s, n in zip(starts, lengths)]


def mlx_logits(model, seq):
    import mlx.core as mx
    out = model(mx.array(seq[:-1])[None])
    return np.array(out[0].astype(mx.float32))


cmd = sys.argv[1]
if cmd == "prep":
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok_dir, ref_dir = sys.argv[2], Path(sys.argv[3])
    nseq = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    L = int(sys.argv[5]) if len(sys.argv) > 5 else 1024
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = AutoTokenizer.from_pretrained(tok_dir).encode(text)
    ids = np.array(ids[: nseq * L], np.int32)
    ref_dir.mkdir(parents=True, exist_ok=True)
    np.savez(ref_dir / "trace.npz", ids=ids, lengths=np.full(nseq, L, np.int32))
    print(f"trace: {nseq} x {L} tokens of WikiText-2 test ({len(text)} chars)")
elif cmd == "ref":
    from mlx_lm import load
    model, _ = load(sys.argv[2])
    ref_dir = Path(sys.argv[3])
    all_ids, all_lp, all_nll = [], [], []
    t0 = time.time()
    for s in seqs(ref_dir):
        z = mlx_logits(model, s).astype(np.float64)
        z -= z.max(axis=1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        top = np.argpartition(-lp, 512, axis=1)[:, :512]
        order = np.argsort(-np.take_along_axis(lp, top, 1), axis=1)
        top = np.take_along_axis(top, order, 1)
        all_ids.append(top.astype(np.int32))
        all_lp.append(np.take_along_axis(lp, top, 1).astype(np.float32))
        all_nll.append(-lp[np.arange(len(lp)), s[1:]])
    nll = np.concatenate(all_nll)
    np.savez(ref_dir / "ref.npz", ids=np.concatenate(all_ids), lp=np.concatenate(all_lp), nll=nll.astype(np.float32))
    print(json.dumps({"ref_model": sys.argv[2], "positions": len(nll), "ppl": float(np.exp(nll.mean())),
                      "seconds": time.time() - t0}))
elif cmd == "eval":
    from mlx_lm import load
    model, _ = load(sys.argv[2])
    ref_dir, out = Path(sys.argv[3]), Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    with np.load(ref_dir / "ref.npz") as r:
        ref_ids, ref_lp, ref_nll = r["ids"], r["lp"], r["nll"]
    kls, agr, nlls, off = [], [], [], 0
    for s in seqs(ref_dir):
        n = len(s) - 1
        kl, a, nll = partition_metrics(mlx_logits(model, s), ref_ids[off:off + n], ref_lp[off:off + n], s[1:])
        kls.append(kl); agr.append(a); nlls.append(nll); off += n
    kl, agr, nll = np.concatenate(kls), np.concatenate(agr), np.concatenate(nlls)
    summary = {"model": sys.argv[2], "positions": len(kl), "mean_kl": float(kl.mean()),
               "median_kl": float(np.median(kl)), "p99_kl": float(np.quantile(kl, .99)),
               "top1_agree": float(agr.mean()), "ppl": float(np.exp(nll.mean())),
               "ref_ppl": float(np.exp(ref_nll.astype(np.float64).mean()))}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
