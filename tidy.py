"""Example: clean up speech-recognition text with the base model, and time it: plain greedy, with the raw transcript as
the draft, and with the fixed part of the prompt cached. The output is the same in all of them.

Draft: the clean text mostly copies the raw transcript. After the last output tokens we look them up in the raw
transcript (longest suffix match, 3 -> 1 tokens) and propose the tokens that follow there.

ANE: one call per step = chain [K known tokens, committed in the call ; D draft tokens, exploration], K + D <= 8.
GPU (MLX): the DeltaNet state cannot be trimmed, so a step is two calls: the known tokens, then the draft on a saved
state that is put back afterwards.

    .venv/bin/python tidy.py ane [build dir] [transcript.txt ...]
    .venv-mlx/bin/python tidy.py gpu <mlx model dir> [transcript.txt ...]
env: REP (9 timed runs), DMAX (7 draft tokens), PROMPT_FILE (examples/prompt.txt)
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
mode = sys.argv[1]
model = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "models/Qwen3.5-0.8B-ANE-tree")
files = sys.argv[3:] or [str(ROOT / f"examples/{i}.txt") for i in range(1, 5)]
want = (ROOT / "examples/expected.txt").read_text().splitlines() if len(sys.argv) <= 3 else [None] * len(files)
NMAX, DMAX, REP = 300, int(os.environ.get("DMAX", "7")), int(os.environ.get("REP", "9"))
PC = {"on": False, "ids": None, "snap": None}         # prefix cache: state after the fixed part of the prompt

if mode == "ane":
    from tokenizers import Tokenizer
    from paths import SRC_MODEL
    from tree_ane import Node, TreeModel
    tok = Tokenizer.from_file(str(SRC_MODEL / "tokenizer.json"))
    m = TreeModel(model)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    dec = tok.decode

    def start(ids):
        p = PC["ids"]
        if PC["on"] and p and ids[:len(p)] == p:
            if PC["snap"] is None:
                m.reset()
                m.feed(p)
                PC["snap"] = m.snapshot()
            m.restore(PC["snap"])                       # KV rows < len(p) are never overwritten later
            lg, _ = m.feed(ids[len(p):])
        else:
            m.reset()
            lg, _ = m.feed(ids)
        return int(np.argmax(lg))

    def step(known, draft):
        """known: tokens to commit (ends with the model's newest token); draft: guesses after it.
        Returns argmax after the last known token and after each draft token."""
        nodes = [Node(t, i - 1) for i, t in enumerate(known + draft)]
        k = len(known)
        lg, _ = m.run(nodes, 0 if m.lazy else k)
        return [int(np.argmax(lg[r])) for r in range(k - 1, k + len(draft))]

    def settle(known, right):
        """Commits the known and the right draft tokens of the last call; returns what the next call still has to run."""
        if not m.lazy:
            return right
        m.accept(len(known) + len(right) - 1)
        return right[-1:]
else:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    mm, tk = load(model)
    enc = lambda s: tk.encode(s, add_special_tokens=False)  # noqa: E731
    dec = tk.decode
    st = {}

    def snap(cs):
        # KVCache: rows below offset are never rewritten, so the offset is the state; ArraysCache: keep its arrays
        return [list(c.cache) if hasattr(c, "cache") else c.offset for c in cs]

    def put(cs, s):
        for c, v in zip(cs, s):
            if hasattr(c, "cache"):
                c.cache = list(v)
            else:
                c.offset = v

    def start(ids):
        p = PC["ids"]
        if PC["on"] and p and ids[:len(p)] == p:
            if PC["snap"] is None:
                PC["c"] = make_prompt_cache(mm)
                mx.eval(mm(mx.array(p)[None], cache=PC["c"]))
                PC["snap"] = snap(PC["c"])
            st["c"] = PC["c"]
            put(st["c"], PC["snap"])
            rest = ids[len(p):]
        else:
            st["c"] = make_prompt_cache(mm)
            rest = ids
        y = mm(mx.array(rest)[None], cache=st["c"])
        return int(mx.argmax(y[0, -1]).item())

    def step(known, draft):
        y = mm(mx.array(known)[None], cache=st["c"])
        first = mx.argmax(y[0, -1])
        if not draft:
            return [int(first.item())]
        # KVCache: the draft only writes rows past offset, so putting offset back is enough (its state may be the
        # live buffer, which slice updates change in place); ArraysCache (DeltaNet conv / rec): keep the arrays
        saved = snap(st["c"])
        y2 = mm(mx.array(draft)[None], cache=st["c"])
        rest = mx.argmax(y2[0], axis=-1)
        out = [int(first.item())] + [int(x) for x in rest.tolist()]
        put(st["c"], saved)
        return out

    def settle(known, right):
        return right


def propose(out, raw, n):
    if n <= 0:
        return []
    for src in (raw, out[:-1]):                         # the raw transcript, then the text written so far
        for L in (3, 2, 1):
            if len(out) < L:
                continue
            suf = out[-L:]
            for i in range(len(src) - L, -1, -1):      # latest match
                if src[i:i + L] == suf and i + L < len(src):
                    return src[i + L:i + L + n]
    return []


def generate(prompt_ids, raw_ids, use_draft):
    """Greedy until the first line break."""
    calls = 0
    out = [start(prompt_ids)]
    known = out[:]
    while "\n" not in dec(out[-8:]) and len(out) < NMAX:
        draft = propose(out, raw_ids, min(DMAX, 8 - len(known))) if use_draft else []
        pred = step(known, draft)
        calls += 1
        acc = 0
        while acc < len(draft) and pred[acc] == draft[acc]:
            acc += 1
        right = draft[:acc] + [pred[acc]]
        out += right
        known = settle(known, right)
    return dec(out).split("\n")[0].strip(), len(out), calls


T = Path(os.environ.get("PROMPT_FILE", ROOT / "examples/prompt.txt")).read_text().rstrip()
# cache up to the line break before the placeholder, so the cached tokens are exactly the full prompt's first ones
head = T[:T.index("{transcript}")]
PC["ids"] = enc(head[:head.rindex("\n") + 1])
ok = True
for f, w in zip(files, want):
    raw = Path(f).read_text().strip()
    prompt, raw_ids = enc(T.replace("{transcript}", raw)), enc(raw)
    assert prompt[:len(PC["ids"])] == PC["ids"], "prefix tokens differ from the full prompt's"
    row, texts = {"file": Path(f).name, "prompt_tokens": len(prompt)}, {}
    for name, use, cache in (("plain", False, False), ("draft", True, False), ("cached", False, True), ("draft+cached", True, True)):
        PC["on"] = cache
        generate(prompt, raw_ids, use)                  # warm
        ts = []
        for _ in range(REP):
            t = time.perf_counter()
            text, n, calls = generate(prompt, raw_ids, use)
            ts.append(time.perf_counter() - t)
        texts[name] = text
        row[name] = {"ms": round(statistics.median(ts) * 1000, 1), "tokens": n, "calls": calls}
    row["same"] = len(set(texts.values())) == 1
    if w is not None:
        row["expected"] = texts["plain"] == w
    ok &= row["same"] and row.get("expected", True)
    print(json.dumps(row), flush=True)
    print("  raw  :", raw, "\n  clean:", texts["plain"], flush=True)
sys.exit(0 if ok else 1)
