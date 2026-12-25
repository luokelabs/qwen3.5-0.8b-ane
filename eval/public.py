"""Public benchmarks through the ANE program itself, with MLX models as reference. Greedy choice among A B C D.

    python eval/public.py kl    ane <build dir>  <ref dir of quality.py> <out.json>
    python eval/public.py mmlu  ane <build dir>  <test.jsonl>            <out.jsonl>
    python eval/public.py cmmlu ane <build dir>  <cmmlu_v1_0_1.zip>      <out.jsonl>
    ... mlx <bf16 model dir>  or  mlx4 <bf16 model dir> (affine 4-bit, group 64) in place of `ane <build dir>`

kl: every position runs through t8 (rows 1-8 of a chain). mmlu / cmmlu: 5 examples, then the question; prefill p64 + t8.
MMLU's examples are the first 5 test questions of the subject (left out of the score), because only the test split is used.
"""
import copy
import csv
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokenizers import Tokenizer  # noqa: E402

MAX_CTX = 2000                                                  # the build keeps 2048 positions


class Ane:
    def __init__(self, path):
        from tree_ane import Node, TreeModel
        self.m, self.Node = TreeModel(path), Node

    def prefix(self, ids):
        self.m.reset()
        self.m.feed(ids)
        self.s = self.m.snapshot()

    def ask(self, ids):
        self.m.restore(self.s)
        return self.m.feed(ids)[0]

    def sequence(self, ids):
        self.m.reset()
        for a in range(0, len(ids), 8):
            c = [self.Node(int(t), i - 1) for i, t in enumerate(ids[a:a + 8])]
            if self.m.lazy:
                z = np.array(self.m.run(c, 0, 8)[0][:len(c)], np.float32)
                self.m.accept(len(c))
            else:
                z = np.array(self.m.run(c, len(c), 8)[0][:len(c)], np.float32)
            yield z


class Mlx:
    def __init__(self, path, bits=None):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        self.mx, self.new = mx, make_prompt_cache
        mx.set_cache_limit(1 << 30)                             # prompts of every length: the buffer cache would fill the memory
        self.m = load(path)[0]
        if bits:
            nn.quantize(self.m, group_size=64, bits=bits)
            mx.eval(self.m.parameters())

    def _run(self, ids, cache):
        z = self.m(self.mx.array(ids)[None], cache=cache)[0, -1].astype(self.mx.float32)
        self.mx.eval(z, [c.state for c in cache])
        return np.array(z)

    def prefix(self, ids):
        self.c = self.new(self.m)
        self._run(ids, self.c)

    def ask(self, ids):
        return self._run(ids, copy.deepcopy(self.c))

    def sequence(self, ids):
        yield np.array(self.m(self.mx.array(ids)[None])[0].astype(self.mx.float32))


def kl(model, ref_dir, out):
    t = np.load(Path(ref_dir) / "trace.npz")
    r = np.load(Path(ref_dir) / "ref.npz")
    rid, rlp, rnll = r["ids"], r["lp"].astype(np.float64), r["nll"].astype(np.float64)
    ks, ag, nl, off, start = [], [], [], 0, 0
    for n in t["lengths"].astype(int):
        s = t["ids"][start:start + n].astype(np.int64)
        start += n
        p = 0
        for z in model.sequence(s[:-1]):
            z = z.astype(np.float64)
            z -= z.max(1, keepdims=True)
            lq = z - np.log(np.exp(z).sum(1, keepdims=True))
            i, rows = slice(off + p, off + p + len(z)), np.arange(len(z))
            q, lp = lq[rows[:, None], rid[i]], rlp[i]
            pt, qt = np.maximum(1 - np.exp(lp).sum(1), 1e-12), np.maximum(1 - np.exp(q).sum(1), 1e-12)
            ks.append((np.exp(lp) * (lp - q)).sum(1) + pt * np.log(pt / qt))
            ag.append(z.argmax(1) == rid[i, 0])
            nl.append(-lq[rows, s[p + 1:p + 1 + len(z)]])
            p += len(z)
        off += n - 1
    ks, ag, nl = map(np.concatenate, (ks, ag, nl))
    res = {"positions": len(ks), "kl": ks.mean(), "top1": ag.mean(), "ppl": np.exp(nl.mean()), "ref_ppl": np.exp(rnll.mean())}
    res = {k: round(float(v), 4) for k, v in res.items()}
    Path(out).write_text(json.dumps(res))
    print("KL", ref_dir, res, flush=True)


def load_mmlu(path):
    by = {}
    for r in map(json.loads, open(path)):                       # rows of cais/mmlu "all" test: question, subject, choices, answer
        by.setdefault(r["subject"], []).append((r["question"], list(r["choices"]), "ABCD"[r["answer"]]))
    return {k: (v[:5], v[5:]) for k, v in sorted(by.items())}, \
        lambda s: f"The following are multiple choice questions (with answers) about {s.replace('_', ' ')}.\n\n", "Answer:", " "


def load_cmmlu(path):
    z = zipfile.ZipFile(path)

    def rows(n):
        return [(r["Question"], [r[c] for c in "ABCD"], r["Answer"].strip()) for r in csv.DictReader(io.StringIO(z.read(n).decode("utf-8-sig")))]
    test = sorted(n for n in z.namelist() if "test/" in n and n.endswith(".csv") and "__MACOSX" not in n)
    return {Path(n).stem: (rows(n.replace("test/", "dev/"))[:5], rows(n)) for n in test}, \
        lambda s: "以下是单项选择题，请直接给出正确答案的选项。\n\n", "答案：", ""


def choice(model, data, tok, out):
    subjects, head, ans, gap = data
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
    body = lambda q, c: q.strip() + "\n" + "\n".join(f"{x}. {t}" for x, t in zip("ABCD", c)) + "\n" + ans  # noqa: E731
    letters = [enc(ans + gap + x)[len(enc(ans)):] for x in "ABCD"]
    assert all(len(x) == 1 for x in letters), letters
    letters = [x[0] for x in letters]
    ok = n = skipped = 0
    t0 = time.time()
    with open(out, "w") as f:
        for s, (shots, qs) in subjects.items():
            qids = [enc(body(q, c)) for q, c, _ in qs]
            for k in range(len(shots), -1, -1):                 # fewer examples when they are too long
                pre = enc(head(s) + "".join(body(q, c) + gap + a + "\n\n" for q, c, a in shots[:k]))
                if len(pre) <= 1300:
                    break
            model.prefix(pre)
            for i, (ids, (_, _, a)) in enumerate(zip(qids, qs)):
                if len(pre) + len(ids) > MAX_CTX:
                    skipped += 1
                    continue
                z = model.ask(ids)[letters]
                p = "ABCD"[int(np.argmax(z))]
                ok += p == a
                n += 1
                f.write(json.dumps({"id": f"{s}/{i}", "pred": p, "answer": a}) + "\n")
            print(f"{s}: {k} shots, {ok}/{n} = {ok / n:.4f}, {time.time() - t0:.0f} s", flush=True)
    print(f"TOTAL {out}: {ok}/{n} = {ok / n:.4f}, skipped {skipped}", flush=True)


if __name__ == "__main__":
    task, kind, path, data, out = sys.argv[1:6]
    model = Ane(path) if kind == "ane" else Mlx(path, 4 if kind == "mlx4" else None)
    if task == "kl":
        kl(model, data, out)
    else:
        from paths import SRC_MODEL
        choice(model, {"mmlu": load_mmlu, "cmmlu": load_cmmlu}[task](data), Tokenizer.from_file(str(SRC_MODEL / "tokenizer.json")), out)
