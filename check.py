"""Is every compiled entry right on this machine? Some sizes compile and then return wrong numbers (T=1 and T=16 on the
M6 ANE), so each one is compared with t8 on real tokens.

  trees   the same small tree (a chain with two side branches) through every t<T> that fits it
  chains  commit a prompt through t<T>, then compare the next token's logits
  p<T>    commit a prompt through the prefill entry against t8 chains
  tree    three branches in one call against each branch run alone as a sequence

    python check.py [build dir]        exit code 1 if any argmax differs
"""
import sys

import numpy as np
from tokenizers import Tokenizer

from paths import SRC_MODEL
from tree_ane import Node, TreeModel

build = sys.argv[1] if len(sys.argv) > 1 else "models/Qwen3.5-0.8B-ANE-tree"
tok = Tokenizer.from_file(str(SRC_MODEL / "tokenizer.json"))
enc = lambda s: tok.encode(s, add_special_tokens=False).ids  # noqa: E731
ids = enc("\n今天下午三点在会议室讨论下一版的发布计划，请大家准时参加。The total is twenty-five dollars, and it is due on "
          "March third. Can we move the meeting to Wednesday afternoon?")
m = TreeModel(build)
bad = 0


def chain(t):
    return [Node(x, i - 1) for i, x in enumerate(t)]


def f32(a):
    return np.array(a, np.float32)


def cmp(name, a, b):
    global bad
    a, b = np.atleast_2d(f32(a)), np.atleast_2d(f32(b))
    same = int((a.argmax(1) == b.argmax(1)).sum())
    bad += same != len(a)
    print(f"{name:28s} argmax same {same}/{len(a)}  max |diff| {np.abs(a - b).max():.3f}", flush=True)


m.feed(ids[:8])
base = m.snapshot()
tree = [Node(ids[8], -1), Node(ids[9], 0), Node(ids[10], 1), Node(ids[20], 0), Node(ids[21], 3), Node(ids[30], -1)]
ref = f32(m.run(tree, 0, 8)[0])
for T in m.Ts:
    if T == 8:
        continue
    n = min(T, len(tree))
    cmp(f"t{T} tree vs t8", m.run(tree[:n], 0, T)[0], ref[:n])

for T in m.Ts:
    k = min(T, 8)                                     # chains deeper than 8 rows lose fp16 precision by design
    out = []
    for t in (T, 8):
        m.restore(base)
        for a in range(8, 8 + 3 * k, k):
            m.run(chain(ids[a:a + k]), k, t)
        out.append(f32(m.run([Node(ids[8 + 3 * k], -1)], 0, 8)[0]))
    if T != 8:
        cmp(f"t{T} commit chain vs t8", out[0], out[1])

for TP in sorted(m.p):
    n = min(TP, len(ids))
    m.reset()
    m.prefill(ids[:n])
    a = f32(m.last[0])
    m.reset()
    for i in range(0, n, 8):
        m.run(chain(ids[i:min(i + 8, n)]), min(8, n - i), 8)
    cmp(f"p{TP} ({n} tokens) vs t8", a, m.last[0])

br = [ids[8:12], ids[8:10] + ids[3:6], enc("明天上午")]
nodes, rows = [], []
for b in br:
    par, r = -1, []
    for t in b:
        nodes.append(Node(t, par))
        par = len(nodes) - 1
        r.append(par)
    rows.append(r)
m.restore(base)
tg = f32(m.run(nodes, 0)[0])
for b, r in zip(br, rows):
    m.restore(base)
    cmp(f"branch of {len(b)} vs sequence", tg[r], m.run(chain(b), 0, 8)[0])
if m.lazy:                                            # commit after the call = commit with the call
    for n in (1, 3, 8):
        out = []
        for late in (True, False):
            m.restore(base)
            m.run(chain(ids[8:16]), 0 if late else n, 8)
            if late:
                m.accept(n)
            out.append(f32(m.run([Node(ids[8 + n], -1)], 0, 8)[0]))
        cmp(f"accept {n} of 8 vs commit", out[0], out[1])
print("OK" if not bad else f"{bad} checks FAILED")
sys.exit(1 if bad else 0)
