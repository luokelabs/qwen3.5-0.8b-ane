"""Milliseconds per decoded token (one committed token per call, host work included) and per call of each entry.

    python eval/speed.py [build dir ...]        several builds are timed interleaved
"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT  # noqa: E402
from tree_ane import Node, TreeModel  # noqa: E402

builds = sys.argv[1:] or [str(ROOT / "models/Qwen3.5-0.8B-ANE-tree")]
ms = [(Path(p).name, TreeModel(p)) for p in builds]
ids = list(range(1000, 1300))
res = {n: [] for n, _ in ms}
for _ in range(8):
    for n, m in ms:
        m.reset()
        m.feed(ids[:200])
        for t in ids[200:210]:
            m.run([Node(t, -1)], 1)                     # warm
        t0 = time.perf_counter()
        for t in ids[210:274]:
            m.run([Node(t, -1)], 1)
        res[n].append((time.perf_counter() - t0) / 64 * 1000)
for n, m in ms:
    print(f"{n}: decode {statistics.median(res[n]):.2f} ms/token (median of 8 x 64)")
    for name, plan in [(f"t{T}", m.e[T]["plan"]) for T in m.Ts] + [(f"p{T}", e["plan"]) for T, e in m.p.items()]:
        ts = []
        for i in range(130):
            t0 = time.perf_counter()
            plan.run()
            ts.append(time.perf_counter() - t0)
        print(f"  {name:4s} {statistics.median(ts[30:]) * 1000:6.2f} ms per call" + ("  (without the head)" if name[0] == "p" else ""))
