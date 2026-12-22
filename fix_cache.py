"""fix_cache.py <decoder dir>...: load every .aimodel; on nilError, evict its Core AI cache entry (key = main.hash) and retry once.

Stale entries appear after the system evicts compiled programs (low disk, other ANE work, a different Python binary):
the cache entry stays and loading fails at once with nilError. Keep 15+ GB of disk free."""
import os, sys, time, shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import BRIDGE, coreai_cache_dirs
sys.path.insert(0, str(BRIDGE)); os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")
import coreai_bridge as B


def tryload(p):
    try:
        m = B.Model(str(p), compute="ane")
        for n in m.function_names: m.function(n)
        return True
    except Exception:
        return False


for d in sys.argv[1:]:
    for p in sorted(Path(d).glob("*.aimodel")):
        t = time.time(); ok = tryload(p); note = ""
        if not ok:
            h = (p / "main.hash").read_bytes().hex()
            for C in coreai_cache_dirs():
                if (C / h).exists(): shutil.rmtree(C / h); note += f" evicted {C.parent.name}/{C.name}"
            ok = tryload(p)
        print(Path(d).name, p.name, "ok" if ok else "FAIL", note, f"{time.time() - t:.0f}s", flush=True)
