"""Runtime for the tree build (export/tree_build.py) of Qwen3.5-0.8B on the ANE, over Forge's Core AI Swift bridge.

State = committed tokens only: KV history rows [0, pos), the DeltaNet states (rec, last 3 conv rows) and the last
committed token's logits. One call takes a token tree under that state. Rows on the commit chain (rows 0..commit-1, a
path from the root) become committed with the call; every other row is exploration and changes nothing, so drafts
and candidate branches never need a state restore.

The call returns what each row adds to the DeltaNet states (kh, vn, cum) and the host adds the committed rows, so rows
can also be committed after the logits were read: run(nodes, 0), then accept(n) for a chain whose first n rows were
right. No row has to run twice. Builds made before 2026-12-24 return the committed state itself (rec_out) and take the
commit chain as an input (cmask, clast); they still load, with `lazy` False and no accept().

    m = TreeModel("models/Qwen3.5-0.8B-ANE-tree")
    logits, lse = m.feed(ids)                                   # commit a prompt, last token's logits
    lg, _ = m.run([Node(t, i - 1) for i, t in enumerate(known + draft)], len(known))
    s = m.snapshot(); m.restore(s)                              # prefix cache: rec / conv copies, KV rows stay
"""
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from paths import BRIDGE, ROOT, SRC_MODEL                            # also sets the environment Forge reads

sys.path.insert(0, str(BRIDGE))
import coreai_bridge as B  # noqa: E402


def config():
    c = json.loads((SRC_MODEL / "config.json").read_text())
    return c.get("text_config", c)


def embed_table():
    """(vocab, hidden) fp16, memory-mapped from EMBED_NPY (see paths.py), written there on first use."""
    path = Path(os.environ["EMBED_NPY"])
    if not path.exists():
        from safetensors import safe_open               # bf16 needs torch
        import torch
        name = "model.language_model.embed_tokens.weight"
        f = json.loads((SRC_MODEL / "model.safetensors.index.json").read_text())["weight_map"][name]
        path.parent.mkdir(parents=True, exist_ok=True)
        with safe_open(str(SRC_MODEL / f), framework="pt") as t:
            np.save(path, t.get_tensor(name).to(torch.float16).numpy())
    return np.load(path, mmap_mode="r")



class FoldLayer(ctypes.Structure):                              # struct Layer in fold.c
    _fields_ = [(n, ctypes.c_void_p) for n in ("rec", "k", "v", "g")] + [
        ("rs", ctypes.c_ssize_t * 2), ("ks", ctypes.c_ssize_t * 3), ("vs", ctypes.c_ssize_t * 2), ("gs", ctypes.c_ssize_t * 2)]


def fold_lib():
    src, lib = ROOT / "fold.c", ROOT / "build/libfold.dylib"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        lib.parent.mkdir(exist_ok=True)
        tmp = lib.with_suffix(f".{os.getpid()}")
        subprocess.run(["clang", "-O3", "-ffast-math", "-mcpu=native", "-dynamiclib", "-o", str(tmp), str(src)], check=True)
        tmp.rename(lib)
    return ctypes.CDLL(str(lib))


def fold_layers(rec, k, v, g):
    """fold.c's arguments for one entry; the buffers stay where they are, so this is done once."""
    st = lambda a, n: tuple(x // 2 for x in a.strides[:n])  # noqa: E731
    out = (FoldLayer * len(rec))()
    for x, r_, k_, v_, g_ in zip(out, rec, k, v, g):
        assert r_.dtype == k_.dtype == v_.dtype == g_.dtype == np.float16 and r_.strides[2] == v_.strides[2] == 2
        x.rec, x.k, x.v, x.g = (a.ctypes.data for a in (r_, k_, v_, g_))
        x.rs[:], x.ks[:], x.vs[:], x.gs[:] = st(r_, 2), st(k_, 3), st(v_, 2), st(g_, 2)
    return out


NEG = -1e4
# A chain deeper than 8 rows inside one tree call loses fp16 precision (the gate products of the single-block delta rule
# underflow; Forge's prefill solves 8-row sub-blocks for this reason): commit chains go through t8 or p<TP> only, and
# tree calls stay shallow.
CHAIN_MAX = 8
PREFILL_FROM = int(os.environ.get("PREFILL_FROM", str(CHAIN_MAX)))   # longer blocks go through the p<TP> entry


class Node:
    __slots__ = ("tok", "parent")

    def __init__(self, tok, parent):
        self.tok, self.parent = tok, parent


class TreeModel:
    def __init__(self, build):
        build = Path(build)
        man = json.loads((build / "manifest.json").read_text())
        self.Ts, self.KV, self.parts = man["Ts"], man["KV"], man["parts"]
        c = config()
        rot = int(c["head_dim"] * c["rope_parameters"]["partial_rotary_factor"])
        self.inv = 1.0 / c["rope_parameters"]["rope_theta"] ** (np.arange(0, rot, 2) / rot)
        self.emb = embed_table()
        chunks = [(B.Model(str(build / ch["file"]), compute="ane"), ch) for ch in man["chunks"]]
        head = B.Model(str(build / man["head"]), compute="ane")
        self._keep = [chunks, head]
        T0 = self.Ts[0]
        f0 = {i: m.function(f"t{T0}") for i, (m, _) in enumerate(chunks)}
        # state buffers shared by every entry: KV history, DeltaNet rec and conv rows (bound as inputs everywhere)
        self.kv = {(i, s, j): f0[i].buffer("input", f"{s}{j}") for i, (_, ch) in enumerate(chunks)
                   for j in ch["att_j"] for s in "kv"}
        self.rec = {(i, j): f0[i].buffer("input", f"rec{j}") for i, (_, ch) in enumerate(chunks) for j in ch["gdn_j"]}
        self.conv = {(i, j): f0[i].buffer("input", f"conv{j}") for i, (_, ch) in enumerate(chunks) for j in ch["gdn_j"]}
        self.mask = f0[0].buffer("input", "mask")
        self.e = {}
        for T in self.Ts:
            fn = {i: m.function(f"t{T}") for i, (m, _) in enumerate(chunks)}
            hf = head.function(f"t{T}")
            own = [n for n in ("cos", "sin", "anc", "tsel", "cmask", "clast") if n in fn[0].inputs]
            self.lazy = "cmask" not in own
            state = ("rows", "kh", "vn", "cum") if self.lazy else ("rows", "rec_out")
            io = {n: fn[0].buffer("input", n) for n in ["x"] + own}
            binds, x, outs_all = [], io["x"], {}
            for i, (_, ch) in enumerate(chunks):
                y = fn[i + 1].buffer("input", "x") if i + 1 < len(chunks) else hf.buffer("input", "x")
                ins = {"x": x, "mask": self.mask, **{n: io[n] for n in own}}
                outs = {"y": y}
                for j in ch["gdn_j"]:
                    ins[f"conv{j}"], ins[f"rec{j}"] = self.conv[(i, j)], self.rec[(i, j)]
                    for s_ in state:
                        outs[f"{s_}{j}"] = outs_all[(i, s_, j)] = fn[i].buffer("output", f"{s_}{j}")
                for j in ch["att_j"]:
                    ins[f"k{j}"], ins[f"v{j}"] = self.kv[(i, "k", j)], self.kv[(i, "v", j)]
                    for s in "kv":
                        outs[f"{s}{j}_new"] = outs_all[(i, s, j)] = fn[i].buffer("output", f"{s}{j}_new")
                binds.append(fn[i].bind(ins, outs))
                x = y
            ho = {n: hf.buffer("output", n) for n in ("logits", "pm", "ps")}
            binds.append(hf.bind({"x": x}, ho))
            self.e[T] = {"plan": B.Plan(binds), "io": {k: v.np for k, v in io.items()}, "out": {k: v.np for k, v in outs_all.items()},
                         "head": {k: v.np for k, v in ho.items()}, "keep": (io, outs_all, ho, x)}
            if self.lazy:
                self.fold = fold_lib().fold
                o = self.e[T]["out"]
                self.e[T]["fold"] = fold_layers([b.np for b in self.rec.values()],
                                                *([o[(i, s, j)] for i, j in self.rec] for s in ("kh", "vn", "cum")))
        self.p = {}
        for TP in man.get("PTs", []):
            fn = {i: m.function(f"p{TP}") for i, (m, _) in enumerate(chunks)}
            io = {n: fn[0].buffer("input", n) for n in ("x", "cos", "sin", "valid", "sel_out")}
            binds, x, outs_all = [], io["x"], {}
            for i, (_, ch) in enumerate(chunks):
                y = fn[i + 1].buffer("input", "x") if i + 1 < len(chunks) else fn[i].buffer("output", "y")
                ins = {"x": x, "mask": self.mask, **{n: io[n] for n in ("cos", "sin", "valid", "sel_out")}}
                outs = {"y": y}
                for j in ch["gdn_j"]:
                    ins[f"conv{j}"], ins[f"rec{j}"] = self.conv[(i, j)], self.rec[(i, j)]
                    for s_ in ("conv_new", "rec_out"):
                        outs[f"{s_}{j}"] = outs_all[(i, s_, j)] = fn[i].buffer("output", f"{s_}{j}")
                for j in ch["att_j"]:
                    ins[f"k{j}"], ins[f"v{j}"] = self.kv[(i, "k", j)], self.kv[(i, "v", j)]
                    for s_ in "kv":
                        outs[f"{s_}{j}_new"] = outs_all[(i, s_, j)] = fn[i].buffer("output", f"{s_}{j}_new")
                binds.append(fn[i].bind(ins, outs))
                x = y
            self.p[TP] = {"plan": B.Plan(binds), "io": {k: v.np for k, v in io.items()}, "y": x.np,
                          "out": {k: v.np for k, v in outs_all.items()}, "keep": (io, outs_all, x)}
        if self.p:                                # head alone on one row (the last prefill row)
            hf = head.function(f"t{T0}")
            hx = hf.buffer("input", "x")
            ho = {n: hf.buffer("output", n) for n in ("logits", "pm", "ps")}
            self.hplan, self.hx, self.ho = B.Plan([hf.bind({"x": hx}, ho)]), hx.np, {k: v.np for k, v in ho.items()}
            self._keep.append((hx, ho))
        self.chunks = [ch for _, ch in chunks]
        self.reset()
        self.calls = 0

    # ---- committed state ------------------------------------------------------------------------------------------
    def reset(self):
        for b in list(self.rec.values()) + list(self.conv.values()):
            b.np[...] = 0
        self.pos, self.last = 0, None          # last: (logits row fp32, lse) of the last committed token
        self.tried = None                      # the last call, while accept() can still commit its rows

    def snapshot(self):
        return {"pos": self.pos, "last": self.last, "rec": {k: b.np.copy() for k, b in self.rec.items()},
                "conv": {k: b.np.copy() for k, b in self.conv.items()}}

    def restore(self, s):
        for k, b in self.rec.items():
            b.np[...] = s["rec"][k]
        for k, b in self.conv.items():
            b.np[...] = s["conv"][k]
        self.pos, self.last, self.tried = s["pos"], s["last"], None

    # ---- one call ------------------------------------------------------------------------------------------------
    def run(self, nodes, commit, T=None):
        """nodes: Node list in topological order, parent = row index or -1 (the committed state). Rows 0..commit-1 must
        be a chain from the root; they are committed. Returns (logits view (n, V) fp16, lse (n,))."""
        n = len(nodes)
        T = T or next(t for t in self.Ts if t >= n)
        e = self.e[T]
        io = e["io"]
        depth = np.zeros(n, np.int64)
        anc = io["anc"]
        anc[...] = 0
        tsel = io["tsel"]
        tsel[...] = 0
        for i, nd in enumerate(nodes):
            p = nd.parent
            depth[i] = 0 if p < 0 else depth[p] + 1
            if p >= 0:
                anc[i, :] = anc[p, :]
            anc[i, i] = 1
            a, k = p, 1
            while k <= 3:                       # 1..3 tokens back: an ancestor row, else the conv history
                if a >= 0:
                    tsel[k - 1, i, 3 + a] = 1
                    a = nodes[a].parent
                else:
                    back = k - depth[i]         # tokens before the root: history row 2 is the last committed
                    tsel[k - 1, i, 3 - back] = 1
                k += 1
        for i in range(n, T):                    # padding rows: their own root, never read
            anc[i, i] = 1
        ids = [nd.tok for nd in nodes]
        x = io["x"]
        x[...] = 0
        x[0, :, 0, :n] = self.emb[ids].T
        pos = np.zeros(T)
        pos[:n] = self.pos + depth
        ang = np.concatenate([np.outer(pos, self.inv)] * 2, axis=1)
        io["cos"][...] = np.cos(ang)
        io["sin"][...] = np.sin(ang)
        m = self.mask.np
        m[...] = NEG
        m[0, :self.pos] = 0
        if not self.lazy:
            io["cmask"][...] = 0
            io["clast"][...] = 0
            if commit:
                io["cmask"][0, :commit] = 1
                io["clast"][0, commit - 1] = 1
        e["plan"].run()
        self.calls += 1
        h = e["head"]
        pm, ps = h["pm"][:n].astype(np.float32), h["ps"][:n].astype(np.float32)
        mx = pm.max(1, keepdims=True)
        lse = (mx + np.log((ps * np.exp(pm - mx)).sum(1, keepdims=True)))[:, 0]
        logits = h["logits"][:n]
        self.tried = (e, logits, lse, [nd.parent for nd in nodes])
        if commit:
            self._commit(commit)
        return logits, lse

    def accept(self, n):
        """Commit rows 0..n-1 of the last run(nodes, 0), which must be a chain from the root."""
        if not self.lazy or self.tried is None:
            raise RuntimeError("accept() needs a build that returns kh / vn / cum, right after run(nodes, 0)")
        if n:
            self._commit(n)

    def _commit(self, n):
        e, logits, lse, parents = self.tried
        out = e["out"]
        self.tried = None
        assert parents[:n] == list(range(-1, n - 1)), "committed rows must be a chain from the root"
        if self.lazy:
            nv, dk, dv = next(iter(self.rec.values())).np.shape
            self.fold(e["fold"], len(self.rec), nv, dk, dv, n)
        else:
            for (i, j), b in self.rec.items():
                b.np[...] = out[(i, "rec_out", j)]
        for (i, j), b in self.conv.items():
            b.np[...] = out[(i, "rows", j)][n:n + 3]     # rows = [history 3 ; this call's T rows]
        for (i, s, j), b in self.kv.items():
            b.np[:, self.pos:self.pos + n] = out[(i, s, j)][:, :n]
        self.pos += n
        self.last = (logits[n - 1].astype(np.float32), float(lse[n - 1]))

    def prefill(self, ids):
        """Commit up to TP ids of one sequence through the p<TP> entry; head on the last row only."""
        n = len(ids)
        TP = next(t for t in sorted(self.p) if t >= n)
        self.tried = None
        e = self.p[TP]
        io = e["io"]
        io["x"][...] = 0
        io["x"][0, :, 0, :n] = self.emb[ids].T
        pos = np.minimum(np.arange(self.pos, self.pos + TP), self.pos + n - 1)
        ang = np.concatenate([np.outer(pos, self.inv)] * 2, axis=1)
        io["cos"][...] = np.cos(ang)
        io["sin"][...] = np.sin(ang)
        io["valid"][...] = 0
        io["valid"][0, :n, 0] = 1
        so = io["sel_out"]
        so[...] = 0
        so[np.arange(3), n + np.arange(3)] = 1
        m = self.mask.np
        m[...] = NEG
        m[0, :self.pos] = 0
        e["plan"].run()
        self.hx[...] = 0
        self.hx[0, :, 0, 0] = e["y"][0, :, 0, n - 1]
        self.hplan.run()
        self.calls += 2
        out = e["out"]
        for (i, j), b in self.rec.items():
            b.np[...] = out[(i, "rec_out", j)]
        for (i, j), b in self.conv.items():
            b.np[...] = out[(i, "conv_new", j)]
        for (i, s_, j), b in self.kv.items():
            b.np[:, self.pos:self.pos + n] = out[(i, s_, j)][:, :n]
        self.pos += n
        pm, ps = self.ho["pm"][:1].astype(np.float32), self.ho["ps"][:1].astype(np.float32)
        mx = pm.max(1, keepdims=True)
        lse = float((mx + np.log((ps * np.exp(pm - mx)).sum(1, keepdims=True)))[0, 0])
        self.last = (self.ho["logits"][0].astype(np.float32), lse)
        return self.last

    def feed(self, ids):
        """Commit ids: blocks of the prefill entry when one is built and the block is longer than PREFILL_FROM rows,
        else chains through the largest tree entry. Returns the last token's (logits, lse)."""
        TP = max(self.p, default=0)
        a = 0
        while a < len(ids):
            r = len(ids) - a
            if TP and r > PREFILL_FROM:
                blk = ids[a:a + TP]
                self.prefill(blk)
            else:
                blk = ids[a:a + CHAIN_MAX]
                self.run([Node(t, i - 1) for i, t in enumerate(blk)], len(blk))
            a += len(blk)
        return self.last
