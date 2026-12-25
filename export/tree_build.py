"""Tree entries for Qwen3.5 (Gated DeltaNet + attention) on Core AI: T rows that form a token tree, one call.

Each row sees only its ancestors (and itself): the chunkwise delta rule stays exact with the ancestor matrix in place of
the causal triangle (the UT-transform system is still nilpotent in topological order; along any root-to-node path every
quantity equals the plain sequence's), the in-block attention mask is the same matrix, and the depthwise conv1d reads
its 3 previous inputs through per-row ancestor selections. A call does not change the state: it returns what each row
adds to it (kh, vn, cum), and the host adds a path of rows once it knows which of them were right.

Built on anemll-forge coreai/qwen38_coreai_build.py (weights, quantized convs, numerics fixes); nothing there changes.

Inputs  x (1, hid, 1, T)  cos/sin (T, rot)  mask (1, KV) history  anc (T, T) ancestor-or-self 0/1 (topological order)
        tsel (3, T, T + 3) rows of [conv history (3) ; this call (T)] that are 1, 2, 3 tokens back
        conv<j> (3, cdim)  rec<j> (nv, dk, dv)   per GDN layer;   k<j>, v<j> (nkv, KV, hd) per attention layer
Outputs y, rows<j> (T + 3, cdim), kh<j> (nv, T, dk), vn<j> (nv, T, dv), cum<j> (nv, T, 1), k<j>_new, v<j>_new (nkv, T, hd)
Head    t<T>: x -> logits (T, vocab), pm / ps (T, parts): per-part max and sum exp(logit - max)

    python export/tree_build.py <out dir> [plan, default 0-7,8-15,16-23] [T list, default 2,8,12,32]

T=1 and T=16 compile but give wrong outputs on the M6 ANE: check every new size with check.py.
env: TREE_KV (history rows, 2048), TREE_PREFILL (prefill entry sizes, 64), TREE_ONLY (one chunk file, or "head"),
TREE_KEEP_HEAD=1 (do not rebuild the head); weights, export and numerics come from paths.py.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import FORGE_COREAI  # noqa: E402  (also sets the environment Forge reads)
sys.path.insert(0, str(FORGE_COREAI))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import qwen38_coreai_build as QB  # noqa: E402

KV = int(os.environ.get("TREE_KV", "2048"))
hid, cdim, kd, nk, nv, dk, dv = QB.hid, QB.cdim, QB.kd, QB.nk, QB.nv, QB.dk, QB.dv
nkv, hd, rot = QB.nkv, QB.hd, QB.rot


def rms_hidden(x, w_plus):
    """Forge's scale-free RMSNorm with m = max|x| + 1e-3 in place of max(max|x|, 1e-3), which coreai-build cannot compile
    for the Neural Engine ahead of time. m cancels out of the result."""
    m = x.abs().amax(1, keepdim=True) + 1e-3
    xs = x / m
    return xs * torch.rsqrt((xs * xs).mean(1, keepdim=True) + QB.EPS / (m * m)) * w_plus


QB.rms_hidden = rms_hidden          # also used by Forge's own MLP block


def gdn_tree(self, h, conv_hist, rec, anc, tsel, T):
    qkv, z, b, a = self.proj(h, T)
    rows = torch.cat([conv_hist, qkv.transpose(0, 1)], 0)                                   # (T + 3, cdim)
    conv = (rows[3:] * self.cw[3:4] + (tsel[0] @ rows) * self.cw[2:3] + (tsel[1] @ rows) * self.cw[1:2]
            + (tsel[2] @ rows) * self.cw[0:1])
    conv = QB.silu(conv).transpose(0, 1)                                                   # (cdim, T)
    qq, kk, vv = conv[:kd], conv[kd:2 * kd], conv[2 * kd:]

    def heads(t):
        t = t.reshape(nk, dk, T).permute(0, 2, 1)
        return t.reshape(nk, 1, T, dk).repeat(1, nv // nk, 1, 1).reshape(nv, T, dk)

    def l2n(t, s):
        return t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6) * s
    vh = vv.reshape(nv, dv, T).permute(0, 2, 1)
    vh = vh * QB.GDN_SV if QB.GDN_SV != 1 else vh
    qh, kh = l2n(heads(qq), dk ** -0.5 * QB.GDN_SQ), l2n(heads(kk), 1.0)
    beta, g = torch.sigmoid(b), QB.softplus(a + self.dt) * self.neg_a                     # (nv, T, 1)
    eye = torch.eye(T, dtype=anc.dtype)
    astr = anc - eye
    cum = (g.reshape(nv, 1, T) @ anc.transpose(0, 1)).reshape(nv, T, 1)                   # sum of gates on the path
    pair = torch.exp(torch.clamp(cum - cum.reshape(nv, 1, T), max=0)) * anc
    kb, vb = kh * beta, vh * beta
    n = (kb @ kh.transpose(1, 2)) * (pair * astr)
    x = QB.tri_solve(n, torch.cat([vb, kb * torch.exp(cum)], -1), T)
    u, wk = x[..., :dv], x[..., dv:]
    vn = u - wk @ rec
    o = (qh * torch.exp(cum)) @ rec + ((qh @ kh.transpose(1, 2)) * pair) @ vn
    # Committing rows 0..n-1 (a chain) is done on the host, once it is known which rows were right:
    # rec * exp(cum[n-1]) + sum_i exp(cum[n-1] - cum[i]) * kh[i]^T vn[i]
    return self.finish(o, z, T), rows, kh, vn, cum


class TreeEntry(nn.Module):
    def __init__(self, layers, T):
        super().__init__()
        self.layers, self.T = layers, T
        self.gdn_j = [j for j, l in enumerate(layers) if l.kind == "linear_attention"]
        self.att_j = [j for j, l in enumerate(layers) if l.kind != "linear_attention"]

    def input_names(self):
        return (["x", "cos", "sin", "mask", "anc", "tsel"]
                + [f"{s}{j}" for j in self.gdn_j for s in ("conv", "rec")]
                + [f"{s}{j}" for j in self.att_j for s in ("k", "v")])

    def output_names(self):
        return (["y"] + [f"{s}{j}" for j in self.gdn_j for s in ("rows", "kh", "vn", "cum")]
                + [f"{s}{j}_new" for j in self.att_j for s in ("k", "v")])

    def forward(self, x, cos, sin, mask, anc, tsel, *rest):
        it = iter(rest)
        gin = {j: (next(it), next(it)) for j in self.gdn_j}
        ain = {j: (next(it), next(it)) for j in self.att_j}
        g_out, a_out = [], []
        tri0 = QB.tri
        QB.tri = lambda n, strict: (anc - torch.eye(n, dtype=anc.dtype)) if strict else anc   # in-block mask = tree
        try:
            for j, layer in enumerate(self.layers):
                h = QB.rms_hidden(x, layer.ln1)
                if j in gin:
                    y, *new = gdn_tree(layer.mix, h, gin[j][0], gin[j][1], anc, tsel, self.T)
                    g_out += new
                else:
                    y, kt, vt = layer.mix(h, cos, sin, mask, ain[j][0], ain[j][1], KV, self.T, None, False, None, False)
                    a_out += [kt, vt]
                x = layer.mlp(x + y)
        finally:
            QB.tri = tri0
        return (x, *g_out, *a_out)

    def example(self):
        T, f = self.T, torch.float16
        ex = [torch.randn(1, hid, 1, T, dtype=f) * 0.02, torch.ones(T, rot, dtype=f), torch.zeros(T, rot, dtype=f),
              torch.zeros(1, KV, dtype=f), torch.tril(torch.ones(T, T, dtype=f)), torch.zeros(3, T, T + 3, dtype=f)]
        for _ in self.gdn_j:
            ex += [torch.zeros(3, cdim, dtype=f), torch.zeros(nv, dk, dv, dtype=f)]
        for _ in self.att_j:
            ex += [torch.zeros(nkv, KV, hd, dtype=f), torch.zeros(nkv, KV, hd, dtype=f)]
        return tuple(ex)


class PrefillEntry(nn.Module):
    """p<T>: T > 8 rows of one sequence, all committed (padding rows valid = 0), through Forge's sub-chunked DeltaNet
    prefill (8-row sub-blocks) and its prefill attention. Same state layout as the tree entries.
    Inputs  x cos sin mask, valid (1, T, 1), sel_out (3, T + 3): the 3 rows of [history ; this call] ending at the
            last valid row, conv<j> rec<j> k<j> v<j>
    Outputs y, conv_new<j> (3, cdim), rec_out<j>, k<j>_new, v<j>_new"""

    def __init__(self, layers, T):
        super().__init__()
        self.layers, self.T = layers, T
        self.gdn_j = [j for j, l in enumerate(layers) if l.kind == "linear_attention"]
        self.att_j = [j for j, l in enumerate(layers) if l.kind != "linear_attention"]
        sel = torch.zeros(3, QB.P + 3, dtype=torch.float16)
        sel[0, 0] = sel[1, 1] = sel[2, 2] = 1
        self.register_buffer("conv_sel", sel)

    def input_names(self):
        return (["x", "cos", "sin", "mask", "valid", "sel_out"] + [f"{s}{j}" for j in self.gdn_j for s in ("conv", "rec")]
                + [f"{s}{j}" for j in self.att_j for s in ("k", "v")])

    def output_names(self):
        return (["y"] + [f"{s}{j}" for j in self.gdn_j for s in ("conv_new", "rec_out")]
                + [f"{s}{j}_new" for j in self.att_j for s in ("k", "v")])

    def forward(self, x, cos, sin, mask, valid, sel_out, *rest):
        it = iter(rest)
        gin = {j: (next(it), next(it)) for j in self.gdn_j}
        ain = {j: (next(it), next(it)) for j in self.att_j}
        f = torch.float16
        pend = torch.zeros(nv, 3 * QB.P + 1, dv, dtype=f)
        commit = torch.zeros(1, QB.P, 1, dtype=f)
        g_out, a_out = [], []
        for j, layer in enumerate(self.layers):
            h = QB.rms_hidden(x, layer.ln1)
            if j in gin:
                rows = torch.cat([gin[j][0], torch.zeros(QB.P, cdim, dtype=f)], 0)
                y, conv_out, s, _ = layer.mix.prefill(h, rows, self.conv_sel, sel_out, gin[j][1], pend, commit, commit,
                                                      valid, self.T)
                g_out += [conv_out[0:3], s]
            else:
                y, kt, vt = layer.mix(h, cos, sin, mask, ain[j][0], ain[j][1], KV, self.T, None, False, None, False)
                a_out += [kt, vt]
            x = layer.mlp(x + y)
        return (x, *g_out, *a_out)

    def example(self):
        T, f = self.T, torch.float16
        ex = [torch.randn(1, hid, 1, T, dtype=f) * 0.02, torch.ones(T, rot, dtype=f), torch.zeros(T, rot, dtype=f),
              torch.zeros(1, KV, dtype=f), torch.ones(1, T, 1, dtype=f), torch.zeros(3, T + 3, dtype=f)]
        for _ in self.gdn_j:
            ex += [torch.zeros(3, cdim, dtype=f), torch.zeros(nv, dk, dv, dtype=f)]
        for _ in self.att_j:
            ex += [torch.zeros(nkv, KV, hd, dtype=f), torch.zeros(nkv, KV, hd, dtype=f)]
        return tuple(ex)


class TreeHead(QB.Head):
    def __init__(self, ck, T):
        super().__init__(ck, T=T)

    def forward(self, x):
        h = QB.rms_hidden(x, self.normw)
        ls, pm, ps = [], [], []
        for p in self.parts:
            l = p(h).reshape(-1, self.T).transpose(0, 1)
            m = l.amax(-1, keepdim=True)
            ls.append(l)
            pm.append(m)
            ps.append(torch.exp(l - m).sum(-1, keepdim=True))
        return torch.cat(ls, 1), torch.cat(pm, 1), torch.cat(ps, 1)


def main():
    out, plan = Path(sys.argv[1]), QB.parse_plan(sys.argv[2] if len(sys.argv) > 2 else "0-7,8-15,16-23")
    Ts = [int(t) for t in (sys.argv[3] if len(sys.argv) > 3 else "2,8,12,32").split(",")]
    PTs = [int(t) for t in os.environ.get("TREE_PREFILL", "64").split(",") if t]
    only = os.environ.get("TREE_ONLY", "")
    out.mkdir(parents=True, exist_ok=True)
    ck = QB.M.Checkpoint()
    man = {"Ts": Ts, "PTs": PTs, "KV": KV, "chunks": [], "head": "head.aimodel", "export": QB.M.EXPORT_DIR.name,
           "parts": 8, "numerics": {"SILU": QB.SILU, "MLP_SILU": QB.MLP_SILU, "GDN_SQ": QB.GDN_SQ, "GDN_SV": QB.GDN_SV}}
    for layers in plan:
        f = f"chunk_L{layers[0]:02d}-{layers[-1]:02d}.aimodel"
        t0 = time.time()
        QB.KNOWN_LUTS.clear()
        W = {}
        for i in layers:
            W.update(QB.layer_arrays(ck, i))
        mods = nn.ModuleList(QB.LayerW(W, i) for i in layers).eval().to(torch.float16)
        es = [TreeEntry(mods, T) for T in Ts]
        ps = [PrefillEntry(mods, T) for T in PTs]
        man["chunks"].append({"file": f, "layers": [layers[0], layers[-1]], "gdn_j": es[0].gdn_j, "att_j": es[0].att_j})
        if not only or only == f:
            QB.save_program([(f"t{T}", e, e.input_names(), e.output_names()) for T, e in zip(Ts, es)]
                            + [(f"p{T}", e, e.input_names(), e.output_names()) for T, e in zip(PTs, ps)], out / f)
            print(json.dumps({"saved": f, "secs": round(time.time() - t0)}), flush=True)
    if (not only or only == "head") and not os.environ.get("TREE_KEEP_HEAD"):
        QB.KNOWN_LUTS.clear()
        hs = [TreeHead(ck, T).eval().to(torch.float16) for T in Ts]
        QB.save_program([(f"t{T}", h, ["x"], ["logits", "pm", "ps"]) for T, h in zip(Ts, hs)], out / "head.aimodel")
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
