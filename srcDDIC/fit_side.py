"""Fit side-conditioned context tables for the DDIC latent (Phase 2).
Tables: pc(6144) self-context, py(12288) self-context+side bit, pn(49152)+side neighbors.
Hierarchical priors reproduce entropy_probe.py exactly: pc<-pa, py<-pc, pn<-py.
"""

from pathlib import Path
import numpy as np


def fit(x, y):
    """x,y: (N,192,8,16) uint8 zigzag. Returns pc(8,6144), py(8,12288), pn(8,49152) as P(1)."""
    x = x.reshape(-1, 192, 128)
    y = y.reshape(-1, 192, 128)
    N = x.shape[0]
    ch = np.arange(192, dtype=np.int32)[None, :, None]
    zx = x.reshape(N, 192, 8, 16)
    zy = y.reshape(N, 192, 8, 16)
    xl = np.zeros_like(zx, dtype=np.int32)
    xl[:, :, :, 1:] = zx[:, :, :, :-1] != 0
    xu = np.zeros_like(zx, dtype=np.int32)
    xu[:, :, 1:] = zx[:, :, :-1] != 0
    xl = xl.reshape(N, 192, 128)
    xu = xu.reshape(N, 192, 128)
    # side left/right FULL symbols (for bit extraction later)
    yl = np.zeros_like(zy, dtype=np.int32)
    yl[:, :, :, 1:] = zy[:, :, :, :-1]
    yr = np.zeros_like(zy, dtype=np.int32)
    yr[:, :, :, :-1] = zy[:, :, :, 1:]
    yl = yl.reshape(N, 192, 128)
    yr = yr.reshape(N, 192, 128)
    pc = np.zeros((8, 6144))
    py = np.zeros((8, 12288))
    pn = np.zeros((8, 49152))
    # proper hierarchical fit (needs pa first)
    pa = np.zeros((8, 1536))
    for k in range(8):
        b = (x >> k) & 1
        prefix = np.minimum(x >> (k + 1), 7).astype(np.int32)
        base = (ch * 8 + prefix).astype(np.int32)
        ctx = (base * 4 + 2 * xl + xu).astype(np.int32)
        side = (y >> k) & 1
        near = 2 * ((yl >> k) & 1) + ((yr >> k) & 1)
        bf = b.ravel()
        basef = base.ravel()
        cf = ctx.ravel()
        # pa
        o = np.bincount(basef, weights=bf, minlength=1536)
        n = np.bincount(basef, minlength=1536)
        pa[k] = (o + 0.5) / (n + 1)
        # pc (prior pa[ctx//4])
        o = np.bincount(cf, weights=bf, minlength=6144)
        n = np.bincount(cf, minlength=6144)
        pc[k] = (o + 16 * pa[k][np.arange(6144) // 4]) / (n + 16)
        # py (prior pc[pyctx//2])
        pyctx = (ctx * 2 + side).astype(np.int32)
        pf = pyctx.ravel()
        o = np.bincount(pf, weights=bf, minlength=12288)
        n = np.bincount(pf, minlength=12288)
        py[k] = (o + 16 * pc[k][np.arange(12288) // 2]) / (n + 16)
        # pn (prior py[pnctx//4])
        pnctx = (pyctx * 4 + near).astype(np.int32)
        qf = pnctx.ravel()
        o = np.bincount(qf, weights=bf, minlength=49152)
        n = np.bincount(qf, minlength=49152)
        pn[k] = (o + 16 * py[k][np.arange(49152) // 4]) / (n + 16)
    return pc, py, pn


if __name__ == "__main__":
    root = Path("entropy")
    for rate in ["3e-05", "6e-05", "0.00011", "0.00022"]:
        d = np.load(root / (rate + ".npz"))
        pc, py, pn = fit(d["x"], d["y"])
        np.savez(root / ("side_%s.npz" % rate), pc=pc, py=py, pn=pn)
        for name, t in [("pc", pc), ("py", py), ("pn", pn)]:
            t.astype("float64").tofile("side_%s_%s.bin" % (rate, name))
        print("fitted", rate, pc.shape, py.shape, pn.shape, flush=True)
