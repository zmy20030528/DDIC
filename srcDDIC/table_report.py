from pathlib import Path
import numpy as np, pandas as pd, json, hashlib
from scipy.stats import beta
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parents[1] / "results"
P = D / "paper"
P.mkdir(exist_ok=True)
rows = []
detail = []
read = lambda p: json.loads(p.read_bytes())
for ds in ["K", "C"]:
    d = D / ("data" + ds)
    data = read(d / "done.json")
    assert len(data) == 48
    idx = np.load(D / "kitti_idx.npy") if ds == "K" else np.arange(1525)[:, None]
    n = idx.size
    g = len(idx)
    assert np.array_equal(np.sort(idx.flatten()), np.arange(n))
    w = np.random.default_rng(1224).multinomial(g, np.ones(g) / g, 10000) / g

    def ci(x):
        return np.percentile(w @ x[idx].mean(1), [2.5, 97.5])

    for j in range(4):
        q = np.load(d / f"q{j}.npz")
        prefix = ds + str(j)
        k0 = prefix + "a0r0"
        kn = prefix + "a-1r0"
        base = q[k0 + "_raw"]
        sz0 = np.load(d / (k0 + ".npz"))["sizes"]
        nn = np.load(d / (kn + ".npz"))["sizes"]
        assert data[kn]["verified_sha"] == data[k0]["verified_sha"]
        b0 = w @ sz0[idx].mean(1)
        bn = w @ nn[idx].mean(1)
        for key, r in data.items():
            if r["j"] != j:
                continue
            u = np.load(d / (key + ".npz"))
            sz = u["sizes"]
            assert len(sz) == n and sz.sum() == r["bytes"]
            b = w @ sz[idx].mean(1)
            sav = 100 * (1 - sz.sum() / sz0.sum())
            sc = np.percentile(100 * (1 - b / b0), [2.5, 97.5])
            nc = np.percentile(100 * (1 - b / bn), [2.5, 97.5])
            dup = prefix + f"a{r['i']}r1"
            if r["i"] > 0:
                assert r["stream"] == data[dup]["stream"]
            for ext in ["raw", "verified"] if r["i"] > 0 else ["raw"]:
                z = q[key + "_" + ext]
                err = u[ext]
                bad = err > 0
                cnt = int(sum(bad))
                assert z.shape == (n, 2) and np.isfinite(z).all() and r[ext] == cnt
                assert np.max(abs(z[~bad] - base[~bad]), initial=0) < 1e-4
                failpairs = int(bad[idx].any(1).sum())
                upper = (
                    100 * beta.ppf(0.95, failpairs + 1, g - failpairs)
                    if failpairs < g
                    else 100
                )
                gap = z[:, 0] - base[:, 0]
                lo, hi = ci(gap)
                gain = z[:, 0] - q[key + "_raw"][:, 0]
                gl, gh = ci(gain)
                delta = z[:, 0] - q[dup + "_" + ext][:, 0] if r["i"] > 0 else gap * 0
                dl, dh = ci(delta)
                rows.append(
                    dict(
                        dataset=ds,
                        checkpoint=j,
                        lambda5=round(float(r["rate"]) * 1e5, 3),
                        alpha=r["alpha"],
                        rule=["NN" if r["i"] == -1 else "CAAC", "pure", "robust"][
                            r["rule"]
                        ],
                        decision=ext,
                        n=n,
                        bytes=r["bytes"],
                        bpp=sz.mean() / 4096,
                        save_pct=sav,
                        save_lo=sc[0],
                        save_hi=sc[1],
                        vs_nn_pct=100 * (1 - sz.sum() / nn.sum()),
                        nn_lo=nc[0],
                        nn_hi=nc[1],
                        fail=cnt,
                        fail_pct=100 * cnt / n,
                        pairs=failpairs,
                        pair_upper=upper,
                        ser_pct=100 * err.mean() / 24576,
                        psnr=z[:, 0].mean(),
                        ssim=z[:, 1].mean(),
                        gap=gap.mean(),
                        gap_lo=lo,
                        gap_hi=hi,
                        verify_gain=gain.mean(),
                        verify_lo=gl,
                        verify_hi=gh,
                        vs_pure=delta.mean(),
                        delta_lo=dl,
                        delta_hi=dh,
                        no_match=r["fallback"],
                        multi=r["multi"],
                        sec=r["sec"],
                        sha=r["stream"],
                    )
                )
X = pd.DataFrame(rows)
assert len(X) == 176
X.to_csv(D / "results.csv", index=False)
A = X.query('rule=="CAAC"')
Xv = X.query('decision=="verified"')
limits = []
for (ds, j, rule), v in Xv.groupby(["dataset", "checkpoint", "rule"]):
    for cap in [0, 1, 5]:
        t = v[(v.fail_pct <= cap) & (v.gap >= -0.1) & (v.save_pct > 0)].sort_values(
            "save_pct"
        )
        limits.append(
            [
                ds,
                j,
                rule,
                cap,
                *(
                    [0, 0, 0, 0]
                    if not len(t)
                    else t.iloc[-1][["alpha", "save_pct", "fail", "gap"]]
                ),
            ]
        )
L = pd.DataFrame(
    limits, columns=["ds", "j", "rule", "cap", "alpha", "save_pct", "fail", "gap"]
)
L.to_csv(D / "limits.csv", index=False)
print(
    A[["dataset", "lambda5", "bytes", "bpp", "vs_nn_pct", "psnr"]]
    .round(5)
    .to_string(index=False)
)
print(L.query("cap==1").round(5).to_string(index=False))
print(
    Xv.query("alpha==.01")[["dataset", "lambda5", "rule", "save_pct", "fail", "gap"]]
    .round(4)
    .to_string(index=False)
)


def tab(name, lines):
    (P / name).write_text(
        "\n".join(" & ".join(map(str, row)) + r"\\" for row in lines) + "\n"
    )


def fmt(t):
    return f"{t:.3f}"


rr = []
vv = []
ss = []
names = {"C": "Cityscapes", "K": "KITTI"}
for ds in ["K", "C"]:
    for j in range(4):
        v = X.query("dataset==@ds and checkpoint==@j")
        a = v[v.rule == "CAAC"].iloc[0]
        h = v[v.rule == "NN"].iloc[0]
        r = f"{a.lambda5:g}"
        rr.append(
            [
                names[ds] if j == 0 else "",
                r,
                h.bytes,
                a.bytes,
                f"{a.bpp:.5f}",
                f"{a.vs_nn_pct:.2f} [{a.nn_lo:.2f}, {a.nn_hi:.2f}]",
                fmt(a.psnr),
            ]
        )
        row = [names[ds] if j == 0 else "", r]
        for rule in ["pure", "robust"]:
            for cap in [0, 1, 5]:
                row.append(
                    fmt(
                        L.query("ds==@ds and j==@j and rule==@rule and cap==@cap")
                        .iloc[0]
                        .save_pct
                    )
                )
        vv.append(row)
        for al in [0.002, 0.005, 0.01, 0.02, 0.03]:
            v1 = v[v.alpha == al]
            a, b, c, e = [
                v1[(v1.rule == method) & (v1.decision == dec)].iloc[0]
                for method in ["pure", "robust"]
                for dec in ["raw", "verified"]
            ]
            ss.append(
                [
                    ds,
                    r,
                    fmt(al),
                    a.bytes,
                    fmt(a.save_pct),
                    a.fail,
                    b.fail,
                    c.fail,
                    e.fail,
                    fmt(b.psnr),
                    fmt(e.psnr),
                    f"{b.ssim:.4f}",
                    f"{e.ssim:.4f}",
                ]
            )
tab("city_base.tex", rr)
tab("city_caps.tex", vv)
tab("city_full.tex", ss)
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "font.size": 8.3,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
    }
)
fig, ax = plt.subplots(2, 2, figsize=(4.8, 3.8), layout="constrained")
for col, ds in enumerate(["K", "C"]):
    for i, metric in enumerate(["fail_pct", "gap"]):
        h = ax[i, col]
        h.set_axisbelow(True)
        h.grid(axis="y", lw=0.5, color="#e3e8ef")
        h.set_xlabel("Saving vs. CAAC (%)")
        h.set_ylabel(["Failures (%)", "PSNR loss (dB)"][i])
        if i == 0:
            h.set_title(names[ds], loc="left", fontsize=9)
        for j, c, m in zip(
            range(4), ["#1e406c", "#4576a7", "#59616b", "#909dab"], "os^D"
        ):
            v = Xv.query(
                'dataset==@ds and checkpoint==@j and rule=="pure"'
            ).sort_values("alpha")
            h.plot(
                v.save_pct,
                v[metric] * (1 if not i else -1),
                marker=m,
                ms=3.5,
                mfc="white",
                color=c,
                lw=1.05,
                label="Checkpoint " + str(j + 1),
            )
fig.legend(
    *ax[0, 0].get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.5, 1),
    ncol=4,
    fontsize=7.5,
    frameon=False,
    columnspacing=1.0,
    handlelength=1.2,
)
for ext in ["pdf", "png"]:
    fig.savefig(
        P / ("city_curve." + ext), dpi=200, bbox_inches="tight", pad_inches=0.04
    )
