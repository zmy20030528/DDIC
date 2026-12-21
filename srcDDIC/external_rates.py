"""Replay the retrospective external comparison from numerical records only."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parents[1] / "results"
O = P / "paper"
O.mkdir(exist_ok=True)
v = np.load(P / "extension/locked/observations.npz", allow_pickle=False)
a = pd.read_csv(P / "paired30/external_rates.csv")
assert len(a) == 500
b = v["167"].astype("int64")
assert (b > 0).all()
# Columns are in tie-preference order. Never use ratios to break integer ties.
lens = np.column_stack(
    [(a[f"y{m}"] + a[f"z{m}"] + 4).to_numpy(dtype=np.int64) for m in (16, 1024)]
)
dist = np.abs(lens - b[:, None])
choice = dist.argmin(axis=1)
ix = np.arange(len(b))
ties = dist[:, 0] == dist[:, 1]
assert ties.sum() == 4 and not choice[ties].any()
ps = a[["ps16", "ps1024"]].to_numpy()[ix, choice]
dd = v["fixed_ps"].astype(float)
web = a.web_bytes.to_numpy(dtype=np.int64)
wd = abs(web - b)
gap = np.maximum(wd, dist[ix, choice])
ld_delta = dd - ps
web_delta = dd - a.web_psnr.to_numpy()
rows = []
for t in [1, 2, 3, 5]:
    mask = 100 * gap <= t * b
    assert np.isfinite(ps[mask]).all()
    diff = ld_delta[mask]
    dw = web_delta[mask]
    rows.append(
        [
            t,
            int(mask.sum()),
            int(sum(diff > 0)),
            int(sum(dw > 0)),
            diff.mean(),
            dw.mean(),
            int(sum(v["fixed_err"][mask] > 0)),
        ]
    )
assert [r[1:4] for r in rows] == [[5, 1, 5], [17, 3, 17], [23, 6, 23], [50, 17, 48]]
assert np.array_equal(
    np.flatnonzero((100 * gap <= 2 * b) & (ld_delta > 0) & (web_delta > 0)),
    [158, 293, 491],
)
assert np.all(v["fixed_err"][100 * gap <= 3 * b] == 0)
assert np.array_equal(
    v["161"][[158, 293, 491]].astype(int) - b[[158, 293, 491]], [24, 19, 21]
)
mask = 100 * wd <= 3 * b
assert mask.sum() == 456 and sum(web_delta[mask] > 0) == 439
out = pd.DataFrame(
    rows,
    columns="tolerance_pct pairs wins_ld wins_web delta_ld_dB delta_web_dB source_failures".split(),
)
out.to_csv(O / "matched.csv", index=False)
print(out)
print("WebP only", mask.sum(), web_delta[mask].mean())
d = pd.DataFrame(
    {
        "index": ix,
        "dd_bytes": b,
        "ld_bytes": lens[ix, choice],
        "ld_profile": np.where(choice == 0, 16, 1024),
        "web_bytes": web,
        "vs_ld": ld_delta,
        "vs_web": web_delta,
    }
)
d.to_csv(O / "selected.csv", index=False)
m = d[100 * gap <= 3 * b].sort_values("dd_bytes")
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)
f, ax = plt.subplots(1, 2, figsize=(7, 2.55), layout="constrained", sharey=True)
for a, col, label in zip(ax, ["vs_ld", "vs_web"], ["LDMIC (adapted)", "WebP"]):
    a.set_title("DDIC vs. " + label, loc="left", fontsize=10, weight="bold")
    a.grid(axis="y", lw=0.5, color="#dce2e8")
    a.set_axisbelow(True)
    a.axhline(0, c="#40586b", lw=0.85)
    a.set_xlim(0.193, 0.306)
    a.set_ylim(-1.65, 2.7)
    a.set_xlabel("DDIC primary rate (bpp)")
    a.set_xticks([0.20, 0.22, 0.24, 0.26, 0.28, 0.30])
    for j, k in enumerate([False, True]):
        s = m[(m[col] > 0) == k]
        a.scatter(
            s.dd_bytes / 4096,
            s[col],
            s=22,
            marker="o" if k else "v",
            color="#177868" if k else "#b15c3a",
            edgecolor="white",
            lw=0.45,
            zorder=4,
        )
    for k, n in zip([158, 293, 491], ["a", "e", "i"]):
        t = m[m["index"] == k].iloc[0]
        a.annotate(
            "(" + n + ")",
            (t.dd_bytes / 4096, t[col]),
            xytext=(2, 5),
            textcoords="offset points",
            color="#16283f",
            size=8,
        )
    a.text(
        0.98,
        0.05,
        f"{sum(m[col]>0)}/23 higher   ·   mean {m[col].mean():+.3f} dB",
        ha="right",
        va="bottom",
        transform=a.transAxes,
        fontsize=8,
        bbox={"fc": "white", "ec": "none", "alpha": 0.85},
    )
ax[0].set_ylabel("PSNR difference (dB)")
f.savefig(
    O / "paired.pdf",
    bbox_inches="tight",
    pad_inches=0.035,
    metadata={"CreationDate": None},
)
