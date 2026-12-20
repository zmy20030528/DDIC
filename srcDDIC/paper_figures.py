from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

D = Path(__file__).resolve().parents[1] / "results"
P = D / "paper"
P.mkdir(exist_ok=True)
t = pd.read_csv(D / "results.csv")
k = pd.read_csv(D / "rgb_all.csv")
c = pd.read_csv(D / "city24/full.csv")
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
    }
)
fig, axs = plt.subplots(1, 4, figsize=(7.05, 1.94), layout="constrained")
palette = ["#637681", "#143e68", "#b25839", "#137671"]
for j, (s, ds) in enumerate([("K", "KITTI"), ("C", "Cityscapes")]):
    u = t[t.dataset == s]
    b = u[u.rule == "CAAC"]
    a = u.query('rule=="pure" and decision=="verified" and alpha==.02')
    r = (
        k.query('ds=="K" and B==128 and alpha==.02')
        if j == 0
        else c.query(
            'rule=="Ratio" and scorer=="RGB" and decision=="verified" and alpha==.02'
        ).rename(columns={"PSNR": "psnr"})
    )
    refs = u[u.rule == "NN"]
    assert all(len(z) == 4 for z in [a, r, b, refs])
    assert list(a.bytes) == list(r.bytes)
    for i, key in enumerate(["psnr", "fail"]):
        ax = axs[2 * j + i]
        ax.grid(color="#d4dee5", linewidth=0.4)
        ax.set_axisbelow(True)
        ax.set_xlabel("File rate (bpp)", labelpad=1)
        ax.set_title(
            ds + (" / PSNR" if not i else " / failures"), fontsize=9, fontweight="bold"
        )
        ax.set_ylabel("dB" if not i else "%", labelpad=1)
        ax.tick_params(length=2.5, pad=2)
        for n, (label, v, marker) in enumerate(
            zip(
                ["NN", "CAAC", "BP-DAC / Table", "BP-DAC / Neural-RGB"],
                [refs, b, a, r],
                ["s", "o", "^", "D"],
            )
        ):
            if i and n < 2:
                continue
            ax.plot(
                v.bpp,
                v.psnr if not i else 100 * v.fail / (1525 if j else 790),
                marker=marker,
                ls=[":", "--", "-.", "-"][n],
                markersize=[5.3, 4.6, 4.2, 3.1][n],
                mfc="white" if n != 3 else palette[n],
                lw=0.92,
                markeredgewidth=0.8,
                label=label,
                c=palette[n],
            )
        if i:
            ax.set_ylim(bottom=-1.8)
            ax.set_yticks([0, 10, 20, 30] if j else [0, 25, 50, 75])
        ax.set_xticks([0, 0.1, 0.2, 0.3] if not j else [0, 0.08, 0.16, 0.24])
fig.legend(
    *axs[0].get_legend_handles_labels(),
    ncol=4,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.98),
    frameon=False,
    handlelength=2.5,
    columnspacing=1.8
)
fig.savefig(P / "rates.pdf", bbox_inches="tight", pad_inches=0.025)
fig.savefig(P / "rates.png", bbox_inches="tight", pad_inches=0.025, dpi=200)

plt.close(fig)
plt.rcdefaults()
x = c.copy()
x = x.query('decision=="verified" and rule=="Ratio"')
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, axs = plt.subplots(2, 2, figsize=(6.5, 3.95), layout="constrained")
for ax, r in zip(axs.flat, [4.5, 10, 16, 32]):
    for label, c, m, sz in zip(
        ["Table", "Latent", "RGB"],
        ["#182b40", "#718696", "#165faa"],
        "os^",
        [4, 6, 3.5],
    ):
        g = x[(x.lambda5 == r) & (x.scorer == label)].sort_values("alpha")
        ax.plot(
            g.saving_pct,
            g.fail_pct,
            marker=m,
            lw=1.12,
            ms=sz,
            color=c,
            mfc="white" if m != "^" else c,
            label=label,
        )
    ax.set_title(r"$10^5\lambda=" + str(r) + "$", loc="left", pad=1)
    ax.grid(axis="y", lw=0.4, color="#d9e2eb")
    ax.set_axisbelow(True)
    ax.axhline(1, color="#455e75", ls=(0, (4, 3)), lw=0.9, zorder=1)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_yticks([0, 1, 5, 20, 80], labels=["0", "1", "5", "20", "80"])
    ax.set_ylim(-0.15, 100)
for ax in axs[:, 0]:
    ax.set_ylabel("Failures (%)")
for ax in axs[1]:
    ax.set_xlabel("Saving vs. CAAC (%)")
fig.legend(
    *axs[0, 0].get_legend_handles_labels(),
    ncol=3,
    frameon=False,
    loc="lower center",
    bbox_to_anchor=(0.5, 1)
)
fig.savefig(P / "city_scoring.pdf", bbox_inches="tight", pad_inches=0.03)

fig.savefig(P / "city_scoring.png", dpi=200, bbox_inches="tight", pad_inches=0.03)
