from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter
import pandas as pd, numpy as np

D = Path(__file__).resolve().parents[1] / "results"
P = D / "paper"
P.mkdir(exist_ok=True)
T = pd.read_csv(D / "results.csv")
K = pd.read_csv(D / "rgb_all.csv")
C = pd.read_csv(D / "city24/full.csv")
V = T.query('decision=="verified" and rule=="pure"')
N = C.query('decision=="verified" and rule=="Ratio"')
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 8.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "axes.edgecolor": "#a3a7aa",
        "axes.linewidth": 0.44,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "text.color": "#212326",
        "xtick.color": "#383b3e",
        "ytick.color": "#383b3e",
        "axes.labelcolor": "#222529",
        "pdf.fonttype": 42,
        "mathtext.fontset": "stixsans",
        "legend.fancybox": False,
    }
)
red = "#d42c31"
blue = "#1669bb"
green = "#17965a"
amber = "#e59413"
gray = "#626978"


def pane(ax, title, yl, xl):
    ax.set_title(title, pad=4.3)
    ax.set_axisbelow(True)
    ax.grid(color="#d4d6d8", lw=0.43)
    ax.set_ylabel(yl, labelpad=3.1)
    ax.set_xlabel(xl, labelpad=2.3)
    ax.tick_params(direction="out", length=1.9, width=0.4, pad=2)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())


def line(ax, x, y, l, c, m, ms=3.8, open=False, lw=0.95):
    ax.plot(
        x,
        y,
        label=l,
        c=c,
        lw=lw,
        marker=m,
        ms=ms,
        mfc="white" if open else c,
        mec=c,
        mew=0.75 if open else 0.32,
        solid_capstyle="round",
        clip_on=False,
    )


def legend(f, ax, order):
    h, l = ax.get_legend_handles_labels()
    le = f.legend(
        [h[i] for i in order],
        [l[i] for i in order],
        loc="upper center",
        bbox_to_anchor=(0.5, 1),
        ncol=len(order),
        columnspacing=2.85,
        handlelength=2.45,
        handletextpad=0.62,
        fontsize=7.65,
        frameon=True,
        edgecolor="#c9ccce",
        framealpha=1,
        borderpad=0.48,
        borderaxespad=0.12,
    )
    le.get_frame().set_linewidth(0.45)


def save(f, name):
    f.savefig(
        P / (name + ".pdf"),
        dpi=250,
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={"CreationDate": None},
    )
    plt.close(f)


def ticks(a, axis, v):
    t = getattr(a, axis + "axis")
    t.set_major_locator(FixedLocator(v))
    t.set_major_formatter(FixedFormatter([f"{x:g}" for x in v]))
    t.set_minor_locator(NullLocator())


for wide in [True]:
    f, axs = (
        plt.subplots(1, 4, figsize=(7.18, 1.99))
        if wide
        else plt.subplots(2, 2, figsize=(7.1, 4.12))
    )
    f.subplots_adjust(
        left=0.063 if wide else 0.07,
        right=0.984,
        bottom=0.178 if wide else 0.099,
        top=0.77 if wide else 0.868,
        wspace=0.405 if wide else 0.24,
        hspace=0.53,
    )
    for j, (ds, label) in enumerate([("K", "KITTI"), ("C", "Cityscapes")]):
        t = T[T.dataset == ds]
        b = t[t.rule == "CAAC"]
        a = V[(V.dataset == ds) & (V.alpha == 0.02)]
        r = (
            K.query('ds=="K" and B==128 and alpha==.02')
            if not j
            else N.query('alpha==.02 and scorer=="RGB"').rename(
                columns={"PSNR": "psnr"}
            )
        )
        nn = t[t.rule == "NN"]
        assert list(a.bytes) == list(r.bytes)
        assert np.array_equal(b.psnr, nn.psnr)
        for i in range(2):
            ax = axs[2 * j + i] if wide else axs[i, j]
            pane(
                ax,
                label + (" (failure rate)" if i else " (PSNR)"),
                "Failure rate (%)" if i else "PSNR (dB)",
                "Bitrate (bpp)",
            )
            ax.set_xscale("log")
            ax.set_xlim((0.037, 0.38) if not j else (0.004, 0.34))
            ticks(
                ax,
                "x",
                ([0.04, 0.08, 0.16, 0.32] if not j else [0.005, 0.02, 0.08, 0.32]),
            )
            if not i:
                ax.set_ylim((18, 26.4) if not j else (28.4, 31.8))
                ticks(
                    ax,
                    "y",
                    (
                        np.arange(18, 27, 2)
                        if not j
                        else [28.5, 29, 29.5, 30, 30.5, 31, 31.5]
                    ),
                )
                line(ax, nn.bpp, nn.psnr, "NN", gray, "s", 4.25, True, 0.7)
                line(ax, b.bpp, b.psnr, "CAAC", green, "o", 3.4, True, 0.7)
            else:
                ax.set_yscale("symlog", linthresh=1, linscale=0.78)
                ax.set_ylim(-0.13, 100)
                ticks(ax, "y", [0, 1, 5, 20, 100])
                ax.axhline(1, color="#73787c", ls=(0, (3, 2)), lw=0.56)
            y = "fail_pct" if i else "psnr"
            line(ax, a.bpp, a[y], "BP-DAC / Table", blue, "^", 3.8, False, 0.9)
            line(ax, r.bpp, r[y], "BP-DAC / Neural-RGB", red, "o", 3, False, 0.98)
            if wide:
                ax.title.set_fontsize(7.45)
                ax.tick_params(labelsize=6.45)
                ax.xaxis.label.set_fontsize(7.1)
                ax.yaxis.label.set_fontsize(7.1)
    legend(f, axs.flat[0], [3, 2, 1, 0])
    save(f, "rates" if wide else "rates_large")
f, axs = plt.subplots(2, 2, figsize=(6.95, 4.1))
f.subplots_adjust(
    left=0.081, right=0.985, bottom=0.094, top=0.868, wspace=0.24, hspace=0.49
)
for j, (ds, label) in enumerate([("K", "KITTI"), ("C", "Cityscapes")]):
    for i in range(2):
        ax = axs[i, j]
        pane(
            ax,
            label + (" (PSNR loss)" if i else " (failure rate)"),
            "PSNR loss (dB)" if i else "Failure rate (%)",
            "Saving over CAAC (%)",
        )
        ax.set_xlim(0, 3.1)
        ticks(ax, "x", [0, 0.5, 1, 1.5, 2, 2.5, 3])
        ax.set_yscale("symlog", linthresh=0.1 if i else 1, linscale=0.85)
        ax.set_ylim((-0.012, 15) if i else (-0.13, 105))
        ticks(ax, "y", [0, 0.1, 0.5, 2, 10] if i else [0, 1, 5, 20, 100])
        ax.axhline(0.1 if i else 1, lw=0.6, color="#707578", ls=(0, (3, 2)))
        for k, (c, m) in enumerate(
            [(blue, "v"), (green, "s"), (amber, "^"), (red, "o")]
        ):
            g = V[(V.dataset == ds) & (V.checkpoint == k)].sort_values("alpha")
            line(
                ax,
                g.save_pct,
                -g.gap if i else g.fail_pct,
                "Checkpoint " + str(k + 1),
                c,
                m,
                3.5,
            )
legend(f, axs.flat[0], [0, 1, 2, 3])
save(f, "city_curve")
f, axs = plt.subplots(2, 2, figsize=(6.95, 4.08))
f.subplots_adjust(
    left=0.075, right=0.988, bottom=0.094, top=0.87, wspace=0.23, hspace=0.49
)
for ax, r in zip(axs.flat, [4.5, 10, 16, 32]):
    pane(
        ax,
        "Cityscapes  ($\\lambda_5 = " + str(r) + "$)",
        "Failure rate (%)",
        "Saving over CAAC (%)",
    )
    ax.set_xlim(0, 3.08)
    ticks(ax, "x", [0, 0.5, 1, 1.5, 2, 2.5, 3])
    ax.set_yscale("symlog", linthresh=1, linscale=1.1)
    ax.set_ylim(-0.12, 106)
    ticks(ax, "y", [0, 0.5, 1, 5, 20, 100])
    ax.axhline(1, lw=0.62, color="#646970", ls=(0, (3, 2)))
    for lab, n, c, m, ms in [
        ("Table", "Table", blue, "^", 3.7),
        ("Latent", "Neural-Latent", green, "s", 5.1),
        ("RGB", "Neural-RGB", red, "o", 2.9),
    ]:
        a = N[(N.lambda5 == r) & (N.scorer == lab)].sort_values("alpha")
        line(ax, a.saving_pct, a.fail_pct, n, c, m, ms, lab == "Latent")
legend(f, axs.flat[0], [2, 1, 0])
save(f, "city_scoring")
