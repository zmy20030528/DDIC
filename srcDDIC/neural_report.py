from pathlib import Path
import hashlib, json, numpy as np, pandas as pd
from scipy.stats import beta
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

D = Path(__file__).resolve().parents[1] / "results"
O = D / "dataC"
N = D / "city24"
read = lambda p: json.loads(p.read_bytes())
ref = read(O / "done.json")
res = read(N / "done.json")
assert len(res) == 80
n = 1525
w = np.random.default_rng(1225).multinomial(n, np.ones(n) / n, 10000) / n
intervals = pd.read_csv(D / "results.csv").drop_duplicates("sha").set_index("sha")
rows = []
limits = []
labels = ["Table", "Latent", "RGB"]
rules = ["Ratio", "Mixture"]
for j, r in enumerate([4.5, 10, 16, 32]):
    old = np.load(O / f"q{j}.npz")
    new = np.load(N / f"q{j}.npz")
    z0 = f"C{j}a0r0"
    q0 = old[z0 + "_raw"]
    base = np.load(O / (z0 + ".npz"))["sizes"]
    assert len(q0) == n and len(new.files) == 40
    for i in range(3, 8):
        for rule in [1, 2]:
            k = f"C{j}a{i}r{rule}"
            t = np.load(O / (k + ".npz"))
            size = t["sizes"]
            h = ref[k]["stream"]
            assert (
                np.array_equal(size, np.load(O / f"C{j}a{i}r1.npz")["sizes"])
                and h == ref[f"C{j}a{i}r1"]["stream"]
            )
            saving = 100 * (1 - size.sum() / base.sum())
            sl, sh = intervals.loc[h, ["save_lo", "save_hi"]]
            for label, suffix in zip(labels, ["", "lat", "rgb"]):
                key = k + suffix
                u = np.load(N / (key + ".npz")) if suffix else t
                f = new if suffix else old
                meta = res[key] if suffix else ref[k]
                assert h == meta["stream"]
                bad = u["verified"] > 0
                raw = u["raw"] > 0
                assert (
                    np.all(~bad | raw)
                    and bad.sum() == meta["verified"]
                    and raw.sum() == meta["raw"]
                )
                assert not ((u["counts"] == 0) & ~bad).any()
                for e in ["raw", "verified"]:
                    q = f[key + "_" + e]
                    fail = u[e] > 0
                    diff = q[:, 0] - old[k + "_" + e][:, 0]
                    loss = q0[:, 0] - q[:, 0]
                    assert np.max(abs(loss[~fail]), initial=0) < 1e-4
                    verify = q[:, 0] - f[key + "_raw"][:, 0]
                    change = 100 * (fail.astype(float) - (t[e] > 0))
                    s = 100 * fail.mean()
                    upper = (
                        100 * beta.ppf(0.95, fail.sum() + 1, n - fail.sum())
                        if fail.sum() < n
                        else 100
                    )
                    row = dict(
                        lambda5=r,
                        alpha=ref[k]["alpha"],
                        rule=rules[rule - 1],
                        scorer=label,
                        decision=e,
                        bytes=size.sum(),
                        bpp=size.mean() / 4096,
                        saving_pct=saving,
                        saving_lo=sl,
                        saving_hi=sh,
                        fail=int(fail.sum()),
                        fail_pct=s,
                        upper_pct=upper,
                        ser_pct=100 * u[e].mean() / 24576,
                        no_match=int((u["counts"] == 0).sum()),
                        multi=int((u["counts"] > 1).sum()),
                        PSNR=q[:, 0].mean(),
                        MS_SSIM=q[:, 1].mean(),
                        rescued=sum((t[e] > 0) & ~fail),
                        regressed=sum((t[e] == 0) & fail),
                        stream=h,
                    )
                    vals = np.stack([diff, loss, verify, change], axis=1)
                    lo, hi = np.percentile(w @ vals, [2.5, 97.5], axis=0)
                    for name, avg, a, b in zip(
                        ["vs_table", "loss", "verify_gain", "delta_fail_pp"],
                        vals.mean(0),
                        lo,
                        hi,
                    ):
                        row[name] = avg
                        row[name + "_lo"] = a
                        row[name + "_hi"] = b
                    rows.append(row)
x = pd.DataFrame(rows)
assert len(x) == 240
x.to_csv(N / "full.csv", index=False)
v = x.query('decision=="verified"')
for (r, rule, scorer), g in v.groupby(["lambda5", "rule", "scorer"]):
    for cap in [0, 1, 5]:
        f = g[(g.loss <= 0.1) & (g.fail_pct <= cap) & (g.saving_pct > 0)].sort_values(
            "saving_pct"
        )
        limits.append(
            [
                r,
                rule,
                scorer,
                cap,
                *(
                    [0, 0, 0, 0, 0]
                    if not len(f)
                    else f.iloc[-1][["alpha", "saving_pct", "fail", "fail_pct", "loss"]]
                ),
            ]
        )
l = pd.DataFrame(
    limits,
    columns="lambda5 rule scorer cap alpha saving_pct fail fail_pct loss".split(),
)
l.to_csv(N / "limits.csv", index=False)
print(l.query("cap==1").round(5).to_string(index=False))
print(
    v.query('rule=="Ratio"').pivot(
        index=["lambda5", "alpha"], columns="scorer", values="fail"
    )
)
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig, axs = plt.subplots(2, 2, figsize=(7.1, 4.8), layout="constrained")
for ax, r in zip(axs.flat, [4.5, 10, 16, 32]):
    for label, color, m in zip(labels, ["#182b40", "#8393a4", "#316cb3"], "os^"):
        g = v.query('lambda5==@r and rule=="Ratio" and scorer==@label').sort_values(
            "alpha"
        )
        ax.plot(
            g.saving_pct,
            g.fail_pct,
            marker=m,
            lw=1.25,
            ms=4,
            color=color,
            mfc="white",
            label=label,
        )
    ax.set_title(r"$10^5\lambda=" + str(r) + "$", loc="left")
    ax.grid(axis="y", lw=0.5, color="#d9e2eb")
    ax.set_axisbelow(True)
    ax.set_xlabel("Saving vs. CAAC (%)")
    ax.set_ylabel("Failed images (%)")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_yticks([0, 1, 5, 20, 80], labels=["0", "1", "5", "20", "80"])
    ax.set_ylim(-0.05, 100)
fig.legend(
    *axs[0, 0].get_legend_handles_labels(),
    ncol=3,
    frameon=False,
    loc="lower center",
    bbox_to_anchor=(0.5, 1),
)
for ext in ["png", "pdf"]:
    fig.savefig(N / ("scoring." + ext), dpi=200, bbox_inches="tight")
