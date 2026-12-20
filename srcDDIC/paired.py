from pathlib import Path
import pandas as pd, numpy as np, json, hashlib
from scipy.stats import binomtest

D = Path(__file__).resolve().parents[1] / "results"
N = D / "city24"
O = D / "dataC"
n = 1525
w = np.random.default_rng(1225).multinomial(n, np.ones(n) / n, 10000) / n
rows = []
read = lambda f: json.loads(f.read_bytes())
ref = read(O / "done.json")
res = read(N / "done.json")
x = pd.read_csv(N / "full.csv")
L = pd.read_csv(N / "limits.csv")
assert x.stream.nunique() == 20
for j, l in enumerate([4.5, 10, 16, 32]):
    q = np.load(N / f"q{j}.npz")
    tab = np.load(O / f"q{j}.npz")
    old = tab[f"C{j}a0r0_raw"]
    for i in range(3, 8):
        for rule in [1, 2]:
            k = f"C{j}a{i}r{rule}"
            a = ref[k]["alpha"]
            t = np.load(O / (k + ".npz"))
            assert ref[k]["bytes"] == t["sizes"].sum()
            arms = {}
            for name, kind in [("Table", ""), ("Latent", "lat"), ("RGB", "rgb")]:
                meta = res[k + kind] if kind else ref[k]
                assert meta["stream"] == ref[k]["stream"]
                f = np.load(N / (k + kind + ".npz")) if kind else t
                z = (q if kind else tab)[k + kind + "_verified"]
                err = f["verified"]
                bad = err > 0
                assert not np.any((f["counts"] == 0) & ~bad)
                assert (
                    np.isfinite(z).all()
                    and np.max(abs(old[~bad] - z[~bad]), initial=0) < 1e-4
                )
                arms[name] = (bad, z[:, 0], err)
            for left, right in [
                ("Latent", "Table"),
                ("RGB", "Table"),
                ("RGB", "Latent"),
            ]:
                b, p, e = arms[left]
                u, s, g = arms[right]
                rec = int(sum(u & ~b))
                reg = int(sum(~u & b))
                delta = p - s
                lo, hi = np.percentile(w @ delta, [2.5, 97.5])
                pv = binomtest(rec, rec + reg).pvalue if rec + reg else 1
                rows.append(
                    dict(
                        lambda5=l,
                        alpha=a,
                        rule=["Ratio", "Mixture"][rule - 1],
                        contrast=left + "-" + right,
                        rescued=rec,
                        regressed=reg,
                        net=rec - reg,
                        err_delta=int(e.sum()) - int(g.sum()),
                        PSNR_delta=delta.mean(),
                        CIlo=lo,
                        CIhi=hi,
                        p=pv,
                    )
                )
df = pd.DataFrame(rows)
df["Holm"] = np.nan
for key, a in df.groupby("contrast"):
    order = a.sort_values("p")
    df.loc[order.index, "Holm"] = np.minimum(
        1, np.maximum.accumulate(order.p.to_numpy() * np.arange(len(order), 0, -1))
    )
df.to_csv(N / "contrast.csv", index=False)
print(
    df.query('contrast=="RGB-Table" and rule=="Ratio"').round(5).to_string(index=False)
)
print(
    "Holm within contrast, 40 settings:",
    df.query("Holm<.05").groupby("contrast").size(),
)
