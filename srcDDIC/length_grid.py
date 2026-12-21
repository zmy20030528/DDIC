"""Compare fixed profiles to the retrospective shorter-file rule; no receiver labels in the rule."""

from pathlib import Path
import numpy as np, pandas as pd

D = Path(__file__).resolve().parents[1] / "results"
O = D / "paired30"
rows = []


def compare(ds, r, a, fmt, model, rule, B, b, s, e, loss):
    choose = s < b
    selected = np.minimum(s, b)
    assert np.all(e >= 0) and np.isfinite(loss).all()

    def effect(w):
        return [int(w.sum()), 100 * (1 - w.sum() / b.sum())]

    fail = e > 0
    adj = np.where(choose, loss, 0.0)
    rows.append(
        [
            ds,
            r,
            a,
            fmt,
            model,
            rule,
            B,
            len(b),
            int(b.sum()),
            *effect(s),
            *effect(selected),
            sum(choose),
            sum(b == s),
            sum(s > b),
            sum(fail),
            sum(fail & (s == b)),
            sum(fail & (s > b)),
            sum(fail & choose),
            loss.mean(),
            adj.mean(),
            loss.max(),
            adj.max(),
            sum(loss > 5),
            sum(adj > 5),
        ]
    )


for ds, rates in [("K", [3, 6, 11, 22]), ("C", [4.5, 10, 16, 32])]:
    d = D / ("data" + ds)
    for j, r in enumerate(rates):
        base = f"{ds}{j}a0r0"
        b = np.load(d / (base + ".npz"))["sizes"]
        q = np.load(d / f"q{j}.npz")
        ref = q[base + "_raw"][:, 0]
        assert not np.load(d / (base + ".npz"))["verified"].any()
        for i, a in enumerate([0.002, 0.005, 0.01, 0.02, 0.03], 3):
            for h, rule in enumerate(["ratio", "mix"], 1):
                k = f"{ds}{j}a{i}r{h}"
                s = np.load(d / (k + ".npz"))["sizes"]
                for m, suf in [("Table", ""), ("Latent", "lat"), ("RGB", "rgb")]:
                    if ds == "K" and suf:
                        continue
                    p = D / "city24" if suf else d
                    v = np.load(p / (k + suf + ".npz"))
                    rec = np.load(p / f"q{j}.npz")[k + suf + "_verified"][:, 0]
                    compare(
                        ds, r, a, "D3", m, rule, 128, b, s, v["verified"], ref - rec
                    )
arr = np.load(O / "length_d4.npz")
df = pd.read_csv(D / "rgb_all.csv")
ff = np.load(D / "extension/flickr.npz")
for row in df.itertuples():
    k = row.key
    v = arr[k]
    b = arr[k[:2] + "a0b128"]
    assert (
        not b[:, 1].any()
        and v[:, 0].sum() == row.bytes
        and sum(v[:, 1] > 0) == row.fail
    )
    if row.alpha == 0:
        continue
    compare(
        row.ds,
        row.lambda5,
        row.alpha,
        "D4",
        "RGB",
        "ratio",
        row.B,
        b[:, 0],
        v[:, 0],
        v[:, 1],
        b[:, 2] - v[:, 2],
    )
    if k in ["F0a5b128", "F0a6b128", "F0a7b128", "F0a11b128"]:
        for h, rule in enumerate(["ratio", "mix", "temperature"]):
            ps, e = ff["F" + k[3:-4] + "r" + str(h)].T
            compare(
                "F",
                3,
                row.alpha,
                "D4",
                "Enhanced",
                rule,
                128,
                b[:, 0],
                v[:, 0],
                e,
                ff["Fref"] - ps,
            )
for m in ["f8", "f16", "f32", "a8", "a16", "n8", "g8"]:
    v = np.load(D / "extension" / (m + ".npz"))
    compare(
        "C",
        32,
        0.02,
        "D3",
        "RGB",
        m,
        int(m[1:]),
        np.load(D / "dataC/C3a0r0.npz")["sizes"],
        np.load(D / "dataC/C3a6r1.npz")["sizes"],
        v["err"],
        v["loss"],
    )
v = np.load(D / "extension/locked/observations.npz")
for m in ["fixed", "guard"]:
    compare(
        "V",
        32,
        0.02,
        "D3",
        "RGB",
        m,
        128 if m == "fixed" else 8,
        v["161"],
        v["167"],
        v[m + "_err"],
        v["ca_ps"] - v[m + "_ps"],
    )
x = pd.DataFrame(
    rows,
    columns="dataset lambda5 alpha fmt model rule beam n caac fixed fixed_pct selected selected_pct searched equal longer fixed_fail equal_fail longer_fail selected_fail fixed_loss selected_loss fixed_max selected_max fixed_gt5 selected_gt5".split(),
)
assert len(x) == 160 + 92 + 12 + 7 + 2 and not x.duplicated(list(x.columns[:7])).any()
assert (x.fixed_fail == x.selected_fail + x.equal_fail + x.longer_fail).all() and (
    x.selected <= x.fixed
).all()
x.to_csv(O / "length_grid.csv", index=False)
print("Length control:", len(x), "positive-overlap receiver settings")
