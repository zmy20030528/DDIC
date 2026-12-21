"""Paired verification effects and primary-only length control. No fitting."""

from pathlib import Path
import numpy as np, pandas as pd, json

D = Path(__file__).resolve().parents[1] / "results"
O = D / "paired30"
O.mkdir(exist_ok=True)
rows = []
length = []
detail = []
times = []
eps = 1e-5


def audit(ds, r, a, rule, model, fmt, bs, sz, e, f, count, q0, q1, q2):
    n = len(e)
    bad = f > 0
    correct = (e > 0) & ~bad
    d = q2[:, 0] - q1[:, 0]
    l1 = q0[:, 0] - q1[:, 0]
    l2 = q0[:, 0] - q2[:, 0]
    inc = d > eps
    dec = d < -eps
    worst = int(d.argmin())
    mask = sz < bs
    assert (
        not np.any(bad & (e == 0))
        and not np.any((count == 0) & ~bad)
        and np.allclose(d, l1 - l2, atol=1e-5)
    )
    common = dict(dataset=ds, lambda5=r, alpha=a, rule=rule, model=model, fmt=fmt, n=n)
    a1 = d[correct].sum() / n
    a2 = d[bad].sum() / n
    assert abs(a1 + a2 - d.mean()) < 1.0e-5
    row = dict(
        **common,
        F=sum(e > 0),
        Fp=sum(bad),
        corrected=sum(correct),
        both_wrong=sum(bad),
        gain=d.mean(),
        fix_term=a1,
        wrong_term=a2,
        up=sum(inc),
        down=sum(dec),
        flat=sum(~inc & ~dec),
        fix_up=sum(inc & correct),
        fix_down=sum(dec & correct),
        wrong_up=sum(inc & bad),
        wrong_down=sum(dec & bad),
        min_delta=d.min(),
        worst_index=worst,
        worst_matches=count[worst],
        worst_before=e[worst],
        worst_after=f[worst],
        ssim_delta=np.mean(q2[:, 1] - q1[:, 1]),
        ser_delta_pp=(f - e).mean() * 100 / 24576,
        loss_raw=l1.mean(),
        loss_post=l2.mean(),
    )
    for t in [1, 5]:
        old = l1 > t
        new = l2 > t
        row.update(
            {
                f"harm{t}": sum(d < -t),
                f"benefit{t}": sum(d > t),
                f"entered{t}": sum(new & ~old),
                f"exited{t}": sum(old & ~new),
                f"raw{t}": sum(old),
                f"post{t}": sum(new),
            }
        )
    rows.append(row)
    for i in range(n):
        detail.append(
            [
                ds,
                r,
                a,
                rule,
                model,
                fmt,
                i,
                bs[i],
                sz[i],
                count[i],
                e[i],
                f[i],
                q0[i, 0],
                q1[i, 0],
                q2[i, 0],
                d[i],
                q1[i, 1],
                q2[i, 1],
            ]
        )
    length.append(
        dict(
            **common,
            caac=sum(bs),
            fixed=sum(sz),
            selected=np.minimum(bs, sz).sum(),
            equal=sum(sz == bs),
            longer=sum(sz > bs),
            searched=sum(mask),
            search_pct=100 * mask.mean(),
            raw=sum(e > 0),
            selected_raw=sum(mask & (e > 0)),
            fixed_fail=sum(bad),
            equal_fail=sum(bad & (sz == bs)),
            selected_fail=sum(mask & bad),
            mean_loss=np.mean(l2 * mask),
            max_loss=np.max(l2 * mask),
            over5=sum(mask & (l2 > 5)),
        )
    )


for ds, rates in [("K", [3, 6, 11, 22]), ("C", [4.5, 10, 16, 32])]:
    T = D / ("data" + ds)
    N = D / "city24"
    ref = json.loads((T / "done.json").read_bytes())
    rgb = pd.read_csv(D / "rgb_all.csv")
    for j, r in enumerate(rates):
        b = f"{ds}{j}a0r0"
        bs = np.load(T / (b + ".npz"))["sizes"]
        old = np.load(T / f"q{j}.npz")
        q0 = old[b + "_raw"].astype(float)
        for i, alpha in enumerate([0.002, 0.005, 0.01, 0.02, 0.03], 3):
            for h, rule in [(1, "ratio"), (2, "mix")]:
                k = f"{ds}{j}a{i}r{h}"
                t = np.load(T / (k + ".npz"))
                for model, suffix in (
                    [("Table", ""), ("Latent", "lat"), ("RGB", "rgb")]
                    if ds == "C"
                    else [("Table", "")]
                ):
                    key = k + suffix
                    u = np.load(N / (key + ".npz")) if suffix else t
                    q = np.load(N / f"q{j}.npz") if suffix else old
                    audit(
                        ds,
                        r,
                        alpha,
                        rule,
                        model,
                        "D3",
                        bs,
                        t["sizes"],
                        u["raw"],
                        u["verified"],
                        u["counts"],
                        q0,
                        q[key + "_raw"].astype(float),
                        q[key + "_verified"].astype(float),
                    )
            if ds == "K" and i >= 5:
                key = f"K{j}a{2*i-3}b128"
                u = np.load(O / (key + ".npz"))
                rr = rgb[rgb.key == key].iloc[0]
                assert (
                    str(u["stream"]) == rr.stream
                    and u["sizes"].sum() == rr.bytes
                    and sum(u["verified"] > 0) == rr.fail
                    and sum(u["raw"] > 0) == rr.raw_fail
                )
                audit(
                    ds,
                    r,
                    alpha,
                    "ratio",
                    "RGB",
                    "D4",
                    bs,
                    u["sizes"],
                    u["raw"],
                    u["verified"],
                    u["counts"],
                    u["baseline"].astype(float),
                    u["before"].astype(float),
                    u["after"].astype(float),
                )
for m in ["a8", "a16", "n8", "g8"]:
    st = np.load(D / "extension" / (m + ".npz"))["stats"]
    ms = st[:, 0] * 1000
    for code, mask in [
        ("stop", st[:, 2] < 32),
        ("retry", st[:, 2] >= 32),
        ("end32", st[:, 2] == 32),
        ("end128", st[:, 2] == 128),
    ]:
        v = ms[mask]
        times.append([m, code, len(v), v.mean(), *np.percentile(v, [25, 50, 75, 95])])
assert len(rows) == 172
pd.DataFrame(rows).to_csv(O / "net.csv", index=False)
pd.DataFrame(length).to_csv(O / "selection.csv", index=False)
pd.DataFrame(
    times, columns="policy group n mean_ms p25 median_ms p75 p95".split()
).to_csv(O / "retry.csv", index=False)
pd.DataFrame(
    detail,
    columns="dataset lambda5 alpha rule scorer format index caac_bytes dac_bytes matches raw_errors post_errors caac_psnr raw_psnr post_psnr delta raw_ms_ssim post_ms_ssim".split(),
).to_csv(
    O / "directions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
)
print(
    "paired verification and length summaries:",
    len(rows),
    "cells",
    len(detail),
    "direction records",
)
