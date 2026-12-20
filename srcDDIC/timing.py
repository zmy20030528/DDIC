from pathlib import Path
import pandas as pd, json, numpy as np

D = Path(__file__).resolve().parents[1] / "results"
B = D / "bench25"
data = pd.DataFrame([json.loads(f.read_bytes()) for f in B.glob("*.json")])
data = data[data.repeat <= 1]
assert len(data) == 8
rows = []
traces = []
for m in ["ca", "tab", "lat", "rgb"]:
    a = data[data.method == m].sort_values("repeat")
    assert list(a.repeat) == list(range(2))
    assert len(a.sha.unique()) == 1
    row = a.iloc[0]
    stats = np.loadtxt(B / (m + "0.stats"))
    pr = stats[:, 2].astype(bool)
    n = int(pr.sum())
    assert n == row.pruned
    nm = np.loadtxt(B / (m + "0.counts"))
    assert not np.any((nm == 0) & ~pr)
    if m != "ca":
        f = np.load(
            D / ("dataC/C3a6r1.npz" if m == "tab" else "city24/C3a6r1" + m + ".npz")
        )
        bad = f["verified"] > 0
        wrong = f["raw"] > 0
        assert (
            np.array_equal(nm, f["counts"])
            and np.all(pr <= bad)
            and np.all(bad <= wrong)
        )
        assert bad.sum() == row.failed and wrong.sum() == row.raw
        traces.append(
            [m, n, int(sum(wrong & ~pr)), int(sum((nm > 0) & pr)), int(sum(bad & ~pr))]
        )
    t = a[a.repeat > 0]
    md = t.median(numeric_only=True)
    rows.append(
        [
            m,
            *[
                md[k]
                for k in ["side", "cpu", "synth", "total", "search_us", "verify_us"]
            ],
            t.gpu_MiB.max(),
            t.host_MiB.max(),
            t.child_MiB.max(),
            t.total.min(),
            t.total.max(),
        ]
    )
print(traces)
df = pd.DataFrame(
    rows,
    columns="method side cpu synth total search_us check_us gpu host child min max".split(),
)
df.to_csv(B / "summary.csv", index=False)
pd.DataFrame(traces, columns="method P M PminusU A".split()).to_csv(
    B / "retention.csv", index=False
)
print(df.round(4).to_string(index=False))
