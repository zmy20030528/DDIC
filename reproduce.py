"""Run from a clean checkout. Does not require images, weights, GPU or network."""

from pathlib import Path
import hashlib, os, subprocess, sys
import pandas as pd

root = Path(__file__).resolve().parent
results = root / "results"
for line in (root / "SHA256SUMS").read_text().splitlines():
    expected, name = line.split("  ", 1)
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input checksum mismatch: {name}")
for name in ("table_report", "neural_report", "paired", "timing", "paper_figures", "paired_effects", "length_grid", "external_rates"):
    print("Running", name, flush=True)
    subprocess.run(
        [sys.executable, str(root / "srcDDIC" / (name + ".py"))],
        check=True,
        env=dict(
            os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg"
        ),
        stdout=subprocess.DEVNULL,
    )

for script in ('verify.py', 'vector.py', 'locked_check.py'):
    subprocess.run([sys.executable, str(results / 'extension' / script)], check=True, stdout=subprocess.DEVNULL)
print('Verified fixed-list rescoring, adaptive replay, Flickr transfer and locked validation.')
x = pd.read_csv(results / "city24/full.csv")
assert len(x) == 240 and x.stream.nunique() == 20
v = x.query('rule == "Ratio" and decision == "verified" and alpha == .02')
print(
    v[["lambda5", "scorer", "bytes", "saving_pct", "fail", "loss"]].to_string(
        index=False
    )
)
assert v[v.scorer == "RGB"].fail.tolist() == [1, 0, 0, 3]
assert v[v.lambda5 == 32].fail.tolist() == [410, 5, 3]
assert (v[v.scorer == "RGB"].loss < 0.0001).all()
assert pd.read_csv(results / "bench25/retention.csv").P.tolist() == [373, 3, 0]
z = pd.read_csv(results / "city24/contrast.csv")
assert len(z) == 120 and z[z.Holm < 0.05].groupby("contrast").size().to_dict() == {
    "Latent-Table": 18,
    "RGB-Table": 20,
    "RGB-Latent": 2,
}
c = pd.read_csv(results / "candidates.csv")
assert len(c) == 39 and c.candidates.sum() == 2281521 and c.verified_fail.sum() == 9477
print(
    "Verified: 176 table-grid rows, 240 scoring rows, 120 paired contrasts, retention and candidate counts."
)
