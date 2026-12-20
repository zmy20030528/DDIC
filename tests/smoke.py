"""Check the C++ packet path on synthetic tensors only, using separate processes."""

import subprocess as sp
import numpy as np
from pathlib import Path
import tempfile

src = Path(__file__).resolve().parents[1] / "srcDDIC"
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)

    def run(*args):
        sp.run(list(map(str, args)), cwd=d, check=True)

    for codec in ["table", "neural"]:
        run(
            "g++",
            "-std=c++17",
            "-O3",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            "-Werror",
            src / (codec + ".cpp"),
            "-o",
            codec,
        )
    rng = np.random.default_rng(17)
    z = np.zeros((2, 192, 128), dtype="u1")
    z.reshape(-1)[rng.choice(z.size, 172, replace=False)] = 1
    z.tofile(d / "x")
    z.tofile(d / "side")
    p = np.full((8, 6144), 0.000001)
    p[0] = 0.004
    p.tofile(d / "pc")
    q = np.full((8, 6144, 8), 0.000001)
    q[0, :, :4] = 0.0001
    q[0, :, 4:] = 0.9999
    q.tofile(d / "pn")
    logits = np.full((2, 128, 8, 192), -14.0, dtype="f4")
    logits[:, :, 0, :] = np.where(z.transpose(0, 2, 1), 10.0, -10.0)
    logits.tofile(d / "logits")
    np.zeros((8, 192, 192), dtype="f4").tofile(d / "logits.weights")
    (d / "pack").mkdir()
    for tag in [128, 134]:
        run("./table", "encode", "pc", "x", "pack", 2, tag)
        reference = (d / "x").read_bytes()
        (d / "x").unlink()
        for codec, side, pn in [("table", "side", "pn"), ("neural", "logits", "-")]:
            run("./" + codec, "decode", "pc", side, "pack", 2, tag, pn, 128, 1, "out")
            assert (d / "out.verified").read_bytes() == reference
        (d / "x").write_bytes(reference)
print("Synthetic CAAC and overlap packet checks passed.")
