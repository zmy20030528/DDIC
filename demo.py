"""Real D3 encode/decode, four deterministic synthetic cases. No model needed."""

from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, hashlib, subprocess as sp, json, os
import numpy as np

root = Path(__file__).resolve().parent
names = ["exact", "multiple_matches", "wrong_singleton", "fallback"]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--case", choices=names + ["all"], default="all")
args = parser.parse_args()
source = (root / "srcDDIC/table.cpp").read_text()
anchor = " copy_n(pool[top].z.data(),N,out);"
assert source.count(anchor) == 1
probe = """
 // Audit only after direct decisions are complete. Re-encode all candidates.
 audit_size=live.size();int count=0,first=-1;lazy_calls=0;
 for(int id:live){const auto& p=pool[id];bool ok=encode(p.z.data(),t,172)==d;
   check(ok==(lengthOK(p,d)&&stateOK(p)));count+=ok;}
 check(count==matches);
 // Stable score order and stop at first byte match; fallback is unchanged.
 auto ranked=live;stable_sort(ranked.begin(),ranked.end(),[&](int a,int b){return pool[a].score>pool[b].score;});
 for(int id:ranked){lazy_calls++;if(encode(pool[id].z.data(),t,172)==d){first=id;break;}}
 check(first==valid && ranked.front()==top);
"""
source = "int audit_size=0,lazy_calls=0;\n" + source.replace(anchor, probe + anchor)
with TemporaryDirectory() as tmp:
    p = Path(tmp)
    (p / "instrumented.cpp").write_text(source)
    sp.run(
        [
            os.environ.get("CXX", "g++"),
            "-std=c++17",
            "-O3",
            "-fopenmp",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            p,
            root / "tests/demo_entry.cpp",
            "-o",
            p / "demo",
        ],
        check=True,
    )
    a = np.load(root / "tests/synthetic_d3.npz", allow_pickle=False)
    for i, name in enumerate(names):
        if args.case not in [name, "all"]:
            continue
        enc = p / ("enc" + str(i))
        dec = p / ("dec" + str(i))
        enc.mkdir()
        dec.mkdir()
        for folder in [enc, dec]:
            for field in ["pc", "cuts"]:
                a[field].tofile(folder / field)
        truth = a[f"{i}.x"]
        truth.tofile(enc / "source")
        a[f"{i}.y"].tofile(dec / "side")
        a["pn"].tofile(dec / "pn")
        sp.run([p / "demo", "encode", str(i)], cwd=enc, check=True)
        packet = (enc / "packet").read_bytes()
        assert packet == a[f"{i}.d3"].tobytes()
        (dec / "packet").write_bytes(packet)
        assert not (dec / "source").exists()
        nm, total, lazy = map(
            int, sp.check_output([p / "demo", "decode", str(i)], cwd=dec).split()
        )
        raw, verified = [np.fromfile(dec / k, "u1") for k in ["raw", "verified"]]
        assert nm == [1, 2, 1, 0][i] and np.array_equal(verified, truth) == (i < 2)
        if nm == 0:
            assert np.array_equal(raw, verified)
        obj = dict(
            case=name,
            packet=packet.hex(),
            matches=nm,
            direct_checks=total,
            exhaustive_encodes=total,
            lazy_encodes=lazy,
            raw_errors=int(sum(raw != truth)),
            verified_errors=int(sum(verified != truth)),
            raw_sha256=hashlib.sha256(raw).hexdigest(),
            verified_sha256=hashlib.sha256(verified).hexdigest(),
        )
        print(json.dumps(obj))
        expected = root / "tests/expected.json"
        assert obj == json.loads(expected.read_text())[i]
