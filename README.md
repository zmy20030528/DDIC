# DDIC: Packet Consistency and Path Retention in Bit-Plane Distributed Arithmetic Coding for Neural Image Compression

**Junwei Zhou · Mingyang Zhang · Rui Ma · Yanchao Yang**  
Wuhan University of Technology

[Overview](#overview) · [Quick start](#quick-start) · [Codec](#codec) · [Training](#training) · [Results](#results) · [Citation](#citation)

## Overview

Can a decoder tell whether a candidate would reproduce the received packet without running the encoder again? DDIC uses a receiver-only side view to score paths in an overlapping arithmetic decoder. The final register and payload length test packet membership for the specified integer coder. They do **not** guarantee the original latent is unique.

![DDIC architecture and receiver decisions](figure/framework.png)

## Quick start

The reviewer path uses the numeric records shipped in this repository. It needs no GPU, credentials, dataset download or external experiment service. Use Python 3.11 or 3.12 and a 64-bit machine with 4 GB free memory.

```bash
git clone https://github.com/zmy20030528/DDIC.git
cd DDIC
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python reproduce.py
```

The script verifies input checksums, recomputes 176 table-grid rows, 240 Cityscapes scoring rows and 120 paired tests, and checks observed retention counts and archived KITTI audit totals. It writes `results/results.csv`, `results/city24/full.csv`, `results/city24/contrast.csv`, `results/bench25/retention.csv` and plots under `results/paper` and `results/city24`. Seed 1224 is used for the common packet intervals, 1225 for neural quality contrasts. Intervals are pointwise. McNemar tests use Holm adjustment separately within each family of 40 settings.

**Scope:** This reproduces the reported statistics from per-direction arrays. It does not regenerate original photographs, timing measurements or all encoder runs. KITTI RGB sweeps and exhaustive candidate counts are supplied as summaries. Runtime numbers are observations, not reproduced by reading a CSV. For the packet test below the codec actually encodes and decodes synthetic tensors. The raw-image-to-PSNR pipeline requires external data and the exact frozen transform checkpoints; neither is redistributed here.

## Codec

Linux, GCC with C++17 and OpenMP, Python and NumPy:

```bash
OMP_NUM_THREADS=2 python tests/smoke.py
g++ -std=c++17 -O3 -fopenmp srcDDIC/table.cpp -o table
g++ -std=c++17 -O3 -fopenmp srcDDIC/neural.cpp -o neural
```

The test creates synthetic inputs, serializes CAAC and overlapping packets, removes the source before decoding, and checks recovery with both decoders. For your own tensors see [data preparation and file contracts](data_paths/README.md). For example, profile 167 is the fourth model at overlap 0.020:

```bash
mkdir -p packets
./table encode pc.bin x.bin packets 1525 167
./table decode pc.bin y.bin packets 1525 167 pn.bin 128 1 table_out
./neural decode pc.bin side.cache packets 1525 167 - 128 1 rgb_out
```

Rule 1 subtracts the log prior; rule 2 uses a half mixture. Both produce `.raw`, `.verified` and `.counts` (score-only, terminal decision including fallback, number of matches). The reference binaries re-encode selected matches for an audit. Use only trusted experimental inputs. `bench23.cpp` and `bench24.cpp` are instrumented variants; observer mode is exclusively for diagnostic comparisons after decisions.

## Training

For neural runs install a compatible PyTorch 2.6+ build separately. One fit per checkpoint and input type, on training pairs only. `train.py` defaults to seed 2401, 60 epochs, batch 32 and Adam at 0.001. Freeze the image codec.

```bash
python srcDDIC/train.py train.npz lat latent.pt
python srcDDIC/train.py train.npz rgb rgb.pt
python srcDDIC/export.py rgb rgb.pt side_rgb.npy side.cache
```

## Results

Cityscapes, 1,525 left-primary test pairs, shared exponent 0.020, beam 128, pure prior subtraction, no refinement. Bytes include four header bytes per image. The saving denominator is zero-overlap CAAC. The common exponent was examined retrospectively.

| 10⁵ λ | CAAC bytes | Packet bytes | Saving | Table failures | Latent failures | RGB failures |
|---:|---:|---:|---:|---:|---:|---:|
| 4.5 | 35,296 | 34,711 | 1.657% | 15 | 2 | 1 |
| 10 | 113,850 | 111,709 | 1.881% | 52 | 2 | 0 |
| 16 | 315,978 | 309,805 | 1.954% | 35 | 1 | 0 |
| 32 | 1,519,783 | 1,489,539 | 1.990% | 410 | 5 | 3 |

![Observed failure rates and measured savings](figure/cityscapes.png)

At the highest checkpoint the true path was absent in **373 / 3 / 0** lists for Table / Neural-Latent / Neural-RGB. RGB still had 146 score-only failures. Checking corrected 143; the remaining three wrong outputs reproduced the packet. In a single batch with shared GPU synthesis the RGB receiver took 320.78 s versus 88.09 s for CAAC, not a real-time speedup. At exponent .030 a single RGB image lost 12.145 dB despite a mean loss of 0.0555 dB.

## Acknowledgements

The frozen image transform follows the cross-attention distributed compression family. We thank the providers of [KITTI](https://www.cvlibs.net/datasets/kitti/), [Cityscapes](https://www.cityscapes-dataset.com/) and [Flickr1024](https://yingqianwang.github.io/Flickr1024/). Dataset terms remain with their providers. See [license scope](LICENSE) for the implementation and accompanying numerical records.

## Citation

```bibtex
@misc{zhou_ddic,
  title = {{DDIC}: Packet Consistency and Path Retention in Bit-Plane Distributed Arithmetic Coding for Neural Image Compression},
  author = {Zhou, Junwei and Zhang, Mingyang and Ma, Rui and Yang, Yanchao},
  howpublished = {Research code and reproducibility materials},
  url = {https://github.com/zmy20030528/DDIC}
}
```
