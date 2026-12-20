"""Export receiver-only logits and prefix weights. No primary input."""

import argparse
from pathlib import Path
import numpy as np
import torch
from neural_side import NeuralSide
from neural_side_raw import RawSidePredictor


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["lat", "rgb"])
    p.add_argument("weights", type=Path)
    p.add_argument(
        "side", type=Path, help="NPY of uint8 side symbols or NHWC side images"
    )
    p.add_argument("output", type=Path)
    args = p.parse_args()
    latent = args.kind == "lat"
    model = NeuralSide() if latent else RawSidePredictor()
    model.load_state_dict(
        torch.load(args.weights, map_location="cpu", weights_only=True)["model"]
    )
    model.eval()
    data = np.load(args.side, allow_pickle=False, mmap_mode="r")
    assert data.dtype == np.uint8 and data.shape[1:] == (
        (192, 8, 16) if latent else (128, 256, 3)
    )
    torch.stack([a.weight[:, -192:, 0, 0].T / 7 for a in model.heads]).numpy().tofile(
        str(args.output) + ".weights"
    )
    with args.output.open("wb") as stream:
        for start in range(0, len(data), 16):
            a = torch.from_numpy(data[start : start + 16].copy())
            if not latent:
                a = a.float().permute(0, 3, 1, 2).contiguous() / 255
            zero = torch.zeros_like(a) if latent else torch.zeros(len(a), 8, 192, 8, 16)
            model(a, zero).permute(0, 3, 4, 1, 2).contiguous().numpy().tofile(stream)


if __name__ == "__main__":
    main()
