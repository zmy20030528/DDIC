"""Train one receiver from licensed, precomputed training tensors only."""

import argparse
from pathlib import Path
import numpy as np
import torch
from neural_side import NeuralSide
from neural_side_raw import RawSidePredictor


def prefix(z):
    return torch.stack([(z >> (k + 1)).clamp(max=7) for k in range(8)], 1).float() / 7


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "data", type=Path, help="NPZ: x, y (ZigZag) and rgb (side view only)"
    )
    p.add_argument("kind", choices=["lat", "rgb"])
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=60)
    args = p.parse_args()
    torch.manual_seed(2401)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    latent = args.kind == "lat"
    with np.load(args.data, allow_pickle=False) as data:
        x = torch.as_tensor(data["x"], device=device)
        y = torch.as_tensor(data["y" if latent else "rgb"], device=device)
    assert x.dtype == y.dtype == torch.uint8 and x.shape[1:] == (192, 8, 16)
    assert y.shape == (x.shape if latent else (len(x), 128, 256, 3))
    if not latent:
        y = y.float().permute(0, 3, 1, 2).contiguous() / 255
    model = (NeuralSide() if latent else RawSidePredictor()).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(2401)
    for epoch in range(args.epochs):
        total = 0
        for idx in torch.randperm(len(x), generator=generator).split(32):
            z = x[idx]
            logits = model(y[idx], z if latent else prefix(z))
            target = torch.stack([(z >> k) & 1 for k in range(8)], 1).float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        print(epoch + 1, float(total) / len(x), flush=True)
    torch.save({"model": model.state_dict()}, args.output)


if __name__ == "__main__":
    main()
