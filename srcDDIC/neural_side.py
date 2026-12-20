import torch
from torch import nn


class NeuralSide(nn.Module):
    def __init__(self, feat=256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(192, feat, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat, feat, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat, feat, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.heads = nn.ModuleList([nn.Conv2d(feat + 192, 192, 1) for _ in range(8)])

    def forward(self, y, x):
        # y: side latent (N,192,8,16) uint8; x: primary latent (N,192,8,16) uint8
        f = self.cnn(y.float())  # (N,feat,8,16)
        out = []
        for k in range(8):
            prefix = (x >> (k + 1)).clamp(
                max=7
            ).float() / 7.0  # (N,192,8,16) causal high bits
            inp = torch.cat([f, prefix], dim=1)  # (N,feat+192,8,16)
            out.append(self.heads[k](inp))  # (N,192,8,16) logits
        return torch.stack(out, dim=1)  # (N,8,192,8,16)
