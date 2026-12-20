import torch
from torch import nn


class RawSidePredictor(nn.Module):
    def __init__(self, ch=192):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 5, stride=2, padding=2), nn.ReLU(inplace=True)
            )

        self.enc = nn.Sequential(
            blk(3, ch),
            blk(ch, ch),
            blk(ch, ch),
            blk(ch, ch),  # 128x256 -> 8x16
        )
        self.heads = nn.ModuleList([nn.Conv2d(ch + ch, ch, 1) for _ in range(8)])

    def forward(
        self, side, prefix
    ):  # side (N,3,128,256) in [0,1]; prefix (N,8,192,8,16)/7
        f = self.enc(side)  # (N,ch,8,16)
        out = []
        for k in range(8):
            inp = torch.cat([f, prefix[:, k]], dim=1)  # (N,ch+ch,8,16)
            out.append(self.heads[k](inp))  # (N,ch,8,16)
        return torch.stack(out, dim=1)  # (N,8,ch,8,16)
