"""Standart U-Net (Ronneberger vd., 2015) — tek kanal giriş, tek kanal logit çıkış."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _Block(nn.Sequential):
    def __init__(self, cin: int, cout: int):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, base: int = 32, depth: int = 4):
        super().__init__()
        chans = [base * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList([_Block(1 if i == 0 else chans[i - 1], c) for i, c in enumerate(chans)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(chans[i + 1], chans[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([_Block(2 * chans[i], chans[i]) for i in range(depth)])
        self.head = nn.Conv2d(base, 1, 1)
        self.depth = depth

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x)
            if i < self.depth:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for i in reversed(range(self.depth)):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], dim=1))
        return self.head(x)


@torch.no_grad()
def predict_prob(model: UNet, image, device: str = "cuda") -> "torch.Tensor":
    """uint8 gri görüntü -> [0,1] olasılık haritası (aynı boyut). 16'nın katına yansıtarak doldurur."""
    import numpy as np

    x = torch.from_numpy(np.ascontiguousarray(image)).float().div(255.0)[None, None].to(device)
    h, w = x.shape[-2:]
    m = 2**model.depth
    ph, pw = (-h) % m, (-w) % m
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    with torch.autocast(device_type=device.split(":")[0], enabled=device.startswith("cuda")):
        y = model(x)
    return torch.sigmoid(y.float())[0, 0, :h, :w].cpu()
