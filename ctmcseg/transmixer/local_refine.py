from __future__ import annotations

import torch
import torch.nn as nn


class LocalRefine(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.in_norm = nn.GroupNorm(dim // 8, dim)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.conv1 = nn.Conv2d(dim, 1, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        b, _, c = x.shape

        x = x.view(b, height, width, c).permute(0, 3, 1, 2)

        x = self.in_norm(x)

        x1 = self.sigmoid(self.conv1(self.maxpool(x)))

        x = x1 * x

        x = x.permute(0, 2, 3, 1).view(b, -1, c)

        return x
