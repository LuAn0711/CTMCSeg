from __future__ import annotations

import torch
import torch.nn as nn


class MultiReceptiveContextRefine(nn.Module):
    def __init__(self, dim: int, reduced_dim: int = None) -> None:
        super().__init__()
        self.dim = dim
        self.reduced_dim = reduced_dim if reduced_dim is not None else dim

        self.input_proj = nn.Conv2d(self.dim, self.reduced_dim, kernel_size=1) if self.reduced_dim != dim else nn.Identity()
        self.output_proj = nn.Conv2d(self.reduced_dim, self.dim, kernel_size=1) if self.reduced_dim != dim else nn.Identity()

        rd = self.reduced_dim
        self.in_norm = nn.GroupNorm(rd // 8, rd)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)

        self.conv1_d1 = nn.Conv2d(rd, rd, kernel_size=3, padding=1, dilation=1)
        self.conv1_d2 = nn.Conv2d(rd, rd, kernel_size=3, padding=2, dilation=2)
        self.conv1_d4 = nn.Conv2d(rd, rd, kernel_size=3, padding=4, dilation=4)

        self.attn_d1 = nn.Sequential(
            nn.Conv2d(rd, 1, 1),
            nn.Sigmoid(),
        )
        self.attn_d2 = nn.Sequential(
            nn.Conv2d(rd, 1, 1),
            nn.Sigmoid(),
        )
        self.attn_d4 = nn.Sequential(
            nn.Conv2d(rd, 1, 1),
            nn.Sigmoid(),
        )

        self.merge_conv = nn.Conv2d(rd * 3, rd, kernel_size=1)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        b, _, c = x.shape
        x = x.view(b, height, width, c).permute(0, 3, 1, 2)

        x = self.input_proj(x)

        x = self.in_norm(x)

        x_d1 = self.conv1_d1(x)
        x_d2 = self.conv1_d2(x)
        x_d4 = self.conv1_d4(x)

        a1 = self.attn_d1(x_d1)
        a2 = self.attn_d2(x_d2)
        a4 = self.attn_d4(x_d4)

        x_out = torch.cat([a1 * x_d1, a2 * x_d2, a4 * x_d4], dim=1)

        x_out = self.merge_conv(x_out)

        x_out = self.output_proj(x_out)

        return x_out.permute(0, 2, 3, 1).view(b, -1, c)


class LocalRefineBottleneck(nn.Module):

    def __init__(self, local_dim: int, reduced_dim: int):
        super().__init__()
        self.local_module = MultiReceptiveContextRefine(local_dim, reduced_dim)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        return self.local_module(x, height, width)
