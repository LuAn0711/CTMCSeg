from __future__ import annotations

import torch
import torch.nn as nn

from .cross_merge import CrossMerge2D
from .layer_norm_2d import LayerNorm2d
from .linear2d import Linear2d


class SSMDecoder2D(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_inner: int,
        k_group: int = 4,
        dropout: float = 0.0,
        bias: bool = False,
        channel_first: bool = True,
    ) -> None:
        super().__init__()
        if not channel_first:
            raise ValueError("SSMDecoder2D expects channel_first=True")

        self.d_model = int(d_model)
        self.d_inner = int(d_inner)
        self.k_group = int(k_group)

        self.cross_merge = CrossMerge2D(scans=0, in_channel_first=True, out_channel_first=True)
        self.out_norm = LayerNorm2d(self.d_inner)

        self.out_act = nn.Identity()
        self.out_proj = Linear2d(self.d_inner, self.d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        ys: torch.Tensor,
        height: int,
        width: int,
        z: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        B = ys.shape[0]

        ys = ys.view(B, self.k_group, -1, height, width)
        y = self.cross_merge(ys)
        y = y.view(B, -1, height, width)

        y = self.out_norm(y)
        y = self.out_act(y)
        y = y.to(dtype)

        y = y * z

        out = self.dropout(self.out_proj(y))
        return out
