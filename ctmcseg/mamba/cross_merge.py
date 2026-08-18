
from __future__ import annotations

import torch
import torch.nn as nn

from .vmamba.csm_triton import cross_merge_fn


class CrossMerge2D(nn.Module):
    def __init__(
        self,
        scans: int = 0,
        in_channel_first: bool = True,
        out_channel_first: bool = True,
        force_torch: bool = False,
    ) -> None:
        super().__init__()
        self.scans = scans
        self.in_channel_first = in_channel_first
        self.out_channel_first = out_channel_first
        self.force_torch = force_torch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cross_merge_fn(
            x,
            in_channel_first=self.in_channel_first,
            out_channel_first=self.out_channel_first,
            scans=self.scans,
            force_torch=self.force_torch,
        )
