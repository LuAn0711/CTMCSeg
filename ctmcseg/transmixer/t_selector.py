from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeltaSelector(nn.Module):
    def forward(
        self,
        delta: torch.Tensor,
        delta_bias: Optional[torch.Tensor],
        ratio: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        if delta_bias is not None:
            delta = delta + delta_bias[..., None]

        delta = F.softplus(delta)

        _, D, _ = delta.shape
        global_channel_num = int(D * ratio)

        _, sorted_indices = torch.sort(delta, descending=True, dim=1)

        global_indices, local_indices = torch.split(
            sorted_indices,
            [global_channel_num, D - global_channel_num],
            dim=1,
        )

        global_indices = global_indices.permute(0, 2, 1)
        local_indices = local_indices.permute(0, 2, 1)

        return global_indices, local_indices
