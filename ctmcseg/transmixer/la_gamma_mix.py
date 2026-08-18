from __future__ import annotations

import math

import torch
import torch.nn as nn

from .multi_receptive_refine import MultiReceptiveContextRefine
from .transmixer_block import TransMixerBlock


class LAGMixBlock(TransMixerBlock):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        gamma_init = min(max(float(self.global_ratio), 1e-4), 1.0 - 1e-4)
        self.gamma_weight = nn.Parameter(torch.tensor(math.log(gamma_init / (1.0 - gamma_init))))
        self.gamma_weight._no_weight_decay = True

        hidden = max(self.dim // 16, 8)
        self.gamma_context = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(self.dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        nn.init.zeros_(self.gamma_context[-1].weight)
        nn.init.zeros_(self.gamma_context[-1].bias)

    def _mix_forward(self, x: torch.Tensor) -> torch.Tensor:
        ys, dts, delta_bias, height, width, z, x_dtype = self.encoder(x)
        B, _, L = ys.shape

        g_idx, l_idx = self.selector(dts, delta_bias, self.global_ratio)
        batch_idx = torch.arange(B, device=ys.device)[:, None, None]
        token_idx = torch.arange(L, device=ys.device)[None, :, None]

        gamma = torch.sigmoid(self.gamma_weight + self.gamma_context(x).flatten(1))
        gamma = gamma.view(B, 1, 1)

        if g_idx.numel() > 0:
            g_ys = ys[batch_idx, g_idx, token_idx]
            g_ys = self.global_module(g_ys, height=height, width=width)
            g_ys = g_ys * (gamma / self.global_ratio)

            ys[batch_idx, g_idx, token_idx] = g_ys.to(ys.dtype)

        if self.local_module is not None and l_idx.numel() > 0:
            l_ys = ys[batch_idx, l_idx, token_idx]
            l_ys = self.local_module(l_ys, height, width)
            l_ys = l_ys * ((1.0 - gamma) / (1.0 - self.global_ratio))
            ys[batch_idx, l_idx, token_idx] = l_ys.to(ys.dtype)

        return self.decoder(ys, height, width, z, x_dtype)
