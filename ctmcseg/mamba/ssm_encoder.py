from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from .cross_scan import CrossScan2D
from .linear2d import Linear2d
from .mamba_init import MambaInit
from .selective_scan import SelectiveScan2D


class SSMEncoder2D(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        ssm_ratio: float = 2.0,
        dt_rank: Any = "auto",
        act_layer: nn.Module = nn.SiLU,
        d_conv: int = 3,
        conv_bias: bool = True,
        bias: bool = False,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,

        initialize: str = "v0",
        channel_first: bool = True,
        selective_scan_backend: Optional[str] = None,
        force_fp32: bool = True,
    ) -> None:
        super().__init__()

        if not channel_first:
            raise ValueError("SSMEncoder2D expects channel_first=True")

        # 核心维度计算
        self.k_group = 4
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(ssm_ratio * d_model)
        self.dt_rank = int(math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank)
        self.channel_first = channel_first
        self.with_dconv = d_conv > 1
        self.force_fp32 = force_fp32

        d_proj = self.d_inner * 2

        self.in_proj = Linear2d(self.d_model, d_proj, bias=bias)

        self.act: nn.Module = act_layer()

        if self.with_dconv:
            self.conv2d = nn.Conv2d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                groups=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                padding=(d_conv - 1) // 2,
            )

        x_proj = [
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False)
            for _ in range(self.k_group)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in x_proj], dim=0))
        del x_proj

        if initialize == "v0":
            self.A_logs, self.Ds, self.dt_projs_weight, self.dt_projs_bias = MambaInit.init_dt_A_D(
                self.d_state,
                self.dt_rank,
                self.d_inner,
                dt_scale,
                dt_init,
                dt_min,
                dt_max,
                dt_init_floor,
                k_group=self.k_group,
            )
        elif initialize == "v1":
            self.Ds = nn.Parameter(torch.ones((self.k_group * self.d_inner)))
            self.A_logs = nn.Parameter(
                torch.randn((self.k_group * self.d_inner, self.d_state))
            )
            self.dt_projs_weight = nn.Parameter(
                0.1 * torch.randn((self.k_group, self.d_inner, self.dt_rank))
            )
            self.dt_projs_bias = nn.Parameter(0.1 * torch.randn((self.k_group, self.d_inner)))
        elif initialize == "v2":
            self.Ds = nn.Parameter(torch.ones((self.k_group * self.d_inner)))
            self.A_logs = nn.Parameter(
                torch.zeros((self.k_group * self.d_inner, self.d_state))
            )
            self.dt_projs_weight = nn.Parameter(
                0.1 * torch.rand((self.k_group, self.d_inner, self.dt_rank))
            )
            self.dt_projs_bias = nn.Parameter(0.1 * torch.rand((self.k_group, self.d_inner)))
        else:
            raise ValueError(f"Unsupported initialize mode: {initialize}")

        self.cross_scan = CrossScan2D(scans=0, in_channel_first=True, out_channel_first=True)
        self.selective_scan = SelectiveScan2D(
            backend=selective_scan_backend,
            oflex=True,
            delta_softplus=True,
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        int,
        torch.Tensor,
        torch.dtype,
    ]:
        if x.dim() != 4:
            raise ValueError("SSMEncoder2D expects input shape (B, C, H, W)")

        B, _, H, W = x.shape

        x = self.in_proj(x)
        x, z = x.chunk(2, dim=1)
        z = self.act(z)

        if self.with_dconv:
            x = self.conv2d(x)
        x = self.act(x)

        xs = self.cross_scan(x)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs, self.x_proj_weight)

        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)

        dts = torch.einsum("b k r l, k d r -> b k d l", dts, self.dt_projs_weight)

        L = H * W
        xs = xs.view(B, -1, L)
        dts = dts.contiguous().view(B, -1, L)

        As = -self.A_logs.to(torch.float).exp()
        Ds = self.Ds.to(torch.float)

        Bs = Bs.contiguous().view(B, self.k_group, self.d_state, L)
        Cs = Cs.contiguous().view(B, self.k_group, self.d_state, L)
        delta_bias = self.dt_projs_bias.view(-1).to(torch.float)

        if self.force_fp32:
            xs = xs.to(torch.float32)
            dts = dts.to(torch.float32)
            Bs = Bs.to(torch.float32)
            Cs = Cs.to(torch.float32)

        ys = self.selective_scan(xs, dts, As, Bs, Cs, Ds, delta_bias)

        return ys, dts, delta_bias, H, W, z, x.dtype
