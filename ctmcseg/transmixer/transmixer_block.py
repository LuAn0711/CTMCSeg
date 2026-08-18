from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn


from ..mamba.layer_norm_2d import LayerNorm2d
from ..mamba.ssm_decoder import SSMDecoder2D
from ..mamba.ssm_encoder import SSMEncoder2D
from .global_attention import GlobalAttention
from .local_refine import LocalRefine
from .multi_receptive_refine import LocalRefineBottleneck
from .t_selector import DeltaSelector


class LightweightConvFFN(nn.Module):

    def __init__(self, dim: int, expansion_ratio: float = 2.0) -> None:
        super().__init__()
        hidden_dim = max(int(dim * expansion_ratio), dim)
        hidden_dim = max((hidden_dim // 8) * 8, 8)
        self.net = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(
                hidden_dim,
                hidden_dim,
                kernel_size=3,
                padding=1,
                groups=hidden_dim,
                bias=False,
            ),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransMixerBlock(nn.Module):
    """
    Input shape: (B, C, H, W)
    Output shape: (B, C, H, W)
    """
    def __init__(
        self,
        dim: int,
        global_ratio: float = 0.5,
        ssm: Optional[nn.Module] = None,
        ssm_d_state: int = 16,
        ssm_ratio: float = 2.0,
        ssm_dt_rank: Any = "auto",
        ssm_act_layer: nn.Module = nn.SiLU,
        ssm_conv: int = 3,
        ssm_conv_bias: bool = True,
        ssm_drop_rate: float = 0.0,
        ssm_init: str = "v0",
        forward_type: str = "v2",
        channel_first: bool = True,
        global_num_heads: int = 8,
        selective_scan_backend: Optional[str] = None,
        local_bottleneck_cap: Optional[int] = 192,
        global_bottleneck_cap: Optional[int] = 512,
        attention_sr_ratio: int = 1,
        ffn_ratio: float = 2.0,
        layer_scale_init: float = 1.0,
        ffn_layer_scale_init: float = 1e-3,
    ) -> None:
        super().__init__()
        if not 0.0 < global_ratio <= 1.0:
            raise ValueError("global_ratio must be in (0, 1]")
        if not channel_first:
            raise ValueError("TransMixerBlock expects channel_first=True for (B, C, H, W) input")
        if forward_type != "v2":
            raise ValueError("TransMixerBlock supports only forward_type='v2'")
        if ssm is not None:
            raise ValueError("Custom ssm is not supported in the explicit TransMixerBlock")

        self.dim = dim
        self.global_ratio = global_ratio

        self.encoder = SSMEncoder2D(
            d_model=dim,
            d_state=ssm_d_state,
            ssm_ratio=ssm_ratio,
            dt_rank=ssm_dt_rank,
            act_layer=ssm_act_layer,
            d_conv=ssm_conv,
            conv_bias=ssm_conv_bias,
            initialize=ssm_init,
            channel_first=channel_first,
            selective_scan_backend=selective_scan_backend,
            force_fp32=True,
        )

        mix_dim = self.encoder.k_group * self.encoder.d_inner
        global_dim = int(mix_dim * global_ratio)
        local_dim = mix_dim - global_dim
        if global_dim <= 0:
            raise ValueError("global_ratio is too small for the current model size")

        local_reduce_dim = dim // 2
        if local_bottleneck_cap is not None:
            local_reduce_dim = min(local_reduce_dim, int(local_bottleneck_cap))
        local_reduce_dim = max(local_reduce_dim, 8)

        global_reduce_dim = min(global_dim, dim)
        if global_bottleneck_cap is not None:
            global_reduce_dim = min(global_reduce_dim, int(global_bottleneck_cap))
        global_reduce_dim = max(global_num_heads, (global_reduce_dim // global_num_heads) * global_num_heads)
        self.global_module = GlobalAttention(
            global_dim,
            num_heads=global_num_heads,
            attn_dim=global_reduce_dim,
            spatial_reduction_ratio=attention_sr_ratio,
        )
        if local_dim > 0:
            self.local_module = LocalRefineBottleneck(local_dim, local_reduce_dim)
        else:
            self.local_module = None
        self.selector = DeltaSelector()
        self.decoder = SSMDecoder2D(
            d_model=dim,
            d_inner=self.encoder.d_inner,
            k_group=self.encoder.k_group,
            dropout=ssm_drop_rate,
            channel_first=channel_first,
        )

        self.pre_norm = LayerNorm2d(dim)
        self.layer_scale = nn.Parameter(torch.full((dim,), float(layer_scale_init)))
        self.layer_scale._no_weight_decay = True
        self.ffn_ratio = float(ffn_ratio)
        if self.ffn_ratio > 0.0:
            self.ffn_norm = LayerNorm2d(dim)
            self.ffn = LightweightConvFFN(dim, expansion_ratio=self.ffn_ratio)
            self.ffn_layer_scale = nn.Parameter(torch.full((dim,), float(ffn_layer_scale_init)))
            self.ffn_layer_scale._no_weight_decay = True
        else:
            self.ffn_norm = None
            self.ffn = None
            self.register_parameter("ffn_layer_scale", None)

    def _mix_forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError("TransMixerBlock expects input shape (B, C, H, W)")

        ys, dts, delta_bias, height, width, z, x_dtype = self.encoder(x)
        B, _, L = ys.shape

        g_idx, l_idx = self.selector(dts, delta_bias, self.global_ratio)

        batch_idx = torch.arange(B, device=ys.device)[:, None, None]
        token_idx = torch.arange(L, device=ys.device)[None, :, None]

        g_ys = ys[batch_idx, g_idx, token_idx]
        g_ys = self.global_module(g_ys, height=height, width=width)

        ys[batch_idx, g_idx, token_idx] = g_ys.to(ys.dtype)

        if self.local_module is not None and l_idx.numel() > 0:

            l_ys = ys[batch_idx, l_idx, token_idx]
            l_ys = self.local_module(l_ys, height, width)
            ys[batch_idx, l_idx, token_idx] = l_ys.to(ys.dtype)

        return self.decoder(ys, height, width, z, x_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError("TransMixerBlock expects input shape (B, C, H, W)")
        mixed = self._mix_forward(self.pre_norm(x))
        x = x + self.layer_scale.view(1, -1, 1, 1) * mixed
        if self.ffn is not None and self.ffn_norm is not None:
            ffn_out = self.ffn(self.ffn_norm(x))
            x = x + self.ffn_layer_scale.view(1, -1, 1, 1) * ffn_out
        return x


__all__ = ["TransMixerBlock", "LightweightConvFFN"]
