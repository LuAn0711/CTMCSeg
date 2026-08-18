from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        attn_dim: int | None = None,
        spatial_reduction_ratio: int = 1,
        qkv_bias: bool = False,
        qk_norm: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()

        self.input_dim = int(dim)
        inner_dim = self.input_dim if attn_dim is None else min(int(attn_dim), self.input_dim)
        if inner_dim < num_heads:
            inner_dim = num_heads
        inner_dim = (inner_dim // num_heads) * num_heads
        if inner_dim <= 0 or inner_dim % num_heads != 0:
            raise ValueError("GlobalAttention attn_dim must be divisible by num_heads")

        self.inner_dim = inner_dim
        self.num_heads = num_heads
        self.head_dim = inner_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.spatial_reduction_ratio = max(int(spatial_reduction_ratio), 1)
        self.fused_attn = True

        self.in_norm = nn.GroupNorm(self._norm_groups(self.input_dim), self.input_dim)
        self.input_proj = (
            nn.Linear(self.input_dim, self.inner_dim, bias=False)
            if self.inner_dim != self.input_dim
            else nn.Identity()
        )

        self.qkv = nn.Linear(self.inner_dim, self.inner_dim * 3, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.inner_dim, self.inner_dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.output_proj = (
            nn.Linear(self.inner_dim, self.input_dim, bias=False)
            if self.inner_dim != self.input_dim
            else nn.Identity()
        )

    @staticmethod
    def _norm_groups(channels: int, max_groups: int = 32) -> int:
        groups = min(max_groups, channels)
        while groups > 1 and channels % groups != 0:
            groups -= 1
        return max(groups, 1)

    def _reduced_tokens(
        self,
        x: torch.Tensor,
        height: int | None,
        width: int | None,
    ) -> torch.Tensor:
        ratio = self.spatial_reduction_ratio
        if ratio <= 1 or height is None or width is None:
            return x
        B, L, C = x.shape
        if height * width != L:
            return x
        spatial = x.transpose(1, 2).reshape(B, C, height, width)
        spatial = F.avg_pool2d(spatial, kernel_size=ratio, stride=ratio, ceil_mode=True)
        return spatial.flatten(2).transpose(1, 2).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        height: int | None = None,
        width: int | None = None,
    ) -> torch.Tensor:
        B, L, _ = x.shape
        x = self.in_norm(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = self.input_proj(x)
        C = self.inner_dim

        if self.spatial_reduction_ratio > 1 and height is not None and width is not None:
            kv_source = self._reduced_tokens(x, height, width)
            q_weight = self.qkv.weight[:C]
            kv_weight = self.qkv.weight[C:]
            if self.qkv.bias is None:
                q_bias = kv_bias = None
            else:
                q_bias = self.qkv.bias[:C]
                kv_bias = self.qkv.bias[C:]
            q = F.linear(x, q_weight, q_bias)
            kv = F.linear(kv_source, kv_weight, kv_bias)
            q = q.reshape(B, L, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
            kv = kv.reshape(B, kv_source.shape[1], 2, self.num_heads, self.head_dim)
            kv = kv.permute(2, 0, 3, 1, 4)
            k, v = kv.unbind(0)
        else:
            qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, self.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)

        q, k = self.q_norm(q), self.k_norm(k)
        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, L, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        x = self.output_proj(x)
        return x
