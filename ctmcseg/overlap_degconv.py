from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .degconv import DEGConv


class OverlapAwareDEGConv(DEGConv):
    def __init__(self, *args, overlap_ratio: float = 0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.overlap_ratio = overlap_ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        residual = x
        kh, kw = H // self.hg, W // self.wg
        pad_h = int(kh * self.overlap_ratio)
        pad_w = int(kw * self.overlap_ratio)

        x_pad = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode="reflect")

        patches = []
        for i in range(self.hg):
            for j in range(self.wg):
                hs = i * kh
                ws = j * kw
                patches.append(x_pad[:, :, hs : hs + kh + 2*pad_h, ws : ws + kw + 2*pad_w])

        x_blocked = torch.cat(patches, dim=0)

        x_hog = self.get_hog_feature(x_blocked)
        x_hog = self.hog_feat(x_hog)
        x1 = self.sigmoid(self.weight_conv(x_blocked + x_hog))
        x2 = self.feat_conv(x_blocked)
        x_processed = x1 * x2

        out = torch.zeros_like(x_pad)
        counts = torch.zeros(
            1,
            1,
            x_pad.shape[2],
            x_pad.shape[3],
            device=x.device,
            dtype=x.dtype,
        )

        idx = 0
        for i in range(self.hg):
            for j in range(self.wg):
                hs = i * kh
                ws = j * kw
                out[:, :, hs : hs + kh + 2*pad_h, ws : ws + kw + 2*pad_w] += x_processed[idx*B : (idx+1)*B]
                counts[:, :, hs : hs + kh + 2*pad_h, ws : ws + kw + 2*pad_w] += 1
                idx += 1

        out = out / counts.clamp(min=1)
        out = out[:, :, pad_h : H + pad_h, pad_w : W + pad_w]

        return self.fuse_block(out + residual)
