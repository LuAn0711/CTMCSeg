import torch
import torch.nn as nn
import torch.nn.functional as F

class EdgeConv(nn.Module):
    def __init__(
        self,
        in_channels,
        mid_channels,
        out_channels,
        kernel_size=3,
        bias=True,
    ):
        super().__init__()
        self.in_proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=mid_channels,
            kernel_size=1,
            bias=bias,
        )
        self.w_conv = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=(1, kernel_size),
            stride=1,
            padding=(0, kernel_size // 2),
            groups=mid_channels,
        )

        self.h_conv = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=(kernel_size, 1),
            stride=1,
            padding=(kernel_size // 2, 0),
            groups=mid_channels,
        )

        self.dw_conv = nn.Conv2d(
            in_channels=mid_channels * 2,
            out_channels=mid_channels * 2,
            kernel_size=3,
            padding=1,
            groups=mid_channels * 2,
            bias=bias,
        )
        self.out_proj = None
        if out_channels != mid_channels * 2:
            self.out_proj = nn.Conv2d(
                in_channels=mid_channels * 2,
                out_channels=out_channels,
                kernel_size=1,
                bias=bias,
            )

    def forward(self, x):
        x = self.in_proj(x)
        x_w = self.w_conv(x)
        x_h = self.h_conv(x)
        x = torch.cat([x_w, x_h], dim=1)
        x = self.dw_conv(x)
        if self.out_proj is not None:
            x = self.out_proj(x)
        return x

class DEGConv(nn.Module):
    def __init__(self, in_dim, nbins, cell_size=(8, 8), patch_grid=(2, 2),):
        super().__init__()

        self.nbins = nbins
        self.cell_size = cell_size
        self.patch_grid = patch_grid
        self.hg, self.wg = patch_grid

        self.hog_feat = nn.Sequential(
            nn.Conv2d(nbins, in_dim, kernel_size=1),
            nn.Conv2d(
                in_dim,
                in_dim,
                kernel_size=3,
                padding=1,
                groups=in_dim,
                bias=False,
            ),
            nn.GroupNorm(in_dim // 8, in_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.weight_conv = nn.Sequential(
            EdgeConv(in_channels=in_dim, mid_channels=in_dim // 2, out_channels=in_dim),
            nn.GroupNorm(in_dim // 8, in_dim),
        )
        self.feat_conv = nn.Sequential(
            EdgeConv(in_channels=in_dim, mid_channels=in_dim // 2, out_channels=in_dim),
            nn.GroupNorm(in_dim // 8, in_dim),
        )

        self.fuse_block = nn.Sequential(
            EdgeConv(in_channels=in_dim, mid_channels=in_dim // 2, out_channels=in_dim, kernel_size=3),
            nn.GroupNorm(in_dim // 8, in_dim),
        )

        self.sigmoid = nn.Sigmoid()

        sobel_x = torch.tensor(
            [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x, persistent=False)
        self.register_buffer("sobel_y", sobel_y, persistent=False)

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x

        if H % self.hg != 0 or W % self.wg != 0:
            pad_h = (self.hg - H % self.hg) % self.hg
            pad_w = (self.wg - W % self.wg) % self.wg
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
            padded = True
            H_p, W_p = x.shape[2], x.shape[3]
        else:
            padded = False
            H_p, W_p = H, W
        x = self.image2patches(x)

        x_hog = self.get_hog_feature(x)
        x_hog = self.hog_feat(x_hog)

        x1 = self.sigmoid(self.weight_conv(x + x_hog))

        x2 = self.feat_conv(x)

        x = x1 * x2

        x = self.patches2image(x, B, C, H_p, W_p)

        if padded:
            x = x[:, :, :H, :W]

        x = self.fuse_block(x + residual)

        return x

    def get_hog_feature(self, x):
        x_mean = x.mean(dim=1, keepdim=True)
        b, _, h, w = x_mean.shape
        dx = F.conv2d(x_mean.float(), self.sobel_x, padding=1)
        dy = F.conv2d(x_mean.float(), self.sobel_y, padding=1)

        gradient_dir = torch.remainder(torch.atan2(dy, dx), torch.pi)

        cell_h = min(self.cell_size[0], h)
        cell_w = min(self.cell_size[1], w)
        h_cells = int(h / cell_h)
        w_cells = int(w / cell_w)
        dirs_crop = gradient_dir[:, :, : h_cells * cell_h, : w_cells * cell_w]
        dirs = dirs_crop.view(b, h_cells, cell_h, w_cells, cell_w)

        bin_width = torch.pi / self.nbins
        bin_indices = (dirs / bin_width).floor().long().long().clamp(0, self.nbins - 1)

        bin_indices_flat = bin_indices.view(b * h_cells * w_cells, -1)

        one_hot = F.one_hot(bin_indices_flat, num_classes=self.nbins).float()

        count = one_hot.sum(dim=1)

        cell_area = cell_h * cell_w
        weight = count.view(b, h_cells, w_cells, self.nbins) / cell_area

        """
        weight = []
        for i in range(bin_indices_flat.shape[0]):
            bins = bin_indices_flat[i]
            count = torch.bincount(bins, minlength=self.nbins)
            weight.append(count)
        weight = torch.stack(weight, dim=0).view(b, h_cells, w_cells, -1) / self.cell_area
        """

        start = torch.pi / (2 * self.nbins)
        ck = torch.linspace(start, torch.pi - start, self.nbins, device=x_mean.device)
        hog_feature = ck.view(1, 1, 1, self.nbins) * weight

        return hog_feature.permute(0, 3, 1, 2)

    def image2patches(self, x):
        B, C, H, W = x.shape
        hg, wg = self.hg, self.wg
        h, w = H // hg, W // wg
        return (
            x.reshape(B, C, hg, h, wg, w)
            .permute(2, 4, 0, 1, 3, 5)
            .reshape(hg * wg * B, C, h, w)
        )

    def patches2image(self, x, B, C, H, W):
        hg, wg = self.hg, self.wg
        h, w = H // hg, W // wg
        return (
            x.reshape(hg, wg, B, C, h, w)
            .permute(2, 3, 0, 4, 1, 5)
            .reshape(B, C, H, W)
        )
