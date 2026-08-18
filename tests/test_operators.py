from __future__ import annotations

import torch

from ctmcseg.degconv import DEGConv
from ctmcseg.mamba.vmamba.csm_triton import cross_merge_fn, cross_scan_fn
from ctmcseg.mamba.vmamba.csms6s import selective_scan_fn


def test_degconv_patch_round_trip() -> None:
    layer = DEGConv(in_dim=8, nbins=9, cell_size=(2, 2), patch_grid=(2, 2))
    image = torch.arange(2 * 8 * 6 * 10, dtype=torch.float32).reshape(2, 8, 6, 10)
    patches = layer.image2patches(image)
    restored = layer.patches2image(patches, *image.shape)
    torch.testing.assert_close(restored, image)


def test_cross_scan_merge_torch_round_trip() -> None:
    image = torch.randn(2, 3, 5, 7, requires_grad=True)
    scans = cross_scan_fn(image, force_torch=True)
    merged = cross_merge_fn(scans.reshape(2, 4, 3, 5, 7), force_torch=True)
    torch.testing.assert_close(merged.reshape_as(image), image * 4)
    merged.sum().backward()
    assert image.grad is not None


def test_selective_scan_reference_shape_and_gradient() -> None:
    batch, groups, channels, state, length = 1, 2, 3, 4, 5
    merged = groups * channels
    u = torch.randn(batch, merged, length, requires_grad=True)
    delta = torch.randn(batch, merged, length, requires_grad=True)
    a = -torch.rand(merged, state, requires_grad=True)
    b = torch.randn(batch, groups, state, length, requires_grad=True)
    c = torch.randn(batch, groups, state, length, requires_grad=True)
    d = torch.randn(merged, requires_grad=True)
    bias = torch.randn(merged, requires_grad=True)

    output = selective_scan_fn(u, delta, a, b, c, d, bias, backend="torch")
    assert output.shape == u.shape
    assert torch.isfinite(output).all()
    output.sum().backward()
    assert u.grad is not None
