"""Selective-scan backends

"""

from __future__ import annotations

import torch


def _try_import(name: str):
    try:
        mod = __import__(name, fromlist=[""])
        return True, mod
    except ImportError:
        return False, None


_WITH_OFLEX, _mod_oflex = _try_import("selective_scan_cuda_oflex")
_WITH_MAMBA, _mod_mamba = _try_import("selective_scan_cuda")

WITH_SELECTIVESCAN_CORE = False

WITH_SELECTIVESCAN_OFLEX = _WITH_OFLEX
WITH_SELECTIVESCAN_MAMBA = _WITH_MAMBA


def available_backends() -> tuple[str, ...]:
    """Return the selective-scan backends available in this environment."""
    backends = ["torch"]
    if _WITH_OFLEX:
        backends.insert(0, "oflex")
    if _WITH_MAMBA:
        backends.insert(0 if not _WITH_OFLEX else 1, "mamba")
    return tuple(backends)


def selective_scan_torch(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    delta_softplus: bool = True,
    oflex: bool = True,
) -> torch.Tensor:
    """Differentiable reference implementation for CPU tests and debugging."""
    dtype_in = u.dtype
    batch, groups, state_dim, length = B.shape
    merged_channels = u.shape[1]
    channels_per_group = merged_channels // groups

    if u.shape != (batch, merged_channels, length):
        raise ValueError("Unexpected selective-scan input shape.")
    if delta.shape != u.shape:
        raise ValueError("delta must have the same shape as u.")
    if A.shape != (merged_channels, state_dim) or C.shape != B.shape:
        raise ValueError("A, B, and C have incompatible selective-scan shapes.")

    if delta_bias is not None:
        delta = delta + delta_bias[..., None]
    if delta_softplus:
        delta = torch.nn.functional.softplus(delta)

    u_f, delta_f, A_f, B_f, C_f = (
        u.float(),
        delta.float(),
        A.float(),
        B.float(),
        C.float(),
    )
    B_f = (
        B_f.reshape(batch, groups, 1, state_dim, length)
        .expand(-1, -1, channels_per_group, -1, -1)
        .reshape(batch, merged_channels, state_dim, length)
    )
    C_f = (
        C_f.reshape(batch, groups, 1, state_dim, length)
        .expand(-1, -1, channels_per_group, -1, -1)
        .reshape(batch, merged_channels, state_dim, length)
    )

    delta_a = torch.exp(torch.einsum("bdl,dn->bdln", delta_f, A_f))
    delta_b_u = torch.einsum("bdl,bdnl,bdl->bdln", delta_f, B_f, u_f)
    state = A_f.new_zeros((batch, merged_channels, state_dim))
    outputs = []
    for index in range(length):
        state = delta_a[:, :, index] * state + delta_b_u[:, :, index]
        outputs.append(torch.einsum("bdn,bdn->bd", state, C_f[:, :, :, index]))
    output = torch.stack(outputs, dim=2)
    if D is not None:
        output = output + u_f * D.float().unsqueeze(-1)
    return output if oflex else output.to(dtype=dtype_in)


class SelectiveScanCuda(torch.autograd.Function):

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, u, delta, A, B, C, D=None, delta_bias=None,
                delta_softplus=False, oflex=True, backend=None):
        ctx.delta_softplus = delta_softplus

        if backend is None:
            if _WITH_OFLEX:
                backend = "oflex"
            elif _WITH_MAMBA:
                backend = "mamba"
            else:
                raise RuntimeError("No selective scan CUDA backend available.")

        ctx.backend = backend

        if backend == "oflex":
            out, x, *_rest = _mod_oflex.fwd(
                u, delta, A, B, C, D, delta_bias, delta_softplus, 1, oflex
            )
        elif backend == "mamba":
            out, x, *_rest = _mod_mamba.fwd(
                u, delta, A, B, C, D, None, delta_bias, delta_softplus
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

        ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
        return out

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, dout, *args):
        u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
        backend = ctx.backend

        if dout.stride(-1) != 1:
            dout = dout.contiguous()

        if backend == "oflex":
            du, ddelta, dA, dB, dC, dD, ddelta_bias, *_rest = _mod_oflex.bwd(
                u, delta, A, B, C, D, delta_bias, dout, x, ctx.delta_softplus, 1
            )
        elif backend == "mamba":
            du, ddelta, dA, dB, dC, dD, ddelta_bias, *_rest = _mod_mamba.bwd(
                u, delta, A, B, C, D, None, delta_bias, dout, x, None, None,
                ctx.delta_softplus, False
            )
        else:
            raise ValueError(f"Unknown backend for backward: {backend}")

        return du, ddelta, dA, dB, dC, dD, ddelta_bias, None, None, None


def selective_scan_fn(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor = None,
    delta_bias: torch.Tensor = None,
    delta_softplus: bool = True,
    oflex: bool = True,
    backend: str = None,
):
    """
    Args:
        u: (B, K * C, L)
        delta: (B, K * C, L)
        A: (K * C, N)
        B: (B, K, N, L)
        C: (B, K, N, L)
        D: (K * C)
        delta_bias: (K * C) delta
        delta_softplus
        oflex
        backend

    Returns:
        (B, K * C, L) SSM
    """
    if backend == "torch" or not u.is_cuda or not (_WITH_OFLEX or _WITH_MAMBA):
        return selective_scan_torch(
            u, delta, A, B, C, D, delta_bias, delta_softplus, oflex
        )
    if backend == "oflex" and not _WITH_OFLEX:
        raise RuntimeError("The selective_scan_cuda_oflex backend is not installed.")
    if backend == "mamba" and not _WITH_MAMBA:
        raise RuntimeError("The mamba-ssm selective_scan_cuda backend is not installed.")
    if backend not in {None, "oflex", "mamba"}:
        raise ValueError(f"Unknown selective-scan backend: {backend!r}")
    return SelectiveScanCuda.apply(
        u, delta, A, B, C, D, delta_bias, delta_softplus, oflex, backend
    )


def flops_selective_scan_fn(B=1, L=256, D=768, N=16, with_D=True, with_Z=False, with_complex=False):
    assert not with_complex
    flops = 9 * B * L * D * N
    if with_D:
        flops += B * D * L
    if with_Z:
        flops += B * D * L
    return flops


if __name__ == "__main__":
    def params(B, K, C, N, L, device=torch.device("cuda"), itype=torch.float):
        As = (-0.5 * torch.rand(K * C, N, device=device, dtype=torch.float32)).requires_grad_()
        Bs = torch.randn((B, K, N, L), device=device, dtype=itype).requires_grad_()
        Cs = torch.randn((B, K, N, L), device=device, dtype=itype).requires_grad_()
        Ds = torch.randn((K * C), device=device, dtype=torch.float32).requires_grad_()
        u = torch.randn((B, K * C, L), device=device, dtype=itype).requires_grad_()
        delta = (0.5 * torch.rand((B, K * C, L), device=device, dtype=itype)).requires_grad_()
        delta_bias = (0.5 * torch.rand((K * C), device=device, dtype=torch.float32)).requires_grad_()
        return u, delta, As, Bs, Cs, Ds, delta_bias

    def bench(func, xs, warmup=30, ntimes=20):
        import time
        torch.cuda.synchronize()
        for _ in range(warmup):
            for x in xs:
                func(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(ntimes):
            for x in xs:
                func(x)
        torch.cuda.synchronize()
        return (time.time() - t0) / ntimes

    def check():
        u, delta, As, Bs, Cs, Ds, delta_bias = params(1, 4, 16, 8, 512, itype=torch.float16)
        u1, delta1, As1, Bs1, Cs1, Ds1, delta_bias1 = [
            x.clone().detach().requires_grad_() for x in [u, delta, As, Bs, Cs, Ds, delta_bias]
        ]

        if _WITH_OFLEX and _WITH_MAMBA:
            out_oflex = selective_scan_fn(u1, delta1, As1, Bs1, Cs1, Ds1, delta_bias1, True, backend="oflex")
            out_mamba = selective_scan_fn(u, delta, As, Bs, Cs, Ds, delta_bias, True, backend="mamba")
            print(f"  oflex vs mamba max diff: {(out_oflex - out_mamba).abs().max():.6e}")

            out_oflex.sum().backward()
            out_mamba.sum().backward()
            for x, y in zip([u, As, Bs, Cs, Ds, delta, delta_bias],
                            [u1, As1, Bs1, Cs1, Ds1, delta1, delta_bias1]):
                print(f"  grad diff: {(x.grad - y.grad).abs().max():.6e}")

        u, delta, As, Bs, Cs, Ds, delta_bias = params(128, 4, 96, 8, 56 * 56)
        print(f"\n  Benchmarks (B=128, H*W={56*56}, C=96, N=8):")
        if _WITH_OFLEX:
            t = bench(lambda x: selective_scan_fn(x[0], x[1], x[2], x[3], x[4], x[5], x[6], True, backend="oflex"),
                      [(u, delta, As, Bs, Cs, Ds, delta_bias)])
            print(f"    oflex: {t*1000:.2f} ms")
        if _WITH_MAMBA:
            t = bench(lambda x: selective_scan_fn(x[0], x[1], x[2], x[3], x[4], x[5], x[6], True, backend="mamba"),
                      [(u, delta, As, Bs, Cs, Ds, delta_bias)])
            print(f"    mamba: {t*1000:.2f} ms")

    print(f"SelectiveScan CUDA backends:")
    print(f"  oflex: {'✓' if _WITH_OFLEX else '✗'}")
    print(f"  mamba: {'✓' if _WITH_MAMBA else '✗'}")
    check()
