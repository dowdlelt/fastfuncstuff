"""Cost functions for image matching.

Implements the INCOR (incomplete correlation) framework from AFNI's
thd_incorrelate.c. The key optimization: the correlation is split into
a fixed part (outside the current patch) and a variable part (inside).
Only the variable part needs recomputation during optimization.

Supported cost functions:
  - Clipped Pearson correlation (default in 3dQwarp)
  - Pure Pearson correlation
  - LPA: Local Pearson Absolute correlation (Gaussian-weighted neighborhoods)
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.utils import accum_dtype, cpu_if_mps, replicate_pad_3d, to_linalg_f64

try:
    from .newton_triton import moments_triton, newton_rows_triton, statistics_triton
except Exception:  # pragma: no cover - Triton is optional and CUDA-only
    moments_triton = newton_rows_triton = statistics_triton = None


def pearson_correlation(base: Tensor, source: Tensor, weight: Tensor | None = None) -> Tensor:
    """Compute weighted Pearson correlation between two images.

    Args:
        base: (N,) base image values.
        source: (N,) source image values (warped).
        weight: (N,) optional weight values. If None, uniform weights.

    Returns:
        Scalar correlation value (higher = better match).
    """
    if weight is not None:
        w = weight
        wsum = w.sum()
        if wsum <= 0:
            return torch.tensor(0.0, device=base.device)
    else:
        w = torch.ones_like(base)
        wsum = torch.tensor(float(base.numel()), device=base.device)

    bm = (w * base).sum() / wsum
    sm = (w * source).sum() / wsum
    bd = base - bm
    sd = source - sm
    bb = (w * bd * bd).sum()
    ss = (w * sd * sd).sum()
    bs = (w * bd * sd).sum()

    denom = torch.sqrt(bb * ss)
    if denom < 1e-10:
        return torch.tensor(0.0, device=base.device)

    return bs / denom


def _rankify(x: Tensor) -> Tensor:
    """Fractional ranks of ``x`` (ties averaged), as float."""
    n = x.numel()
    order = x.argsort()
    ranks = torch.empty(n, dtype=x.dtype, device=x.device)
    ranks[order] = torch.arange(n, dtype=x.dtype, device=x.device)

    # Average the ranks within each run of equal values, so that a volume with
    # large flat regions (a zeroed background, a mask edge) does not get an
    # arbitrary ordering imposed on its ties.
    xs = x[order]
    new_run = torch.ones(n, dtype=torch.bool, device=x.device)
    new_run[1:] = xs[1:] != xs[:-1]
    group = new_run.cumsum(0) - 1
    ng = int(group[-1].item()) + 1 if n else 0
    sums = torch.zeros(ng, dtype=x.dtype, device=x.device).index_add_(
        0, group, torch.arange(n, dtype=x.dtype, device=x.device)
    )
    counts = torch.zeros(ng, dtype=x.dtype, device=x.device).index_add_(
        0, group, torch.ones(n, dtype=x.dtype, device=x.device)
    )
    return (sums / counts)[group][ranks.long()]


def spearman_correlation(base: Tensor, source: Tensor) -> Tensor:
    """Spearman (rank-order) correlation (AFNI ``sp`` / THD_spearman_corr_nd).

    Unweighted by construction — AFNI marks ``sp`` as a no-weight method, since
    ranking discards the magnitudes a weight would modulate.
    """
    b = to_linalg_f64(base.reshape(-1))
    s = to_linalg_f64(source.reshape(-1))
    n = max(1, b.numel())
    # Ranks run to N (millions of voxels), and the correlation sums their
    # squares — in float32 that overflows to inf and the correlation collapses
    # to 0. Rank in float64 and rescale to [0, 1] before correlating.
    return pearson_correlation(_rankify(b) / n, _rankify(s) / n).float().to(base.device)


def clipped_pearson_correlation(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None = None,
    base_clip: tuple[float, float] | None = None,
    source_clip: tuple[float, float] | None = None,
) -> Tensor:
    """Compute clipped Pearson correlation."""
    if base_clip is None:
        base_clip = _auto_clip(base, weight)
    if source_clip is None:
        source_clip = _auto_clip(source, weight)

    bc = base.clamp(base_clip[0], base_clip[1])
    sc = source.clamp(source_clip[0], source_clip[1])
    return pearson_correlation(bc, sc, weight)


def _auto_clip(data: Tensor, weight: Tensor | None = None) -> tuple[float, float]:
    """Compute automatic clip range (matching AFNI's INCOR_2Dhist_xyclip)."""
    if weight is not None:
        mask = weight > 0
        d = data[mask]
    else:
        d = data

    if d.numel() < 10:
        return (float(d.min()), float(d.max()))

    sorted_d, _ = d.sort()
    n = sorted_d.numel()
    i_lo = max(0, int(0.01 * n))
    i_hi = min(n - 1, int(0.99 * n))
    return (float(sorted_d[i_lo]), float(sorted_d[i_hi]))


def incor_clipate(data: Tensor, weight: Tensor | None = None) -> tuple[float, float, float, float]:
    """AFNI's pearclp clip (``INCOR_clipate``): ``(cbot, ctop, dbot, dtop)``.

    ``cbot`` is ``THD_cliplevel(0.321)`` and ``ctop`` the 0.987 quantile capped at
    6.543 * cbot, both over the masked voxels. A value beyond a clip is replaced
    not by the clip itself but slightly past it -- ``dbot = cbot - min(5% of the
    range, half the gap to the minimum)``, likewise above -- and the voxel's weight
    is divided by 1 + the number of its clipped coordinates (see
    :func:`apply_incor_clip`). ffs's own pearclp (:func:`_auto_clip`) clamps at the
    1st/99th percentiles with full weight.
    """
    from .weight import _thd_cliplevel

    d = data[weight > 0] if weight is not None else data.reshape(-1)
    if d.numel() < 10:
        lo, hi = float(d.min()), float(d.max())
        return lo, hi, lo, hi
    cbot = _thd_cliplevel(d, 0.321)
    # mri_quantile over everything in the mask, its zeros included
    order = d.to(cpu_if_mps(d.device, "weight_image")).float().sort().values
    at = 0.987 * order.numel()
    i = min(int(at), order.numel() - 2)
    ctop = float(order[i] + (at - i) * (order[i + 1] - order[i]))
    if cbot > 0:
        ctop = min(ctop, 6.543 * cbot)
    dmin, dmax = float(d.min()), float(d.max())
    if not ctop > cbot:
        return dmin, dmax, dmin, dmax
    rng = ctop - cbot
    dbot = cbot - min(0.05 * rng, 0.5 * max(cbot - dmin, 0.0))
    dtop = ctop + min(0.05 * rng, 0.5 * max(dmax - ctop, 0.0))
    return cbot, ctop, dbot, dtop


def apply_incor_clip(x: Tensor, clip: tuple[float, ...] | None) -> tuple[Tensor, Tensor | None]:
    """Clip ``x`` by a 2-tuple (ffs: clamp) or a 4-tuple from :func:`incor_clipate`
    (AFNI: replace beyond the clip). Returns the values and, for the 4-tuple, a
    0/1 tensor marking the replaced voxels (None otherwise)."""
    if not clip:
        return x, None
    if len(clip) == 2:
        return x.clamp(clip[0], clip[1]), None
    cbot, ctop, dbot, dtop = clip
    lo, hi = x <= cbot, x >= ctop  # on the limit counts: on integer images, a whole grey level
    out = torch.where(lo, torch.full_like(x, dbot), torch.where(hi, torch.full_like(x, dtop), x))
    return out, (lo | hi).to(x.dtype)


def _clip_weight(w: Tensor, nb: Tensor | None, ns: Tensor | None) -> Tensor:
    """AFNI's down-weighting of clipped voxels: weight / (1 + clipped coordinates)."""
    if nb is None and ns is None:
        return w
    n = (nb if nb is not None else 0) + (ns if ns is not None else 0)
    return w / (1.0 + n)


# ---------------------------------------------------------------------------
# LPA: Local Pearson Absolute correlation
# ---------------------------------------------------------------------------


def _gauss_kernel_1d(sigma: float, device: torch.device) -> Tensor:
    """Create a 1D Gaussian kernel."""
    radius = int(3.0 * sigma + 0.5)
    if radius < 1:
        radius = 1
    x = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _box_kernel_1d(radius: int, device: torch.device) -> Tensor:
    """Create a 1D box (uniform) kernel with half-width ``radius``.

    Returns a normalized kernel of length ``2*radius + 1`` where every
    element has the same weight.  When applied separably along each axis
    this gives uniform weighting inside a cube of side ``2*radius + 1``.
    """
    if radius < 1:
        radius = 1
    size = 2 * radius + 1
    return torch.ones(size, dtype=torch.float32, device=device) / size


def _afni_fir_kernel_1d(sigma: float, device: torch.device) -> Tensor:
    """AFNI's FIR Gaussian (``fir_gaussian_load``): each tap is the Gaussian integrated
    over its voxel, cut at 2.5 sigma where ours samples it out to 3."""
    radius = max(1, math.ceil(2.5 * sigma))
    sub = torch.arange(-11, 12, dtype=torch.float64) / 22.0
    x = torch.arange(-radius, radius + 1, dtype=torch.float64)[:, None] + sub
    ends = torch.ones(23, dtype=torch.float64)
    ends[[0, -1]] = 0.5  # trapezoid
    k = (torch.exp(-0.5 * (x / sigma) ** 2) * ends).sum(1)
    return (k / k.sum()).to(device=device, dtype=torch.float32)


def _make_kernel_1d(
    kernel_type: str,
    param: float,
    device: torch.device,
) -> Tensor:
    """Create a 1D kernel from a type string and parameter.

    Args:
        kernel_type: ``"gauss"`` or ``"afni"`` (param=sigma), or ``"box"`` (param=radius).
        param: Sigma for Gaussian, half-width radius for box.
        device: Torch device.
    """
    if kernel_type == "box":
        return _box_kernel_1d(int(round(param)), device)
    if kernel_type == "afni":
        return _afni_fir_kernel_1d(param, device)
    return _gauss_kernel_1d(param, device)


def auto_box_radius(n_voxels_target: int = 500) -> int:
    """Compute box kernel half-width that gives ~n_voxels_target in a cube.

    The cube has side ``2*r + 1`` and ``(2*r+1)^3`` voxels.  We solve for
    the smallest ``r`` where ``(2*r+1)^3 >= n_voxels_target``.
    """
    side = round(n_voxels_target ** (1.0 / 3.0))
    if side % 2 == 0:
        side += 1  # ensure odd
    r = side // 2
    return max(r, 1)


class _ClampedCorrelate1d(torch.autograd.Function):
    """1-D correlation along one axis of a (1, G, D, H, W) CPU volume, edges replicated.

    The same arithmetic as the replicate-pad + window-sum path, accumulated in double by
    :func:`numba_kernels.correlate1d_cpu` instead of an unfold + matmul. Measured at
    193x229x193 with a 25-tap Gaussian: ~40 ms against 1108 ms for a 3-axis pass. The backward is the
    reason this is a Function at all: autograd through unfold + matmul materialises a
    K-wide window gradient and scatter-adds it back (2.5 s per 3-axis pass), whereas the
    adjoint of a clamped correlation is just the flipped correlation over a zero-padded
    gradient with the overhang folded onto the two edge samples.
    """

    @staticmethod
    def forward(ctx, vol: Tensor, kernel: Tensor, axis: int) -> Tensor:
        weights = kernel.detach().to(torch.float64).numpy()
        ctx.weights, ctx.axis = weights, axis
        from .numba_kernels import correlate1d_cpu

        arr = vol.detach()[0].contiguous().numpy()
        return torch.from_numpy(correlate1d_cpu(arr, weights, axis - 2, False))[None]

    @staticmethod
    def backward(ctx, *grad_outputs: Tensor):
        (grad,) = grad_outputs
        return _clamped_correlate_adjoint(grad, ctx.weights, ctx.axis), None, None


class _Smooth3dCPU(torch.autograd.Function):
    """The three axes of :func:`_separable_smooth_3d` on a (1, G, D, H, W) CPU volume."""

    @staticmethod
    def forward(ctx, vol: Tensor, sigmas: tuple[float, float, float], kernel_type: str) -> Tensor:
        from .volume_cpu import smooth3d_cpu

        ctx.sigmas, ctx.kernel_type = sigmas, kernel_type
        kernels = [
            _make_kernel_1d(kernel_type, s, vol.device).to(torch.float64).numpy()
            if n > 1 and s > 0
            else None
            for n, s in zip(vol.shape[2:], sigmas, strict=True)
        ]
        groups = vol.detach()[0].contiguous().numpy()
        out = torch.empty_like(vol).numpy()
        for g, o in zip(groups, out[0], strict=True):
            smooth3d_cpu(g, kernels, o)
        return torch.from_numpy(out)

    @staticmethod
    def backward(ctx, *grad_outputs: Tensor):
        (grad,) = grad_outputs
        return _separable_smooth_3d_adjoint_cpu(grad, ctx.sigmas, ctx.kernel_type), None, None


def _fused_on_cpu(*volumes: Tensor) -> bool:
    """Whether :mod:`volume_cpu` can stand in for the torch expression of these volumes."""
    v = volumes[0]
    return (
        v.device.type == "cpu"
        and v.dtype in (torch.float32, torch.float64)
        and all(u.ndim == 3 and u.dtype == v.dtype for u in volumes)
        and not (torch.is_grad_enabled() and any(u.requires_grad for u in volumes))
        and not torch.compiler.is_compiling()
    )


def _clamped_correlate_adjoint(grad: Tensor, weights, axis: int) -> Tensor:
    """Adjoint of :class:`_ClampedCorrelate1d` along ``axis`` of a (1, G, D, H, W) tensor:
    the flipped correlation of the zero-padded gradient, with the overhang that fell on
    the replicated pad folded back onto the two edge samples."""
    import numpy as np

    from .numba_kernels import correlate1d_cpu

    axis = axis - 1  # in the (G, D, H, W) array
    r = weights.shape[0] // 2
    g = grad.detach()[0].contiguous().numpy()
    n = g.shape[axis]
    pad = [(0, 0)] * g.ndim
    pad[axis] = (r, r)
    full_t = torch.from_numpy(correlate1d_cpu(np.pad(g, pad), weights[::-1].copy(), axis - 1, True))
    out = full_t.narrow(axis, r, n).clone()
    if r:
        out.narrow(axis, 0, 1).add_(full_t.narrow(axis, 0, r).sum(axis, keepdim=True))
        out.narrow(axis, n - 1, 1).add_(full_t.narrow(axis, n + r, r).sum(axis, keepdim=True))
    return out[None]


def _conv1d_along_axis(vol: Tensor, kernel: Tensor, axis: int, n_groups: int) -> Tensor:
    """One separable pass: convolve ``vol`` (1, G, D, H, W) along ``axis`` with a symmetric
    odd-length ``kernel``.

    Replicate-padded on that axis alone, so a blur radius wider than the extent
    still applies.

    Two implementations, and which one is right turns on the same thing as the
    grid_sample lane split: what the CPU kernel has to thread over. A grouped
    conv3d threads over the groups, so with several it is the fast path and with
    exactly one it leaves the cores idle -- and then falls off a cache cliff
    once the volume passes a few MB, where it measured 8-10x slower than a
    strided-window matmul over the same points (60x220x220, K=9: 30 ms against
    3 ms). The matmul path is the loser as soon as there IS a group dimension,
    so the single-group test is the whole dispatch.

    CUDA takes the one-pass Triton kernel, or under autograd the grouped conv.
    """
    radius = kernel.shape[0] // 2

    if vol.device.type == "cuda" and not torch.compiler.is_compiling():
        # One read and one write per axis; the conv pads a copy of the volume first (3-4x).
        from fastfuncstuff.stats.smooth3d import fused_blur

        fused = fused_blur(vol)
        if fused is not None:
            return fused(vol, kernel, axis, edge="replicate")

    if (
        vol.device.type == "cpu"
        and vol.dtype in (torch.float32, torch.float64)
        and not torch.compiler.is_compiling()
    ):
        return _ClampedCorrelate1d.apply(vol, kernel, axis)

    if vol.device.type == "cpu" and n_groups == 1:
        # Convolve along the outermost spatial axis, permuting to get there:
        # unfold's window dim then strides over whole planes, which matmul reads
        # as a strided gemv rather than materialising the K-fold window stack.
        # The permute copies one volume; the conv it replaces is worth many.
        moved = vol.movedim(axis, 2).contiguous() if axis != 2 else vol
        padded = F.pad(moved, (0, 0, 0, 0, radius, radius), mode="replicate")
        out = torch.matmul(padded.unfold(2, kernel.shape[0], 1), kernel)
        return out.movedim(2, axis) if axis != 2 else out

    if (
        vol.device.type == "mps"
        and vol.dtype == torch.float32
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and (vol.requires_grad or kernel.requires_grad))
    ):
        from ..metal_kernels import blur_metal

        return blur_metal(vol, kernel, axis)

    if vol.device.type == "mps":
        # Metal's 3-D conv with 1-D kernels (1x1xK / 1xKx1 / Kx1x1) is ~14x slower
        # than 1-D conv1d (104.9 ms vs 7.6 ms on 3x179x210x179, torch 2.14 M4 Max),
        # and 1-D replicate pad avoids Metal's 5-D depth-pad bug at H*W >= 2**16.
        mv = vol if axis == 4 else vol.movedim(axis, -1).contiguous()
        lead = mv.shape[:-1]
        length = mv.shape[-1]
        padded = F.pad(mv.reshape(-1, 1, length), (radius, radius), mode="replicate")
        out = F.conv1d(padded, kernel.to(vol.dtype).reshape(1, 1, -1))
        out = out.reshape(*lead, length)
        return out if axis == 4 else out.movedim(-1, axis)

    pad = [0, 0, 0, 0, 0, 0]
    pad[(4 - axis) * 2] = radius
    pad[(4 - axis) * 2 + 1] = radius
    shape = [1, 1, 1, 1, 1]
    shape[axis] = kernel.shape[0]
    k = kernel.reshape(shape).expand(n_groups, 1, *shape[2:])
    return F.conv3d(replicate_pad_3d(vol, tuple(pad)), k, groups=n_groups)


def _separable_smooth_3d(
    vol: Tensor,
    sigma: float | tuple[float, float, float],
    kernel_type: str = "gauss",
) -> Tensor:
    """Apply 3D smoothing using separable convolution.

    Args:
        vol: (N, C, D, H, W) or (D, H, W) volume.
        sigma: Kernel parameter — Gaussian sigma or box radius, in voxels. A
            3-tuple gives a per-axis ``(z, y, x)`` extent, which is how a
            physical (mm) smoothing width is expressed on an anisotropic grid.
        kernel_type: ``"gauss"`` or ``"box"``.

    Returns:
        Smoothed volume, same shape as input.
    """
    squeeze = vol.ndim == 3
    if squeeze:
        vol = vol[None, None]

    if vol.ndim != 5:
        raise ValueError(f"expected a 3-D or 5-D volume, got shape {tuple(vol.shape)}")

    # Treat every batch/channel plane as an independent convolution group. This
    # preserves the scalar-volume result while allowing vector fields and banks of
    # local-statistic moments to share one padding and convolution launch per axis.
    n_batch, n_chan, nz, ny, nx = vol.shape
    n_groups = n_batch * n_chan
    vol = vol.reshape(1, n_groups, nz, ny, nx)

    sigmas = (sigma, sigma, sigma) if isinstance(sigma, (int, float)) else sigma
    if (
        vol.device.type == "cpu"
        and vol.dtype in (torch.float32, torch.float64)
        and not torch.compiler.is_compiling()
    ):
        vol = _Smooth3dCPU.apply(vol, tuple(sigmas), kernel_type)  # type: ignore[assignment]
        sigmas = (0.0, 0.0, 0.0)

    for axis, axis_sigma in zip((2, 3, 4), sigmas, strict=True):
        # A zero extent is the identity on that axis. Bug of record: a 0.31x0.31x0.8
        # GRE base decimated to 0.8 mm asked for sigma 0 along z, and the Gaussian
        # kernel exp(-(x/0)^2) came back NaN, so allineate saw an all-NaN base.
        if vol.shape[axis] > 1 and axis_sigma > 0:
            kernel = _make_kernel_1d(kernel_type, axis_sigma, vol.device)
            vol = _conv1d_along_axis(vol, kernel, axis, n_groups)

    vol = vol.reshape(n_batch, n_chan, nz, ny, nx)

    if squeeze:
        vol = vol[0, 0]
    return vol


def _separable_smooth_3d_adjoint_cpu(
    vol: Tensor, sigma: float | tuple[float, float, float], kernel_type: str = "gauss"
) -> Tensor:
    """Adjoint of :func:`_separable_smooth_3d` on a CPU (1, G, D, H, W) volume: the
    per-axis adjoints applied in reverse order, with the same axes skipped."""
    sigmas = (sigma, sigma, sigma) if isinstance(sigma, (int, float)) else sigma
    for axis, axis_sigma in reversed(list(zip((2, 3, 4), sigmas, strict=True))):
        if vol.shape[axis] > 1 and axis_sigma > 0:
            kernel = _make_kernel_1d(kernel_type, axis_sigma, vol.device)
            vol = _clamped_correlate_adjoint(vol, kernel.to(torch.float64).numpy(), axis)
    return vol


_LOCAL_CORR_MODES = {"lpa": 0, "cc": 1}


class LocalCorrelationCPU(torch.autograd.Function):
    """Weighted local-correlation cost of two CPU float32 images, with its gradient.

    ``mode`` ``"lpa"`` is ``-_packed_lpa_correlation`` (mean |local Pearson r|) and
    ``"cc"`` is formwarp's ``_local_cc_cost`` (mean local r^2); both are built from the
    same six filtered moments. Autograd through the torch versions records ~30
    full-volume elementwise ops forward and replays ~40 backward. Here the moments are
    one pass, the per-voxel correlation and its five derivatives with respect to the
    filtered moments another, then the adjoint filters and one pass to combine them
    into d/da and d/db -- the analytic chain rule of the same formulas. ``smoothed_weight``
    is the filtered weight, which is constant while the images move, so a caller
    iterating with one weight can filter it once.

    Per-voxel arithmetic follows the torch op order in float32; the sums are in double.
    """

    @staticmethod
    def forward(
        ctx,
        a: Tensor,
        b: Tensor,
        weight: Tensor,
        smoothed_weight: Tensor | None,
        sigma: float,
        kernel_type: str,
        mode: str,
    ) -> Tensor:
        from .numba_kernels import local_corr_cpu, moments5_cpu

        a_np, b_np, w_np = (t.detach().contiguous().numpy() for t in (a, b, weight))
        moments = torch.from_numpy(moments5_cpu(a_np, b_np, w_np))[None]
        smoothed = _separable_smooth_3d(moments, sigma, kernel_type=kernel_type)[0].numpy()
        if smoothed_weight is None:
            smoothed_weight = _separable_smooth_3d(weight.detach(), sigma, kernel_type=kernel_type)
        s0 = smoothed_weight.detach().contiguous().numpy()
        want_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        total, wsum, grads = local_corr_cpu(s0, smoothed, w_np, _LOCAL_CORR_MODES[mode], want_grad)
        denom = max(wsum, 1e-10 if mode == "lpa" else 1e-6)
        if want_grad:
            ctx.save_for_backward(a.detach(), b.detach(), weight.detach())
            ctx.grads = grads
            ctx.denom, ctx.sigma, ctx.kernel_type = denom, sigma, kernel_type
        return torch.tensor(-total / denom, dtype=a.dtype)

    @staticmethod
    def backward(ctx, *grad_outputs: Tensor):
        from .numba_kernels import combine_local_corr_grad_cpu

        (gout,) = grad_outputs
        a, b, w = ctx.saved_tensors
        h = _separable_smooth_3d_adjoint_cpu(
            torch.from_numpy(ctx.grads)[None], ctx.sigma, ctx.kernel_type
        )[0].numpy()
        scale = -float(gout) / ctx.denom
        ga, gb = combine_local_corr_grad_cpu(a.numpy(), b.numpy(), w.numpy(), h, scale)
        return torch.from_numpy(ga), torch.from_numpy(gb), None, None, None, None, None


def _filter_moment_bank(
    moments: tuple[Tensor, ...],
    sigma: float | tuple[float, float, float],
    kernel_type: str,
) -> tuple[Tensor, ...]:
    """Smooth several same-shape volumes, batched or not according to the device.

    One grouped convolution is the right shape for CUDA, which would otherwise launch
    three tiny kernels per moment and be bound by the launches: at 256x300x256 the
    six-moment bank costs 23 ms batched against 58 ms one at a time, and the saving is
    larger again in the backward, where each separate pass also drags its own
    ``replication_pad3d_backward`` (440 ms -> 90 ms for cost plus gradient).

    On CPU it is the opposite, and for the reason ``_conv1d_along_axis`` already
    documents: its strided-gemv path only applies with a single group, so batching
    forfeits it and falls back to grouped conv3d. Measured at 128x150x128, filtering
    the bank as one group of six costs 261 ms against 157 ms one at a time. Looping the
    gemv over slices of a batched pad does not recover it either (570 ms) -- the win is
    in the whole single-group call, not in the matmul alone.
    """
    if moments[0].device.type == "cpu":
        return tuple(_separable_smooth_3d(m, sigma, kernel_type=kernel_type) for m in moments)
    stacked = torch.stack(moments)[None]
    smoothed = _separable_smooth_3d(stacked, sigma, kernel_type=kernel_type)[0]
    return tuple(smoothed.unbind(0))


def _smoothed_weighted_moments_3d(
    x: Tensor,
    y: Tensor,
    weight: Tensor,
    sigma: float | tuple[float, float, float],
    kernel_type: str,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Filter the six weighted local-correlation moments as one channel bank."""
    sw, swx, swy, swxx, swyy, swxy = _filter_moment_bank(
        (weight, weight * x, weight * y, weight * x * x, weight * y * y, weight * x * y),
        sigma,
        kernel_type,
    )
    return sw, swx, swy, swxx, swyy, swxy


def _smoothed_weighted_fixed_moments_3d(
    fixed: Tensor,
    weight: Tensor,
    sigma: float | tuple[float, float, float],
    kernel_type: str,
) -> tuple[Tensor, Tensor, Tensor]:
    """Filter the three moments invariant while one image is repeatedly warped."""
    sw, swf, swff = _filter_moment_bank(
        (weight, weight * fixed, weight * fixed * fixed), sigma, kernel_type
    )
    return sw, swf, swff


def _smoothed_weighted_moments_3d_from_fixed(
    moving: Tensor,
    fixed: Tensor,
    weight: Tensor,
    sigma: float | tuple[float, float, float],
    kernel_type: str,
    fixed_moments: tuple[Tensor, Tensor, Tensor],
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Filter only moving-side/cross moments and combine with a fixed-side cache."""
    if _fused_on_cpu(moving, fixed, weight):
        from .volume_cpu import moving_moments_cpu

        products = moving_moments_cpu(moving, fixed, weight).unbind(0)
    else:
        products = (weight * moving, weight * moving * moving, weight * moving * fixed)
    smoothed = _filter_moment_bank(products, sigma, kernel_type)
    sw, swf, swff = fixed_moments
    return sw, smoothed[0], swf, smoothed[1], swff, smoothed[2]


def _local_pearson_from_moments(
    moments: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
) -> Tensor:
    """Build the local Pearson field from already-filtered weighted moments."""
    sw, swx, swy, swxx, swyy, swxy = moments
    sw = sw.clamp(min=1e-10)
    mx = swx / sw
    my = swy / sw
    vxx = (swxx / sw - mx * mx).clamp(min=1e-10)
    vyy = (swyy / sw - my * my).clamp(min=1e-10)
    vxy = swxy / sw - mx * my
    return vxy / (vxx * vyy).sqrt()


def _lpa_from_moments(
    moments: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    weight: Tensor | None,
) -> Tensor:
    if weight is not None and _fused_on_cpu(*moments, weight):
        from .volume_cpu import local_pearson_cpu

        return weight.new_tensor(local_pearson_cpu(moments, weight, signed=False))
    local_abs_corr = _local_pearson_from_moments(moments).abs()
    if weight is None:
        return local_abs_corr.mean()
    return (weight * local_abs_corr).sum() / weight.sum().clamp(min=1e-10)


def _lpc_from_moments(
    moments: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    weight: Tensor | None,
) -> Tensor:
    if weight is not None and _fused_on_cpu(*moments, weight):
        from .volume_cpu import local_pearson_cpu

        return weight.new_tensor(local_pearson_cpu(moments, weight, signed=True))
    local_corr = _local_pearson_from_moments(moments).clamp(-0.99, 0.99)
    z = torch.atanh(local_corr)
    z_weighted = z * z.abs()
    if weight is None:
        return -z_weighted.mean()
    return -(weight * z_weighted).sum() / weight.sum().clamp(min=1e-10)


def _packed_lpa_correlation(
    base: Tensor,
    source: Tensor,
    weight: Tensor,
    sigma: float,
    kernel_type: str,
) -> Tensor:
    moments = _smoothed_weighted_moments_3d(base, source, weight, sigma, kernel_type)
    return _lpa_from_moments(moments, weight)


def _packed_lpc_correlation(
    base: Tensor,
    source: Tensor,
    weight: Tensor,
    sigma: float,
    kernel_type: str,
) -> Tensor:
    moments = _smoothed_weighted_moments_3d(base, source, weight, sigma, kernel_type)
    return _lpc_from_moments(moments, weight)


def lpa_correlation(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None = None,
    sigma: float = 4.0,
    kernel_type: str = "gauss",
) -> Tensor:
    """Compute Local Pearson Absolute (LPA) correlation.

    For each voxel, computes the absolute Pearson correlation in a
    local neighborhood. The overall cost is the weighted mean of local
    absolute correlations.

    This is computed efficiently using separable convolutions:
      local_mean_x = smooth(w*x) / smooth(w)
      local_var_x  = smooth(w*x*x) / smooth(w) - local_mean_x^2
      local_cov_xy = smooth(w*x*y) / smooth(w) - local_mean_x * local_mean_y
      local_corr   = local_cov_xy / sqrt(local_var_x * local_var_y)

    Args:
        base: (nz, ny, nx) base image.
        source: (nz, ny, nx) source/warped image.
        weight: (nz, ny, nx) optional weight image.
        sigma: Kernel parameter — Gaussian sigma or box radius, in voxels.
        kernel_type: ``"gauss"`` (Gaussian weighting) or ``"box"``
            (uniform weighting, like AFNI's space-filling blocks).

    Returns:
        Scalar: mean absolute local correlation (higher = better).
    """
    if weight is None:
        w = torch.ones_like(base)
    else:
        w = weight

    x = base
    y = source

    def _sm(v: Tensor) -> Tensor:
        return _separable_smooth_3d(v, sigma, kernel_type=kernel_type)

    moments = (_sm(w), _sm(w * x), _sm(w * y), _sm(w * x * x), _sm(w * y * y), _sm(w * x * y))
    return _lpa_from_moments(moments, weight)


def lpc_correlation(
    base: Tensor,
    source: Tensor,
    weight: Tensor | None = None,
    sigma: float = 4.0,
    kernel_type: str = "gauss",
) -> Tensor:
    """Compute Local Pearson Correlation (LPC) for cross-modality alignment.

    Designed for non-similar contrast (e.g., EPI-to-anat) where local
    correlations are typically negative due to contrast inversion.

    Uses Fisher Z (atanh) + z*|z| weighting matching AFNI's aggregation.
    AFNI's lpc = mean(z*|z|) is minimized (more negative = better).
    We return -mean(z*|z|) so that higher = better in our convention.

    For similar-contrast alignment, use LPA instead.

    Args:
        base: (nz, ny, nx) base image.
        source: (nz, ny, nx) source/warped image.
        weight: (nz, ny, nx) optional weight image.
        sigma: Kernel parameter — Gaussian sigma or box radius, in voxels.
        kernel_type: ``"gauss"`` or ``"box"``.

    Returns:
        Scalar: -mean(z*|z|) (higher = better, matching our convention).
    """
    if weight is None:
        w = torch.ones_like(base)
    else:
        w = weight

    x = base
    y = source

    def _sm(v: Tensor) -> Tensor:
        return _separable_smooth_3d(v, sigma, kernel_type=kernel_type)

    moments = (_sm(w), _sm(w * x), _sm(w * y), _sm(w * x * x), _sm(w * y * y), _sm(w * x * y))
    return _lpc_from_moments(moments, weight)


def lpa_cost_patch(
    base_patch: Tensor,
    source_patch: Tensor,
    weight_patch: Tensor,
    sigma: float = 2.5,
    kernel_type: str = "gauss",
) -> Tensor:
    """LPA correlation on a single patch (3D). Returns scalar, differentiable."""
    return lpa_correlation(
        base_patch, source_patch, weight_patch, sigma=sigma, kernel_type=kernel_type
    )


# ---------------------------------------------------------------------------
# Batched LPA for GPU-parallel patch processing
# ---------------------------------------------------------------------------


def _batched_separable_smooth_3d(vol: Tensor, kernel: Tensor) -> Tensor:
    """Apply separable 3D Gaussian smoothing to batched volumes.

    Uses groups=B so all patches are convolved in a single kernel call per axis.

    Args:
        vol: (B, 1, D, H, W) batched volumes.
        kernel: 1D Gaussian kernel.

    Returns:
        Smoothed (B, 1, D, H, W).
    """
    B = vol.shape[0]

    # Reshape from (B, 1, D, H, W) to (1, B, D, H, W) for grouped conv
    vol = vol.permute(1, 0, 2, 3, 4)  # (1, B, D, H, W)

    for axis in (2, 3, 4):
        if vol.shape[axis] > 1:
            vol = _conv1d_along_axis(vol, kernel, axis, B)

    # Back to (B, 1, D, H, W)
    return vol.permute(1, 0, 2, 3, 4)


def batched_lpa_cost(
    base_patches: Tensor,
    source_patches: Tensor,
    weight_patches: Tensor,
    nzh: int,
    nyh: int,
    nxh: int,
    sigma: float = 4.0,
    kernel_type: str = "gauss",
) -> Tensor:
    """Compute LPA cost for B patches in parallel. Fully differentiable.

    Implements Local Pearson Absolute correlation using separable
    convolutions for local statistics computation.

    Fisher Z-transform (atanh) and z*|z| weighting match AFNI's aggregation.

    Args:
        base_patches: (B, V) base image patch data.
        source_patches: (B, V) warped source patch data.
        weight_patches: (B, V) weight data.
        nzh, nyh, nxh: Patch dimensions (V = nzh * nyh * nxh).
        sigma: Kernel parameter — Gaussian sigma or box radius, in voxels.
        kernel_type: ``"gauss"`` or ``"box"``.

    Returns:
        (B,) correlation values (higher = better match). Differentiable.
    """
    B = base_patches.shape[0]
    device = base_patches.device

    # Reshape flat patches to 3D: (B, 1, D, H, W)
    x = base_patches.reshape(B, 1, nzh, nyh, nxh)
    y = source_patches.reshape(B, 1, nzh, nyh, nxh)
    w = weight_patches.reshape(B, 1, nzh, nyh, nxh)

    # Build kernel once
    kernel = _make_kernel_1d(kernel_type, sigma, device)

    # Smoothed weighted statistics (6 convolutions, each batched)
    sw = _batched_separable_smooth_3d(w, kernel).clamp(min=1e-10)
    swx = _batched_separable_smooth_3d(w * x, kernel)
    swy = _batched_separable_smooth_3d(w * y, kernel)
    swxx = _batched_separable_smooth_3d(w * x * x, kernel)
    swyy = _batched_separable_smooth_3d(w * y * y, kernel)
    swxy = _batched_separable_smooth_3d(w * x * y, kernel)

    # Local means
    mx = swx / sw
    my = swy / sw

    # Local variances and covariance
    vxx = (swxx / sw - mx * mx).clamp(min=1e-10)
    vyy = (swyy / sw - my * my).clamp(min=1e-10)
    vxy = swxy / sw - mx * my

    # Local Pearson correlation, clamped for atanh stability
    local_corr = (vxy / (vxx * vyy).sqrt()).clamp(-0.99, 0.99)

    # Fisher Z-transform (atanh), matching AFNI
    z = torch.atanh(local_corr)

    # AFNI aggregation: weighted mean of z * |z| (emphasizes strong correlations)
    z_weighted = z * z.abs()

    # Average over spatial dims, weighted by w
    # Reshape to (B, V) for reduction
    z_flat = z_weighted.reshape(B, -1)
    w_flat = w.reshape(B, -1)

    # Weighted mean per patch → (B,)
    result = (w_flat * z_flat).sum(dim=1) / w_flat.sum(dim=1).clamp(min=1e-10)

    return result


# ---------------------------------------------------------------------------
# Incremental correlation (original serial version, kept for compatibility)
# ---------------------------------------------------------------------------


class IncrementalCorrelation:
    """Incremental correlation calculator matching AFNI's INCOR framework."""

    def __init__(self, method: str = "pearclp"):
        self.method = method
        self._n_fixed: int = 0
        self._sw_fixed: float = 0.0
        self._swx_fixed: float = 0.0
        self._swy_fixed: float = 0.0
        self._swxx_fixed: float = 0.0
        self._swyy_fixed: float = 0.0
        self._swxy_fixed: float = 0.0
        self._base_clip: tuple[float, float] | None = None
        self._source_clip: tuple[float, float] | None = None

    def set_clips(
        self,
        base_clip: tuple[float, float],
        source_clip: tuple[float, float],
    ) -> None:
        self._base_clip = base_clip
        self._source_clip = source_clip

    def add_fixed(self, base: Tensor, source: Tensor, weight: Tensor) -> None:
        mask = weight > 0
        if not mask.any():
            return

        w = weight[mask]
        x = base[mask]
        y = source[mask]

        if self._base_clip is not None:
            x = x.clamp(self._base_clip[0], self._base_clip[1])
        if self._source_clip is not None:
            y = y.clamp(self._source_clip[0], self._source_clip[1])

        self._n_fixed = int(mask.sum().item())
        self._sw_fixed = float(plinalg.stable_sum(w).item())
        self._swx_fixed = float(plinalg.stable_sum(w * x).item())
        self._swy_fixed = float(plinalg.stable_sum(w * y).item())
        self._swxx_fixed = float(plinalg.stable_sum(w * x * x).item())
        self._swyy_fixed = float(plinalg.stable_sum(w * y * y).item())
        self._swxy_fixed = float(plinalg.stable_sum(w * x * y).item())

    def evaluate(self, base_patch: Tensor, source_patch: Tensor, weight_patch: Tensor) -> float:
        mask = weight_patch > 0
        if not mask.any():
            return 0.0

        w = weight_patch[mask]
        x = base_patch[mask]
        y = source_patch[mask]

        if self._base_clip is not None:
            x = x.clamp(self._base_clip[0], self._base_clip[1])
        if self._source_clip is not None:
            y = y.clamp(self._source_clip[0], self._source_clip[1])

        sw = self._sw_fixed + float(plinalg.stable_sum(w).item())
        if sw <= 0:
            return 0.0

        swx = self._swx_fixed + float(plinalg.stable_sum(w * x).item())
        swy = self._swy_fixed + float(plinalg.stable_sum(w * y).item())
        swxx = self._swxx_fixed + float(plinalg.stable_sum(w * x * x).item())
        swyy = self._swyy_fixed + float(plinalg.stable_sum(w * y * y).item())
        swxy = self._swxy_fixed + float(plinalg.stable_sum(w * x * y).item())

        xbar = swx / sw
        ybar = swy / sw
        vxx = swxx / sw - xbar * xbar
        vyy = swyy / sw - ybar * ybar
        vxy = swxy / sw - xbar * ybar

        denom = vxx * vyy
        if denom <= 0:
            return 0.0

        return vxy / (denom**0.5)


# ---------------------------------------------------------------------------
# Batched GPU-native correlation for parallel patch processing
# ---------------------------------------------------------------------------


def _fused(*tensors: Tensor) -> bool:
    """Whether the fused CUDA sums serve these (B, V) patches: they carry no gradient."""
    return (
        moments_triton is not None
        and os.environ.get("FFS_INCOR_NO_TRITON") != "1"
        and all(t.device.type == "cuda" and t.dtype == torch.float32 for t in tensors)
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        and not torch.compiler.is_compiling()
    )


class BatchedIncrementalCorrelation:
    """Batched incremental correlation for B patches simultaneously.

    All computations stay on GPU as tensors (no .item() calls).
    The result is differentiable for autograd.
    """

    def __init__(
        self,
        method: str = "pearclp",
        base_clip: tuple[float, ...] | None = None,
        source_clip: tuple[float, ...] | None = None,
        fisher_z: bool = False,
    ):
        """A 4-tuple clip (from :func:`incor_clipate`) selects AFNI's replace-and-
        down-weight clipping; ``fisher_z`` returns atanh(r) as AFNI does for pearson
        and pearclp (it changes the cost's balance with the penalty by 1/(1-r^2))."""
        self.method = method
        self.base_clip = base_clip
        self.source_clip = source_clip
        self.fisher_z = fisher_z

        self._sw_fixed: Tensor | None = None
        self._swx_fixed: Tensor | None = None
        self._swy_fixed: Tensor | None = None
        self._swxx_fixed: Tensor | None = None
        self._swyy_fixed: Tensor | None = None
        self._swxy_fixed: Tensor | None = None
        self._fixed: Tensor | None = None  # the six above, (B, 6), on the fused route

    def precompute_fixed_parts(
        self,
        base: Tensor,
        warped_source: Tensor,
        weight: Tensor,
        patch_slices: list[tuple[int, int, int, int, int, int]],
        base_patches: Tensor | None = None,
        weight_patches: Tensor | None = None,
        source_patches: Tensor | None = None,
    ) -> None:
        """Precompute fixed (outside-patch) statistics for all B patches.

        Uses the efficient strategy: compute global sums once, then subtract
        each patch's contribution (avoids B full-image passes).

        Args:
            base, warped_source, weight: (nz, ny, nx) full images.
            patch_slices: List of (ibot, itop, jbot, jtop, kbot, ktop) for B patches.
            base_patches: Optional pre-extracted (B, V) base patches (avoids re-extraction).
            weight_patches: Optional pre-extracted (B, V) weight patches (avoids re-extraction).
            source_patches: Optional pre-extracted (B, V) warped_source patches.
        """
        _B = len(patch_slices)
        _device = base.device

        if (
            base.device.type == "cpu"
            and base.dtype == warped_source.dtype == weight.dtype == torch.float32
            and base_patches is not None
            and source_patches is not None
            and weight_patches is not None
        ):
            from .newton_cpu import moments_cpu

            clips = (self.base_clip, self.source_clip)
            planes = (v.reshape(v.shape[0], -1) for v in (base, warped_source, weight))
            whole = moments_cpu(*planes, *clips).sum(0)
            self._set_fixed(
                whole - moments_cpu(base_patches, source_patches, weight_patches, *clips)
            )
            return

        b = base.reshape(-1)
        s = warped_source.reshape(-1)
        w = weight.reshape(-1)

        b, nb = apply_incor_clip(b, self.base_clip)
        s, ns = apply_incor_clip(s, self.source_clip)

        mask = w > 0
        wm = _clip_weight(w * mask.float(), nb, ns)

        # Totals in float64: a patch of the finest level is worth ~1e-6 of the whole
        # volume's correlation, which float32 totals round away.
        acc = accum_dtype(b.device)

        def total(v: Tensor) -> Tensor:
            return v.sum(dtype=acc)

        sw_g = total(wm)
        swx_g = total(wm * b)
        swy_g = total(wm * s)
        swxx_g = total(wm * b * b)
        swyy_g = total(wm * s * s)
        swxy_g = total(wm * b * s)

        # Subtract each patch's contribution (vectorized: gather all patches at once)
        # Use pre-extracted patches if available, otherwise extract from volumes
        if base_patches is not None:
            bp_all = base_patches
        else:
            bp_all = torch.stack(
                [
                    base[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1].reshape(-1)
                    for ibot, itop, jbot, jtop, kbot, ktop in patch_slices
                ]
            )
        if source_patches is not None:
            sp_all = source_patches
        else:
            sp_all = torch.stack(
                [
                    warped_source[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1].reshape(-1)
                    for ibot, itop, jbot, jtop, kbot, ktop in patch_slices
                ]
            )
        if weight_patches is not None:
            wp_all = weight_patches
        else:
            wp_all = torch.stack(
                [
                    weight[kbot : ktop + 1, jbot : jtop + 1, ibot : itop + 1].reshape(-1)
                    for ibot, itop, jbot, jtop, kbot, ktop in patch_slices
                ]
            )

        if _fused(bp_all, sp_all, wp_all):
            assert moments_triton is not None
            mine = moments_triton(bp_all, sp_all, wp_all, self.base_clip, self.source_clip)
            whole = torch.stack([sw_g, swx_g, swy_g, swxx_g, swyy_g, swxy_g])
            self._set_fixed(whole - mine)
            return
        bp_all, nbp = apply_incor_clip(bp_all, self.base_clip)
        sp_all, nsp = apply_incor_clip(sp_all, self.source_clip)

        wpm_all = _clip_weight(wp_all * (wp_all > 0).float(), nbp, nsp)

        # (B,) sums over voxel dim
        self._sw_fixed = sw_g - wpm_all.sum(dim=-1, dtype=acc)
        self._swx_fixed = swx_g - (wpm_all * bp_all).sum(dim=-1, dtype=acc)
        self._swy_fixed = swy_g - (wpm_all * sp_all).sum(dim=-1, dtype=acc)
        self._swxx_fixed = swxx_g - (wpm_all * bp_all * bp_all).sum(dim=-1, dtype=acc)
        self._swyy_fixed = swyy_g - (wpm_all * sp_all * sp_all).sum(dim=-1, dtype=acc)
        self._swxy_fixed = swxy_g - (wpm_all * bp_all * sp_all).sum(dim=-1, dtype=acc)

    def _set_fixed(self, m: Tensor) -> None:
        """Take (B, 6) outside-patch sums, ordered as ``newton_triton.moments_triton``."""
        self._fixed = m
        (self._sw_fixed, self._swx_fixed, self._swy_fixed,
         self._swxx_fixed, self._swyy_fixed, self._swxy_fixed) = m.unbind(1)  # fmt: skip

    def _statistics(self, x: Tensor, y: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
        assert statistics_triton is not None
        return statistics_triton(
            x, y, w, self.base_clip, self.source_clip, self._fixed, self.fisher_z
        )

    def fused(self, *patches: Tensor) -> bool:
        """Whether :meth:`newton_eqs` has a kernel for these patches."""
        cpu = all(t.device.type == "cpu" and t.dtype == torch.float32 for t in patches)
        return self._fixed is not None and (cpu or _fused(*patches))

    def newton_eqs(
        self,
        base_patches: Tensor,
        source_patches: Tensor,
        weight_patches: Tensor,
        grad: Tensor,
        half_widths: Tensor,
        bt: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Gauss-Newton normal equations ``(hmat, grad)`` of ``-r`` in the parameters, by a
        fused kernel (CUDA or CPU). ``grad`` is the (D, B, V) source gradient."""
        patches = (base_patches, source_patches, weight_patches)
        clips = (self.base_clip, self.source_clip)
        if base_patches.device.type == "cuda":
            from .gn_triton import gn_rows_triton

            assert newton_rows_triton is not None
            _, stats = self._statistics(*patches)
            rows = newton_rows_triton(*patches, stats, *clips)
            return gn_rows_triton(grad, half_widths, bt, *rows)
        from .newton_cpu import moments_cpu, newton_eqs_cpu

        m = moments_cpu(*patches, *clips) + self._fixed
        inv = m[:, 0].clamp(min=1e-10).reciprocal()
        xbar, ybar = m[:, 1] * inv, m[:, 2] * inv
        vxx = (m[:, 3] * inv - xbar * xbar).clamp(min=1e-20)
        vyy = (m[:, 4] * inv - ybar * ybar).clamp(min=1e-20)
        sd = (vxx * vyy).sqrt()
        r = (m[:, 5] * inv - xbar * ybar) / sd
        fz = (r.abs() < 0.9999) / (1.0 - r * r) if self.fisher_z else 1.0
        a, c = inv / sd * fz, inv / vyy * fz
        stats = torch.stack([a, c * r, xbar, ybar, c * r.clamp(min=0.1)]).float()
        return newton_eqs_cpu(*patches, stats, *clips, grad, half_widths, bt)

    def evaluate(
        self,
        base_patches: Tensor,
        source_patches: Tensor,
        weight_patches: Tensor,
    ) -> Tensor:
        """Compute correlation for B patches. Returns (B,) tensor, differentiable.

        This is the HOT PATH that runs every optimizer iteration.
        No .item() calls, no Python loops, pure tensor ops.
        """
        if (
            base_patches.device.type == "cpu"
            and base_patches.dtype == source_patches.dtype == weight_patches.dtype == torch.float32
            and not (
                torch.is_grad_enabled()
                and (
                    base_patches.requires_grad
                    or source_patches.requires_grad
                    or weight_patches.requires_grad
                )
            )
            and not torch.compiler.is_compiling()
        ):
            from .numba_kernels import incor_eval_cpu

            corr, _, _, _ = incor_eval_cpu(
                base_patches,
                source_patches,
                weight_patches,
                self._sw_fixed,
                self._swx_fixed,
                self._swy_fixed,
                self._swxx_fixed,
                self._swyy_fixed,
                self._swxy_fixed,
                self.base_clip,
                self.source_clip,
                self.fisher_z,
                False,
            )
            return corr
        if self._fixed is not None and _fused(base_patches, source_patches, weight_patches):
            corr = self._statistics(base_patches, source_patches, weight_patches)[0]
            return corr.clamp(-0.9999, 0.9999).atanh() if self.fisher_z else corr
        x, nx_ = apply_incor_clip(base_patches, self.base_clip)
        y, ny_ = apply_incor_clip(source_patches, self.source_clip)
        w = _clip_weight(weight_patches, nx_, ny_)

        # Sum over voxels (dim=1), keep batch dim → (B,)
        assert self._sw_fixed is not None
        acc = self._sw_fixed.dtype
        sw = self._sw_fixed + w.sum(dim=1, dtype=acc)
        swx = self._swx_fixed + (w * x).sum(dim=1, dtype=acc)
        swy = self._swy_fixed + (w * y).sum(dim=1, dtype=acc)
        swxx = self._swxx_fixed + (w * x * x).sum(dim=1, dtype=acc)
        swyy = self._swyy_fixed + (w * y * y).sum(dim=1, dtype=acc)
        swxy = self._swxy_fixed + (w * x * y).sum(dim=1, dtype=acc)

        sw_safe = sw.clamp(min=1e-10)
        xbar = swx / sw_safe
        ybar = swy / sw_safe
        vxx = (swxx / sw_safe - xbar * xbar).clamp(min=1e-20)
        vyy = (swyy / sw_safe - ybar * ybar).clamp(min=1e-20)
        vxy = swxy / sw_safe - xbar * ybar

        corr = vxy / (vxx * vyy).sqrt()
        if self.fisher_z:
            corr = corr.clamp(-0.9999, 0.9999).atanh()
        return corr

    def evaluate_with_grad(
        self,
        base_patches: Tensor,
        source_patches: Tensor,
        weight_patches: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """:meth:`evaluate` and its derivative: the first two of :meth:`evaluate_parts`."""
        return self.evaluate_parts(base_patches, source_patches, weight_patches)[:2]

    def evaluate_parts(
        self,
        base_patches: Tensor,
        source_patches: Tensor,
        weight_patches: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """:meth:`evaluate`, its derivative with respect to ``source_patches``, and what a
        Gauss-Newton step on it needs, ``(r, grad, weight, curv)``, in closed form:
        autograd through these thirty-odd small passes was a large share of a step.

        To Gauss-Newton order the curvature of ``-r`` in the source values is ``curv *
        diag(weight)``: ``weight`` (B, V) the voxel weights after clipping, zero where the
        clip replaced the value, and ``curv`` (B,) positive. The mean and spread are the
        whole volume's, as in the cost, not the patch's own.

        With ``r = vxy / sqrt(vxx vyy)`` over the weighted sums,
        ``dr/dy_v = w_v / sw * ((x_v - xbar) / sqrt(vxx vyy) - r (y_v - ybar) / vyy)``;
        a clipped source voxel is replaced by a constant, so it has no derivative,
        and the Fisher z multiplies by ``1 / (1 - r^2)`` inside its clamp. Matches
        autograd away from the variance and correlation clamps.
        """
        if (
            base_patches.device.type == "cpu"
            and base_patches.dtype == source_patches.dtype == weight_patches.dtype == torch.float32
            and not torch.compiler.is_compiling()
        ):
            from .numba_kernels import incor_eval_cpu

            r, grad, w_live, b = incor_eval_cpu(
                base_patches,
                source_patches,
                weight_patches,
                self._sw_fixed,
                self._swx_fixed,
                self._swy_fixed,
                self._swxx_fixed,
                self._swyy_fixed,
                self._swxy_fixed,
                self.base_clip,
                self.source_clip,
                self.fisher_z,
                True,
            )
            assert grad is not None and w_live is not None and b is not None
            return r, grad, w_live, b
        x, nx_ = apply_incor_clip(base_patches, self.base_clip)
        y, ny_ = apply_incor_clip(source_patches, self.source_clip)
        w = _clip_weight(weight_patches, nx_, ny_)
        if self.source_clip and len(self.source_clip) == 2:
            live = (source_patches >= self.source_clip[0]) & (source_patches <= self.source_clip[1])
        elif ny_ is not None:
            live = ny_ == 0
        else:
            live = None

        assert self._sw_fixed is not None
        acc = self._sw_fixed.dtype
        sw = self._sw_fixed + w.sum(dim=1, dtype=acc)
        swx = self._swx_fixed + (w * x).sum(dim=1, dtype=acc)
        swy = self._swy_fixed + (w * y).sum(dim=1, dtype=acc)
        swxx = self._swxx_fixed + (w * x * x).sum(dim=1, dtype=acc)
        swyy = self._swyy_fixed + (w * y * y).sum(dim=1, dtype=acc)
        swxy = self._swxy_fixed + (w * x * y).sum(dim=1, dtype=acc)

        sw_safe = sw.clamp(min=1e-10)
        xbar = swx / sw_safe
        ybar = swy / sw_safe
        vxx = (swxx / sw_safe - xbar * xbar).clamp(min=1e-20)
        vyy = (swyy / sw_safe - ybar * ybar).clamp(min=1e-20)
        vxy = swxy / sw_safe - xbar * ybar
        sd = (vxx * vyy).sqrt()
        r = vxy / sd

        a = 1.0 / (sw_safe * sd)  # per patch: d r / d y = w * (a (x - xbar) - b (y - ybar))
        b = r / (sw_safe * vyy)
        if self.fisher_z:
            inside = (r > -0.9999) & (r < 0.9999)
            fz = torch.where(inside, 1.0 / (1.0 - r * r), torch.zeros_like(r))
            a, b = a * fz, b * fz
            r = r.clamp(-0.9999, 0.9999).atanh()
        curv = torch.where(r > 0.1, b, a * 0.1 * sd / vyy).to(w.dtype)
        a, b, xbar, ybar = (t.to(w.dtype)[:, None] for t in (a, b, xbar, ybar))
        grad = w * (a * (x - xbar) - b * (y - ybar))
        if live is not None:
            grad, w = grad * live, w * live
        return r, grad, w, curv
