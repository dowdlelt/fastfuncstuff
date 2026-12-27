"""AFNI-faithful local Pearson cost (LPC / LPA) via blok tiling.

Ports 3dAllineate's local-Pearson machinery:
  - blok geometry from ``create_GA_BLOK_set`` (mri_genalign_util.c)
  - per-blok correlation aggregation from ``GA_pearson_local`` (mri_genalign.c)

Space is tiled into space-filling polyhedra (RHDD / TOHD / CUBE — the
Voronoi cells of the FCC / BCC / cubic lattices).  For each blok we compute a
weighted Pearson ``r``, stretch it with a Fisher transform
``p = log((1+r)/(1-r)) = 2*atanh(r)`` (clamped at |r| <= CMAX), and aggregate

    psum = sum_blok( ws * p * |p|^ppow )      wss = sum_blok( ws )
    value = 0.25 * psum / wss

where ``ws`` is the summed weight inside the blok.  This matches AFNI exactly:
  - LPC  = value                (signed; more negative == better cross-modal)
  - LPA  = 1 - |value|          (minimised; rewards strong |correlation|)

AFNI minimises its cost; ffs maximises, so the convention helpers return the
ffs (higher == better) values:
  - lpc -> -value
  - lpa -> |value|

The blok lattice and the per-voxel blok assignment depend only on the base
grid, so :func:`assign_bloks` is computed once and reused for every cost
evaluation.  The eval (:func:`local_pearson`) is a handful of ``index_add``
scatter-reductions and is differentiable in the warped source.

One deliberate deviation from AFNI: where a point falls inside more than one
blok (rare, only near boundaries when the shrink factor != 1) AFNI counts it in
each; we assign it to the single nearest blok centre (a clean Voronoi
partition).  With the default space-filling shapes this affects a negligible
fraction of voxels.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

# Max correlation allowed before the Fisher stretch blows up (mri_genalign.c).
_CMAX = 0.9999


# volume(blok) / siz**3 for each shape — used by the auto-radius formula
# (GA_BLOK_VOLFAC + the inside-test comments in mri_genalign_util.c).
_VOLFAC = {"ball": 4.18879, "cube": 8.0, "rhdd": 2.0, "tohd": 4.0}

# Minimum points in a blok for it to contribute (MINCOR in GA_pearson_local).
_MIN_BLOK_PTS = 9


def auto_blok_radius(voxdims: tuple[float, float, float], bloktype: str = "rhdd") -> float:
    """Blok radius giving ~555 base voxels per blok (3dAllineate.c).

    ``voxdims`` is (dx, dy, dz) in mm.  Mirrors
    ``blokrad = cbrt(555 * voxvol / VOLFAC)``.
    """
    dx, dy, dz = (abs(float(v)) or 1.0 for v in voxdims)
    voxvol = dx * dy * dz
    return float((555.0 * voxvol / _VOLFAC[bloktype]) ** (1.0 / 3.0))


def _lattice(bloktype: str, blokrad: float) -> tuple[list[list[float]], float]:
    """Return (lattice basis columns, siz) for a blok type (shfac == 1).

    The 3x3 matrix's *columns* are the lattice vectors that translate a blok
    centre by integer (p, q, r); ``siz`` parametrises the inside test.
    """
    a = float(blokrad)
    if bloktype == "cube":
        lat = [[2 * a, 0.0, 0.0], [0.0, 2 * a, 0.0], [0.0, 0.0, 2 * a]]
        siz = a
    elif bloktype == "rhdd":
        lat = [[a, 0.0, a], [a, a, 0.0], [0.0, a, a]]
        siz = a
    elif bloktype == "tohd":
        lat = [[-a, a, a], [a, -a, a], [a, a, -a]]
        siz = a
    else:
        raise ValueError(f"Unsupported blok type for tiling: {bloktype!r}")
    return lat, siz


def _inside(off: Tensor, bloktype: str, siz: float) -> Tensor:
    """Boolean test: is offset (u, v, w) inside the blok polyhedron?

    ``off`` is (..., 3); returns bool of shape (...).  Ports the
    ``GA_BLOK_inside_*`` macros (FAS(a, s) == |a| <= s).
    """
    u, v, w = off[..., 0], off[..., 1], off[..., 2]
    au, av, aw = u.abs(), v.abs(), w.abs()
    if bloktype == "cube":
        return (au <= siz) & (av <= siz) & (aw <= siz)
    if bloktype == "rhdd":
        return (
            ((u + v).abs() <= siz)
            & ((u - v).abs() <= siz)
            & ((u + w).abs() <= siz)
            & ((u - w).abs() <= siz)
            & ((v + w).abs() <= siz)
            & ((v - w).abs() <= siz)
        )
    # tohd
    s15 = 1.5 * siz
    return (
        (au <= siz)
        & (av <= siz)
        & (aw <= siz)
        & ((u + v + w).abs() <= s15)
        & ((u - v + w).abs() <= s15)
        & ((u + v - w).abs() <= s15)
        & ((u - v - w).abs() <= s15)
    )


@dataclass
class BlokSet:
    """Per-voxel blok assignment for one base grid (computed once)."""

    index: Tensor  # (N,) long; -1 for excluded voxels (masked / sparse blok)
    nblok: int
    bloktype: str
    blokrad: float
    n_populated: int = 0  # distinct bloks that survived pruning (for overlap)


def assign_bloks(
    shape: tuple[int, int, int],
    voxdims: tuple[float, float, float] = (1.0, 1.0, 1.0),
    bloktype: str = "rhdd",
    blokrad: float | None = None,
    mask: Tensor | None = None,
    device: torch.device | None = None,
    min_share: float = 0.456,
) -> BlokSet:
    """Assign every voxel of a (nz, ny, nx) grid to a space-filling blok.

    Args:
        shape: (nz, ny, nx) base grid.
        voxdims: (dx, dy, dz) voxel sizes in mm (x is the fastest axis).
        bloktype: "rhdd" (default), "tohd", or "cube".
        blokrad: blok radius in mm; ``None`` auto-sizes to ~555 voxels.
        mask: optional (nz, ny, nx) tensor; voxels where ``mask <= 0`` are
            excluded and do not count toward the sparse-blok threshold.
        device: torch device (defaults to mask's / cpu).
        min_share: drop bloks holding less than this much of the fullest one: 0.456 in
            3dAllineate, 0.321 in 3dQwarp.

    Returns:
        :class:`BlokSet` with a flat (N,) blok index per voxel (row-major,
        matching ``vol.reshape(-1)``); excluded voxels carry index -1.
    """
    nz, ny, nx = shape
    dx, dy, dz = (float(v) for v in voxdims)
    if device is None:
        device = mask.device if mask is not None else torch.device("cpu")
    if blokrad is None:
        blokrad = auto_blok_radius((dx, dy, dz), bloktype)

    valid_mask = None if mask is None else (mask.reshape(-1) > 0)
    index, nblok, n_populated = _assign_to_bloks(
        None, (nz, ny, nx), (dx, dy, dz), bloktype, blokrad, device, valid_mask, min_share
    )
    return BlokSet(
        index=index, nblok=nblok, bloktype=bloktype, blokrad=float(blokrad), n_populated=n_populated
    )


def assign_bloks_points(
    coords_xyz_mm: Tensor,
    bloktype: str = "tohd",
    blokrad: float | None = None,
    voxdims: tuple[float, float, float] = (1.0, 1.0, 1.0),
    device: torch.device | None = None,
) -> BlokSet:
    """Assign an arbitrary set of points (in mm) to space-filling bloks.

    The point-sampled analogue of :func:`assign_bloks` for subsampled matching:
    instead of tiling a full grid, only the given ``coords_xyz_mm`` (M, 3) are
    assigned, so the per-iteration cost is O(M). ``blokrad`` keeps the same
    geometric (volume-based) size as the full-grid path — the bloks are simply
    populated by the sampled points (AFNI sizes bloks by volume and fills them
    with the npt_match samples). Returns a :class:`BlokSet` whose ``index`` is
    length M.
    """
    if device is None:
        device = coords_xyz_mm.device
    if blokrad is None:
        blokrad = auto_blok_radius(voxdims, bloktype)
    index, nblok, n_populated = _assign_to_bloks(
        coords_xyz_mm, None, (1.0, 1.0, 1.0), bloktype, blokrad, device, None
    )
    return BlokSet(
        index=index, nblok=nblok, bloktype=bloktype, blokrad=float(blokrad), n_populated=n_populated
    )


def _assign_to_bloks(
    xyz: Tensor | None,
    grid: tuple[int, int, int] | None,
    step: tuple[float, float, float],
    bloktype: str,
    blokrad: float,
    device: torch.device,
    valid_mask: Tensor | None,
    min_share: float = 0.456,
) -> tuple[Tensor, int, int]:
    """Core blok assignment over points ``xyz`` (N, 3) mm or a whole voxel ``grid``.

    Returns ``(index, nblok, n_populated)`` where ``index`` is (N,) long with -1
    for points outside any blok / masked out / in a sparse blok. Compiled, on the CPU for
    every device: it is float64 geometry, done once per grid.
    """
    import numpy as np

    from . import blok_cpu

    lat_list, siz = _lattice(bloktype, blokrad)
    lat = np.array(lat_list)
    index, nblok, n_populated = blok_cpu.assign(
        None if xyz is None else xyz.detach().cpu().double().numpy(),
        grid, step, lat, np.linalg.inv(lat), bloktype, siz,
        None if valid_mask is None else valid_mask.cpu().numpy(),
        _MIN_BLOK_PTS, min_share,
    )  # fmt: skip
    return torch.from_numpy(index).to(device), nblok, n_populated


def local_pearson_value(
    base: Tensor,
    warped: Tensor,
    weight: Tensor | None,
    blokset: BlokSet,
    ppow: float = 1.0,
) -> Tensor:
    """AFNI's signed local-Pearson aggregate ``0.25 * sum(ws*p*|p|^ppow)/sum(ws)``.

    This is the raw value matching ``GA_pearson_local``: LPC uses it directly,
    LPA uses ``1 - |value|``.  Differentiable in ``warped``.

    Args:
        base, warped, weight: (nz, ny, nx) or flat (N,) tensors on one device.
            ``weight`` may be None (each blok then weighted equally, ws == 1).
        blokset: precomputed :class:`assign_bloks` result for the base grid.
        ppow: emphasis exponent on |p| (AFNI default 1.0).

    Returns:
        Scalar tensor (AFNI-convention signed value).
    """
    device = base.device
    idx = blokset.index.to(device)
    b = base.reshape(-1)
    y = warped.reshape(-1)
    valid = idx >= 0
    bi = idx[valid]
    bv = b[valid]
    yv = y[valid]
    nblok = blokset.nblok

    if weight is None:
        wv = torch.ones_like(bv)
    else:
        wv = weight.reshape(-1)[valid]

    # One fused scatter instead of seven: stack the per-point quantities into a
    # (Nvalid, 7) tensor and index_add once into (nblok, 7). This is the
    # per-iteration hot path of the subsampled refinement, so collapsing seven
    # kernel launches (and their memory passes) into one is a measurable win.
    wb = wv * bv
    wy = wv * yv
    stacked = torch.stack([wv, wb, wy, wb * bv, wy * yv, wb * yv, torch.ones_like(wv)], dim=1)
    seg = torch.zeros(nblok, 7, dtype=stacked.dtype, device=device).index_add(0, bi, stacked)
    sw, swx, swy, swxx, swyy, swxy, cnt = seg.unbind(1)

    sw_safe = sw.clamp(min=1e-12)
    xv_ = swxx - swx * swx / sw_safe
    yv_ = swyy - swy * swy / sw_safe
    xy_ = swxy - swx * swy / sw_safe

    ok = (cnt >= _MIN_BLOK_PTS) & (xv_ > 0) & (yv_ > 0) & (sw > 0)

    denom = (xv_ * yv_).clamp(min=1e-24).sqrt()
    pcor = (xy_ / denom).clamp(-_CMAX, _CMAX)
    # Fisher stretch: log((1+r)/(1-r)) == 2*atanh(r).
    p = torch.log((1.0 + pcor) / (1.0 - pcor))
    pabs = p.abs() if ppow == 1.0 else p.abs().pow(ppow)

    # blok weight ws: summed weights (weighted) or 1 per blok (unweighted)
    ws = torch.ones_like(sw) if weight is None else sw
    contrib = torch.where(ok, ws * p * pabs, torch.zeros_like(p))
    wsum = torch.where(ok, ws, torch.zeros_like(ws)).sum()

    if wsum <= 0:
        return torch.zeros((), device=device, dtype=base.dtype)
    agg = 0.25 * contrib.sum() / wsum
    return agg * _overlap_factor(ok, blokset)


def _csr_bin_sums(arrays, lens_np, bin_ptr):
    """Per-bin sums of CSR-sorted arrays, deterministic, 0 for empty bins.

    reduceat only over the non-empty bins: with every start strictly increasing it sums
    a[start_i:start_i+1] and the last bin to the end. Clamping the starts of trailing empty
    bins instead cut the last populated bin short by one point."""
    import numpy as np

    full = lens_np > 0
    starts = bin_ptr[:-1][full]
    out = []
    for a in arrays:
        s = np.zeros(lens_np.shape[0], dtype=a.dtype)
        if starts.size:
            s[full] = np.add.reduceat(a, starts)
        out.append(s)
    return out


def _overlap_factor(ok: Tensor, blokset: BlokSet) -> Tensor:
    """Squared fraction of populated bloks that contributed (detached gate).

    Scaling the aggregate by overlap**2 strongly penalises low-overlap
    configurations (a brain shifted partly out of the FOV), so the coarse
    search can't drift to a far position that manufactures a spuriously strong
    correlation from the few bloks that still overlap. Squared (rather than
    linear) because a partial overlap with high spurious local correlation can
    otherwise still out-score the true, fully-overlapping alignment.
    """
    if blokset.n_populated <= 0:
        return torch.ones((), device=ok.device)
    frac = (ok.sum(dim=-1).float() / blokset.n_populated).clamp(max=1.0)
    return (frac * frac).detach()


@dataclass(frozen=True)
class BatchedLocalPearsonBase:
    """Base-only local-Pearson reductions reused across candidate evaluations."""

    valid: Tensor
    blok_index: Tensor
    base: Tensor
    weight: Tensor
    weight_sum: Tensor
    weight_sum_safe: Tensor
    weighted_base_sum: Tensor
    base_variance: Tensor
    count: Tensor
    score_weight: Tensor
    blokset: BlokSet
    # Points pre-sorted by blok so every blok sum is deterministic (segment_reduce on
    # CUDA, fused CSR Numba on CPU, padded row-sum on Metal -- zero index_add atomics).
    gather: Tensor | None = None
    lengths: Tensor | None = None
    cpu_csr: tuple | None = None
    mps_padded: tuple | None = None

    @functools.cached_property
    def on_host(self) -> BatchedLocalPearsonBase:
        """The per-blok tensors :func:`_score_blok_sums` reads, on the CPU."""
        names = ("weight_sum", "weight_sum_safe", "weighted_base_sum", "base_variance", "count")
        host = {n: getattr(self, n).cpu() for n in (*names, "score_weight")}
        return dataclasses.replace(self, **host)

    @functools.cached_property
    def score_stats(self) -> tuple:
        """What :func:`numba_kernels.blok_scores_cpu` reads, per blok in float64."""
        h = self.on_host
        ok = (h.count >= _MIN_BLOK_PTS) & (h.base_variance > 0) & (h.weight_sum > 0)
        of = (h.weight_sum_safe, h.weighted_base_sum, h.base_variance, h.score_weight)
        sw, swx, xv, ws = (t.double().numpy() for t in of)
        return sw, swx, xv, ok.numpy(), ws


def _segment_sum(vals: Tensor, lengths: Tensor) -> Tensor:
    """Sums of consecutive runs of ``lengths`` along the last axis of ``vals``."""
    if vals.dim() == 1:
        return torch.segment_reduce(vals, "sum", lengths=lengths)
    lens = lengths.expand(*vals.shape[:-1], -1).contiguous()
    return torch.segment_reduce(vals, "sum", lengths=lens, axis=vals.dim() - 1)


def _pack_padded_segments(
    pos_sorted: Tensor,
    w_sorted: Tensor,
    wx_sorted: Tensor,
    lengths: Tensor,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pack sorted CSR segments into padded 2-D ``(n_seg, max_len)`` tables for Metal.

    Padding slots point to index 0 with zero weight, so row sums are 100% deterministic
    and ~10x faster than atomic ``index_add`` on MPS.
    """
    n_seg = int(lengths.numel())
    max_len = int(lengths.max().item()) if n_seg else 0
    if n_seg == 0 or max_len == 0:
        empty_i = torch.zeros((n_seg, 1), dtype=torch.long, device=device)
        empty_f = torch.zeros((n_seg, 1), dtype=w_sorted.dtype, device=device)
        return empty_i, empty_f, empty_f
    # Compute destination (seg, col) positions on CPU once (fast, one-time prep).
    lens_cpu = lengths.cpu()
    n_tot = int(pos_sorted.numel())
    seg_ids = torch.repeat_interleave(torch.arange(n_seg, dtype=torch.long), lens_cpu)
    starts = torch.zeros(n_seg, dtype=torch.long)
    if n_seg > 1:
        starts[1:] = lens_cpu.cumsum(0)[:-1]
    cols = torch.arange(n_tot, dtype=torch.long) - starts[seg_ids]
    dst = (seg_ids * max_len + cols).to(device)
    pos_pad = torch.zeros(n_seg * max_len, dtype=torch.long, device=device)
    w_pad = torch.zeros(n_seg * max_len, dtype=w_sorted.dtype, device=device)
    wx_pad = torch.zeros(n_seg * max_len, dtype=wx_sorted.dtype, device=device)
    pos_pad[dst] = pos_sorted
    w_pad[dst] = w_sorted
    wx_pad[dst] = wx_sorted
    return (
        pos_pad.reshape(n_seg, max_len),
        w_pad.reshape(n_seg, max_len),
        wx_pad.reshape(n_seg, max_len),
    )


def prepare_local_pearson_batched(
    base: Tensor,
    weight: Tensor | None,
    blokset: BlokSet,
) -> BatchedLocalPearsonBase:
    """Precompute statistics that do not depend on the warped candidate batch."""
    import numpy as np

    device = base.device
    idx = blokset.index.to(device)
    valid = idx >= 0
    nblok = blokset.nblok
    pos = valid.nonzero().squeeze(1)
    order = torch.argsort(idx[pos], stable=True)
    gather = pos[order]
    bi = idx[gather]
    lengths = torch.bincount(bi, minlength=nblok)
    b = base.reshape(-1)[gather]
    w = torch.ones_like(b) if weight is None else weight.reshape(-1)[gather]
    wb = w * b

    mps_padded = None
    cpu_csr = None
    if device.type == "cuda":
        sw = _segment_sum(w, lengths)
        swx = _segment_sum(wb, lengths)
        swxx = _segment_sum(wb * b, lengths)
        cnt = lengths.to(w.dtype)
        use_lengths: Tensor | None = lengths
    elif device.type == "mps":
        pos_pad, w_pad, wb_pad = _pack_padded_segments(gather, w, wb, lengths, device)
        b_pad = base.reshape(-1)[pos_pad]
        sw = w_pad.sum(dim=1)
        swx = wb_pad.sum(dim=1)
        swxx = (wb_pad * b_pad).sum(dim=1)
        cnt = lengths.to(w.dtype)
        mps_padded = (pos_pad, w_pad, wb_pad)
        use_lengths = None
    else:
        lens_np = lengths.numpy()
        bin_ptr = np.zeros(nblok + 1, dtype=np.int64)
        np.cumsum(lens_np, out=bin_ptr[1:])
        w_np = np.ascontiguousarray(w.detach().numpy())
        wb_np = np.ascontiguousarray(wb.detach().numpy())
        b_np = np.ascontiguousarray(b.detach().numpy())
        sw_np, swx_np, swxx_np = _csr_bin_sums((w_np, wb_np, wb_np * b_np), lens_np, bin_ptr)
        sw = torch.from_numpy(np.ascontiguousarray(sw_np, dtype=w_np.dtype))
        swx = torch.from_numpy(np.ascontiguousarray(swx_np, dtype=w_np.dtype))
        swxx = torch.from_numpy(np.ascontiguousarray(swxx_np, dtype=w_np.dtype))
        cnt = lengths.to(w.dtype)
        use_lengths = None

    sw_safe = sw.clamp(min=1e-12)
    xv = swxx - swx * swx / sw_safe
    score_weight = torch.ones_like(sw) if weight is None else sw
    if device.type == "cpu":
        valid_base_np = np.ascontiguousarray(
            ((cnt >= _MIN_BLOK_PTS) & (xv > 0) & (sw > 0)).numpy(), dtype=np.bool_
        )
        cpu_csr = (
            np.ascontiguousarray(gather.numpy(), dtype=np.int64),
            np.ascontiguousarray(w.detach().numpy()),
            np.ascontiguousarray(wb.detach().numpy()),
            bin_ptr,
            np.ascontiguousarray(sw.numpy()),
            np.ascontiguousarray(sw_safe.numpy()),
            np.ascontiguousarray(swx.numpy()),
            np.ascontiguousarray(xv.numpy()),
            valid_base_np,
            np.ascontiguousarray(score_weight.numpy()),
        )

    return BatchedLocalPearsonBase(
        valid=valid,
        blok_index=bi,
        base=b,
        weight=w,
        weight_sum=sw,
        weight_sum_safe=sw_safe,
        weighted_base_sum=swx,
        base_variance=xv,
        count=cnt,
        score_weight=score_weight,
        blokset=blokset,
        gather=gather,
        lengths=use_lengths,
        cpu_csr=cpu_csr,
        mps_padded=mps_padded,
    )


def local_pearson_value_batched_prepared(
    prepared: BatchedLocalPearsonBase,
    warped_batch: Tensor,
    ppow: float = 1.0,
) -> Tensor:
    """Evaluate warped candidates using prepared base-only reductions."""
    B = warped_batch.shape[0]
    if (
        prepared.cpu_csr is not None
        and warped_batch.device.type == "cpu"
        and not (torch.is_grad_enabled() and warped_batch.requires_grad)
        and not torch.compiler.is_compiling()
    ):
        from .numba_kernels import local_pearson_batched_cpu

        (
            gather_np,
            w_np,
            wb_np,
            bin_ptr,
            sw_np,
            sws_np,
            swx_np,
            xv_np,
            valid_base_np,
            score_w_np,
        ) = prepared.cpu_csr
        return local_pearson_batched_cpu(
            warped_batch,
            gather_np,
            w_np,
            wb_np,
            bin_ptr,
            sw_np,
            sws_np,
            swx_np,
            xv_np,
            valid_base_np,
            score_w_np,
            prepared.blokset.n_populated,
            _CMAX,
            ppow,
        )

    flat = warped_batch.reshape(B, -1)
    if prepared.mps_padded is not None:
        pos_pad, w_pad, wb_pad = prepared.mps_padded
        # (B, nblok, max_len) deterministic row sums -- zero index_add atomics on Metal.
        yb = flat[:, pos_pad]
        wy = yb * w_pad[None, :, :]
        swy = wy.sum(dim=2)
        swyy = (wy * yb).sum(dim=2)
        swxy = (yb * wb_pad[None, :, :]).sum(dim=2)
    else:
        yb = flat[:, prepared.valid] if prepared.gather is None else flat[:, prepared.gather]
        wy = prepared.weight[None, :] * yb
        nblok = prepared.blokset.nblok

        def _seg_batch(vals: Tensor) -> Tensor:
            if prepared.lengths is not None:
                return _segment_sum(vals, prepared.lengths)
            return torch.zeros(B, nblok, dtype=vals.dtype, device=vals.device).index_add(
                1, prepared.blok_index, vals
            )

        swy = _seg_batch(wy)
        swyy = _seg_batch(wy * yb)
        swxy = _seg_batch(wy * prepared.base[None, :])

    return _score_blok_sums(prepared, swy, swyy, swxy, ppow)


def fused_blok_kernels(volume: Tensor):
    """``(sums, pull)`` for ``volume``'s device: the one-pass sample-and-sum kernel and its
    gradient over the matrices, or None."""
    if volume.dtype != torch.float32:
        return None
    if volume.device.type == "mps":
        from ..metal_kernels import blok_pull_metal, blok_sums_metal

        return blok_sums_metal, blok_pull_metal
    if volume.device.type == "cuda":
        try:
            from .blok_triton import blok_pull_cuda, blok_sums_cuda
        except ImportError:  # Triton is optional
            return None
        return blok_sums_cuda, blok_pull_cuda
    if volume.device.type == "cpu":
        from .numba_kernels import blok_pull_cpu, blok_sums_cpu

        return blok_sums_cpu, blok_pull_cpu
    return None


def sorted_blok_points(prepared: BatchedLocalPearsonBase, points_xyz: Tensor) -> tuple:
    """The match points sorted by blok, for :func:`affine_local_pearson_fused`."""
    if prepared.cpu_csr is not None:
        gather, w, wx, ptr = prepared.cpu_csr[:4]
        return points_xyz.detach().to(torch.float32).numpy()[gather].T.copy(), w, wx, ptr
    lengths = prepared.count.to(torch.int32)  # before the cumsum: float32 ends at 2**24
    ptr = torch.cat([lengths.new_zeros(1), lengths.cumsum(0).to(torch.int32)])
    pts = points_xyz.to(torch.float32)[prepared.gather].contiguous()
    return pts, prepared.weight, prepared.weight * prepared.base, ptr


class _BlokSums(torch.autograd.Function):
    """A device's fused blok sums, differentiable in the matrices. The score needs only the
    sums, so its gradient takes one more pass over the points and no stored samples."""

    @staticmethod
    def forward(ctx, matrices, source, points, sums, pull):
        ctx.held = matrices.detach(), source, points, pull
        return sums(source, matrices.detach(), *points)

    @staticmethod
    def backward(ctx, *grad_outputs):
        matrices, source, points, pull = ctx.held
        rows = pull(source, matrices, *points, grad_outputs[0]).to(matrices.dtype)
        return torch.nn.functional.pad(rows, (0, 0, 0, 1)), None, None, None, None


# Sums small enough to score on the CPU: ~25 elementwise steps (and as many back) are each a
# launch on the device, against one short copy.
_HOST_SCORE_MAX = 300_000
# Poses are scored in slices of this many sums. A T1 -> T1 coarse search is 59k poses x 6k
# bloks: 4 GB of sums and as much again in the score's temporaries.
_SUMS_PER_SLICE = 30_000_000


def affine_local_pearson_fused(
    prepared: BatchedLocalPearsonBase,
    source: Tensor,
    matrices: Tensor,
    blok_points: tuple,
    ppow: float = 1.0,
) -> Tensor:
    """Sample ``source`` at the match points under ``(B, 4, 4)`` candidates and score each,
    in one pass on the device: no ``(B, M)`` samples. A CMA-ES generation of 68 candidates x
    1.2M points takes 2.6 ms on CUDA, 28 through torch; ~6x on Metal. Trilinear;
    differentiable in ``matrices``."""
    step = max(1, _SUMS_PER_SLICE // (3 * max(1, prepared.blokset.nblok)))
    if matrices.shape[0] > step and not matrices.requires_grad:
        parts = matrices.split(step)
        return torch.cat(
            [affine_local_pearson_fused(prepared, source, m, blok_points, ppow) for m in parts]
        )
    kernels = fused_blok_kernels(source)
    assert kernels is not None
    sums = _BlokSums.apply(matrices, source, blok_points, *kernels)
    device, dtype = sums.device, prepared.weight.dtype
    if device.type != "cpu" and sums.numel() > _HOST_SCORE_MAX:
        return _score_blok_sums(prepared, *sums.unbind(-1), ppow)
    sums = sums.cpu()
    if sums.requires_grad:
        return _score_blok_sums(prepared.on_host, *sums.unbind(-1), ppow).to(device, dtype)
    from .numba_kernels import blok_scores_cpu

    populated = prepared.blokset.n_populated
    return blok_scores_cpu(sums, prepared.score_stats, populated, _CMAX, ppow).to(device, dtype)


def _score_blok_sums(
    prepared: BatchedLocalPearsonBase, swy: Tensor, swyy: Tensor, swxy: Tensor, ppow: float
) -> Tensor:
    """``(B,)`` costs from each candidate's blok sums ``(B, nblok)``."""
    B = swy.shape[0]
    sw_safe = prepared.weight_sum_safe
    xv = prepared.base_variance
    yv = swyy - swy * swy / sw_safe[None, :]
    xy = swxy - swy * prepared.weighted_base_sum[None, :] / sw_safe[None, :]

    ok = (
        (prepared.count[None, :] >= _MIN_BLOK_PTS)
        & (xv[None, :] > 0)
        & (yv > 0)
        & (prepared.weight_sum[None, :] > 0)
    )
    denom = (xv[None, :] * yv).clamp(min=1e-24).sqrt()
    pcor = (xy / denom).clamp(-_CMAX, _CMAX)
    p = torch.log((1.0 + pcor) / (1.0 - pcor))
    pabs = p.abs() if ppow == 1.0 else p.abs().pow(ppow)

    ws = prepared.score_weight[None, :]
    contrib = torch.where(ok, ws * p * pabs, torch.zeros_like(p))
    wsum = torch.where(ok, ws.expand(B, -1), torch.zeros_like(p)).sum(dim=1)
    agg = 0.25 * contrib.sum(dim=1) / wsum.clamp(min=1e-12)
    agg = agg * _overlap_factor(ok, prepared.blokset)
    return torch.where(wsum > 0, agg, torch.zeros_like(agg))


def local_pearson_value_batched(
    base: Tensor,
    warped_batch: Tensor,
    weight: Tensor | None,
    blokset: BlokSet,
    ppow: float = 1.0,
) -> Tensor:
    """Batched :func:`local_pearson_value` over B warped volumes -> (B,)."""
    return local_pearson_value_batched_prepared(
        prepare_local_pearson_batched(base, weight, blokset), warped_batch, ppow
    )


@dataclass
class BlokPairs:
    """Compact (patch, blok) binning for batched per-patch local Pearson.

    Depends only on the per-patch blok assignment (constant while a patch set is
    optimized), so it is built once per checkerboard phase and reused across the
    optimizer's iterations. ``torch.unique`` collapses the global blok ids each
    patch touches (a handful) into a dense bin space, so memory is O(occupied
    (patch, blok) pairs) rather than O(B * nblok_global).
    """

    inv: Tensor  # (Nvalid,) valid-voxel -> compact bin id
    bin_row: Tensor  # (P,) compact bin -> patch index
    valid: Tensor  # (B*V,) bool, voxels assigned to a real blok
    n_bins: int
    batch: int


def prepare_blok_pairs(blok_idx: Tensor, nblok: int) -> BlokPairs:
    """Precompute the compact binning for :func:`local_pearson_value_pairs`.

    Args:
        blok_idx: (B, V) long; global blok id per patch voxel, <0 to exclude.
        nblok: total number of bloks in the global lattice.
    """
    B, V = blok_idx.shape
    device = blok_idx.device
    valid = (blok_idx >= 0).reshape(-1)
    row = torch.arange(B, device=device)[:, None].expand(B, V).reshape(-1)
    gid = (row * nblok + blok_idx.reshape(-1))[valid]  # unique per (patch, blok)
    uniq, inv = torch.unique(gid, return_inverse=True)
    bin_row = torch.div(uniq, nblok, rounding_mode="floor")
    return BlokPairs(inv=inv, bin_row=bin_row, valid=valid, n_bins=int(uniq.numel()), batch=B)


def local_pearson_value_pairs(
    base: Tensor,
    warped: Tensor,
    weight: Tensor,
    prep: BlokPairs,
    ppow: float = 1.0,
) -> Tensor:
    """Local-Pearson value for B *independent* (base, warped) pairs -> (B,).

    Unlike :func:`local_pearson_value_batched` (one shared base, B warped
    candidates -- 3dAllineate's coarse search), every batch element here is its
    own base+warped pair sharing the per-voxel blok assignment in ``prep``. This
    is what 3dQwarp needs: B overlapping patches, each scored over the global
    blok-lattice voxels that fall inside it.

    The per-blok aggregation matches AFNI's GA_pearson_local (Fisher-z log
    transform, ppow weighting, MINCOR points/blok). The FOV-overlap guard from
    the allineate path is intentionally omitted -- 3dQwarp does not use it.
    Differentiable through ``warped``.
    """
    return prepare_local_pearson_pairs(base, weight, prep, ppow)(warped)


def _pack_patch_bins_mps(
    bin_row: Tensor, batch: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Pack per-patch bin ids into ``(B, max_pb)`` + boolean mask for deterministic MPS sum."""
    counts_cpu = torch.bincount(bin_row.cpu(), minlength=batch)
    max_pb = int(counts_cpu.max().item()) if batch else 0
    if batch == 0 or max_pb == 0:
        return (
            torch.zeros((batch, 1), dtype=torch.long, device=device),
            torch.zeros((batch, 1), dtype=torch.bool, device=device),
        )
    # bin_row is already sorted non-decreasing (from sorted torch.unique(gid)).
    n_bins = int(bin_row.numel())
    starts = torch.zeros(batch, dtype=torch.long)
    if batch > 1:
        starts[1:] = counts_cpu.cumsum(0)[:-1]
    br_cpu = bin_row.cpu()
    cols = torch.arange(n_bins, dtype=torch.long) - starts[br_cpu]
    dst = (br_cpu * max_pb + cols).to(device)
    idx_pad = torch.zeros(batch * max_pb, dtype=torch.long, device=device)
    mask_pad = torch.zeros(batch * max_pb, dtype=torch.bool, device=device)
    idx_pad[dst] = torch.arange(n_bins, dtype=torch.long, device=device)
    mask_pad[dst] = True
    return idx_pad.reshape(batch, max_pb), mask_pad.reshape(batch, max_pb)


def prepare_local_pearson_pairs(
    base: Tensor,
    weight: Tensor,
    prep: BlokPairs,
    ppow: float = 1.0,
) -> Callable[[Tensor], Tensor]:
    """Bind the fixed patch data for one Qwarp phase, including its bin reductions.

    Pre-sorts valid patch voxels by compact bin id once per phase so every subsequent
    cost evaluation avoids atomic ``index_add`` scatters:
    - CPU (no-grad): fused CSR Numba kernel (zero intermediates, deterministic).
    - Metal (MPS): padded row reductions (10x faster than ``index_add``, deterministic).
    - CUDA: native deterministic ``segment_reduce``.
    """
    import numpy as np

    device = base.device
    P = prep.n_bins
    B = prep.batch
    pos = prep.valid.nonzero().flatten()
    if P == 0 or pos.numel() == 0:
        zeros = torch.zeros(B, dtype=base.dtype, device=device)
        return lambda warped: zeros.to(dtype=warped.dtype)

    order = torch.argsort(prep.inv, stable=True)
    pos_sorted = pos[order]
    inv_sorted = prep.inv[order]
    lengths = torch.bincount(inv_sorted, minlength=P)
    patch_counts = torch.bincount(prep.bin_row, minlength=B)

    x_s = base.reshape(-1)[pos_sorted]
    w_s = weight.reshape(-1)[pos_sorted]
    wx_s = w_s * x_s

    mps_tiers: list[tuple[Tensor, Tensor, Tensor, Tensor]] | None = None
    mps_patch: tuple[Tensor, Tensor] | None = None
    cpu_csr: tuple | None = None

    if device.type == "cuda":
        sw = _segment_sum(w_s, lengths)
        swx = _segment_sum(wx_s, lengths)
        swxx = _segment_sum(wx_s * x_s, lengths)
        cnt = lengths.to(w_s.dtype)
    elif device.type == "mps":
        # Pack into 1 or 2 width tiers so padding overhead stays small even when
        # patch boundaries clip some bloks to a few voxels.
        max_len = int(lengths.max().item())
        n_valid = int(pos_sorted.numel())
        if P * max_len <= 3 * n_valid or max_len <= 64:
            pos_p, w_p, wx_p = _pack_padded_segments(pos_sorted, w_s, wx_s, lengths, device)
            mps_tiers = [(torch.arange(P, dtype=torch.long, device=device), pos_p, w_p, wx_p)]
            x_p = base.reshape(-1)[pos_p]
            sw = w_p.sum(dim=1)
            swx = wx_p.sum(dim=1)
            swxx = (wx_p * x_p).sum(dim=1)
        else:
            split = 64
            lo_bins = (lengths <= split).nonzero(as_tuple=False).flatten()
            hi_bins = (lengths > split).nonzero(as_tuple=False).flatten()
            mps_tiers = []
            sw = torch.zeros(P, dtype=w_s.dtype, device=device)
            swx = torch.zeros(P, dtype=w_s.dtype, device=device)
            swxx = torch.zeros(P, dtype=w_s.dtype, device=device)
            # Map each sorted point to its tier.
            is_lo = lengths[inv_sorted] <= split
            for tier_bins, pt_mask in ((lo_bins, is_lo), (hi_bins, ~is_lo)):
                if tier_bins.numel() == 0:
                    continue
                t_lens = lengths[tier_bins]
                pos_p, w_p, wx_p = _pack_padded_segments(
                    pos_sorted[pt_mask], w_s[pt_mask], wx_s[pt_mask], t_lens, device
                )
                mps_tiers.append((tier_bins, pos_p, w_p, wx_p))
                x_p = base.reshape(-1)[pos_p]
                sw[tier_bins] = w_p.sum(dim=1)
                swx[tier_bins] = wx_p.sum(dim=1)
                swxx[tier_bins] = (wx_p * x_p).sum(dim=1)
        cnt = lengths.to(w_s.dtype)
        mps_patch = _pack_patch_bins_mps(prep.bin_row, B, device)
    else:
        lens_np = lengths.numpy()
        bin_ptr = np.zeros(P + 1, dtype=np.int64)
        np.cumsum(lens_np, out=bin_ptr[1:])
        p_counts_np = patch_counts.numpy()
        patch_ptr = np.zeros(B + 1, dtype=np.int64)
        np.cumsum(p_counts_np, out=patch_ptr[1:])
        w_np = np.ascontiguousarray(w_s.detach().numpy())
        wx_np = np.ascontiguousarray(wx_s.detach().numpy())
        x_np = np.ascontiguousarray(x_s.detach().numpy())
        sw_np, swx_np, swxx_np = _csr_bin_sums((w_np, wx_np, wx_np * x_np), lens_np, bin_ptr)
        sw = torch.from_numpy(np.ascontiguousarray(sw_np, dtype=w_np.dtype))
        swx = torch.from_numpy(np.ascontiguousarray(swx_np, dtype=w_np.dtype))
        swxx = torch.from_numpy(np.ascontiguousarray(swxx_np, dtype=w_np.dtype))
        cnt = lengths.to(w_s.dtype)

    sw_safe = sw.clamp(min=1e-12)
    xv = swxx - swx * swx / sw_safe
    valid_base = (cnt >= _MIN_BLOK_PTS) & (xv > 0) & (sw > 0)

    if device.type == "cpu":
        cpu_csr = (
            np.ascontiguousarray(pos_sorted.numpy(), dtype=np.int64),
            np.ascontiguousarray(w_s.detach().numpy()),
            np.ascontiguousarray(wx_s.detach().numpy()),
            bin_ptr,
            patch_ptr,
            np.ascontiguousarray(sw.numpy()),
            np.ascontiguousarray(sw_safe.numpy()),
            np.ascontiguousarray(swx.numpy()),
            np.ascontiguousarray(xv.numpy()),
            np.ascontiguousarray(valid_base.numpy(), dtype=np.bool_),
        )

    def score(warped: Tensor) -> Tensor:
        if (
            cpu_csr is not None
            and warped.device.type == "cpu"
            and not (torch.is_grad_enabled() and warped.requires_grad)
            and not torch.compiler.is_compiling()
        ):
            from .numba_kernels import local_pearson_pairs_cpu

            return local_pearson_pairs_cpu(warped, *cpu_csr, _CMAX, ppow)

        flat = warped.reshape(-1)
        if mps_tiers is not None:
            if len(mps_tiers) == 1:
                _, pos_p, w_p, wx_p = mps_tiers[0]
                yp = flat[pos_p]
                wyp = w_p * yp
                swy = wyp.sum(dim=1)
                swyy = (wyp * yp).sum(dim=1)
                swxy = (wx_p * yp).sum(dim=1)
            else:
                swy = torch.zeros(P, dtype=warped.dtype, device=device)
                swyy = torch.zeros(P, dtype=warped.dtype, device=device)
                swxy = torch.zeros(P, dtype=warped.dtype, device=device)
                for tier_bins, pos_p, w_p, wx_p in mps_tiers:
                    yp = flat[pos_p]
                    wyp = w_p * yp
                    swy[tier_bins] = wyp.sum(dim=1)
                    swyy[tier_bins] = (wyp * yp).sum(dim=1)
                    swxy[tier_bins] = (wx_p * yp).sum(dim=1)
        elif device.type == "cuda":
            y = flat[pos_sorted]
            wy = w_s * y
            swy = _segment_sum(wy, lengths)
            swyy = _segment_sum(wy * y, lengths)
            swxy = _segment_sum(wx_s * y, lengths)
        else:
            y = flat[pos_sorted]
            wy = w_s * y
            swy = torch.zeros(P, dtype=wy.dtype, device=device).index_add(0, inv_sorted, wy)
            swyy = torch.zeros(P, dtype=wy.dtype, device=device).index_add(0, inv_sorted, wy * y)
            swxy = torch.zeros(P, dtype=wy.dtype, device=device).index_add(0, inv_sorted, wx_s * y)

        yv = swyy - swy * swy / sw_safe
        xy = swxy - swx * swy / sw_safe

        ok = valid_base & (yv > 0)
        denom = (xv * yv).clamp(min=1e-24).sqrt()
        pcor = (xy / denom).clamp(-_CMAX, _CMAX)
        p = torch.log((1.0 + pcor) / (1.0 - pcor))
        pabs = p.abs() if ppow == 1.0 else p.abs().pow(ppow)

        # Per-blok contributions, then reduce each blok into its patch deterministically.
        contrib = torch.where(ok, sw * p * pabs, torch.zeros_like(p))
        wcon = torch.where(ok, sw, torch.zeros_like(sw))
        if mps_patch is not None:
            idx_p, mask_p = mps_patch
            num = torch.where(mask_p, contrib[idx_p], torch.zeros_like(contrib[:1])).sum(dim=1)
            den = torch.where(mask_p, wcon[idx_p], torch.zeros_like(wcon[:1])).sum(dim=1)
        elif device.type == "cuda":
            num = _segment_sum(contrib, patch_counts)
            den = _segment_sum(wcon, patch_counts)
        else:
            num = torch.zeros(B, dtype=contrib.dtype, device=device).index_add(
                0, prep.bin_row, contrib
            )
            den = torch.zeros(B, dtype=wcon.dtype, device=device).index_add(0, prep.bin_row, wcon)
        agg = 0.25 * num / den.clamp(min=1e-12)
        return torch.where(den > 0, agg, torch.zeros_like(agg))

    return score


def lpc_value_pairs(base, warped, weight, prep, ppow=1.0) -> Tensor:
    """Per-patch LPC (higher == better): ``-value``."""
    return -local_pearson_value_pairs(base, warped, weight, prep, ppow)


def lpa_value_pairs(base, warped, weight, prep, ppow=1.0) -> Tensor:
    """Per-patch LPA (higher == better): ``|value|``."""
    return local_pearson_value_pairs(base, warped, weight, prep, ppow).abs()


def lpc_cost_batched(base, warped_batch, weight, blokset, ppow=1.0) -> Tensor:
    """Batched LPC (higher == better): ``-value`` per warped volume."""
    return -local_pearson_value_batched(base, warped_batch, weight, blokset, ppow)


def lpa_cost_batched(base, warped_batch, weight, blokset, ppow=1.0) -> Tensor:
    """Batched LPA (higher == better): ``|value|`` per warped volume."""
    return local_pearson_value_batched(base, warped_batch, weight, blokset, ppow).abs()


def lpc_cost(base, warped, weight, blokset, ppow: float = 1.0) -> Tensor:
    """LPC in ffs (higher == better) convention: ``-value``."""
    return -local_pearson_value(base, warped, weight, blokset, ppow)


def lpa_cost(base, warped, weight, blokset, ppow: float = 1.0) -> Tensor:
    """LPA in ffs (higher == better) convention: ``|value|``."""
    return local_pearson_value(base, warped, weight, blokset, ppow).abs()
