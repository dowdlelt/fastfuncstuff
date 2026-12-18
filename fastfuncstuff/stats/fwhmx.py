"""3dFWHMx-faithful whole-volume smoothness estimation (classic + ACF).

This mirrors AFNI ``3dFWHMx`` (``mri_fwhm.c``), which estimates the *overall*
spatial blurring of an image, NOT the per-voxel local ACF that ``3dLocalACF`` /
:mod:`fastfuncstuff.stats.localstat` computes. The two are easy to confuse but
use different sample dimensions:

* ``3dLocalACF`` correlates neighbouring voxels **across time** (per-voxel-pair
  temporal correlation) and produces a spatially-varying map.
* ``3dFWHMx`` correlates neighbouring voxels **across space** within each
  sub-brick, normalised by that sub-brick's spatial variance, then **averages
  the ACF over sub-bricks**. One (a, b, c, FWHM) per dataset (here: per run).

For residual smoothness / cluster-correction (``3dClustSim -acf``) the FWHMx
estimator is the correct one, so ``ffs_reml -save_acf`` uses this module.

Faithful details replicated from ``mri_fwhm.c``:

* Classic Forman 1-difference FWHM per axis (``mri_estimate_FWHM_1dif``), used
  both as a reported diagnostic and to set the default ACF radius.
* Default ACF radius ``max(2.999 * combined_FWHM, 3.999 * cbrt(dx·dy·dz))``
  (``3dFWHMx.c``); geometric-mean combination over axes and sub-bricks.
* Spatial ACF ``mag[δ] = mean_t[ Σ_x (v-x̄)(v(x+δ)-x̄) / (fvar_t·(n_δ-1)) ]``
  (``mri_estimate_ACF`` + ``THD_estimate_ACF``), sphere cluster subsampled to
  ``NCLU_GOAL`` points like ``get_ACF_cluster``.
* Model ``a·exp(-r²/2b²)+(1-a)·exp(-r/c)`` fit (``ACF_cluster_to_modelE``) —
  reuses the batched Powell/LM fitter in :mod:`localstat`.

Memory: sub-bricks are streamed in timepoint chunks sized by the Memory module,
so peak VRAM is a few 3-D volumes rather than the whole 4-D residual stack.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.memory import get_available_memory
from fastfuncstuff.stats.localstat import (
    build_neighborhood,
    fit_acf_batched,
)
from fastfuncstuff.utils import linalg_device

# AFNI get_ACF_cluster point budget (mri_fwhm.c).
_NCLU_BASE = 111
_NCLU_GOAL = 666
_S2F = 2.35482  # sqrt(8 ln 2), sigma -> FWHM


@dataclass
class FWHMxResult:
    """Per-run smoothness estimate (see :func:`estimate_fwhmx_run`)."""

    a: float
    b: float
    c: float
    fwhm: float  # ACF effective FWHM (mm)
    radius: float  # ACF radius actually used (mm)
    classic_fwhm: tuple[float, float, float]  # Forman 1-diff (x, y, z) mm
    classic_combined: float  # geometric-mean combined classic FWHM (mm)
    n_subbricks: int  # timepoints that contributed
    # Per-axis ACF FWHM (mm), in volume_shape order. AFNI reports only the radial
    # (isotropic) `fwhm`; this fits the same model separately along each axis, which
    # matters for a resel product FWHMx*FWHMy*FWHMz on anisotropic data. -1.0 per axis
    # where the fit had too few offsets to be meaningful.
    acf_fwhm_axes: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    # The empirical ACF the model was fitted to: mean correlation by radius (mm), one
    # bin per distinct offset distance, as 3dFWHMx -acf writes it. Empty when unfitted.
    acf_r: tuple[float, ...] = ()
    acf_y: tuple[float, ...] = ()


# ---------------------------------------------------------------------------
# Classic Forman 1-difference FWHM (mri_estimate_FWHM_1dif), batched over time
# ---------------------------------------------------------------------------


def _spatial_mean_demean(vol: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor, int]:
    """Return (mean_t, demeaned_masked_vol, fvar_t, count).

    ``vol`` is (T, Z, Y, X); ``mask`` is (Z, Y, X) bool. The demeaned volume is
    zeroed outside the mask so cross-products with out-of-mask neighbours vanish
    (AFNI only accumulates GOOD-GOOD pairs). ``fvar_t`` is the per-sub-brick
    spatial variance over the mask, exactly ``(Σf² - (Σf)²/n)/(n-1)``.
    """
    count = int(mask.sum())
    m = mask.unsqueeze(0)  # (1, Z, Y, X)
    fsum = (vol * m).sum(dim=(1, 2, 3), dtype=torch.float64)  # (T,)
    mean = fsum / max(count, 1)
    vd = (vol - mean.view(-1, 1, 1, 1).to(vol.dtype)) * m
    # float64 accumulation (not a full float64 copy of vd -- that doubles VRAM).
    fvar = (vd * vd).sum(dim=(1, 2, 3), dtype=torch.float64) / max(count - 1, 1)
    return mean, vd, fvar, count


def _axis_diff_var(vol: Tensor, mask: Tensor, axis: int) -> Tensor:
    """Per-sub-brick variance of the forward first difference along ``axis``.

    ``axis`` is a spatial axis of ``vol`` (1=z, 2=y, 3=x); the corresponding
    mask axis is ``axis-1``. Matches ``mri_estimate_FWHM_1dif``: a difference is
    counted only when both voxels are in the mask; variance uses the same
    ``(Σd² - (Σd)²/n)/(n-1)`` form and returns 0 when fewer than 6 pairs.
    """
    lo = [slice(None)] * 4
    hi = [slice(None)] * 4
    lo[axis] = slice(0, -1)
    hi[axis] = slice(1, None)
    d = vol[tuple(hi)] - vol[tuple(lo)]  # (T, ...)

    mlo = [slice(None)] * 3
    mhi = [slice(None)] * 3
    mlo[axis - 1] = slice(0, -1)
    mhi[axis - 1] = slice(1, None)
    valid = (mask[tuple(mhi)] & mask[tuple(mlo)]).unsqueeze(0)  # (1, ...)
    cnt = int(valid.sum())
    if cnt < 6:
        return torch.zeros(vol.shape[0], dtype=torch.float64, device=vol.device)
    # float64 accumulation over float32 differences (no float64 volume copy).
    # Differences of a smooth field are ~zero-mean, so dsum**2/cnt << dsq and the
    # subtraction is well-conditioned.
    dv = d * valid  # float32
    dsum = dv.sum(dim=(1, 2, 3), dtype=torch.float64)
    dsq = (dv * dv).sum(dim=(1, 2, 3), dtype=torch.float64)
    return (dsq - dsum * dsum / cnt) / (cnt - 1)


def _forman_fwhm(var: Tensor, dvar: Tensor, vox_mm: float) -> Tensor:
    """FWHM per sub-brick from noise/derivative variance (Forman formula).

    ``arg = 1 - 0.5*dvar/var``; ``FWHM = 2.35482*sqrt(-1/(4 ln arg))*vox`` where
    ``0 < arg < 1``, else NaN (invalid, dropped from the geometric mean).
    """
    arg = 1.0 - 0.5 * dvar / var.clamp_min(1e-30)
    ok = (arg > 0.0) & (arg < 1.0)
    fwhm = torch.full_like(arg, float("nan"))
    safe = arg.clamp(1e-12, 1 - 1e-12)
    fwhm[ok] = _S2F * torch.sqrt(-1.0 / (4.0 * torch.log(safe[ok]))) * vox_mm
    return fwhm


def _classic_accumulate(
    vol: Tensor, mask: Tensor, widths: tuple[float, float, float], log_s: list, n_s: list
) -> int:
    """Add a (T, ...) chunk's per-axis log Forman FWHMs into ``log_s`` / ``n_s`` (for
    the geometric mean over sub-bricks); returns how many sub-bricks had variance."""
    _, _, fvar, _count = _spatial_mean_demean(vol, mask)
    for ax, width in enumerate(widths, start=1):
        arr = _forman_fwhm(fvar, _axis_diff_var(vol, mask, ax), width)
        good = arr[torch.isfinite(arr) & (arr > 0)]
        if good.numel():
            log_s[ax - 1] += float(torch.log(good).sum().item())
            n_s[ax - 1] += good.numel()
    return int((fvar > 0).sum().item())


def classic_fwhm(vol: Tensor, mask: Tensor, voxdims: tuple[float, float, float]) -> float:
    """3dFWHMx's combined classic (Forman 1-difference) FWHM of a ``(T, s0, s1, s2)``
    stack inside ``mask`` -- the number 3dBlurToFWHM steers by, without the ACF pass."""
    log_s, n_s = [0.0, 0.0, 0.0], [0, 0, 0]
    w0, w1, w2 = (abs(float(v)) for v in voxdims)
    widths = (w0, w1, w2)
    _classic_accumulate(vol, mask.to(torch.bool), widths, log_s, n_s)
    return _geom_combine(*(float(np.exp(log_s[i] / n_s[i])) if n_s[i] else 0.0 for i in range(3)))


# ---------------------------------------------------------------------------
# ACF cluster (get_ACF_cluster) + radius binning (ACF_cluster_to_modelE)
# ---------------------------------------------------------------------------


def _trigref(corder: int, nvals: int, device) -> Tensor:
    """AFNI's ``THD_build_trigref`` baseline: (nvals, 2*corder+3).

    Columns are ``1``, ``(t-tmid)*fac``, ``((t-tmid)*fac)^2`` and then ``corder``
    sin/cos pairs at ``2*pi*k/nvals`` (``thd_detrend.c:559``) -- the same basis
    3dDespike uses, deliberately not a polynomial one.
    """
    device = linalg_device(device)  # float64 throughout; Metal has none
    t = torch.arange(nvals, dtype=torch.float64, device=device)
    tm = 0.5 * (nvals - 1.0)
    fac = 2.0 / nvals
    cols = [torch.ones(nvals, dtype=torch.float64, device=device), (t - tm) * fac]
    cols.append(((t - tm) * fac) ** 2)
    for k in range(1, corder + 1):
        fq = (2.0 * np.pi * k) / nvals
        cols.append(torch.sin(fq * t))
        cols.append(torch.cos(fq * t))
    return torch.stack(cols, dim=1)


def _acf_cluster(radius_mm: float, voxdims: tuple[float, float, float]) -> tuple[Tensor, Tensor]:
    """Sphere offsets + per-offset radii for the ACF, subsampled like AFNI.

    ``build_neighborhood`` gives the full ``MCW_spheremask`` (radius-sorted,
    centre first). ``get_ACF_cluster`` caps the count at ``NCLU_GOAL`` by keeping
    the central ``NCLU_BASE`` points and striding the outer shell; replicated
    here so the offset loop stays cheap on large radii.
    """
    nb = build_neighborhood(f"SPHERE({radius_mm})", voxdims)
    offs, radii = nb.offsets, nb.radii  # (P,3), (P,) sorted ascending, centre @0
    p = offs.shape[0]
    if p <= _NCLU_GOAL:
        return offs, radii
    dp = max(1, int(round((p - _NCLU_BASE) / (_NCLU_GOAL - _NCLU_BASE))))
    outer = torch.arange(_NCLU_BASE, p, dp)
    keep = torch.cat([torch.arange(_NCLU_BASE), outer])
    return offs[keep], radii[keep]


def _collapse_radius_bins(radii: Tensor, mag: Tensor) -> tuple[Tensor, Tensor]:
    """Collapse offsets whose radii agree within 1% (ACF_cluster_to_modelE).

    Averages the per-offset ACF magnitudes within each group; the group radius
    is its smallest member. Returns (bin_radii, bin_mag), both 1-D float64.
    """
    order = torch.argsort(radii)
    r = radii[order].tolist()
    y = mag[order].tolist()
    br: list[float] = []
    bm: list[float] = []
    i, n = 0, len(r)
    while i < n:
        thr = r[i] * 1.01
        j = i + 1
        while j < n and r[j] <= thr:
            j += 1
        br.append(r[i])
        bm.append(float(np.mean(y[i:j])))
        i = j
    return (
        torch.tensor(br, dtype=torch.float64),
        torch.tensor(bm, dtype=torch.float64),
    )


# ---------------------------------------------------------------------------
# Main entry: one run's residuals -> FWHMxResult
# ---------------------------------------------------------------------------


def estimate_fwhmx_run(
    resid_2d: Tensor,
    voxel_mask: Tensor,
    volume_shape: tuple[int, int, int],
    voxdims: tuple[float, float, float],
    *,
    radius_mm: float | None = None,
    demed: bool = False,
    unif: bool = False,
    corder: int | None = None,
    unif_scale: str = "mad",
    device: torch.device | None = None,
    progress: bool = True,
    progress_desc: str = "FWHMx",
) -> FWHMxResult:
    """3dFWHMx classic + ACF estimate for a single run.

    Args:
        resid_2d: (n_masked, n_time) residual timeseries; rows correspond to the
            True voxels of ``voxel_mask`` in row-major order.
        voxel_mask: bool (or 0/1) mask on ``volume_shape`` the residual rows
            live on.
        volume_shape: ``(s0, s1, s2)`` grid, in the same axis order the voxel
            index is flattened (e.g. NIfTI ``(nx, ny, nz)``).
        voxdims: per-axis voxel widths (mm), aligned to ``volume_shape`` —
            ``voxdims[i]`` is the width of ``volume_shape[i]``.
        radius_mm: ACF radius; None → AFNI's data-driven default.
        demed: subtract each voxel's temporal median before estimating
            (``3dFWHMx -demed``).
        unif: divide each voxel by its temporal MAD after de-medianing, so the
            spatial variance is uniform (``3dFWHMx -unif``; implies ``demed``).
            AFNI turns this on automatically whenever ``-detrend`` is used — it
            markedly changes the ACF on data with spatially non-uniform variance
            (high-res, anisotropic), and removes a spurious non-monotonic bump
            at larger lags. Applied to both the classic and ACF passes.
        corder: ``3dFWHMx -detrend``. None (default) detrends nothing, which is
            right for input that is already residuals. ``-1`` picks AFNI's own
            default order ``n_time // 30``; a positive value sets it directly.
            Detrending implies ``unif`` (AFNI: "-detrend disables -demed, and
            includes -unif"). Pass this for *raw* timeseries: low-frequency drift
            is spatially structured, so leaving it in biases the spatial ACF.
        unif_scale: what ``unif`` divides each voxel by. ``"mad"`` (AFNI's, after
            de-medianing) or ``"sd"`` (after de-meaning). A MAD from n points has
            ~1.17/sqrt(n) relative error, spatially white, which reads as roughness:
            on noise of known width the classic FWHM comes out -9% at 40 time points
            and -3% at 120, and the ACF grows a white nugget (a 0.994 -> 0.973 at 40).
            The SD is within ~1% at any length, and is what ``stats.blur_to``'s
            neighbour-correlation estimate equals. Keep ``"mad"`` for 3dFWHMx parity.
        progress: show a tqdm bar over timepoint chunks and the offset loop.

    Returns:
        :class:`FWHMxResult`. ``classic_fwhm`` is per axis, in ``volume_shape``
        order.
    """
    if device is None:
        device = resid_2d.device if resid_2d.is_cuda else torch.device("cpu")
    device = linalg_device(device)  # float64 throughout; Metal has none

    # AFNI -detrend: project out the trigonometric baseline before anything else
    # (3dFWHMx.c:546 -> THD_build_trigref), and force -unif as AFNI does.
    if corder is not None:
        n_v = int(resid_2d.shape[1])
        order = n_v // 30 if corder < 0 else int(corder)
        if order > 0 and 2 * order + 3 < n_v:
            ref = _trigref(order, n_v, resid_2d.device)
            # Least-squares projection: r <- r - (r @ ref) @ pinv(ref'ref) @ ref'.
            q = plinalg.qr(ref.to(torch.float32))[0].to(resid_2d.device)
            resid_2d = resid_2d - (resid_2d @ q) @ q.T
            unif = True
            demed = True

    # AFNI de-median / uniformize (THD_estimate_ACF's demed/unif). Scale is
    # irrelevant to the ACF, but dividing each voxel by its temporal MAD makes
    # the per-voxel variance uniform, which is what actually changes the spatial
    # correlation on non-stationary data. Done once here so both passes see it.
    if unif and unif_scale == "sd":
        resid_2d = resid_2d - resid_2d.mean(dim=1, keepdim=True)
        sd = resid_2d.std(dim=1, keepdim=True)
        resid_2d = resid_2d / torch.where(sd > 0, sd, torch.ones_like(sd))
    elif demed or unif:
        med = resid_2d.median(dim=1, keepdim=True).values
        resid_2d = resid_2d - med
        if unif:
            mad = resid_2d.abs().median(dim=1, keepdim=True).values
            resid_2d = resid_2d / torch.where(mad > 0, mad, torch.ones_like(mad))
    mask = voxel_mask.reshape(volume_shape).to(device).to(torch.bool)
    # Work in the mask's bounding box: every pass is dense over the box, and outside the
    # mask is zeros. Cropping keeps the row-major order of the mask voxels, so the residual
    # rows are unchanged. Half the work on a 1.1 mm run (box = 48% of the grid, 2026-12-02).
    nz = mask.nonzero()
    if nz.numel():
        lo, hi = nz.min(0).values.tolist(), (nz.max(0).values + 1).tolist()
        mask = mask[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    s0, s1, s2 = (int(s) for s in mask.shape)
    v0, v1, v2 = (abs(float(v)) for v in voxdims)  # widths aligned to axes 0,1,2
    n_time = int(resid_2d.shape[1])

    # Timepoint chunk sized to fit a handful of float32 working volumes (vol,
    # demeaned copy, transient products). Diagnostics run AFTER the fit -- a
    # stage boundary -- so the flush in get_available_memory is wanted here; it
    # sizes against the driver's free figure, so tensors still resident from the
    # fit are accounted for. ~6 planes/timepoint covers the working copies.
    plane_bytes = s0 * s1 * s2 * 4
    avail = get_available_memory(device)
    tchunk = max(1, min(n_time, int(avail // max(1, plane_bytes * 6))))

    # First pass over chunks: classic FWHM (Forman) to fix the ACF radius.
    # Volume axes 1/2/3 correspond to grid axes 0/1/2 with widths v0/v1/v2;
    # per-axis FWHMs are combined by geometric mean over sub-bricks.
    log_s = [0.0, 0.0, 0.0]
    n_s = [0, 0, 0]
    n_bricks = 0

    chunks = list(range(0, n_time, tchunk))
    bar1 = tqdm(
        chunks,
        desc=f"{progress_desc}: classic",
        leave=False,
        disable=not progress or len(chunks) < 2,
    )
    on_cpu = device.type == "cpu"
    if on_cpu:  # fused numba passes: the torch forms below are memory-bound on the CPU
        from fastfuncstuff.processing.numba_kernels import fwhm_moments, numba_threads

        mask_np = mask.numpy()
        count = int(mask_np.sum())
        pairs = [
            int((mask[tuple(_shift(ax, 1))] & mask[tuple(_shift(ax, 0))]).sum()) for ax in range(3)
        ]
        moments = []
    for t0 in bar1:
        t1 = min(n_time, t0 + tchunk)
        vol = _scatter(resid_2d[:, t0:t1], mask, (t1 - t0, s0, s1, s2), device)
        if on_cpu:
            with numba_threads():
                mom = torch.from_numpy(fwhm_moments(vol.numpy(), mask_np))
            mean = mom[:, 0] / max(count, 1)
            fvar = (mom[:, 1] - mom[:, 0] ** 2 / max(count, 1)) / max(count - 1, 1)
            moments.append((mean, fvar))
            for ax, width in enumerate((v0, v1, v2)):
                n_p = pairs[ax]
                if n_p < 6:
                    continue
                dvar = (mom[:, 3 + 2 * ax] - mom[:, 2 + 2 * ax] ** 2 / n_p) / (n_p - 1)
                arr = _forman_fwhm(fvar, dvar, width)
                good = arr[torch.isfinite(arr) & (arr > 0)]
                log_s[ax] += float(torch.log(good).sum())
                n_s[ax] += good.numel()
            n_bricks += int((fvar > 0).sum())
        else:
            n_bricks += _classic_accumulate(vol, mask, (v0, v1, v2), log_s, n_s)
        del vol

    classic = tuple(float(np.exp(log_s[i] / n_s[i])) if n_s[i] else 0.0 for i in range(3))
    combined = _geom_combine(*classic)

    if radius_mm is None:
        radius_mm = max(2.999 * combined, 3.999 * float(np.cbrt(v0 * v1 * v2)))

    # build_neighborhood maps its returned offset columns to (voxdims[2],
    # voxdims[1], voxdims[0]); pass widths reversed so column c aligns to our
    # grid axis c (and the per-offset radii use the matching width).
    offsets, radii_off = _acf_cluster(radius_mm, (v2, v1, v0))
    offsets = offsets.to(device)
    n_off = offsets.shape[0]

    # nacf[δ]: number of GOOD-GOOD pairs at each offset (constant over time).
    nacf = torch.zeros(n_off, dtype=torch.float64, device=device)
    s_acc = torch.zeros(n_off, dtype=torch.float64, device=device)  # Σ_t dot/fvar
    offs_list = offsets.tolist()

    bar2 = tqdm(
        total=len(chunks) * n_off,
        desc=f"{progress_desc}: ACF",
        leave=False,
        disable=not progress or len(chunks) * n_off < 200,
    )
    nout = 0
    first = True
    for t0 in chunks:
        t1 = min(n_time, t0 + tchunk)
        vol = _scatter(resid_2d[:, t0:t1], mask, (t1 - t0, s0, s1, s2), device)
        if on_cpu:
            from fastfuncstuff.processing.numba_kernels import acf_offset_sums

            mean, fvar = moments[t0 // tchunk]
            valid_t = fvar > 0
            inv_fvar = torch.where(valid_t, 1.0 / fvar.clamp_min(1e-30), torch.zeros_like(fvar))
            nout += int(valid_t.sum())
            if first:
                kmin, kmax = _row_extents(mask_np)
                maskf = mask_np.astype(np.float32)
                offs_np = offsets.cpu().numpy()
                for oi, (o0, o1, o2) in enumerate(offs_list):
                    a0, a1 = max(0, -o0), s0 - max(0, o0)
                    b0, b1 = max(0, -o1), s1 - max(0, o1)
                    c0, c1 = max(0, -o2), s2 - max(0, o2)
                    mc = mask[a0:a1, b0:b1, c0:c1]
                    ms = mask[a0 + o0 : a1 + o0, b0 + o1 : b1 + o1, c0 + o2 : c1 + o2]
                    nacf[oi] = (mc & ms).sum()
            with numba_threads():
                s_acc += torch.from_numpy(
                    acf_offset_sums(
                        vol.numpy(), maskf, mean.numpy(), inv_fvar.numpy(), offs_np, kmin, kmax
                    )
                )
            bar2.update(n_off)
            first = False
            del vol
            continue
        _, vd, fvar, _count = _spatial_mean_demean(vol, mask)
        del vol
        valid_t = fvar > 0
        inv_fvar = torch.where(valid_t, 1.0 / fvar.clamp_min(1e-30), torch.zeros_like(fvar))
        nout += int(valid_t.sum().item())
        for oi, (o0, o1, o2) in enumerate(offs_list):
            a0, a1 = max(0, -o0), s0 - max(0, o0)
            b0, b1 = max(0, -o1), s1 - max(0, o1)
            c0, c1 = max(0, -o2), s2 - max(0, o2)
            center = vd[:, a0:a1, b0:b1, c0:c1]
            shifted = vd[:, a0 + o0 : a1 + o0, b0 + o1 : b1 + o1, c0 + o2 : c1 + o2]
            # float32 spatial reduction (~2.5x faster than float64 on consumer
            # GPUs, and the hot inner op). vd is already demeaned so there is no
            # catastrophic cancellation; torch's tree reduction keeps the error
            # far below the FWHM tolerance. Only the tiny (T,) accumulate is f64.
            dot = (center * shifted).sum(dim=(1, 2, 3))
            s_acc[oi] += (dot.to(torch.float64) * inv_fvar).sum()
            if first:
                mc = mask[a0:a1, b0:b1, c0:c1]
                ms = mask[a0 + o0 : a1 + o0, b0 + o1 : b1 + o1, c0 + o2 : c1 + o2]
                nacf[oi] = (mc & ms).sum()  # stays on the device: no sync per offset
            bar2.update(1)
        first = False
        del vd
    bar2.close()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # mag[δ] = mean_t[ dot_t / (fvar_t (n_δ-1)) ]; centre (δ=0) yields 1 exactly.
    denom = (nacf - 1.0).clamp_min(1.0) * max(nout, 1)
    mag = (s_acc / denom).cpu()
    bin_r, bin_y = _collapse_radius_bins(radii_off, mag)

    a, b, c, fwhm = fit_acf_curve(bin_r, bin_y, device)
    axes_fwhm = _per_axis_acf_fwhm(offsets.cpu(), radii_off, mag, device)
    return FWHMxResult(
        a=a,
        b=b,
        c=c,
        fwhm=fwhm,
        radius=float(radius_mm),
        classic_fwhm=classic,
        classic_combined=combined,
        n_subbricks=n_bricks,
        acf_fwhm_axes=axes_fwhm,
        acf_r=tuple(float(v) for v in bin_r),
        acf_y=tuple(float(v) for v in bin_y),
    )


def _shift(axis: int, hi: int) -> list[slice]:
    """Slices of a 3-D mask for the forward-difference pair along ``axis``: hi=1 the
    upper voxel, hi=0 the lower."""
    sl = [slice(None)] * 3
    sl[axis] = slice(1, None) if hi else slice(0, -1)
    return sl


def _row_extents(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and one-past-last mask voxel along the last axis of each (i, j) row; an
    empty row gets an empty range."""
    any_ = mask.any(axis=2)
    kmin = np.where(any_, mask.argmax(axis=2), mask.shape[2]).astype(np.int64)
    kmax = np.where(any_, mask.shape[2] - mask[:, :, ::-1].argmax(axis=2), 0).astype(np.int64)
    return kmin, kmax


def _scatter(chunk: Tensor, mask: Tensor, shape: tuple[int, int, int, int], device) -> Tensor:
    """Place (n_masked, T) residual columns onto a (T, Z, Y, X) grid."""
    vol = torch.zeros(shape, dtype=torch.float32, device=device)
    vol[:, mask] = chunk.to(device).float().T
    return vol


def _geom_combine(cx: float, cy: float, cz: float) -> float:
    """Geometric mean over the positive per-axis FWHMs (3dFWHMx default -geom)."""
    vals = [v for v in (cx, cy, cz) if v > 0]
    if not vals:
        return 0.0
    return float(np.exp(np.mean(np.log(vals))))


def _afni_model_fwhm(a: float, b: float, c: float, bin_r: Tensor) -> float:
    """AFNI-faithful FWHM from a fitted ACF model (``ACF_cluster_to_modelE``).

    3dFWHMx does NOT report the analytic half-max of ``a e^{-r²/2b²}+(1-a)e^{-r/c}``.
    It evaluates the *fitted model* at the discrete ACF radius bins (including
    r=0) and linearly interpolates where that sampled curve crosses 0.5, then
    doubles the radius (``interp_inverse_floatvec`` + ``interp_floatvec``,
    mri_fwhm.c:1211-1218). On coarsely-sampled high-res data this sits a few
    percent below the analytic value, so we replicate it for drop-in parity;
    ``a, b, c`` (what 3dClustSim consumes) come straight from the fit.
    """
    r = bin_r.to(torch.float64)
    model = a * torch.exp(-0.5 * r * r / (b * b)) + (1.0 - a) * torch.exp(-r / c)
    below = (model < 0.5).nonzero(as_tuple=False)
    if below.numel() == 0:  # never crosses 0.5 within the sampled radii
        return -1.0
    i = int(below[0].item())
    if i == 0:
        return 0.0
    m0, m1 = float(model[i - 1]), float(model[i])
    r0, r1 = float(r[i - 1]), float(r[i])
    t = (m0 - 0.5) / (m0 - m1) if m0 != m1 else 0.0
    return 2.0 * (r0 + t * (r1 - r0))


def _per_axis_acf_fwhm(
    offsets: Tensor, radii: Tensor, mag: Tensor, device
) -> tuple[float, float, float]:
    """FWHM (mm) along each grid axis from the axis-aligned ACF samples.

    3dFWHMx fits its (a, b, c) model to the *radially* binned ACF, so it reports one
    isotropic FWHM. The resel product FWHMx*FWHMy*FWHMz wants three, and on anisotropic
    acquisitions (thick slices) the radial number is wrong for every axis. The offsets
    lying on each axis are already in ``mag``, so this costs no extra passes.

    The 3-parameter model is not fitted here: within the default ACF radius an axis
    carries only a handful of distinct radii (four at 3 mm voxels), which will not
    constrain three parameters. Instead the sampled curve is interpolated to its half
    maximum and doubled -- the same discrete-crossing rule :func:`_afni_model_fwhm`
    applies to the fitted model, just applied to the measurements directly.

    Returns -1.0 for an axis whose curve never reaches 0.5 within the sampled radii.
    """
    del device  # all reductions here are tiny; stay on the CPU tensors
    out: list[float] = []
    for ax in range(3):
        others = [i for i in range(3) if i != ax]
        on_axis = (offsets[:, others[0]] == 0) & (offsets[:, others[1]] == 0)
        idx = on_axis.nonzero(as_tuple=False).flatten()
        if idx.numel() < 2:
            out.append(-1.0)
            continue
        # +delta and -delta share a radius; average them, and keep radii ascending.
        r_ax = radii[idx].to(torch.float64)
        y_ax = mag[idx].to(torch.float64)
        uniq: dict[float, list[float]] = {}
        for r_v, y_v in zip(r_ax.tolist(), y_ax.tolist(), strict=True):
            uniq.setdefault(round(r_v, 6), []).append(y_v)
        rs = sorted(uniq)
        ys = [float(np.mean(uniq[r])) for r in rs]
        out.append(_half_max_crossing(rs, ys))
    return (out[0], out[1], out[2])


def _half_max_crossing(rs: list[float], ys: list[float]) -> float:
    """Twice the radius where the sampled curve (rs, ys) first falls below 0.5."""
    for i in range(1, len(rs)):
        if ys[i] < 0.5:
            y0, y1 = ys[i - 1], ys[i]
            r0, r1 = rs[i - 1], rs[i]
            t = (y0 - 0.5) / (y0 - y1) if y0 != y1 else 0.0
            return 2.0 * (r0 + t * (r1 - r0))
    return -1.0


def fit_acf_curve(bin_r: Tensor, bin_y: Tensor, device) -> tuple[float, float, float, float]:
    """Fit ACF(r)=a e^{-r²/2b²}+(1-a)e^{-r/c} and return (a, b, c, FWHM)."""
    device = linalg_device(device)  # float64 throughout; Metal has none
    if bin_r.numel() < 5:
        return -1.0, -1.0, -1.0, -1.0
    radii = bin_r.to(device=device).to(torch.float64)
    y = bin_y.to(device=device).to(torch.float64).view(1, -1)
    w = torch.ones_like(y)
    a, b, c, _ok = fit_acf_batched(radii, y, w)
    af, bf, cf = float(a.item()), float(b.item()), float(c.item())
    return af, bf, cf, _afni_model_fwhm(af, bf, cf, bin_r)
