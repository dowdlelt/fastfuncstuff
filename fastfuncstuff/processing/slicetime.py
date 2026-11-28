"""GPU-accelerated slice-timing correction (matches 3dTshift).

Shifts each slice's time series so all slices appear to be acquired at
the same time within each TR.  Supports Fourier, polynomial (linear
through heptic), and windowed-sinc (wsinc5, wsinc9) interpolation.

Algorithm per-voxel (following AFNI's 3dTshift):
    1. Record original range
    2. Linear detrend (remove mean + slope)
    3. Record detrended range
    4. Temporal shift via chosen kernel
    5. Clip to detrended range
    6. Retrend (add mean + slope back)
    7. Clip to original range

Reference: https://github.com/afni/afni/blob/master/src/3dTshift.c
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm.auto import tqdm

from fastfuncstuff.utils import widest_float_dtype

try:
    from numba import config as _numba_config
    from numba import njit, prange
    from numba import set_num_threads as _numba_set_num_threads

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


def _interp_dtype(device: torch.device) -> torch.dtype:
    """Interpolation working dtype: float64, or float32 on MPS (no float64).

    Slice-timing shifts are interpolations whose error floor sits well below
    fMRI SNR, so float32 on MPS is acceptable (use ``-device cpu`` for the exact
    float64 path that matches 3dTshift bit-for-bit).
    """
    return widest_float_dtype(device)


def _row_chunk(n_rows: int, nt: int, device: torch.device) -> int:
    """Time series per chunk for the detrend -> shift -> retrend chain on ``device``.

    The per-row model is :func:`fastfuncstuff.memory.bytes_per_row_slicetime`.
    Bounds are 1..n_rows rather than the config's voxel-chunk defaults: a row is
    a whole time series, and one chunk covering the group is the common case.
    Planned once per shift group, so no cache flush.
    """
    from fastfuncstuff.memory import estimate_chunk_size

    n = max(1, n_rows)
    return estimate_chunk_size(
        n_voxels=n,
        n_timepoints=nt,
        n_regressors=0,
        device=device,
        operation="slicetime",
        min_chunk_size=1,
        max_chunk_size=n,
        empty_cache=False,
    )


# ---------------------------------------------------------------------------
# Slice timing loading
# ---------------------------------------------------------------------------


def load_slice_timing(path: str | Path) -> list[float]:
    """Load slice timing from a text file or BIDS sidecar JSON.

    Text file: one number per line (seconds), one per slice.
    JSON: expects a ``SliceTiming`` field (list of floats).

    In both cases, entry *i* gives the acquisition time offset (in seconds)
    for spatial slice *i* (slice 0 = first slice in the file = typically
    the most-inferior slice).
    """
    p = Path(path)
    text = p.read_text().strip()

    if p.suffix == ".json":
        data = json.loads(text)
        if "SliceTiming" not in data:
            raise ValueError(f"JSON file has no 'SliceTiming' field: {p}")
        return [float(v) for v in data["SliceTiming"]]

    # Plain text: one value per line
    vals = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        vals.append(float(line))
    return vals


# ---------------------------------------------------------------------------
# Linear detrend / retrend  (batched, works on any (N, nt) tensor)
# ---------------------------------------------------------------------------


def _linear_detrend(ts: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Remove mean + linear trend from (n_vox, nt) time series."""
    nt = ts.shape[1]
    t = torch.arange(nt, device=ts.device, dtype=ts.dtype)
    t_mean = (nt - 1) / 2.0
    t_centered = t - t_mean
    t_var = (t_centered * t_centered).sum()

    means = ts.mean(dim=1)
    slopes = ((ts - means[:, None]) * t_centered[None, :]).sum(dim=1) / t_var
    intercepts = means

    trend = intercepts[:, None] + slopes[:, None] * t_centered[None, :]
    detrended = ts - trend
    return detrended, intercepts, slopes


def _linear_retrend(ts: Tensor, intercepts: Tensor, slopes: Tensor) -> Tensor:
    """Add mean + linear trend back."""
    nt = ts.shape[1]
    t = torch.arange(nt, device=ts.device, dtype=ts.dtype)
    t_centered = t - (nt - 1) / 2.0
    return ts + intercepts[:, None] + slopes[:, None] * t_centered[None, :]


# ---------------------------------------------------------------------------
# Interpolation kernels — all operate on (n_vox, nt) batches
# ---------------------------------------------------------------------------


def _next_fft_size(n: int) -> int:
    """Next integer >= n that is a product of 2, 3, and 5 only."""
    while True:
        m = n
        while m % 2 == 0:
            m //= 2
        while m % 3 == 0:
            m //= 3
        while m % 5 == 0:
            m //= 5
        if m == 1:
            return n
        n += 1


def _shift_fourier(ts: Tensor, frac_shift: float) -> Tensor:
    """Shift via Fourier phase rotation.  Promoted to float64 (float32 on MPS)."""
    orig_dtype = ts.dtype
    dtype = _interp_dtype(ts.device)
    ts = ts.to(dtype)

    nt = ts.shape[1]
    nup = _next_fft_size(nt + 4)

    # Zero-pad
    padded = torch.zeros(ts.shape[0], nup, device=ts.device, dtype=dtype)
    padded[:, :nt] = ts

    # Forward FFT
    spec = torch.fft.rfft(padded, dim=1)

    # Phase shift: exp(-i * 2π * k * frac_shift / nup)
    nfreq = spec.shape[1]
    k = torch.arange(nfreq, device=ts.device, dtype=dtype)
    phase = -2.0 * math.pi * frac_shift * k / nup
    shift_kernel = torch.complex(torch.cos(phase), torch.sin(phase))
    spec = spec * shift_kernel[None, :]

    # Zero Nyquist imaginary part
    spec[:, -1] = spec[:, -1].real.to(spec.dtype)

    # Inverse FFT
    shifted = torch.fft.irfft(spec, n=nup, dim=1)
    return shifted[:, :nt].to(orig_dtype)


def _sinc(x: Tensor) -> Tensor:
    """Normalized sinc: sin(pi*x) / (pi*x), Taylor near zero."""
    result = torch.ones_like(x)
    ax = x.abs()
    big = ax >= 0.01
    px = math.pi * x[big]
    result[big] = torch.sin(px) / px
    small = (~big) & (ax > 0)
    result[small] = 1.0 - 1.6449341 * x[small] * x[small]
    return result


def _m3_window(x: Tensor) -> Tensor:
    """Minimum-sidelobe 3-term window.  Zero for |x| > 1."""
    result = (
        0.4243801 + 0.4973406 * torch.cos(math.pi * x) + 0.0782793 * torch.cos(2.0 * math.pi * x)
    )
    result[x.abs() > 1.0] = 0.0
    return result


def _fir_kernel(frac_shift: float, method: str) -> tuple[int, np.ndarray] | None:
    """Return ``(offset_0, weights_f64)`` for an FIR temporal shift, or None for fourier.

    Output sample ``t`` is ``sum_j weights[j] * x[t + offset_0 + j]`` with out-of-range
    samples treated as zero (matching AFNI's 3dTshift).
    """
    m = method.lower()
    if m == "fourier":
        return None
    af = -frac_shift
    ia = int(math.floor(af))
    aa = af - ia

    poly_orders = {"linear": 1, "cubic": 3, "quintic": 5, "heptic": 7}
    if m in poly_orders:
        order = poly_orders[m]
        half = order // 2
        n_pts = order + 1
        nodes = [float(-half + j) for j in range(n_pts)]
        w = np.empty(n_pts, dtype=np.float64)
        for j in range(n_pts):
            val = 1.0
            for k_idx in range(n_pts):
                if k_idx != j:
                    val *= (aa - nodes[k_idx]) / (nodes[j] - nodes[k_idx])
            w[j] = val
        return ia - half, w

    wsinc_hw = {"wsinc5": 5, "wsinc9": 9}
    if m in wsinc_hw:
        hw = wsinc_hw[m]
        offsets = np.arange(-(hw - 1), hw + 1, dtype=np.float64)
        dist = aa - offsets
        ad = np.abs(dist)
        sinc = np.ones_like(dist)
        big = ad >= 0.01
        px = math.pi * dist[big]
        sinc[big] = np.sin(px) / px
        small = (~big) & (ad > 0.0)
        sinc[small] = 1.0 - 1.6449341 * dist[small] * dist[small]
        x = dist / hw
        win = 0.4243801 + 0.4973406 * np.cos(math.pi * x) + 0.0782793 * np.cos(2.0 * math.pi * x)
        win[np.abs(x) > 1.0] = 0.0
        w = sinc * win
        wsum = float(w.sum())
        if abs(wsum) > 1e-10:
            w /= wsum
        return ia - (hw - 1), w

    raise ValueError(f"Unknown interpolation method: {method}")


def _shift_fir_conv1d(ts: Tensor, offset_0: int, weights_np: np.ndarray) -> Tensor:
    """Apply a 1-D zero-padded FIR shift to ``(n_vox, nt)`` via ``F.conv1d``."""
    orig_dtype = ts.dtype
    dtype = _interp_dtype(ts.device)
    x = ts.to(dtype)
    nt = x.shape[1]
    k = int(weights_np.size)
    lo = offset_0
    hi = offset_0 + k - 1
    if nt + lo <= 0 or nt - 1 + hi < 0:
        return torch.zeros_like(ts)

    # Slice the overlapping source range [src_start, src_end) and zero-pad outside [0, nt).
    src_start = max(0, lo)
    src_end = min(nt, nt + hi)
    pad_l = max(0, -lo)
    pad_r = max(0, hi)
    # Trim excess pad if the whole window shifted past one edge.
    src = x[:, src_start:src_end]
    need_len = nt + k - 1
    if src.shape[1] + pad_l + pad_r != need_len:
        pad_r = need_len - src.shape[1] - pad_l
    if pad_l > 0 or pad_r > 0:
        src = F.pad(src, (pad_l, pad_r), mode="constant", value=0.0)
    w = torch.as_tensor(weights_np, dtype=dtype, device=ts.device).view(1, 1, k)
    out = F.conv1d(src.unsqueeze(1), w).squeeze(1)
    return out.to(orig_dtype)


def _shift_polynomial(ts: Tensor, frac_shift: float, order: int) -> Tensor:
    """Shift using Lagrange polynomial interpolation.  Promoted to float64.

    order: 1=linear, 3=cubic, 5=quintic, 7=heptic
    """
    method = {1: "linear", 3: "cubic", 5: "quintic", 7: "heptic"}[order]
    kern = _fir_kernel(frac_shift, method)
    assert kern is not None
    return _shift_fir_conv1d(ts, kern[0], kern[1])


def _shift_wsinc(ts: Tensor, frac_shift: float, half_width: int) -> Tensor:
    """Windowed-sinc shift.  Promoted to float64.  half_width=5 or 9."""
    method = {5: "wsinc5", 9: "wsinc9"}[half_width]
    kern = _fir_kernel(frac_shift, method)
    assert kern is not None
    return _shift_fir_conv1d(ts, kern[0], kern[1])


if _HAS_NUMBA:

    @njit(parallel=True, cache=True)
    def _slicetime_fir_cpu_numba(
        vol_in: np.ndarray,
        vol_out: np.ndarray,
        slices: np.ndarray,
        offset_0: int,
        weights: np.ndarray,
        ignore: int,
    ) -> None:
        """Fused detrend -> FIR shift -> clamp -> retrend -> clamp on CPU.

        Processes contiguous 32-voxel spatial tiles so DRAM reads/writes along
        (nt, nz, ny*nx) hit sequential cache lines while each voxel's time series
        stays L1-resident in float64 across detrend, shift, and retrend.
        """
        nt_total = vol_in.shape[0]
        n_vox = vol_in.shape[2]
        nt = nt_total - ignore
        n_slices = slices.shape[0]
        k_len = weights.shape[0]
        t_mean = 0.5 * (nt - 1)
        t_var = 0.0
        for t in range(nt):
            dt = t - t_mean
            t_var += dt * dt
        inv_nt = 1.0 / nt
        inv_tvar = 1.0 / t_var if t_var > 0.0 else 0.0

        tile = 32
        n_tiles = (n_vox + tile - 1) // tile
        total_tasks = n_slices * n_tiles

        for task in prange(total_tasks):
            si = task // n_tiles
            ti = task - si * n_tiles
            kk = slices[si]
            v0 = ti * tile
            v1 = v0 + tile
            if v1 > n_vox:
                v1 = n_vox
            nv = v1 - v0

            tile_in = np.empty((nv, nt), dtype=np.float32)
            tile_out = np.empty((nv, nt), dtype=np.float32)
            for t in range(nt):
                t_in = ignore + t
                for dv in range(nv):
                    tile_in[dv, t] = vol_in[t_in, kk, v0 + dv]

            buf = np.empty(nt, dtype=np.float64)
            for dv in range(nv):
                # 1. Copy to float64 + orig range + linear trend
                x0 = float(tile_in[dv, 0])
                orig_min = x0
                orig_max = x0
                sum_x = 0.0
                sum_tx = 0.0
                for t in range(nt):
                    x = float(tile_in[dv, t])
                    buf[t] = x
                    if x < orig_min:
                        orig_min = x
                    if x > orig_max:
                        orig_max = x
                    sum_x += x
                    sum_tx += (t - t_mean) * x
                mean = sum_x * inv_nt
                slope = sum_tx * inv_tvar

                # 2. Detrend + detrended range
                dt_min = 1e308
                dt_max = -1e308
                for t in range(nt):
                    d = buf[t] - (mean + slope * (t - t_mean))
                    buf[t] = d
                    if d < dt_min:
                        dt_min = d
                    if d > dt_max:
                        dt_max = d

                # 3. FIR shift + clamp + retrend + clamp
                for t in range(nt):
                    s0 = t + offset_0
                    acc = 0.0
                    j_start = 0 if s0 >= 0 else -s0
                    j_end = k_len if s0 + k_len <= nt else nt - s0
                    for j in range(j_start, j_end):
                        acc += weights[j] * buf[s0 + j]
                    if acc < dt_min:
                        acc = dt_min
                    elif acc > dt_max:
                        acc = dt_max
                    acc += mean + slope * (t - t_mean)
                    if acc < orig_min:
                        acc = orig_min
                    elif acc > orig_max:
                        acc = orig_max
                    tile_out[dv, t] = np.float32(acc)

            for t in range(nt):
                t_out = ignore + t
                for dv in range(nv):
                    vol_out[t_out, kk, v0 + dv] = tile_out[dv, t]


# ---------------------------------------------------------------------------
# Shift dispatcher
# ---------------------------------------------------------------------------


def shift_timeseries(ts: Tensor, frac_shift: float, method: str = "fourier") -> Tensor:
    """Shift a batch of time series by frac_shift samples.

    Parameters
    ----------
    ts : (n_vox, nt)
    frac_shift : float — shift in units of TR (fractional samples)
    method : str — interpolation method

    Returns
    -------
    (n_vox, nt) shifted time series
    """
    if abs(frac_shift) < 1e-6:
        return ts.clone()

    method = method.lower()
    if method == "fourier":
        return _shift_fourier(ts, frac_shift)
    elif method == "linear":
        return _shift_polynomial(ts, frac_shift, order=1)
    elif method == "cubic":
        return _shift_polynomial(ts, frac_shift, order=3)
    elif method == "quintic":
        return _shift_polynomial(ts, frac_shift, order=5)
    elif method == "heptic":
        return _shift_polynomial(ts, frac_shift, order=7)
    elif method == "wsinc5":
        return _shift_wsinc(ts, frac_shift, half_width=5)
    elif method == "wsinc9":
        return _shift_wsinc(ts, frac_shift, half_width=9)
    else:
        raise ValueError(f"Unknown interpolation method: {method}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def slicetime_correct(
    vol4d: Tensor,
    slice_timing: list[float],
    tr: float,
    tzero: float | None = None,
    method: str = "fourier",
    ignore: int = 0,
    device: torch.device | None = None,
    verbose: bool = False,
) -> Tensor:
    """Apply slice-timing correction to a 4D volume.

    Parameters
    ----------
    vol4d : (nt, nz, ny, nx) float tensor
        Input 4D time series in our internal convention.
    slice_timing : list of float
        Per-slice acquisition time offsets in seconds.  Entry *i* gives the
        time offset for spatial slice *i* (slice 0 = most inferior / first
        in file).  Length must equal nz.
    tr : float
        Repetition time in seconds.
    tzero : float, optional
        Target time to align all slices to (seconds within TR).
        Default: mean of slice_timing (same as 3dTshift default).
    method : str
        Interpolation: fourier, linear, cubic, quintic, heptic, wsinc5, wsinc9.
    ignore : int
        Number of initial volumes to skip (pass through unchanged).
    device : torch.device, optional
        Device for computation.
    verbose : bool
        Print progress info.

    Returns
    -------
    (nt, nz, ny, nx) float tensor — corrected 4D volume.
    """
    # `device` is where the arithmetic runs; the series stays where the caller holds
    # it and comes back there. A series too big for the card is held on the host and
    # streamed through the GPU a chunk of time series at a time ([[Device management]]).
    compute = device if device is not None else vol4d.device
    source = vol4d.device

    nt, nz, ny, nx = vol4d.shape

    if len(slice_timing) != nz:
        raise ValueError(f"slice_timing has {len(slice_timing)} entries but volume has {nz} slices")

    if tzero is None:
        tzero = sum(slice_timing) / len(slice_timing)

    if verbose:
        print(
            f"  slicetime: {nz} slices, TR={tr:.4f}s, tzero={tzero:.4f}s, "
            f"method={method}, device={compute}"
        )

    nt_shift = nt - ignore

    # Group slices by fractional shift → batch all slices with same shift
    shift_groups: dict[float, list[int]] = {}
    for kk in range(nz):
        fshift = -(tzero - slice_timing[kk]) / tr
        fshift_key = round(fshift, 10)
        shift_groups.setdefault(fshift_key, []).append(kk)

    skip_slices = [kk for f, ss in shift_groups.items() if abs(f) < 1e-6 for kk in ss]
    n_skip = len(skip_slices)
    groups_to_shift = {f: ss for f, ss in shift_groups.items() if abs(f) >= 1e-6}

    # Fast CPU path for FIR kernels: one L1-resident Numba pass per 32-voxel tile,
    # avoiding the full-volume clone, per-group permute copies, and 18-tap DRAM traffic.
    use_cpu_fir = (
        _HAS_NUMBA
        and compute.type == "cpu"
        and source.type == "cpu"
        and vol4d.dtype == torch.float32
        and nt_shift >= 2
        and method.lower() != "fourier"
    )
    if use_cpu_fir:
        out = torch.empty_like(vol4d)
        if ignore > 0:
            out[:ignore] = vol4d[:ignore]
        if skip_slices:
            out[ignore:, skip_slices] = vol4d[ignore:, skip_slices]
        vol_in_np = vol4d.contiguous().view(nt, nz, ny * nx).numpy()
        vol_out_np = out.view(nt, nz, ny * nx).numpy()
        _numba_set_num_threads(min(max(1, torch.get_num_threads()), _numba_config.NUMBA_NUM_THREADS))
        pbar = tqdm(
            total=nz - n_skip,
            desc="  Slicetime",
            unit="slices",
            disable=not verbose,
            leave=False,
        )
        for fshift, slices in groups_to_shift.items():
            kern = _fir_kernel(fshift, method)
            assert kern is not None
            offset_0, weights = kern
            _slicetime_fir_cpu_numba(
                vol_in_np,
                vol_out_np,
                np.asarray(slices, dtype=np.int64),
                int(offset_0),
                weights,
                int(ignore),
            )
            pbar.update(len(slices))
        pbar.close()
        if verbose:
            print(
                f"  slicetime: {nz} slices done, {len(shift_groups)} unique shifts "
                f"({n_skip} at tzero, skipped)"
            )
        return out

    out = vol4d.clone()
    pbar = tqdm(
        total=nz - n_skip,
        desc="  Slicetime",
        unit="slices",
        disable=not verbose,
        leave=False,
    )

    hp_dtype = _interp_dtype(compute)
    for fshift, slices in groups_to_shift.items():
        n_slices = len(slices)

        # Gather all voxels from all slices in this group → (n_slices * ny*nx, nt_shift)
        slabs = vol4d[ignore:, slices, :, :]  # (nt_shift, n_slices, ny, nx)
        ts_all = slabs.permute(1, 2, 3, 0).reshape(-1, nt_shift).contiguous()
        n_rows = ts_all.shape[0]
        chunk = _row_chunk(n_rows, nt_shift, compute)
        shifted_all = ts_all if chunk >= n_rows else torch.empty_like(ts_all)

        for r0 in range(0, n_rows, chunk):
            ts = ts_all[r0 : r0 + chunk].to(compute)

            # 1. Record original range
            orig_min = ts.min(dim=1).values
            orig_max = ts.max(dim=1).values

            # 2. Detrend (stay in hp_dtype through shift + retrend to skip redundant casts)
            ts_hp = ts.to(hp_dtype)
            ts_dt, intercepts, slopes = _linear_detrend(ts_hp)

            # 3. Record detrended range
            dt_min = ts_dt.min(dim=1).values
            dt_max = ts_dt.max(dim=1).values

            # 4. Shift — one call for all voxels in this chunk of the shift group
            ts_shifted = shift_timeseries(ts_dt, fshift, method=method)

            # 5. Clip to detrended range
            ts_shifted = ts_shifted.clamp(min=dt_min[:, None], max=dt_max[:, None])

            # 6. Retrend
            ts_shifted = _linear_retrend(ts_shifted, intercepts, slopes).to(ts.dtype)

            # 7. Clip to original range
            ts_shifted = ts_shifted.clamp(min=orig_min[:, None], max=orig_max[:, None])
            if chunk >= n_rows:
                shifted_all = ts_shifted.to(source)
            else:
                shifted_all[r0 : r0 + chunk] = ts_shifted.to(source)
            del ts, ts_hp, ts_dt, ts_shifted, intercepts, slopes

        # Scatter back: (n_slices*ny*nx, nt_shift) → (nt_shift, n_slices, ny, nx)
        ts_back = shifted_all.reshape(n_slices, ny, nx, nt_shift).permute(3, 0, 1, 2)
        out[ignore:, slices, :, :] = ts_back

        pbar.update(n_slices)

    pbar.close()

    if verbose:
        print(
            f"  slicetime: {nz} slices done, {len(shift_groups)} unique shifts "
            f"({n_skip} at tzero, skipped)"
        )

    return out


def temporal_resample(
    vol4d: Tensor,
    tr_old: float,
    tr_new: float,
    method: str = "cubic",
    device: torch.device | None = None,
    verbose: bool = False,
) -> Tensor:
    """Resample a 4D volume to a new TR grid via temporal interpolation.

    After slice-timing correction all slices share the same temporal grid
    (at ``tr_old``).  This function resamples onto a new grid with spacing
    ``tr_new``, which is typically shorter (upsampling) so that event onsets
    align to TR boundaries — a requirement for GLMsingle-style analysis.

    Parameters
    ----------
    vol4d : (nt_old, nz, ny, nx) float tensor
    tr_old : float
        Current TR in seconds.
    tr_new : float
        Desired output TR in seconds.
    method : str
        Interpolation: 'linear', 'cubic' (default).
    device : torch.device, optional
    verbose : bool

    Returns
    -------
    (nt_new, nz, ny, nx) float tensor at the new TR.
    """
    # Computed slice by slice on `device`; the series and the result stay on the
    # caller's device, so a host-held series streams through the GPU a slice at a time.
    compute = device if device is not None else vol4d.device

    nt_old, nz, ny, nx = vol4d.shape

    # Total duration = (nt_old - 1) * tr_old  (from first to last sample)
    total_duration = (nt_old - 1) * tr_old
    nt_new = int(total_duration / tr_new) + 1

    if verbose:
        print(f"  resample: {nt_old} vols @ {tr_old:.4f}s -> {nt_new} vols @ {tr_new:.4f}s")
        print(f"  duration: {total_duration:.2f}s, method: {method}")

    # Build old and new time grids (float32 on MPS, which has no float64)
    grid_dtype = _interp_dtype(compute)
    t_old = torch.arange(nt_old, device=compute, dtype=grid_dtype) * tr_old
    t_new = torch.arange(nt_new, device=compute, dtype=grid_dtype) * tr_new

    # Clamp new times to old range (avoid extrapolation)
    t_new = t_new.clamp(max=t_old[-1].item())

    # Process slice-by-slice to keep memory manageable
    out = torch.zeros(nt_new, nz, ny, nx, device=vol4d.device, dtype=vol4d.dtype)

    for kk in range(nz):
        # (ny*nx, nt_old) — each voxel's time series as a row
        ts = vol4d[:, kk, :, :].to(compute).reshape(nt_old, -1).T.to(grid_dtype)

        if method == "linear":
            # Find insertion indices for t_new in t_old
            idx = torch.searchsorted(t_old, t_new).clamp(1, nt_old - 1)
            t0 = t_old[idx - 1]
            t1 = t_old[idx]
            w = ((t_new - t0) / (t1 - t0)).unsqueeze(0)  # (1, nt_new)
            v0 = ts[:, idx - 1]  # (n_vox, nt_new)
            v1 = ts[:, idx]
            interp = v0 * (1 - w) + v1 * w

        elif method == "cubic":
            # Cubic Hermite (Catmull-Rom) spline interpolation
            idx = torch.searchsorted(t_old, t_new).clamp(1, nt_old - 1)
            t0 = t_old[idx - 1]
            t1 = t_old[idx]
            frac = (t_new - t0) / (t1 - t0)  # (nt_new,)
            f = frac.unsqueeze(0)  # (1, nt_new)
            f2 = f * f
            f3 = f2 * f

            # Catmull-Rom basis
            h00 = 2 * f3 - 3 * f2 + 1
            h10 = f3 - 2 * f2 + f
            h01 = -2 * f3 + 3 * f2
            h11 = f3 - f2

            # Values at grid points
            p0 = ts[:, idx - 1]
            p1 = ts[:, idx]

            # Tangents (finite difference, clamped at boundaries)
            im1 = (idx - 2).clamp(0)
            ip1 = idx.clamp(max=nt_old - 1)
            m0 = (ts[:, idx] - ts[:, im1]) / 2.0
            m1 = (ts[:, ip1] - ts[:, idx - 1]) / 2.0

            # Scale tangents by the interval length (for non-uniform grids, though
            # here we have a uniform grid so dt = tr_old for all intervals)
            interp = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1

        else:
            raise ValueError(f"Unknown resample method: {method}. Use 'linear' or 'cubic'.")

        # (n_vox, nt_new) -> (nt_new, ny, nx)
        out[:, kk, :, :] = interp.to(vol4d.dtype).T.reshape(nt_new, ny, nx).to(out.device)

    if verbose:
        print(f"  resample: done ({nt_new} output volumes)")

    return out


def tween_midpoints(
    vol4d: Tensor,
    method: str = "linear",
    device: torch.device | None = None,
    verbose: bool = False,
) -> Tensor:
    """Resample a 4D series onto the MIDPOINTS between consecutive frames.

    Slice-timing-agnostic: ignores any timing table and applies a single uniform
    half-TR shift to every voxel, so output frame ``k`` is the interpolated value at
    continuous time ``k + 0.5`` — the midpoint of input frames ``k`` and ``k + 1``.
    Returns ``nt - 1`` frames (the ``k = nt-1`` midpoint would fall past the last
    acquired sample and is dropped). The TR is unchanged — the midpoints are still one
    TR apart, just offset by half a TR.

    ``method='linear'`` (the default for this operation) makes each output frame the
    plain average of its two bracketing frames — literally "the sample in between",
    with no sinc ringing or leakage from distant samples. Higher-order methods
    (``cubic``/``fourier``/``wsinc*`` …) are selectable but reach beyond the two
    neighbours, which is usually not what a midpoint tween wants.

    Parameters
    ----------
    vol4d : (nt, nz, ny, nx) float tensor
    method : str — interpolation method (default 'linear' = neighbour average)

    Returns
    -------
    (nt - 1, nz, ny, nx) float tensor at the inter-frame midpoints.
    """
    if vol4d.ndim != 4:
        raise ValueError(f"tween expects a 4D series, got {vol4d.ndim}D")
    # As in slicetime_correct: computed on `device` in chunks of time series, returned
    # on the caller's device, so the float64 working copies never span the volume.
    compute = device if device is not None else vol4d.device
    nt, nz, ny, nx = vol4d.shape
    if nt < 2:
        raise ValueError(f"tween needs ≥2 frames, got {nt}")

    # out[i] = ts_cont(i + 0.5): a -0.5-sample shift (shift_timeseries: out[i] = ts(i - s)).
    frac = -0.5
    ts_all = vol4d.reshape(nt, -1).T  # (n_vox, nt)
    n_rows = ts_all.shape[0]
    rows = torch.empty((n_rows, nt - 1), dtype=vol4d.dtype, device=vol4d.device)
    dtype = _interp_dtype(compute)
    t_shift = (torch.arange(nt, device=compute, dtype=dtype) - frac) - (nt - 1) / 2.0
    chunk = _row_chunk(n_rows, nt, compute)

    for r0 in range(0, n_rows, chunk):
        ts = ts_all[r0 : r0 + chunk].to(compute)
        # Detrend → shift residual → RE-add the trend at the SHIFTED grid (t = i - frac).
        # This keeps a linear trend exact at the midpoints — so 'linear' stays the plain
        # neighbour average — while sparing the Fourier/sinc methods the ringing a
        # non-periodic drift would otherwise cause. (The usual same-grid retrend would
        # bias every frame by slope·0.5.)
        detr, intercepts, slopes = _linear_detrend(ts.to(dtype))
        shifted = shift_timeseries(detr.to(ts.dtype), frac, method=method).to(dtype)
        retr = shifted + intercepts[:, None] + slopes[:, None] * t_shift[None, :]
        # Drop the trailing frame, whose midpoint falls past the last acquired sample.
        rows[r0 : r0 + chunk] = retr[:, : nt - 1].to(vol4d.dtype).to(rows.device)
        del ts, detr, shifted, retr, intercepts, slopes

    out = rows.T.reshape(nt - 1, nz, ny, nx)

    if verbose:
        print(f"  tween: {nt} -> {nt - 1} midpoint frames (method={method})")
    return out
