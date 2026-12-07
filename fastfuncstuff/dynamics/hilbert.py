"""Shared analytic-signal (Hilbert) and cortical N-depth sampling primitives.

Both ``ffs_plexica`` (Complex PCA / Complex ICA) and ``ffs_dynaica`` (LEiDA and
sliding-window dFC) share two front-end operations:

1. **Analytic signal via FFT Hilbert transform** — batched on GPU/CPU with
   exact parity to ``scipy.signal.hilbert`` for both even and odd lengths, plus
   optional Tukey edge tapering to suppress Gibbs ringing at run boundaries.
2. **Cortical N-depth ribbon sampling** — samples 4-D fMRI volumes onto white/pial
   meshes across ``N`` equivolume or equidistant depths (default 3: deep, mid,
   superficial), returning a tidy ``(V_total, D, T)`` representation plus
   per-hemisphere metadata so downstream decompositions and surface renderers
   stay geometry-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from fastfuncstuff.connectivity.prep import build_cleaner
from fastfuncstuff.design.builder import legendre_polynomials
from fastfuncstuff.memory import get_available_memory


def clean_run_series(
    runs: list[np.ndarray],
    *,
    polort: int = 2,
    passband: tuple[float, float] | None = None,
    tr: float = 1.0,
    device: torch.device | None = None,
) -> list[np.ndarray]:
    """Per-run rank-safe Legendre detrend + optional passband via ``connectivity.prep.build_cleaner``."""
    if polort < 0 and passband is None:
        return runs
    dev = device or torch.device("cpu")
    out: list[np.ndarray] = []
    for arr in runs:
        n_t = int(arr.shape[1])
        poly = legendre_polynomials(n_t, polort) if polort >= 0 else None
        cleaner = build_cleaner(
            [poly],
            [0],
            n_t,
            tr=tr,
            passband=passband,
        )
        t_in = torch.as_tensor(arr, dtype=torch.float32)
        cleaned = cleaner.apply(t_in, device=dev, out_device=torch.device("cpu"))
        out.append(cleaned.numpy().astype(np.float32, copy=False))
    return out


def _hilbert_multiplier(n: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Frequency-domain multiplier matching ``scipy.signal.hilbert`` for length ``n``."""
    h = torch.zeros(n, device=device, dtype=dtype)
    if n <= 0:
        return h
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    return h


def analytic_signal(
    x: Tensor,
    *,
    dim: int = -1,
    conjugate: bool = False,
    taper_frac: float = 0.0,
    chunk_rows: int | None = None,
) -> Tensor:
    """Compute the analytic signal along ``dim`` via FFT Hilbert transform.

    Matches ``scipy.signal.hilbert(x, axis=dim)`` to floating-point precision.
    For 2-D ``(N, T)`` inputs with ``dim=-1`` (the standard voxel/ROI-by-time
    layout), large matrices are chunked along the feature axis using
    :func:`fastfuncstuff.memory.estimate_chunk_size` so whole-brain or
    multi-depth cortical runs never blow VRAM.

    Parameters
    ----------
    x : Tensor
        Real-valued input tensor (float32 or float64).
    dim : int, default -1
        Time axis along which to apply the Hilbert transform.
    conjugate : bool, default False
        If True, return the complex conjugate (Bolt et al. 2022 CPCA convention).
    taper_frac : float, default 0.0
        Optional cosine-taper fraction ``[0, 0.5]`` applied to each end of the
        time axis before the FFT (reduces boundary ringing on unpadded runs).
    chunk_rows : int, optional
        Override automatic row chunk size for 2-D ``dim=-1`` inputs.
    """
    if x.is_complex():
        return x.conj() if conjugate else x

    dim = dim % x.ndim
    n = int(x.shape[dim])
    if n == 0:
        out_dtype = torch.complex128 if x.dtype == torch.float64 else torch.complex64
        return torch.empty(x.shape, device=x.device, dtype=out_dtype)

    real_dtype = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    x = x.to(dtype=real_dtype)
    h = _hilbert_multiplier(n, x.device, real_dtype)

    taper: Tensor | None = None
    if taper_frac > 0.0:
        if not 0.0 < taper_frac <= 0.5:
            raise ValueError(f"taper_frac must be in [0, 0.5], got {taper_frac}")
        taper_np = _tukey_window(n, alpha=2.0 * taper_frac)
        taper = torch.as_tensor(taper_np, device=x.device, dtype=real_dtype)

    # Chunk 2-D (V, T) along rows to keep FFT workspace bounded.
    if x.ndim == 2 and dim == 1:
        n_rows = int(x.shape[0])
        elem_bytes = 8 if real_dtype == torch.float64 else 4
        # Input + complex FFT + output ≈ 6x real bytes per element.
        bytes_per_row = max(1, n * elem_bytes * 6)
        avail = max(get_available_memory(x.device), bytes_per_row)
        step = (
            int(chunk_rows)
            if chunk_rows is not None
            else max(1, min(n_rows, int(avail // bytes_per_row)))
        )
        out_dtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64
        out = torch.empty((n_rows, n), device=x.device, dtype=out_dtype)
        for start in range(0, n_rows, step):
            end = min(start + step, n_rows)
            blk = x[start:end]
            if taper is not None:
                blk = blk * taper.unsqueeze(0)
            xf = torch.fft.fft(blk, dim=1)
            xf.mul_(h.unsqueeze(0))
            z = torch.fft.ifft(xf, dim=1)
            if conjugate:
                z = z.conj()
            out[start:end] = z
        return out

    work = x
    if taper is not None:
        shape = [1] * x.ndim
        shape[dim] = n
        work = work * taper.view(shape)
    xf = torch.fft.fft(work, dim=dim)
    shape = [1] * x.ndim
    shape[dim] = n
    xf = xf * h.view(shape)
    z = torch.fft.ifft(xf, dim=dim)
    return z.conj() if conjugate else z


def instantaneous_phase(
    x: Tensor,
    *,
    dim: int = -1,
    trim_edges: int = 0,
    taper_frac: float = 0.0,
) -> Tensor:
    """Instantaneous phase in ``[-pi, pi]`` via Hilbert transform.

    Parameters
    ----------
    x : Tensor
        Real-valued time series.
    dim : int, default -1
        Time axis.
    trim_edges : int, default 0
        Number of frames to drop from each end after Hilbert transform
        (LEiDA uses ``trim_edges=1`` to remove the first and last boundary TRs).
    """
    z = analytic_signal(x, dim=dim, conjugate=False, taper_frac=taper_frac)
    phase = torch.angle(z)
    if trim_edges > 0:
        n = phase.shape[dim % phase.ndim]
        if 2 * trim_edges >= n:
            raise ValueError(f"trim_edges={trim_edges} leaves no timepoints for length {n}")
        slices = [slice(None)] * phase.ndim
        slices[dim % phase.ndim] = slice(trim_edges, n - trim_edges)
        phase = phase[tuple(slices)]
    return phase


def _tukey_window(n: int, alpha: float) -> np.ndarray:
    """Tukey (tapered cosine) window of length ``n`` with taper fraction ``alpha``."""
    if n <= 1 or alpha <= 0.0:
        return np.ones(n, dtype=np.float64)
    if alpha >= 1.0:
        return np.hanning(n)
    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    w = np.ones(n, dtype=np.float64)
    left = x < alpha / 2.0
    right = x > (1.0 - alpha / 2.0)
    w[left] = 0.5 * (1.0 + np.cos(2.0 * np.pi / alpha * (x[left] - alpha / 2.0)))
    w[right] = 0.5 * (1.0 + np.cos(2.0 * np.pi / alpha * (x[right] - 1.0 + alpha / 2.0)))
    return w


def depth_fractions(n_depths: int) -> np.ndarray:
    """Bin-centre depth fractions in ``(0, 1)`` from white (0) to pial (1).

    For ``n_depths=3`` this returns ``[1/6, 3/6, 5/6]`` (deep, mid, superficial);
    for ``n_depths=1`` it returns ``[0.5]`` (midthickness).
    """
    if n_depths < 1:
        raise ValueError(f"n_depths must be >= 1, got {n_depths}")
    return (np.arange(n_depths, dtype=np.float64) + 0.5) / float(n_depths)


def depth_labels(n_depths: int) -> list[str]:
    """Human-readable names for ``n_depths`` cortical depth bins (deep -> superficial)."""
    if n_depths == 1:
        return ["mid"]
    if n_depths == 3:
        return ["deep", "mid", "superficial"]
    return [f"depth_{i + 1}" for i in range(n_depths)]


@dataclass
class CorticalDepthData:
    """Multi-depth cortical ribbon time series sampled from 4-D volume(s).

    ``series`` has shape ``(V_total, D, T)`` float32 (or ``list`` of per-run
    ``(V_total, D, T_r)`` arrays) where ``V_total`` is the concatenation of the
    included hemispheres (ordered ``lh`` then ``rh``).
    """

    runs: list[np.ndarray]  # each (V_total, D, T_r) float32
    depths: np.ndarray  # (D,) float64 in (0, 1)
    depth_names: list[str]
    method: str  # "equivolume" or "equidistant"
    hemis: list[dict]  # [{"hemi": "lh", "start": 0, "stop": V_lh, "cortex": mask}, ...]
    valid_mask: np.ndarray  # (V_total,) bool: cortex & finite across depths/runs
    tr: float

    @property
    def n_vertices(self) -> int:
        return int(self.hemis[-1]["stop"]) if self.hemis else 0

    @property
    def n_depths(self) -> int:
        return int(self.depths.size)

    def stacked_runs(self, *, valid_only: bool = True) -> list[np.ndarray]:
        """Return each run reshaped to ``(V_sel * D, T_r)`` with vertex-major order.

        Row ``v * D + d`` corresponds to vertex ``v`` at depth ``d``.
        """
        out: list[np.ndarray] = []
        for arr in self.runs:
            sub = arr[self.valid_mask] if valid_only else arr
            v_sel, d, t = sub.shape
            out.append(sub.reshape(v_sel * d, t))
        return out

    def unpack_vertex_depth(
        self, values: np.ndarray, *, valid_only: bool = True
    ) -> dict[str, np.ndarray]:
        """Unpack ``(K, V_sel * D)`` or ``(V_sel * D,)`` back to per-hemi ``(V_h, D, K)``."""
        arr = np.asarray(values)
        is_1d = arr.ndim == 1
        if is_1d:
            arr = arr[None, :]  # (1, F)
        k = arr.shape[0]
        d = self.n_depths
        v_tot = self.n_vertices
        full = np.zeros((v_tot, d, k), dtype=arr.dtype)
        if valid_only:
            full[self.valid_mask] = arr.reshape(k, -1, d).transpose(1, 2, 0)
        else:
            full[:] = arr.reshape(k, v_tot, d).transpose(1, 2, 0)
        out: dict[str, np.ndarray] = {}
        for info in self.hemis:
            h_arr = full[info["start"] : info["stop"]]
            out[info["hemi"]] = h_arr[..., 0] if is_1d else h_arr
        return out


def sample_volumes_to_depths(
    volume_paths: list[str],
    hemispheres: dict,
    *,
    n_depths: int = 3,
    method: str = "equivolume",
    device: torch.device | None = None,
    tr_override: float | None = None,
) -> CorticalDepthData:
    """Sample 4-D NIfTI volume(s) across ``n_depths`` cortical depths on white/pial meshes.

    Reuses :func:`fastfuncstuff.surface.profiles.sample_depths` so equivolume
    interpolation matches ``ffs_util_surfplot`` and ``ffs_nwarp -surf``.
    """
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.surface.mesh import vertex_areas
    from fastfuncstuff.surface.profiles import sample_depths

    if method not in ("equivolume", "equidistant"):
        raise ValueError(f"depth method must be 'equivolume' or 'equidistant', got {method!r}")

    fracs = depth_fractions(n_depths)
    ordered_hemis = [h for h in ("lh", "rh") if h in hemispheres]
    if not ordered_hemis:
        ordered_hemis = list(hemispheres.keys())

    # Precompute vertex areas once for equivolume mode.
    areas: dict[str, tuple[np.ndarray | None, np.ndarray | None]] = {}
    hemi_meta: list[dict] = []
    offset = 0
    for h in ordered_hemis:
        hemi = hemispheres[h]
        w = hemi.states["white"]
        p = hemi.states["pial"]
        n_v = int(w.shape[0])
        if method == "equivolume":
            areas[h] = (vertex_areas(w, hemi.faces), vertex_areas(p, hemi.faces))
        else:
            areas[h] = (None, None)
        cortex = (
            np.asarray(hemi.cortex, dtype=bool)
            if getattr(hemi, "cortex", None) is not None
            else np.ones(n_v, dtype=bool)
        )
        hemi_meta.append({"hemi": h, "start": offset, "stop": offset + n_v, "cortex": cortex})
        offset += n_v

    runs: list[np.ndarray] = []
    tr_val = float(tr_override) if tr_override is not None else 0.0
    valid = np.concatenate([m["cortex"] for m in hemi_meta])

    for path in volume_paths:
        img = load_nifti(path)
        if tr_val <= 0.0:
            zooms = img.header.get_zooms()
            tr_val = float(zooms[3]) if len(zooms) > 3 and zooms[3] > 0 else 1.0
        data = np.asarray(img.dataobj, dtype=np.float32)
        if data.ndim == 3:
            data = data[..., None]
        parts: list[np.ndarray] = []
        for h in ordered_hemis:
            hemi = hemispheres[h]
            w_area, p_area = areas[h]
            reads = sample_depths(
                hemi.states["white"],
                hemi.states["pial"],
                data,
                img.affine,
                fracs,
                white_area=w_area,
                pial_area=p_area,
                device=device,
            )  # (V_h, D, T)
            parts.append(reads.astype(np.float32, copy=False))
        merged = np.concatenate(parts, axis=0)  # (V_total, D, T)
        # Drop vertices that are non-finite or flat across time at any depth.
        finite_v = np.isfinite(merged).all(axis=(1, 2))
        var_v = merged.std(axis=2).min(axis=1) > 1e-8
        valid &= finite_v & var_v
        runs.append(merged)

    return CorticalDepthData(
        runs=runs,
        depths=fracs,
        depth_names=depth_labels(n_depths),
        method=method,
        hemis=hemi_meta,
        valid_mask=valid,
        tr=tr_val,
    )
