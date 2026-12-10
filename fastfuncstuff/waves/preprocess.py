"""Volume-to-ribbon surface projection and temporal preprocessing for cortical waves.

Projects 4D BOLD NIfTI volumes onto equivolume midthickness or mid-cortex ribbon
bands using :func:`fastfuncstuff.surface.projection.depth_surfaces` and
:class:`fastfuncstuff.surface.sampling.VolumeSampler`, extracts repetition time
from NIfTI headers, and applies Legendre polynomial detrending plus optional
zero-phase FFT bandpass filtering.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from tqdm.auto import tqdm

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.glm.core import construct_polynomial_matrix
from fastfuncstuff.surface.projection import depth_surfaces
from fastfuncstuff.surface.sampling import VolumeSampler
from fastfuncstuff.surface.volume_depth import RibbonSurfaces

__all__ = [
    "extract_nifti_tr",
    "preprocess_surface_timeseries",
    "project_volume_to_ribbon",
]


def extract_nifti_tr(img) -> float | None:
    """Return repetition time in seconds from a nibabel NIfTI header, or ``None``.

    Converts millisecond / microsecond ``xyzt_units`` to seconds when present.
    """
    header = getattr(img, "header", None)
    if header is None:
        return None
    zooms = header.get_zooms()
    if len(zooms) < 4:
        return None
    tr = float(zooms[3])
    if not math.isfinite(tr) or tr <= 0.0:
        return None
    if hasattr(header, "get_xyzt_units"):
        _, t_unit = header.get_xyzt_units()
        if t_unit == "msec":
            tr /= 1000.0
        elif t_unit == "usec":
            tr /= 1e6
    return tr


def project_volume_to_ribbon(
    volume: np.ndarray,
    affine: np.ndarray,
    ribbon: RibbonSurfaces,
    *,
    depth_frac: float = 0.5,
    depth_range: tuple[float, float] | None = None,
    n_depth_samples: int = 3,
    equivolume: bool = True,
    interp: str = "linear",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample a 4D BOLD volume ``(X, Y, Z, T)`` onto a cortical ribbon surface.

    Parameters
    ----------
    volume : (X, Y, Z, T) array
        4D functional image data.
    affine : (4, 4) array
        Voxel-to-scanner RAS affine transform.
    ribbon : RibbonSurfaces
        Hemisphere white/pial meshes and optional cortex mask in scanner RAS.
    depth_frac : float, default 0.5
        Single cortical depth fraction (0 = white, 1 = pial) used when
        ``depth_range`` is ``None``.
    depth_range : (lo, hi) tuple of float, optional
        If given, averages ``n_depth_samples`` equivolume surfaces spanning
        ``[lo, hi]`` (e.g. ``(0.2, 0.8)`` for mid-cortex ribbon averaging).
    n_depth_samples : int, default 3
        Number of depth surfaces sampled across ``depth_range``.
    equivolume : bool, default True
        Use equivolume (Bok) depth placement rather than equidistant.
    interp : {"linear", "cubic", "nearest"}, default "linear"
        Interpolation mode forwarded to :class:`VolumeSampler`.

    Returns
    -------
    midthickness_vertices : (V, 3) float64 array
        Equivolume midthickness surface coordinates (at depth 0.5).
    faces : (F, 3) int64 array
        Triangle indices.
    timeseries : (V, T) float32 array
        Projected surface timeseries.
    cortex_mask : (V,) bool array
        True for cortical vertices (all True when ``ribbon.cortex`` is None).
    """
    vol = np.asarray(volume)
    if vol.ndim != 4:
        raise ValueError(f"expected a 4D (X, Y, Z, T) volume, got shape {vol.shape}")

    faces = np.asarray(ribbon.faces, dtype=np.int64)
    if depth_range is not None:
        lo, hi = float(depth_range[0]), float(depth_range[1])
        if lo > hi:
            raise ValueError(f"depth_range must satisfy lo <= hi, got ({lo}, {hi})")
        n_samp = max(1, int(n_depth_samples))
        fractions = np.linspace(lo, hi, n_samp, dtype=np.float64)
    else:
        fractions = np.array([float(depth_frac)], dtype=np.float64)

    sample_surfs = depth_surfaces(
        ribbon.white, ribbon.pial, faces, fractions, equivolume=equivolume
    )
    if depth_range is None and abs(float(depth_frac) - 0.5) < 1e-12:
        mid_verts = np.asarray(sample_surfs[0], dtype=np.float64)
    else:
        mid_verts = np.asarray(
            depth_surfaces(ribbon.white, ribbon.pial, faces, [0.5], equivolume=equivolume)[0],
            dtype=np.float64,
        )

    n_verts = mid_verts.shape[0]
    n_time = vol.shape[3]
    ts = np.empty((n_verts, n_time), dtype=np.float32)

    for t in tqdm(
        range(n_time),
        desc=f"Projecting {ribbon.name} ribbon",
        leave=True,
        disable=n_time < 20,
    ):
        sampler = VolumeSampler(vol[..., t], affine, mode=interp)
        vals = sampler(sample_surfs)  # (K, V)
        ts[:, t] = vals.mean(axis=0, dtype=np.float64).astype(np.float32)

    if ribbon.cortex is not None:
        cortex_mask = np.asarray(ribbon.cortex, dtype=bool).copy()
    else:
        cortex_mask = np.ones(n_verts, dtype=bool)

    return mid_verts, faces, ts, cortex_mask


def preprocess_surface_timeseries(
    timeseries: np.ndarray,
    tr: float,
    *,
    detrend_order: int = 2,
    fmin: float | None = None,
    fmax: float | None = None,
    cortex_mask: np.ndarray | None = None,
    device: torch.device | None = None,
) -> np.ndarray:
    """Legendre polynomial detrending and optional zero-phase FFT bandpass filter.

    Handles medial-wall (``~cortex_mask``) and zero-variance vertices cleanly by
    setting them to zero without producing NaNs.

    Parameters
    ----------
    timeseries : (V, T) array
        Surface timeseries.
    tr : float
        Repetition time in seconds (must be positive).
    detrend_order : int, default 2
        Maximum Legendre polynomial degree to project out (degrees ``0..detrend_order``).
        Pass ``0`` (or negative) to disable polynomial detrending.
    fmin : float, optional
        High-pass cutoff frequency in Hz (e.g. ``0.01``).
    fmax : float, optional
        Low-pass cutoff frequency in Hz (e.g. ``0.1``).
    cortex_mask : (V,) bool array, optional
        Vertices outside the mask (medial wall) are zeroed out.
    device : torch.device, optional
        Compute device (defaults to CPU).
    """
    if tr <= 0.0 or not math.isfinite(tr):
        raise ValueError(f"tr must be positive and finite, got {tr}")
    if fmin is not None and fmin < 0.0:
        raise ValueError(f"fmin must be non-negative, got {fmin}")
    if fmax is not None and fmax <= 0.0:
        raise ValueError(f"fmax must be positive, got {fmax}")
    if fmin is not None and fmax is not None and fmin >= fmax:
        raise ValueError(f"fmin ({fmin}) must be strictly less than fmax ({fmax})")

    dev = device if device is not None else torch.device("cpu")
    y = torch.as_tensor(np.asarray(timeseries, dtype=np.float32), dtype=torch.float32, device=dev)
    if y.ndim != 2:
        raise ValueError(f"expected 2D (V, T) timeseries, got shape {tuple(y.shape)}")

    n_verts, n_time = y.shape
    y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    if cortex_mask is not None:
        mask = torch.as_tensor(np.asarray(cortex_mask, dtype=bool), dtype=torch.bool, device=dev)
        if mask.shape != (n_verts,):
            raise ValueError(
                f"cortex_mask length {mask.shape[0]} does not match vertices {n_verts}"
            )
    else:
        mask = torch.ones(n_verts, dtype=torch.bool, device=dev)

    # Vertices with zero temporal variance (e.g. constant background/medial wall) stay 0.
    nonzero_var = torch.std(y, dim=1) > 1e-12 if n_time > 1 else torch.abs(y[:, 0]) > 1e-12
    active = mask & nonzero_var
    y = torch.where(active[:, None], y, torch.zeros_like(y))

    if detrend_order > 0 and n_time >= 2:
        eff_degree = min(int(detrend_order), max(0, n_time - 2))
        poly = construct_polynomial_matrix(n_time, eff_degree, device=dev, dtype=torch.float32)
        coeffs = plinalg.lstsq(poly, y.T).solution  # (deg+1, V)
        y = y - (poly @ coeffs).T

    if (fmin is not None or fmax is not None) and n_time >= 2:
        freqs = torch.fft.rfftfreq(n_time, d=float(tr), device=dev)
        keep = torch.ones_like(freqs, dtype=torch.bool)
        if fmin is not None and fmin > 0.0:
            keep &= freqs >= float(fmin)
        if fmax is not None:
            keep &= freqs <= float(fmax)
        spec = torch.fft.rfft(y, dim=1)
        spec = spec * keep.to(spec.dtype).unsqueeze(0)
        y = torch.fft.irfft(spec, n=n_time, dim=1)

    y = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    y = torch.where(active[:, None], y, torch.zeros_like(y))
    return y.detach().cpu().numpy().astype(np.float32)
