"""FreeSurfer ribbon loading, 4-D volume projection, and GIfTI I/O for ffs_z_otalign."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fastfuncstuff.io.afni import load_nifti
from fastfuncstuff.io.gifti import mesh_fingerprint, save_gifti_data
from fastfuncstuff.surface.projection import depth_surfaces
from fastfuncstuff.surface.sampling import VolumeSampler
from fastfuncstuff.surface.volume_depth import RibbonSurfaces, resolve_ribbon_surfaces


@dataclass
class SubjectSurfaceData:
    """Cortical surface geometry and projected functional features for one subject."""

    features: np.ndarray  # (N_ctx, T) float32
    vertices: np.ndarray  # (N_ctx, 3) float32 midthickness RAS coordinates
    faces: np.ndarray  # (F_full, 3) int64 original hemisphere faces
    full_vertices: np.ndarray  # (V_full, 3) float32 full midthickness RAS coordinates
    cortex_mask: np.ndarray | None  # (V_full,) bool, or None when all vertices are kept
    hemi: str  # "lh" or "rh"
    run_lengths: list[int]  # frames per input 4-D volume
    fingerprint: str  # GIfTI mesh fingerprint of the full mesh
    n_vertices_full: int


def _as_str_list(val: str | Path | Sequence[str | Path] | None) -> list[str] | None:
    if val is None:
        return None
    if isinstance(val, (str, Path)):
        return [str(val)]
    return [str(v) for v in val]


def _detrend_and_zscore_run(
    run_data: np.ndarray,
    *,
    detrend: bool = True,
    zscore: bool = True,
) -> np.ndarray:
    """Linearly detrend and z-score each vertex timecourse in a ``(V, T)`` run."""
    x = np.asarray(run_data, dtype=np.float64)
    n_time = x.shape[1]
    if n_time < 2:
        return x.astype(np.float32)

    if detrend:
        # Mean-centered linear trend so intercept and slope are orthogonal.
        t = np.linspace(-1.0, 1.0, n_time, dtype=np.float64)
        mean = x.mean(axis=1, keepdims=True)
        xc = x - mean
        slope = (xc @ t) / float(np.dot(t, t))
        x = xc - slope[:, None] * t[None, :]

    if zscore:
        x = x - x.mean(axis=1, keepdims=True)
        std = x.std(axis=1, keepdims=True)
        x = np.divide(x, std, out=np.zeros_like(x), where=std > 1e-8)

    return x.astype(np.float32)


def _project_volume_to_points(
    vol_path: str | Path,
    sample_points: np.ndarray,
    *,
    interp: str = "linear",
) -> np.ndarray:
    """Sample a 3-D or 4-D NIfTI volume at ``(K, V, 3)`` scanner-RAS points.

    Returns ``(V, T)`` float32 averaged across the ``K`` depth surfaces.
    """
    img = load_nifti(vol_path)
    data = np.asarray(img.dataobj, dtype=np.float32)
    affine = np.asarray(img.affine, dtype=np.float64)

    if data.ndim == 3:
        data = data[..., None]
    if data.ndim != 4:
        raise ValueError(f"{vol_path}: expected 3-D or 4-D volume, got shape {data.shape}")

    n_k, n_v, _ = sample_points.shape
    n_time = data.shape[3]
    out = np.empty((n_v, n_time), dtype=np.float32)

    for t in range(n_time):
        sampler = VolumeSampler(data[..., t], affine, mode=interp)
        vals = sampler(sample_points)  # (K, V)
        out[:, t] = vals[0] if n_k == 1 else vals.mean(axis=0)
    return out


def load_subject_from_ribbon(
    *,
    fs_subj: str | Path | None = None,
    white_mesh: str | Path | Sequence[str | Path] | None = None,
    pial_mesh: str | Path | Sequence[str | Path] | None = None,
    cortex_label: str | Path | Sequence[str | Path] | None = None,
    white: str = "white",
    pial: str = "pial",
    hemi: str = "lh",
    vols: str | Path | Sequence[str | Path],
    depth_frac: float = 0.5,
    depth_range: tuple[float, float] | None = None,
    interp: str = "linear",
    detrend: bool = True,
    zscore: bool = True,
    log: Callable[[str], None] | None = None,
) -> SubjectSurfaceData:
    """Load a subject's native ribbon surfaces and project 4-D BOLD volumes onto cortex.

    Resolves white/pial surfaces via :func:`resolve_ribbon_surfaces`, computes
    equivolume midthickness (or depth-range) coordinates via :func:`depth_surfaces`,
    projects each volume with :class:`VolumeSampler`, linearly detrends and z-scores
    each run per vertex, and restricts features/vertices to the cortical mask when
    ``?h.cortex.label`` is available.
    """
    if hemi not in ("lh", "rh"):
        raise ValueError(f"hemi must be 'lh' or 'rh', got {hemi!r}")

    vol_list = _as_str_list(vols)
    if not vol_list:
        raise ValueError("At least one 4-D volume path must be supplied")

    ribbons: list[RibbonSurfaces] = resolve_ribbon_surfaces(
        fs_subj=fs_subj,
        white=white,
        pial=pial,
        white_mesh=_as_str_list(white_mesh),
        pial_mesh=_as_str_list(pial_mesh),
        cortex_label=_as_str_list(cortex_label),
        hemi=hemi,
        log=log,
    )
    ribbon = ribbons[0]

    # Anatomical midthickness surface at depth_frac (equivolume).
    mid_full = depth_surfaces(
        ribbon.white, ribbon.pial, ribbon.faces, [float(depth_frac)], equivolume=True
    )[0].astype(np.float32)

    # Sampling surfaces: single depth_frac or average across depth_range.
    if depth_range is not None:
        lo, hi = float(depth_range[0]), float(depth_range[1])
        fracs = np.linspace(lo, hi, 5) if abs(hi - lo) > 1e-6 else np.array([lo])
        sample_full = depth_surfaces(
            ribbon.white, ribbon.pial, ribbon.faces, fracs, equivolume=True
        )
    else:
        sample_full = mid_full[None, :, :]

    cortex_mask = np.asarray(ribbon.cortex, dtype=bool) if ribbon.cortex is not None else None
    if cortex_mask is not None and cortex_mask.any():
        sample_pts = sample_full[:, cortex_mask, :]
        vertices = mid_full[cortex_mask]
    else:
        cortex_mask = None
        sample_pts = sample_full
        vertices = mid_full

    runs: list[np.ndarray] = []
    run_lengths: list[int] = []
    for vp in vol_list:
        raw_run = _project_volume_to_points(vp, sample_pts, interp=interp)
        proc_run = _detrend_and_zscore_run(raw_run, detrend=detrend, zscore=zscore)
        runs.append(proc_run)
        run_lengths.append(int(proc_run.shape[1]))

    features = np.concatenate(runs, axis=1) if len(runs) > 1 else runs[0]
    fp = mesh_fingerprint(ribbon.faces, mid_full.shape[0])

    return SubjectSurfaceData(
        features=features,
        vertices=vertices,
        faces=np.asarray(ribbon.faces, dtype=np.int64),
        full_vertices=mid_full,
        cortex_mask=cortex_mask,
        hemi=ribbon.name,
        run_lengths=run_lengths,
        fingerprint=fp,
        n_vertices_full=int(mid_full.shape[0]),
    )


def expand_to_full_mesh(
    values: np.ndarray,
    cortex_mask: np.ndarray | None,
    n_vertices_full: int,
    *,
    fill: float = 0.0,
) -> np.ndarray:
    """Scatter cortical-only vertex data back onto the full hemisphere vertex array."""
    arr = np.asarray(values, dtype=np.float32)
    if cortex_mask is None:
        return arr
    out_shape = (n_vertices_full,) + arr.shape[1:]
    out = np.full(out_shape, fill, dtype=np.float32)
    out[cortex_mask] = arr
    return out


def _hemi_structure(hemi: str) -> str:
    return "CortexLeft" if hemi == "lh" else "CortexRight"


def save_otalign_giftis(
    prefix: str | Path,
    *,
    aligned_features: np.ndarray,
    log2_mass_ratio: np.ndarray,
    displacement_mm: np.ndarray | None,
    target_surface: SubjectSurfaceData,
) -> list[Path]:
    """Write ``.func.gii`` and ``.shape.gii`` outputs on the target mesh."""
    stem = str(prefix)
    base_meta = {
        "mesh_fingerprint": target_surface.fingerprint,
        "AnatomicalStructurePrimary": _hemi_structure(target_surface.hemi),
    }
    written: list[Path] = []

    aligned_full = expand_to_full_mesh(
        aligned_features, target_surface.cortex_mask, target_surface.n_vertices_full
    )
    p_func = Path(f"{stem}_aligned.func.gii")
    save_gifti_data(p_func, aligned_full, meta=base_meta, time_series=True)
    written.append(p_func)

    mass_full = expand_to_full_mesh(
        log2_mass_ratio, target_surface.cortex_mask, target_surface.n_vertices_full
    )
    p_mass = Path(f"{stem}_log2_mass_ratio.shape.gii")
    save_gifti_data(
        p_mass,
        mass_full,
        meta=base_meta,
        time_series=False,
        names=["log2_mass_ratio"],
    )
    written.append(p_mass)

    if displacement_mm is not None:
        disp_full = expand_to_full_mesh(
            displacement_mm, target_surface.cortex_mask, target_surface.n_vertices_full
        )
        p_disp = Path(f"{stem}_displacement_mm.shape.gii")
        save_gifti_data(
            p_disp,
            disp_full,
            meta=base_meta,
            time_series=False,
            names=["displacement_mm"],
        )
        written.append(p_disp)

    return written


def save_barycenter_gifti(
    prefix: str | Path,
    *,
    barycenter_features: np.ndarray,
    template_surface: SubjectSurfaceData,
) -> Path:
    """Write the barycenter functional template as a ``.func.gii`` on the template mesh."""
    base_meta = {
        "mesh_fingerprint": template_surface.fingerprint,
        "AnatomicalStructurePrimary": _hemi_structure(template_surface.hemi),
    }
    bary_full = expand_to_full_mesh(
        barycenter_features, template_surface.cortex_mask, template_surface.n_vertices_full
    )
    p_bary = Path(f"{prefix}_barycenter.func.gii")
    save_gifti_data(p_bary, bary_full, meta=base_meta, time_series=True)
    return p_bary


__all__ = [
    "SubjectSurfaceData",
    "expand_to_full_mesh",
    "load_subject_from_ribbon",
    "save_barycenter_gifti",
    "save_otalign_giftis",
]
