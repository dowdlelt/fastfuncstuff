"""I/O, BIDS sidecar discovery, phase scaling, automask, and surface projection for ffs_z_complex_me."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fastfuncstuff.complex_me.physics import TWO_PI


def _sidecar_json_path(nifti_path: str | Path) -> Path:
    """Map ``foo.nii.gz``, ``foo.nii.zst``, or ``foo.nii`` to its sibling ``foo.json``."""
    p = Path(nifti_path)
    name = p.name
    for ext in (".nii.gz", ".nii.zst", ".nii"):
        if name.endswith(ext):
            return p.with_name(name[: -len(ext)] + ".json")
    return p.with_suffix(".json")


def discover_echo_times_ms(nifti_paths: Sequence[str | Path]) -> list[float] | None:
    """Discover per-echo ``EchoTime`` values (in ms) from BIDS ``.json`` sidecars.

    Checks the sibling ``.json`` file for every path in ``nifti_paths``. Values
    strictly below ``1.0`` are treated as seconds (BIDS standard) and converted
    to milliseconds; values ``>= 1.0`` are assumed to already be in milliseconds.

    Returns ``None`` if ``nifti_paths`` is empty or if any echo lacks a valid
    positive ``EchoTime`` entry.
    """
    if not nifti_paths:
        return None
    tes_ms: list[float] = []
    for path in nifti_paths:
        sidecar = _sidecar_json_path(path)
        if not sidecar.is_file():
            return None
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        raw_te = meta.get("EchoTime")
        if raw_te is None:
            return None
        try:
            te_val = float(raw_te)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(te_val) or te_val <= 0.0:
            return None
        tes_ms.append(te_val * 1000.0 if te_val < 1.0 else te_val)
    return tes_ms


def ensure_phase_radians(phase: torch.Tensor) -> tuple[torch.Tensor, str]:
    """Detect common MRI scanner phase encodings and rescale to radians ``[-pi, pi]``.

    Handles:
    - Already in radians ``[-pi, pi]`` (no-op).
    - Unsigned radians ``[0, 2*pi]`` (wrapped to ``[-pi, pi]``).
    - Philips / GE scaled milliradians ``[-3141.6, 3141.6]`` or ``[0, 6283.2]``.
    - Siemens unsigned 12-bit ``[0, 4095]`` and signed 12-bit ``[-4096, 4095]``.
    - 16-bit signed ``[-32768, 32767]`` and unsigned ``[0, 65535]``.
    - Arbitrary linear fallback if outside the standard scanner ranges.

    Returns
    -------
    phase_rad : Tensor
        Float32 phase tensor in ``[-pi, pi]``.
    description : str
        Human-readable description of the conversion applied.
    """
    p = phase.float()
    finite = p[torch.isfinite(p)]
    if finite.numel() == 0:
        return p, "empty phase (unchanged)"

    p_min = float(finite.min())
    p_max = float(finite.max())
    p_abs_max = max(abs(p_min), abs(p_max))

    # 1. Already in [-pi, pi] (with small tolerance for float rounding / reslicing).
    if p_min >= -math.pi - 0.1 and p_max <= math.pi + 0.1:
        return p, f"already in radians [{p_min:.3f}, {p_max:.3f}]"

    # 2. Unsigned radians [0, 2*pi].
    if p_min >= -0.1 and p_max <= TWO_PI + 0.1:
        p_rad = torch.remainder(p + math.pi, TWO_PI) - math.pi
        return p_rad, f"radians [0, 2*pi] ({p_min:.3f}..{p_max:.3f}) wrapped to [-pi, pi]"

    # 3. Philips / GE milliradians: signed [-3141.6, 3141.6] (1000 * rad).
    if p_min < 0.0 and p_abs_max <= 3250.0:
        p_rad = p / 1000.0
        return p_rad, f"scaled milliradians [{p_min:.1f}, {p_max:.1f}] -> /1000 to [-pi, pi]"

    # 4. Siemens unsigned 12-bit [0, 4095] (or [0, 4096]).
    if p_min >= 0.0 and p_max <= 4096.5:
        p_rad = (p / 4096.0) * TWO_PI - math.pi
        return p_rad, f"Siemens unsigned 12-bit [{p_min:.0f}, {p_max:.0f}] -> [-pi, pi]"

    # 5. Siemens signed 12-bit [-4096, 4095].
    if p_min < 0.0 and p_abs_max <= 4096.5:
        p_rad = (p / 4096.0) * math.pi
        return p_rad, f"Siemens signed 12-bit [{p_min:.0f}, {p_max:.0f}] -> [-pi, pi]"

    # 6. Unsigned milliradians [0, 6283.2].
    if p_min >= 0.0 and p_max <= 6400.0:
        p_rad = torch.remainder(p / 1000.0 + math.pi, TWO_PI) - math.pi
        return (
            p_rad,
            f"unsigned milliradians [{p_min:.1f}, {p_max:.1f}] -> /1000 wrapped to [-pi, pi]",
        )

    # 7. Signed 16-bit [-32768, 32767].
    if p_min < 0.0 and p_abs_max <= 32768.5:
        p_rad = (p / 32768.0) * math.pi
        return p_rad, f"signed 16-bit [{p_min:.0f}, {p_max:.0f}] -> [-pi, pi]"

    # 8. Unsigned 16-bit [0, 65535].
    if p_min >= 0.0 and p_max <= 65536.5:
        p_rad = (p / 65536.0) * TWO_PI - math.pi
        return p_rad, f"unsigned 16-bit [{p_min:.0f}, {p_max:.0f}] -> [-pi, pi]"

    # 9. Generic linear fallback.
    if p_min >= 0.0 and p_max > p_min:
        p_rad = ((p - p_min) / (p_max - p_min)) * TWO_PI - math.pi
    elif p_abs_max > 0.0:
        p_rad = (p / p_abs_max) * math.pi
    else:
        p_rad = p
    return p_rad, f"rescaled linear range [{p_min:.1f}, {p_max:.1f}] -> [-pi, pi]"


def auto_brain_mask(
    mag_echo0: torch.Tensor,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute a 3D brain mask from echo-1 magnitude using ``fastfuncstuff``'s automask.

    Parameters
    ----------
    mag_echo0 : Tensor
        Echo-1 magnitude volume of shape ``(X, Y, Z)`` or ``(X, Y, Z, T)``.
    device : torch.device, optional
        Compute device for ``automask`` (defaults to ``mag_echo0.device``).

    Returns
    -------
    Tensor
        Boolean 3D mask of shape ``(X, Y, Z)`` on ``mag_echo0.device``.
    """
    from fastfuncstuff.processing.mask import automask

    if mag_echo0.ndim == 4:
        mean_xyz = mag_echo0.float().mean(dim=-1)
    elif mag_echo0.ndim == 3:
        mean_xyz = mag_echo0.float()
    else:
        raise ValueError(f"Expected 3D or 4D echo-1 magnitude, got shape {tuple(mag_echo0.shape)}")

    dev = device or mag_echo0.device
    # automask operates in fastfuncstuff's (Z, Y, X) layout.
    mean_zyx = mean_xyz.permute(2, 1, 0).contiguous()
    mask_xyz: torch.Tensor | None = None
    try:
        mask_zyx = automask(mean_zyx, device=dev, verbose=False)
        if int(mask_zyx.sum().item()) > 0:
            mask_xyz = (
                mask_zyx.permute(2, 1, 0).contiguous().to(dtype=torch.bool, device=mag_echo0.device)
            )
    except Exception:
        mask_xyz = None

    if mask_xyz is not None:
        return mask_xyz

    # Graceful fallback for tiny synthetic phantoms where AFNI peel erosion
    # collapses the entire foreground.
    max_val = float(mean_xyz.max().item()) if mean_xyz.numel() > 0 else 0.0
    if max_val <= 0.0:
        return torch.zeros(mean_xyz.shape, dtype=torch.bool, device=mag_echo0.device)
    return (mean_xyz > 0.2 * max_val).to(dtype=torch.bool, device=mag_echo0.device)


def extract_tr_from_nifti(path_or_img: str | Path | dict[str, Any] | Any) -> float:
    """Extract repetition time (seconds) from a NIfTI path, header dict, or nibabel image.

    Returns ``1.0`` if the 4th zoom is missing, non-finite, or non-positive.
    """
    hdr: Any = None
    if isinstance(path_or_img, dict):
        hdr = path_or_img.get("header")
    elif isinstance(path_or_img, (str, Path)):
        import nibabel as nib

        hdr = nib.load(str(path_or_img)).header
    elif hasattr(path_or_img, "header"):
        hdr = path_or_img.header
    elif hasattr(path_or_img, "get_zooms"):
        hdr = path_or_img

    get_zooms = getattr(hdr, "get_zooms", None)
    if not callable(get_zooms):
        return 1.0
    zooms = get_zooms()
    if isinstance(zooms, (tuple, list)) and len(zooms) > 3:
        tr = float(zooms[3])
        if math.isfinite(tr) and tr > 0.0:
            return tr
    return 1.0


def _sample_4d_at_points(
    vol_4d: np.ndarray,
    affine: np.ndarray,
    points_mm: np.ndarray,
) -> np.ndarray:
    """Trilinearly sample a ``(X, Y, Z, T)`` volume at ``(V, 3)`` scanner-RAS mm points."""
    from scipy.ndimage import map_coordinates

    inv_aff = np.linalg.inv(np.asarray(affine, dtype=np.float64))
    ijk = np.asarray(points_mm, dtype=np.float64) @ inv_aff[:3, :3].T + inv_aff[:3, 3]
    coords = ijk.T
    n_verts = points_mm.shape[0]
    n_time = vol_4d.shape[3]
    out = np.empty((n_verts, n_time), dtype=np.float32)
    for t in range(n_time):
        out[:, t] = map_coordinates(vol_4d[..., t], coords, order=1, mode="nearest")
    return out


def project_complex_me_to_surface(
    result: Any,
    prefix: str | Path,
    header_info: dict[str, Any] | None,
    *,
    fs_subj: str | None = None,
    white: str = "white",
    pial: str = "pial",
    white_mesh: list[str] | None = None,
    pial_mesh: list[str] | None = None,
    cortex_label: list[str] | None = None,
    hemi: str = "both",
    depth_frac: float = 0.5,
    verb: int = 1,
) -> list[Path]:
    """Project unmixed ``delta_r2s_micro``, ``vein_index``, and ``t2s_ms`` onto cortical surfaces.

    Writes per-hemisphere GIfTI files:
    - ``<prefix>_<hemi>_delta_R2s_micro.func.gii``
    - ``<prefix>_<hemi>_vein_index.shape.gii``
    - ``<prefix>_<hemi>_T2star_ms.shape.gii``
    """
    from fastfuncstuff.io.gifti import mesh_fingerprint, save_gifti_data
    from fastfuncstuff.surface.projection import depth_surfaces
    from fastfuncstuff.surface.sampling import VolumeSampler
    from fastfuncstuff.surface.volume_depth import resolve_ribbon_surfaces

    if not (0.0 <= depth_frac <= 1.0):
        raise ValueError(f"-depth_frac must be in [0, 1], got {depth_frac}")

    log = print if verb >= 1 else None
    surfaces = resolve_ribbon_surfaces(
        fs_subj=fs_subj,
        white=white,
        pial=pial,
        white_mesh=white_mesh,
        pial_mesh=pial_mesh,
        cortex_label=cortex_label,
        hemi=hemi,
        log=log,
    )

    affine = (
        np.asarray(header_info["affine"], dtype=np.float64)
        if header_info is not None and "affine" in header_info
        else np.eye(4, dtype=np.float64)
    )
    vein_sampler = VolumeSampler(result.vein_index.detach().cpu().numpy(), affine, mode="linear")
    t2s_sampler = VolumeSampler(result.t2s_ms.detach().cpu().numpy(), affine, mode="linear")
    dr2s_np = np.ascontiguousarray(result.delta_r2s_micro.detach().cpu().numpy(), dtype=np.float32)

    p = Path(prefix)
    p.parent.mkdir(parents=True, exist_ok=True)
    stem = str(p)
    written: list[Path] = []

    for surf in surfaces:
        pts = depth_surfaces(surf.white, surf.pial, surf.faces, [depth_frac], equivolume=True)[
            0
        ]  # (V, 3)
        vein_v = vein_sampler(pts).astype(np.float32, copy=False)
        t2s_v = t2s_sampler(pts).astype(np.float32, copy=False)
        dr2s_vt = _sample_4d_at_points(dr2s_np, affine, pts)

        if surf.cortex is not None:
            medial = ~surf.cortex
            vein_v[medial] = 0.0
            t2s_v[medial] = 0.0
            dr2s_vt[medial, :] = 0.0

        meta = {
            "hemi": surf.name,
            "mesh_fingerprint": mesh_fingerprint(surf.faces, surf.white.shape[0]),
            "depth_frac": f"{depth_frac:g}",
        }

        p_func = Path(f"{stem}_{surf.name}_delta_R2s_micro.func.gii")
        p_vein = Path(f"{stem}_{surf.name}_vein_index.shape.gii")
        p_t2s = Path(f"{stem}_{surf.name}_T2star_ms.shape.gii")

        save_gifti_data(p_func, dr2s_vt, meta=meta, time_series=True)
        save_gifti_data(p_vein, vein_v, meta=meta, time_series=False, names=["vein_index"])
        save_gifti_data(p_t2s, t2s_v, meta=meta, time_series=False, names=["T2star_ms"])
        written.extend([p_func, p_vein, p_t2s])

    if verb >= 1:
        print(
            f"Projected cortical maps at depth_frac={depth_frac:g} "
            f"({len(written)} GIfTI files with prefix '{stem}_*')"
        )
    return written
