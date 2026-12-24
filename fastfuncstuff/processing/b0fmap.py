"""B0 fieldmap (dual-echo GRE) -> off-resonance field -> PE undistortion warp.

The other half of susceptibility distortion correction from :mod:`.blipflip`
(``ffs_blipflip``). There the field is *estimated* from two EPIs with opposing
phase-encode polarity; here it is *measured* directly from the phase evolution
between two gradient-echo acquisitions at different echo times::

    f[Hz] = (phi(TE2) - phi(TE1)) / (2*pi * (TE2 - TE1))

which is only that simple once the phase is unwrapped. Unwrapping is the whole
difficulty (see the SPM FieldMap toolbox's ``FieldMap_principles.md``), and we do
not reimplement it: ROMEO (Dymerska et al. 2021, MRM 85:2294-2308; the ``romeo``
binary from MRItools) already does the unwrap, the multi-echo SNR-weighted B0
combination, the robust magnitude mask, and the global n*2pi offset correction.
ROMEO is an established dependency of this repo -- ``ffs_autoproc`` already shells
out to it for temporal phase unwrapping.

What is left for us, and what this module is:

* marshalling the BIDS ``fmap/`` forms (``phase1``/``phase2``, ``phasediff``, or a
  ready-made Hz map) into the one 4-D call ROMEO wants,
* **conditioning** the field where ROMEO's mask ends -- a measured field is only
  defined over tissue, and a hard mask edge is a cliff in the field and therefore
  a tear in the warp. Growth beyond the mask is strictly **along the phase-encode
  axis**, with a fold-safe decay, since that is the only direction EPI distortion
  displaces signal (see :func:`extend_field_along_pe`),
* Hz -> PE voxel displacement -> the 4-D mm pull warp that ``ffs_nwarp`` composes,
  in exactly the convention ``ffs_blipflip`` writes,
* the geometry hand-off to the EPI. A GRE fieldmap is measured in *undistorted*
  space while the EPI is distorted, so -- following SPM's ``FieldMap('MatchVDM')``
  -- the magnitude is first forward-warped by the field into a synthetic
  "distorted magnitude" that actually resembles an EPI, and *that* is what gets
  affine-registered to the EPI.

Note there is no field inversion anywhere here. SPM inverts the voxel displacement
map only for ``epifm==1``, i.e. a fieldmap that was itself acquired with EPI and so
lives in distorted space. A GRE fieldmap is already in undistorted space, which is
precisely what a pull-resample ``undistorted(i) = distorted(i + disp)`` wants.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..io.headers import total_readout_time
from .blipflip import _NIFTI_AXIS_TO_TDIM
from .cost import _separable_smooth_3d
from .medic import PE_AXIS_MAP, field_to_displacement_pe, invert_displacement_pe

__all__ = [
    "B0FieldResult",
    "RomeoOutputs",
    "condition_field",
    "extend_field_along_pe",
    "field_to_pe_warp",
    "read_echo_times",
    "romeo_available",
    "run_romeo",
    "synthesize_distorted",
]


# ---------------------------------------------------------------------------
# ROMEO
# ---------------------------------------------------------------------------
def find_romeo(romeo_bin: str = "romeo") -> str:
    """The ROMEO to run: one the user named, else ``ffs_util_config``'s, else whatever is on ``PATH``."""
    if romeo_bin != "romeo":
        return romeo_bin
    from ..site_config import get

    return get("romeo") or romeo_bin


def romeo_available(romeo_bin: str = "romeo") -> bool:
    """True if there is a ROMEO binary to run (see :func:`find_romeo`)."""
    return shutil.which(find_romeo(romeo_bin)) is not None


@dataclass
class RomeoOutputs:
    """What ROMEO wrote, loaded back as (nx, ny, nz) numpy arrays."""

    b0_hz: np.ndarray
    mask: np.ndarray  # bool
    snr: np.ndarray | None = None  # B0_snr.nii, the per-voxel B0 SNR
    quality: np.ndarray | None = None  # quality.nii, ROMEO's unwrap quality [0,1]
    outdir: Path | None = None


def run_romeo(
    phase: np.ndarray,
    magnitude: np.ndarray,
    tes_ms: list[float],
    affine: np.ndarray,
    *,
    outdir: str | Path | None = None,
    romeo_bin: str = "romeo",
    mask: str = "robustmask",
    correct_global: bool = True,
    phase_offset_correction: bool = True,
    phase_units: str = "auto",
    phase_range: tuple[float, float] | None = None,
    extra_args: list[str] | None = None,
    verbose: bool = True,
) -> RomeoOutputs:
    """Unwrap phase and compute a B0 map in Hz with ROMEO.

    ``phase`` and ``magnitude`` are ``(nx, ny, nz)`` or ``(nx, ny, nz, ne)``; ``tes_ms``
    has one echo time (ms) per echo.

    Phase is converted to radians **here**, not by ROMEO, and ``--no-phase-rescale`` is
    always passed. ROMEO's own rescale pools the whole 4-D: measured directly, holding
    one echo fixed and merely widening another echo's range halved the first echo's
    scaling (6.2832 -> 3.1424 rad). Scaling has to be per echo, and radians must not be
    rescaled at all.

    ``phase_units``: ``"radians"`` passes the data through untouched; ``"scanner"``
    maps each echo's own ``[min, max]`` onto the circle, **independently per echo**,
    because the reconstruction writes every phase image filling its full quantisation
    range -- the range belongs to the image, not the series. ``"auto"`` (default) picks
    by data range, treating anything within +/-pi as radians. ``phase_range`` pins an
    explicit ``(lo, hi)`` for every echo, for the rare input that does not fill its
    range (a pre-masked phase image).

    The single-echo form is how a Siemens ``phasediff`` image is handled: the volume
    already *is* the inter-echo phase difference, so passing ``tes_ms=[dTE]`` makes
    ROMEO's ``phi / (2*pi*TE)`` the correct ``dphi / (2*pi*dTE)``.

    ``correct_global`` (ROMEO ``-g``) removes the global n*2pi offset, which otherwise
    shows up as a constant Hz bias and hence a constant PE shift of the whole brain.
    ``phase_offset_correction`` (MCPC3D-S) is meaningful only for >= 2 echoes and is
    silently skipped for one.
    """
    if not romeo_available(romeo_bin):
        raise RuntimeError(
            f"ROMEO binary {romeo_bin!r} not found on PATH or in ffs_util_config. It ships with "
            "mritools (https://github.com/korbinian90/CompileMRI.jl/releases)."
        )
    romeo_bin = find_romeo(romeo_bin)
    phase = np.asarray(phase, dtype=np.float32)
    magnitude = np.asarray(magnitude, dtype=np.float32)
    if phase.ndim == 3:
        phase = phase[..., None]
    if magnitude.ndim == 3:
        magnitude = magnitude[..., None]
    ne = phase.shape[3]
    if len(tes_ms) != ne:
        raise ValueError(f"{ne} phase echoes but {len(tes_ms)} echo times")
    if magnitude.shape[3] not in (1, ne):
        raise ValueError(f"magnitude has {magnitude.shape[3]} echoes, expected 1 or {ne}")
    if magnitude.shape[3] == 1 and ne > 1:
        magnitude = np.repeat(magnitude, ne, axis=3)

    obs_lo, obs_hi = float(np.nanmin(phase)), float(np.nanmax(phase))
    if phase_units == "auto":
        phase_units = (
            "radians" if (obs_lo >= -np.pi * 1.01 and obs_hi <= np.pi * 1.01) else "scanner"
        )
    elif phase_units not in ("radians", "scanner"):
        raise ValueError(f"phase_units must be auto/radians/scanner, got {phase_units!r}")

    if phase_units == "scanner":
        # Per echo, each from its OWN min/max -- the reconstruction writes every phase
        # image filling its full quantisation range, so the range is a property of the
        # image, not of the series. This is SPM's conversion verbatim
        # (``pm_scale_phase.m``: ``-pi + (vol-mn)*2*pi/(mx-mn)``).
        for i in range(ne):
            e = phase[..., i]
            lo, hi = phase_range if phase_range is not None else (float(e.min()), float(e.max()))
            if hi <= lo:
                raise ValueError(f"echo {i}: phase is constant ({lo:g}); cannot scale it")
            phase[..., i] = (e - lo) / (hi - lo) * (2.0 * np.pi) - np.pi
            if verbose:
                print(f"  phase echo {i}: [{lo:g}, {hi:g}] -> [-pi, pi]")

    import nibabel as nib

    tmp = None
    if outdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="ffs_b0fmap_")
        work = Path(tmp.name)
    else:
        work = Path(outdir)
        work.mkdir(parents=True, exist_ok=True)

    try:
        # ROMEO reads files, and cannot read .zst; plain .nii keeps it fastest.
        p_path, m_path = work / "phase.nii", work / "mag.nii"
        nib.save(nib.Nifti1Image(phase.squeeze(-1) if ne == 1 else phase, affine), p_path)
        nib.save(nib.Nifti1Image(magnitude.squeeze(-1) if ne == 1 else magnitude, affine), m_path)
        out = work / "romeo"
        cmd = [
            romeo_bin,
            "-p",
            str(p_path),
            "-m",
            str(m_path),
            "-t",
            "[" + ",".join(f"{t:g}" for t in tes_ms) + "]",
            "-o",
            str(out),
            "-B",  # combined B0 map in Hz -- the whole point
            "-k",
            mask,
            "--no-phase-rescale",  # we converted to radians ourselves, above
            "-q",  # quality map, reused below as the smoothing weight
        ]
        # -u masks the unwrapped result, but ROMEO documents that -u with "nomask"
        # *substitutes* robustmask -- so passing it unconditionally silently masks the
        # output of a run that explicitly asked for no masking.
        if mask != "nomask":
            cmd.append("-u")
        if correct_global:
            cmd.append("-g")
        if phase_offset_correction and ne > 1:
            cmd.append("--phase-offset-correction")
        if extra_args:
            cmd.extend(extra_args)
        if verbose:
            print("  " + " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"romeo failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )

        from ..io.afni import load_nifti

        def _load(name: str) -> np.ndarray | None:
            """Load a ROMEO output as 3-D. Some (B0_snr, quality) come back 4-D with a
            per-echo axis even for a single echo; average it away."""
            p = out / name
            if not p.exists():
                return None
            arr = np.asarray(load_nifti(str(p)).dataobj, dtype=np.float32)
            return arr.mean(axis=-1) if arr.ndim == 4 else arr

        b0 = _load("B0.nii")
        if b0 is None:
            raise RuntimeError(f"romeo wrote no B0.nii in {out} (stdout:\n{proc.stdout})")
        msk = _load("mask.nii")
        return RomeoOutputs(
            b0_hz=np.nan_to_num(b0, nan=0.0, posinf=0.0, neginf=0.0),
            mask=(msk > 0) if msk is not None else np.isfinite(b0),
            snr=_load("B0_snr.nii"),
            quality=_load("quality.nii"),
            outdir=None if tmp is not None else out,
        )
    finally:
        if tmp is not None:
            tmp.cleanup()


# ---------------------------------------------------------------------------
# Field conditioning: smooth inside the mask, extend along PE outside it
# ---------------------------------------------------------------------------
def _weighted_smooth(
    field: Tensor, weight: Tensor, sigma_vox: tuple[float, float, float]
) -> Tensor:
    """Normalised-convolution smooth: ``G*(f*w) / G*w``, so zeros outside the
    weight do not bleed in and drag the edge of the field toward zero."""
    num = _separable_smooth_3d(field * weight, sigma_vox)
    den = _separable_smooth_3d(weight, sigma_vox)
    return torch.where(den > 1e-6, num / den.clamp_min(1e-6), field)


def extend_field_along_pe(
    field: Tensor,
    mask: Tensor,
    pe_tdim: int,
    *,
    hold_vox: float,
    decay_vox: float,
    disp_per_unit: float = 0.0,
    jac_margin: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Extend the field past the mask **along the phase-encode axis only**.

    EPI distortion displaces signal along one axis. The field therefore only ever needs
    to be defined a little beyond the object *along that axis* -- far enough to pull back
    signal that distortion pushed outside the object outline, and no further.

    Extending isotropically instead (a neighbourhood-average or Laplace fill) propagates
    the field along the boundary *normal*, so at a curved skull it carries a large value
    out sideways. The warp component stays on the PE axis, but its magnitude out there is
    inherited from tissue that lies medially and has no bearing on that column. Worse, a
    subsequent taper then drives that inherited value to zero over a short distance, and
    since the Jacobian here is ``1 + d(disp)/d(PE)``, a large value collapsing over a few
    voxels folds the warp. That is exactly where folds were concentrated -- overwhelmingly
    outside the brain, in the halo rather than in tissue.

    So: interior gaps are filled by 1-D interpolation along PE; outside the mask the
    boundary value is held for ``hold_vox`` and then decays exponentially. The decay
    length is raised per column to at least ``|edge displacement| / jac_margin``, which
    bounds ``|d(disp)/d(PE)|`` by ``jac_margin`` and so *guarantees* a Jacobian of at
    least ``1 - jac_margin``. Orthogonal to PE nothing is extrapolated at all, so columns
    that never touch the object stay at zero and their warp is the identity.

    ``disp_per_unit`` converts field units to PE voxels (the readout time, for Hz);
    leave it 0 to skip the fold-safety widening and use ``decay_vox`` as given.

    Returns the extended field and the mask of where it is now defined.
    """
    f = field.movedim(pe_tdim, -1)
    m = mask.movedim(pe_tdim, -1)
    n = f.shape[-1]
    far = 10 * n
    idx = torch.arange(n, device=f.device).expand_as(m)

    # Nearest valid sample at or before / at or after each position, along PE.
    prev = torch.where(m, idx, torch.full_like(idx, -far)).cummax(-1).values
    nxt = torch.where(m, idx, torch.full_like(idx, far)).flip(-1).cummin(-1).values.flip(-1)
    has_prev, has_next = prev >= 0, nxt < n
    p, q = prev.clamp(0, n - 1), nxt.clamp(0, n - 1)
    fp, fq = f.gather(-1, p), f.gather(-1, q)

    # Interior gaps: linear interpolation between the bracketing valid samples.
    span = (q - p).clamp(min=1).to(f.dtype)
    t = (idx - p).clamp(min=0).to(f.dtype) / span
    interior = fp * (1.0 - t) + fq * t

    # Outside: hold the boundary value, then decay. distance is measured from the
    # boundary sample, which is `nxt` below the object and `prev` above it.
    edge = torch.where(has_prev, fp, fq)
    dist = torch.where(has_prev, (idx - p), (q - idx)).clamp(min=0).to(f.dtype)

    length = torch.full_like(edge, float(max(decay_vox, 1e-3)))
    if disp_per_unit != 0.0 and jac_margin > 0:
        need = edge.abs() * abs(disp_per_unit) / jac_margin
        length = torch.maximum(length, need)
    env = torch.exp(-(dist - hold_vox).clamp(min=0.0) / length)

    valid = has_prev | has_next
    out = torch.where(m, f, torch.where(has_prev & has_next, interior, edge * env))
    out = torch.where(valid, out, torch.zeros_like(out))
    return out.movedim(-1, pe_tdim).contiguous(), valid.movedim(-1, pe_tdim).contiguous()


def condition_field(
    field_hz: Tensor,
    mask: Tensor,
    voxel_sizes: tuple[float, float, float],
    pe_tdim: int,
    *,
    weight: Tensor | None = None,
    fwhm_mm: float = 4.0,
    extend_mm: float = 16.0,
    rolloff_mm: float = 8.0,
    disp_per_unit: float = 0.0,
    jac_margin: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Smooth inside the mask, then extend along PE only.

    ``voxel_sizes`` is ``(vz, vy, vx)`` to match the ``(nz, ny, nx)`` tensor layout.
    ``weight`` (ROMEO's B0 SNR or quality map) makes the smoothing inverse-noise
    weighted the way SPM's ``pm_smooth_phasemap`` is; without it the mask alone is
    the weight.

    ``fwhm_mm`` defaults far below SPM's 10 mm on purpose: SPM smooths a raw
    single-pair phase difference, whereas ROMEO's ``-B`` output is already an
    SNR-weighted combination across echoes, so heavy smoothing here only blurs away
    the sharp sinus gradients that matter.

    Smoothing is 3-D, which is right *inside* the object where the field really is a
    smooth 3-D structure -- but its result is re-masked before extension, because a
    normalised convolution also bleeds a couple of sigma past the boundary and that
    halo is isotropic. All growth beyond the mask is left to
    :func:`extend_field_along_pe`, which is 1-D and fold-safe.

    Returns ``(conditioned_field, support_mask)``.
    """
    m = mask.to(field_hz.dtype)
    w = m if weight is None else (m * weight.clamp_min(0.0).to(field_hz.dtype))

    sigma_vox = tuple((fwhm_mm / 2.354820045) / v for v in voxel_sizes)  # FWHM -> sigma, per axis
    if fwhm_mm > 0:
        field_hz = _weighted_smooth(field_hz * m, w, sigma_vox)

    pe_vox_mm = voxel_sizes[pe_tdim]
    field_hz, support = extend_field_along_pe(
        field_hz * m,
        m > 0.5,
        pe_tdim,
        hold_vox=extend_mm / pe_vox_mm,
        decay_vox=rolloff_mm / pe_vox_mm,
        disp_per_unit=disp_per_unit,
        jac_margin=jac_margin,
    )
    return field_hz, support


# ---------------------------------------------------------------------------
# Field -> warp, and the synthetic distorted magnitude
# ---------------------------------------------------------------------------
@dataclass
class B0FieldResult:
    """A conditioned off-resonance field and everything derived from it.

    All volumes are ``(nz, ny, nx)`` tensors in the fieldmap's own grid unless
    they have been moved onto the EPI grid by the caller.
    """

    field_hz: Tensor
    field_raw_hz: Tensor
    mask: Tensor  # ROMEO's mask
    support: Tensor  # mask after extrapolation
    magnitude: Tensor  # reference (first-echo) magnitude
    affine: np.ndarray


def field_to_pe_warp(field_hz: Tensor, readout_s: float, pe_dir: str) -> tuple[Tensor, Tensor, int]:
    """Hz field -> (pull warp, inverse warp, PE tensor dim), all in voxel units.

    The pull warp is the ``ffs_blipflip`` / ``ffs_nwarp`` convention
    ``undistorted(i) = distorted(i + warp)``. A GRE field is measured in undistorted
    space, so the displacement *is* the pull warp -- no inversion (see module
    docstring). The returned inverse maps undistorted -> distorted, which is what
    :func:`synthesize_distorted` needs.
    """
    if pe_dir not in PE_AXIS_MAP:
        raise ValueError(f"bad phase-encode direction {pe_dir!r}")
    pe_tdim = _NIFTI_AXIS_TO_TDIM[PE_AXIS_MAP[pe_dir]]
    pull = field_to_displacement_pe(field_hz, readout_s, pe_dir)
    return pull, invert_displacement_pe(pull, pe_tdim), pe_tdim


def synthesize_distorted(vol: Tensor, inv_disp: Tensor, pe_tdim: int) -> Tensor:
    """Push an undistorted volume through the field to look like a distorted EPI.

    This is SPM's forward-warped magnitude (``wfmag_``), and it exists for one
    reason: the fieldmap magnitude is geometrically faithful while the EPI is not,
    so registering them directly asks an affine to absorb a nonlinear susceptibility
    warp. Distorting the magnitude first leaves the affine only the rigid-body
    difference it can actually represent.

    SPM approximates the inverse displacement by negating it; we use the true 1-D
    inverse from ``invert_displacement_pe``, which is exact where the warp is
    monotone and costs one fixed-point loop.
    """
    from .blipflip import _resample_pe

    return _resample_pe(vol, inv_disp, pe_tdim)


# ---------------------------------------------------------------------------
# BIDS sidecar helpers
# ---------------------------------------------------------------------------
def _sidecar(path: str | Path) -> dict:
    """The JSON sidecar next to a NIfTI, or ``{}``."""
    p = Path(str(path).split("[")[0])
    name = p.name
    for ext in (".nii.gz", ".nii.zst", ".nii"):
        if name.endswith(ext):
            name = name[: -len(ext)]
            break
    j = p.with_name(name + ".json")
    if j.exists():
        with open(j) as fh:
            return json.load(fh)
    return {}


def read_echo_times(paths: list[str], *, phasediff: bool = False) -> list[float] | None:
    """Echo times in **ms** from BIDS sidecars, or ``None`` if unavailable.

    For a ``phasediff`` image BIDS stores ``EchoTime1``/``EchoTime2`` on the one
    sidecar and the meaningful quantity is their difference, so a single-element
    list ``[dTE]`` comes back -- exactly what :func:`run_romeo` wants for that form.
    """
    if phasediff:
        js = _sidecar(paths[0])
        t1, t2 = js.get("EchoTime1"), js.get("EchoTime2")
        if t1 is None or t2 is None:
            return None
        return [abs(float(t2) - float(t1)) * 1000.0]
    tes = []
    for p in paths:
        te = _sidecar(p).get("EchoTime")
        if te is None:
            return None
        tes.append(float(te) * 1000.0)
    return tes


def read_epi_geometry(path: str) -> tuple[str | None, float | None]:
    """``(PhaseEncodingDirection, TotalReadoutTime)`` from an EPI's BIDS sidecar.

    ``TotalReadoutTime`` is preferred; ``EffectiveEchoSpacing`` times the number of
    PE lines minus one is the BIDS-sanctioned fallback for datasets that only
    recorded the former.
    """
    js = _sidecar(path)
    pe = js.get("PhaseEncodingDirection")
    trt = total_readout_time(js, str(path).split("[")[0])
    return (str(pe) if pe else None), trt
