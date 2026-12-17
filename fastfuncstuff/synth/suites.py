"""Suites: which perturbations a tool is put through, and how a case is built and scored.

A case is (parent, axis values, seed): everything needed to rebuild it bit for bit, so
a failure found in a random draw is a replayable recipe. Every arm (a tool command line)
of a case sees the identical pair.
"""

from __future__ import annotations

import hashlib
import itertools
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .acquire import acquire, add_noise, bias_field, recontrast, robust_scale
from .geometry import Grid, random_direction, random_rigid, rotation_matrix
from .parents import Parent
from .score import mask_points, score_field, score_linear, truth_field, truth_matrix
from .transforms import Affine, EpiDistortion, Sinusoid, VelocityField

# Bump when the same recipe would build a different pair: results across versions do not compare.
# 4: head parents (tissue classes), base_noise, base_strip; 3: tissue contrast on the
# parent; 2: _seg is labels, not a mask. A stripped parent builds the same pair under 4 as 3.
GENERATOR_VERSION = "4"

# EPI-like intensity of each SPM tissue class outside the brain (GM, WM, CSF, bone, soft
# tissue, air), in the parent's units (brain p99 = 1): CSF bright as in the brain map,
# bone nearly dark, scalp muscle moderate under fat suppression.
_EPI_CLASS_LEVELS = (0.8, 0.6, 1.0, 0.08, 0.35, 0.0)


@dataclass
class Axis:
    default: list
    kind: type
    help: str


ALLINEATE_AXES: dict[str, Axis] = {
    "move": Axis(["data"], str, "data: the source is acquired moved; header: the data are "
                 "aligned and the source header lies by the same move (lossless)"),
    "rot": Axis([10.0], float, "rotation, degrees, about a random axis through the brain centre"),
    "shift": Axis([10.0], float, "translation, mm, in a random direction"),
    "base_dxyz": Axis(["1"], str, "base voxel size, mm (x or x:y:z)"),
    "src_dxyz": Axis(["2"], str, "source voxel size, mm (x or x:y:z)"),
    "oblique": Axis(["0:0"], str, "source grid tilt, degrees, pitch:roll (about world x, then y): "
                    "a double-oblique acquisition its header reports"),
    "slab": Axis([1.0], float, "fraction of the source's field of view kept across -slab_plane"),
    "slab_plane": Axis(["axial"], str, "axial, coronal, sagittal, or several joined by + (a block)"),
    "slab_offset": Axis([0.0], float, "slab centre offset, fraction of the full extent across the plane"),
    "contrast": Axis(["none"], str, "source histogram, kind[:param] joined by +. Tissue: invert, "
                     "gamma, flat, equalize, epi; measured: shift, gain, clip, floor, window, quant "
                     "(e.g. epi+clip:0.6)"),
    "bias": Axis([0.0], float, "source multiplicative bias swing (0.3 = 30 percent each way)"),
    "noise": Axis([0.02], float, "noise SD on the source (and on the base unless "
                  "-base_noise), fraction of the brain p99"),
    "base_noise": Axis(["same"], str, "noise SD on the base; same: -noise. A T1 is far "
                       "cleaner than an EPI, and a noisy base also grows the autoweight"),
    "base_strip": Axis(["no"], str, "yes: zero the base outside the brain (a head parent's "
                       "T1 as a skull-stripped base)"),
    "noise_kind": Axis(["gaussian"], str, "gaussian or rician"),
    "distort": Axis([0.0], float, "EPI susceptibility distortion: the largest displacement in the brain, mm, along "
                    "the source's phase-encode (j) axis, from field bumps at the orbits and ear "
                    "canals that move with the head; pile-up scales the intensity. The truth "
                    "stays the undistorted rigid pose"),
    "dropout": Axis([0.0], float, "EPI signal loss where the distortion field varies "
                    "through-slice: exp(-(f * slice mm * gradient)^2); 1-2 is typical"),
}  # fmt: skip

WARP_AXES: dict[str, Axis] = {
    "family": Axis(["sinusoid"], str, "identity, sinusoid, svf (random velocity field)"),
    "amp": Axis([3.0], float, "sinusoid: peak of each shear, mm; svf: RMS displacement, mm"),
    "scale": Axis([48.0], float, "sinusoid: wavelength, mm; svf: correlation length, mm"),
    "dxyz": Axis(["2"], str, "voxel size of both images, mm (x or x:y:z)"),
    "contrast": Axis(["none"], str, "source histogram, kind[:param] joined by +. Tissue: invert, "
                     "gamma, flat, equalize, epi; measured: shift, gain, clip, floor, window, quant "
                     "(e.g. clip:0.6+shift:0.2)"),
    "bias": Axis([0.0], float, "source multiplicative bias swing (0.3 = 30 percent each way)"),
    "noise": Axis([0.02], float, "noise SD on each image, fraction of the brain p99"),
    "noise_kind": Axis(["gaussian"], str, "gaussian or rician"),
}  # fmt: skip

EQUIVARIANCE_AXES: dict[str, Axis] = {
    "rot": Axis([10.0], float, "rotation, degrees, about a random axis through the brain centre"),
    "shift": Axis([10.0], float, "translation, mm, in a random direction"),
    "noise": Axis([0.0], float, "noise SD on each image, fraction of the brain p99"),
}

SUITES = {"allineate": ALLINEATE_AXES, "warp": WARP_AXES, "equivariance": EQUIVARIANCE_AXES}
# Suites whose parents are real (base, source) pairs rather than one image.
PAIRED = {"equivariance"}


def parse_dxyz(spec: str) -> np.ndarray:
    v = [float(x) for x in str(spec).split(":")]
    return np.array(v * 3 if len(v) == 1 else v, dtype=np.float64)


def case_seed(parent_sha: str, params: dict, seed: int) -> int:
    """A case's own seed: fixed by its recipe, independent of draw order."""
    key = "|".join([parent_sha, str(seed), *(f"{k}={params[k]}" for k in sorted(params))])
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)


def draw_cases(axes: dict[str, list], n: int | None, seed: int) -> list[dict]:
    """The full factorial of the axis values, or ``n`` of it drawn without replacement."""
    names = list(axes)
    combos = [dict(zip(names, vals, strict=True)) for vals in itertools.product(*axes.values())]
    if n is None or n >= len(combos):
        return combos
    pick = np.random.default_rng(seed).choice(len(combos), size=n, replace=False)
    return [combos[i] for i in sorted(pick)]


@dataclass
class Pair:
    base: torch.Tensor
    base_header: dict
    source: torch.Tensor
    source_header: dict
    base_grid: Grid
    source_grid: Grid
    mask: torch.Tensor  # brain on the base grid
    truth: Any  # 4x4 base-voxel -> source-voxel matrix, or a (3, z, y, x) voxel field
    start: Any = None  # what the tool is handed: the header pose (linear)
    info: dict = field(default_factory=dict)


def _source_tissue(parent: Parent, p: dict) -> torch.Tensor:
    """The parent with the source's tissue contrast: a property of the object, so it is
    applied before acquisition, and partial volume then acts on the EPI-like intensities."""
    outside = None
    if parent.classes is not None:
        levels = torch.tensor(_EPI_CLASS_LEVELS, dtype=parent.classes.dtype)
        outside = (parent.classes * levels[:, None, None, None]).sum(0)
    return recontrast(
        parent.image, parent.mask, p.get("contrast", "none"), 1.0, "tissue", outside=outside
    )


def _degrade(img, mask, p: dict, scale: float, seed: int, grid: Grid, device, source: bool):
    """After acquisition: bias, noise, then the measured-signal histogram maps."""
    spec = p.get("contrast", "none") if source else "none"
    if source and p.get("bias", 0) > 0:
        img = img * bias_field(grid, p["bias"], seed + 1, device)
    noise_seed = seed + (2 if source else 3)
    sd = p.get("noise", 0.0)
    if not source and str(p.get("base_noise", "same")) != "same":
        sd = float(p["base_noise"])
    img = add_noise(img, sd, scale, noise_seed, p.get("noise_kind", "gaussian"))
    return recontrast(img, mask, spec, scale, "measured")


def build_allineate(parent: Parent, p: dict, seed: int, device) -> Pair:
    bg = parent.grid.resized(parse_dxyz(p["base_dxyz"]))
    sg = parent.grid.resized(parse_dxyz(p["src_dxyz"]))
    pitch, _, roll = str(p.get("oblique", "0:0")).partition(":")
    if float(pitch) or float(roll or 0):
        sg = sg.tilted(float(pitch), float(roll or 0), parent.centre)
    if p["slab"] < 1:
        sg = sg.section(p.get("slab_plane", "axial"), p["slab"], p["slab_offset"])
    rng = np.random.default_rng(seed)
    t = random_rigid(rng, p["rot"], p["shift"], parent.centre)
    base = acquire(parent.image, parent.grid, bg, device=device)
    bmask = acquire(parent.mask.float(), parent.grid, bg, device=device) > 0.5
    if p["move"] == "data":
        moved, sh, m_true = t, sg.header(), truth_matrix(bg, sg, t)
    elif p["move"] == "header":
        moved, sh, m_true = None, sg.header(t @ sg.affine), truth_matrix(bg, sg, None)
    else:
        raise ValueError(f"move must be data or header, not {p['move']!r}")
    xf = None if moved is None else Affine(moved)
    if p.get("distort", 0) > 0:
        xf = _epi_distortion(parent, sg, np.eye(4) if moved is None else moved, p, rng)
    src = acquire(_source_tissue(parent, p), parent.grid, sg, xf, device=device)
    smask = acquire(parent.mask.float(), parent.grid, sg, xf, device=device) > 0.5
    if isinstance(xf, EpiDistortion):
        src = src * _epi_intensity(xf, sg, p, device)
    scale = robust_scale(base, bmask)
    if str(p.get("base_strip", "no")) == "yes":
        base = base * acquire(parent.mask.float(), parent.grid, bg, device=device)
    base = _degrade(base, bmask, p, scale, seed, bg, device, source=False)
    src = _degrade(src, smask, p, scale, seed, sg, device, source=True)
    return Pair(
        base=base, base_header=bg.header(), source=src, source_header=sh,
        base_grid=bg, source_grid=sg, mask=bmask.cpu(), truth=m_true,
        start=np.linalg.inv(sh["affine"]) @ bg.affine,
    )  # fmt: skip


def _epi_distortion(parent: Parent, sg: Grid, moved: np.ndarray, p: dict, rng) -> EpiDistortion:
    """Field bumps where real ones sit, placed from the brain's box: under the orbitofrontal
    cortex (the sinuses) and under each inferior temporal lobe (the ear canals), centred
    just outside the brain so it sees their flanks. The polarity is the phase-encode
    blip's, drawn per case."""
    lo, hi = _brain_box(parent)
    ext, mid = hi - lo, (hi + lo) / 2
    # Fractions of the brain box from MNI landmarks (box x +-70, y -105..70, z -72..78):
    # the frontal sinus under the orbitofrontal cortex near (0, 40, -35), the ear canals
    # near (+-65, -20, -40).
    frontal = [mid[0], hi[1] - 0.17 * ext[1], lo[2] + 0.25 * ext[2]]
    temporal = [[mid[0] + sx * 0.46 * ext[0], mid[1], lo[2] + 0.21 * ext[2]] for sx in (-1, 1)]
    centres, sigmas, rel = [frontal, *temporal], [16.0, 12.0, 12.0], np.array([1.0, 0.6, 0.6])
    # Scale so -distort is the largest displacement any brain voxel sees: the bumps sit
    # outside the brain, and their peak value says nothing about the tissue's shift.
    kji = torch.nonzero(parent.mask).double().numpy()
    w = torch.as_tensor(parent.grid.world(kji[:, ::-1]))
    unit = EpiDistortion(np.eye(4), centres, sigmas, rel, sg.affine[:3, 1])
    peak = float(unit.field(w).abs().max())
    sign = float(rng.choice([-1.0, 1.0]))
    amps = rel * float(p["distort"]) * sign / max(peak, 1e-6)
    return EpiDistortion(moved, centres, sigmas, amps, sg.affine[:3, 1])


def _epi_intensity(xf: EpiDistortion, sg: Grid, p: dict, device) -> torch.Tensor:
    """Pile-up and stretch (the PE Jacobian), and through-slice dephasing, at voxel centres."""
    nz = int(sg.shape[0])
    ijk = sg.ijk(0, nz, device, torch.float64)
    a = torch.as_tensor(sg.affine, dtype=torch.float64, device=device)
    w = ijk @ a[:3, :3].T + a[:3, 3]
    jac = (1 + xf.derivative(w, sg.affine[:3, 1])).clamp(0.1, 4.0)
    f = float(p.get("dropout", 0))
    if f > 0:
        thick = float(np.linalg.norm(sg.affine[:3, 2]))
        g = xf.derivative(w, sg.affine[:3, 2])
        jac = jac * torch.exp(-((f * thick * g) ** 2))
    return jac.float()


def _brain_box(parent: Parent) -> tuple[np.ndarray, np.ndarray]:
    kji = torch.nonzero(parent.mask).double()
    corners = np.array(
        list(
            itertools.product(
                *zip(kji.min(0).values.numpy(), kji.max(0).values.numpy(), strict=True)
            )
        )
    )
    w = parent.grid.world(corners[:, ::-1])
    return w.min(0), w.max(0)


def warp_transform(parent: Parent, p: dict, seed: int):
    fam = p["family"]
    if fam == "identity":
        return None
    rng = np.random.default_rng(seed)
    if fam == "sinusoid":
        orient = rotation_matrix(rng.uniform(0, 180) * random_direction(rng))
        return Sinusoid(
            p["amp"], p["scale"], parent.centre, tuple(rng.uniform(0, 2 * np.pi, 3)), orient
        )
    if fam == "svf":
        lo, hi = _brain_box(parent)
        return VelocityField(p["amp"], p["scale"], lo, hi, seed)
    raise ValueError(f"unknown warp family {fam!r}")


def build_warp(parent: Parent, p: dict, seed: int, device) -> Pair:
    g = parent.grid.resized(parse_dxyz(p["dxyz"]))
    t = warp_transform(parent, p, seed)
    base = acquire(parent.image, parent.grid, g, device=device)
    mask = acquire(parent.mask.float(), parent.grid, g, device=device) > 0.5
    src = acquire(_source_tissue(parent, p), parent.grid, g, t, device=device)
    smask = acquire(parent.mask.float(), parent.grid, g, t, device=device) > 0.5
    truth = torch.zeros((3, *g.shape)) if t is None else truth_field(t, g)
    scale = robust_scale(base, mask)
    base = _degrade(base, mask, p, scale, seed, g, device, source=False)
    src = _degrade(src, smask, p, scale, seed, g, device, source=True)
    return Pair(base, g.header(), src, g.header(), g, g, mask.cpu(), truth)


@dataclass
class RealPair:
    """Two real images already in one session's world (an EPI mean and its T1): there is
    no synthetic truth, so the reference is the tool's own fit with the true headers."""

    base: Parent
    source: Parent

    @property
    def name(self) -> str:
        return f"{self.base.name}__{self.source.name}"

    @property
    def sha(self) -> str:
        return f"{self.base.sha}{self.source.sha}"


def build_equivariance(rp: RealPair, p: dict, seed: int, device) -> Pair:
    """The real pair with the source header moved by a known rigid map: lossless (the
    voxels are untouched), so the right answer in voxels is exactly the unmoved fit's.
    ``truth`` is left None: it is that baseline, fitted once per arm."""
    t = random_rigid(np.random.default_rng(seed), p["rot"], p["shift"], rp.base.centre)
    bg, sg = rp.base.grid, rp.source.grid
    base, src = rp.base.image.to(device), rp.source.image.to(device)
    base = add_noise(base, p.get("noise", 0.0), 1.0, seed + 3)
    src = add_noise(src, p.get("noise", 0.0), 1.0, seed + 2)
    sh = sg.header(t @ sg.affine)
    return Pair(
        base=base, base_header=bg.header(), source=src, source_header=sh,
        base_grid=bg, source_grid=sg, mask=rp.base.mask, truth=None,
        start=np.linalg.inv(sh["affine"]) @ bg.affine,
    )  # fmt: skip


def baseline(rp: RealPair, tool: str, args: str, device) -> tuple[np.ndarray, Pair]:
    """The arm's fit of the real pair with its true headers: what every moved case must
    return to. Returns the matrix and the unmoved pair (scored against its header pose)."""
    from . import adapters

    p = {"rot": 0.0, "shift": 0.0, "noise": 0.0}
    pair = build_equivariance(rp, p, 0, device)
    m = adapters.fit_allineate(
        pair.base, pair.base_header, pair.source, pair.source_header, args, device
    )
    return m, pair


# The four tiers, every one from a single parent so the truth is exact. Values are the
# axis grid a sweep draws from (-n draws mix them); arms are what each tier is judged by.
PRESETS: dict[str, tuple[str, dict[str, list[str]], list[tuple[str, str]]]] = {
    "anat_rigid": ("allineate", {
        "rot": ["0", "10", "20", "30", "45"], "shift": ["0", "10", "20", "40"],
        "src_dxyz": ["1", "1.5", "2"], "contrast": ["none", "gamma:0.5", "shift:0.2", "clip:0.7"],
        "bias": ["0", "0.3"], "noise": ["0.02", "0.05"]},
        [("auto", "allineate -rigid -cost auto"), ("lpa", "allineate -rigid -cost lpa")]),
    "anat_warp": ("warp", {
        "family": ["svf", "sinusoid"], "amp": ["1", "3", "6"], "scale": ["10", "20", "40"]},
        [("hs", "optiwarp -force hs"), ("demons", "optiwarp"), ("syn", "formwarp")]),
    "epi_t1": ("allineate", {
        "contrast": ["epi"], "src_dxyz": ["2", "2.5:2.5:3", "3:3:4"],
        "rot": ["0", "10", "20", "30"], "shift": ["0", "10", "20"],
        "noise": ["0.03", "0.06"], "base_noise": ["0.02"], "noise_kind": ["rician"],
        "bias": ["0", "0.3"]},
        [("auto", "allineate -rigid -cost auto"), ("lpc", "allineate -rigid -cost lpc")]),
    "epi_t1_hard": ("allineate", {
        "contrast": ["epi", "epi+clip:0.7", "epi+shift:0.2", "epi+gamma:0.6", "epi+quant:12"],
        "src_dxyz": ["2.5:2.5:3", "3:3:4"], "oblique": ["0:0", "15:0", "20:15", "30:20"],
        "slab": ["1", "0.6", "0.4", "0.25"], "slab_plane": ["axial", "coronal", "sagittal"],
        "slab_offset": ["-0.2", "0", "0.2"], "rot": ["0", "10", "20", "30"],
        "shift": ["0", "10", "20"], "noise": ["0.03", "0.08"], "base_noise": ["0.02"],
        "noise_kind": ["rician"], "bias": ["0", "0.3", "0.5"]},
        [("auto", "allineate -rigid -cost auto"), ("lpc", "allineate -rigid -cost lpc")]),
}  # fmt: skip

BUILDERS = {"allineate": build_allineate, "warp": build_warp, "equivariance": build_equivariance}
METRICS = {
    "allineate": ["err_mean_mm", "err_p95_mm", "err_max_mm", "start_mean_mm", "start_p95_mm", "start_max_mm"],
    "equivariance": ["err_mean_mm", "err_p95_mm", "err_max_mm", "start_mean_mm", "start_p95_mm",
                     "start_max_mm", "baseline_from_header_mm"],
    "warp": ["epe_mean_mm", "epe_median_mm", "epe_p95_mm", "epe_rms_mm", "true_mean_mm", "est_mean_mm",
             "recovered", "slope", "folds", "logjac_r", "logjac_err"],
}  # fmt: skip


def run_arm(
    suite: str, tool: str, args: str, pair: Pair, device, truth=None, keep: dict | None = None
) -> tuple[dict, float]:
    """Fit one arm on one pair and score it; ``truth`` overrides the pair's (the baseline
    fit for an equivariance case). ``keep``, if given, receives the raw estimate."""
    from . import adapters

    if truth is not None:
        pair.truth = truth
    t0 = time.monotonic()
    if suite in ("allineate", "equivariance"):
        m = adapters.fit_allineate(
            pair.base, pair.base_header, pair.source, pair.source_header, args, device,
            brain=pair.mask,
        )  # fmt: skip
        dt = time.monotonic() - t0
        if keep is not None:
            keep["estimate"] = m
        return score_linear(m, pair.truth, pair.start, pair.source_grid, mask_points(pair.mask)), dt
    field_est = adapters.fit_warp(tool, pair.base, pair.source, args, device)
    dt = time.monotonic() - t0
    if keep is not None:
        keep["estimate"] = field_est
    return score_field(field_est, pair.truth, pair.mask, pair.base_grid), dt
