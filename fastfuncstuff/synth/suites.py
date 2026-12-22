"""Suites: which perturbations a tool is put through, and how a case is built and scored.

A case is (parent, axis values, seed): everything needed to rebuild it bit for bit, so
a failure found in a random draw is a replayable recipe. Every arm (a tool command line)
of a case sees the identical pair.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from .acquire import (
    acquire,
    add_artifacts,
    add_noise,
    bias_field,
    blur_fwhm,
    recontrast,
    robust_scale,
)
from .adapters import WARP_TOOLS
from .geometry import Grid, random_direction, random_rigid, rotation_matrix
from .parents import Parent
from .score import (
    mask_points,
    score_field,
    score_linear,
    score_series,
    truth_field,
    truth_matrix,
)
from .series import acquire_series, load_path
from .transforms import Affine, Chain, EpiDistortion, Sinusoid, VelocityField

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
    "artifact": Axis(["none"], str, "what the source has and the base does not, kind[:strength] "
                     "joined by +: ghost (EPI half-FoV ghost), stripe (odd/even slices), hole "
                     "(dark ball, radius mm), blob (local activation)"),
    "blur": Axis([0.0], float, "extra Gaussian blur of the source, FWHM mm"),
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
    "base_noise": ALLINEATE_AXES["base_noise"],
    "rot": Axis([0.0], float, "leftover rotation on top of the warp, degrees"),
    "shift": Axis([0.0], float, "leftover translation on top of the warp, mm"),
    "distort": Axis([0.0], float, "EPI distortion of the source along j on top of the warp, largest "
                    "in-brain displacement in mm. Part of the truth: the warp should undo it"),
    "dropout": ALLINEATE_AXES["dropout"],
    "cover": Axis([1.0], float, "fraction of slices the source covers (the rest are zero); scored "
                  "where the source has data"),
    "artifact": ALLINEATE_AXES["artifact"],
    "blur": ALLINEATE_AXES["blur"],
}  # fmt: skip

MOCO_AXES: dict[str, Axis] = {
    "trace": Axis(["random:small"], str, "the head's path: a 3dvolreg/ffs_moco -1Dfile (the volumes "
                  "around its largest jerk), or random:tiny, random:small, random:large"),
    "nvol": Axis([20], int, "volumes"),
    "vox": Axis(["2.4"], str, "voxel size, mm (x or x:y:z); at least 2x the parent's"),
    "readout": Axis(["box"], str, "box, kspace or gauss: independent ways to read the moved image. "
                    "Believe a ranking of kernels only if it holds for all three"),
    "timing": Axis(["volume"], str, "volume: the head holds still during a volume; slice: each slice "
                   "at its own time along the path (truth: the volume's average pose)"),
    "gain": Axis([0.0], float, "whole-volume brightness changes, uniform within +-this"),
    "bias": Axis([0.0], float, "scanner-fixed multiplicative bias swing"),
    "noise": Axis([0.02], float, "noise SD, fraction of the brain p99"),
    "noise_kind": Axis(["rician"], str, "gaussian or rician"),
    "artifact": ALLINEATE_AXES["artifact"],
}  # fmt: skip

EQUIVARIANCE_AXES: dict[str, Axis] = {
    "rot": Axis([10.0], float, "rotation, degrees, about a random axis through the brain centre"),
    "shift": Axis([10.0], float, "translation, mm, in a random direction"),
    "noise": Axis([0.0], float, "noise SD on each image, fraction of the brain p99"),
}

SUITES = {
    "allineate": ALLINEATE_AXES,
    "warp": WARP_AXES,
    "moco": MOCO_AXES,
    "equivariance": EQUIVARIANCE_AXES,
}
# What decides the truth, per suite: under -paired only these feed a case's seed, so two
# noise levels see the same move.
GEOMETRY = {
    "allineate": {
        "move",
        "rot",
        "shift",
        "base_dxyz",
        "src_dxyz",
        "oblique",
        "slab",
        "slab_plane",
        "slab_offset",
    },
    "warp": {"family", "amp", "scale", "dxyz", "rot", "shift"},
    "moco": {"trace", "nvol", "vox"},
    "equivariance": {"rot", "shift"},
}
# Axes added after generator 4 leave the seed alone at their defaults, so an old command
# line still draws the pairs it used to.
_LATE_AXES = {
    "allineate": ("artifact", "blur"),
    "warp": ("base_noise", "rot", "shift", "distort", "dropout", "cover", "artifact", "blur"),
}
# Suites whose parents are real (base, source) pairs rather than one image.
PAIRED = {"equivariance"}


def parse_dxyz(spec: str) -> np.ndarray:
    v = [float(x) for x in str(spec).split(":")]
    return np.array(v * 3 if len(v) == 1 else v, dtype=np.float64)


def case_seed(parent_sha: str, params: dict, seed: int) -> int:
    """A case's own seed: fixed by its recipe, independent of draw order."""
    key = "|".join([parent_sha, str(seed), *(f"{k}={params[k]}" for k in sorted(params))])
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)


def seed_params(suite: str, params: dict, paired: bool = False) -> dict:
    """The part of a recipe that seeds it."""
    if paired:
        return {k: v for k, v in params.items() if k in GEOMETRY[suite]}
    late = _LATE_AXES.get(suite, ())
    return {k: v for k, v in params.items() if k not in late or v != SUITES[suite][k].default[0]}


def draw_cases(axes: dict[str, list], n: int | None, seed: int) -> list[dict]:
    """The full factorial of the axis values, or ``n`` of it drawn without replacement.

    Drawn cases are decoded from their index, never listed: a dozen mixed axes make
    billions of combinations."""
    names, sizes = list(axes), [len(v) for v in axes.values()]
    total = math.prod(sizes)
    if n is None or n >= total:
        return [dict(zip(names, vals, strict=True)) for vals in itertools.product(*axes.values())]
    out = []
    for i in sorted(
        int(x) for x in np.random.default_rng(seed).choice(total, size=n, replace=False)
    ):
        case = {}
        for name, size in zip(reversed(names), reversed(sizes), strict=True):
            i, r = divmod(i, size)
            case[name] = axes[name][r]
        out.append({k: case[k] for k in names})
    return out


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
    if source:
        img = add_artifacts(img, mask, p.get("artifact", "none"), grid, seed + 4)
        img = blur_fwhm(img, p.get("blur", 0.0), grid)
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
    rng = np.random.default_rng(seed + 5)
    rigid = random_rigid(rng, p.get("rot", 0.0), p.get("shift", 0.0), parent.centre)
    epi = _epi_distortion(parent, g, rigid, p, rng) if p.get("distort", 0) > 0 else None
    moved = p.get("rot", 0.0) or p.get("shift", 0.0)
    parts = [x for x in (epi or (Affine(rigid) if moved else None), t) if x is not None]
    t = Chain(*parts) if len(parts) > 1 else (parts[0] if parts else None)
    base = acquire(parent.image, parent.grid, g, device=device)
    mask = acquire(parent.mask.float(), parent.grid, g, device=device) > 0.5
    src = acquire(_source_tissue(parent, p), parent.grid, g, t, device=device)
    smask = acquire(parent.mask.float(), parent.grid, g, t, device=device) > 0.5
    truth = torch.zeros((3, *g.shape)) if t is None else truth_field(t, g)
    if epi is not None:
        src = src * _epi_intensity(epi, g, p, device)
    scale = robust_scale(base, mask)
    base = _degrade(base, mask, p, scale, seed, g, device, source=False)
    src = _degrade(src, smask, p, scale, seed, g, device, source=True)
    mask = mask.cpu()
    if p.get("cover", 1.0) < 1:
        nz = g.shape[0]
        keep = max(1, round(nz * p["cover"]))
        z0 = (nz - keep) // 2
        src[:z0], src[z0 + keep :] = 0, 0
        at = torch.arange(nz)[:, None, None] + truth[2]
        mask = mask & (at >= z0) & (at <= z0 + keep - 1)
    return Pair(base, g.header(), src, g.header(), g, g, mask, truth)


def build_moco(parent: Parent, p: dict, seed: int, device) -> Pair:
    """``source`` is the series, ``base`` its first volume, ``truth`` a matrix per volume."""
    rng = np.random.default_rng(seed)
    path = load_path(p["trace"], int(p["nvol"]), parent.centre, rng)
    if p["timing"] not in ("volume", "slice"):
        raise ValueError(f"timing must be volume or slice, not {p['timing']!r}")
    s = acquire_series(parent, parse_dxyz(p["vox"]), path, p["readout"], p["timing"] == "slice")
    g, cpu = s.grid, torch.device("cpu")
    mask = acquire(parent.mask.float(), parent.grid, g, device=cpu) > 0.5
    scale = robust_scale(s.data[0], mask)
    gain = 1 + p["gain"] * torch.from_numpy(rng.uniform(-1, 1, len(path))).float()
    gain[0] = 1
    x = s.data * gain[:, None, None, None] * bias_field(g, p["bias"], seed + 1, cpu)
    # Patches of activation or a void belong to some volumes, not to the base.
    arts = str(p["artifact"]).split("+")
    fixed = "+".join(a for a in arts if a.partition(":")[0] in ("ghost", "stripe"))
    local = "+".join(a for a in arts if a.partition(":")[0] not in ("ghost", "stripe"))
    x = add_artifacts(x, mask, fixed, g, seed + 4)
    x[1::2] = add_artifacts(x[1::2], mask, local, g, seed + 4)
    x = add_noise(x, p["noise"], scale, seed + 2, p["noise_kind"])
    return Pair(
        base=x[0], base_header=g.header(), source=x, source_header=g.header(), base_grid=g,
        source_grid=g, mask=mask, truth=np.stack([truth_matrix(g, g, t) for t in s.poses]),
        info={"left_mm": s.left_mm},
    )  # fmt: skip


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

# "Mess it up": every nuisance at once, one image against itself. Always drawn with -n.
_MESS = {
    "bias": ["0", "0.2", "0.5"], "base_noise": ["same", "0.02"], "noise": ["0.02", "0.05", "0.1"],
    "noise_kind": ["rician"], "blur": ["0", "3"],
}  # fmt: skip
_T1_MESS = {**_MESS, "contrast": ["none", "gamma:0.6", "gamma:1.5", "clip:0.8", "shift:0.2"],
            "artifact": ["none", "hole:10", "hole:20"]}  # fmt: skip
_EPI_MESS = {**_MESS, "contrast": ["none", "gamma:0.7", "gamma:1.4", "gain:1.3"], "distort": ["0", "3", "6"],
             "dropout": ["0", "1"], "artifact": ["none", "ghost", "stripe", "blob", "ghost+stripe+blob"]}  # fmt: skip
_RIGID = {"rot": ["0.5", "3", "10", "25"], "shift": ["0.5", "5", "20"]}
_WARP = {"family": ["svf", "svf", "svf", "identity"], "amp": ["1", "3", "6"], "scale": ["20", "30", "40"],
         "rot": ["0", "1"], "shift": ["0", "1"]}  # fmt: skip
_RIGID_ARMS = [("auto", "allineate -rigid -cost auto"), ("lpa", "allineate -rigid -cost lpa")]
_WARP_ARMS = [
    ("hs", "optiwarp -force hs"),
    ("demons", "optiwarp"),
    ("syn", "formwarp"),
    ("qwarp", "qwarp"),
]
PRESETS.update({
    "t1_rigid_mess": ("allineate", {**_T1_MESS, **_RIGID, "slab": ["1", "0.5", "0.3"], "base_dxyz": ["1.5"],
                                    "src_dxyz": ["1.5", "2", "1:1:3"]}, _RIGID_ARMS),
    "epi_rigid_mess": ("allineate", {**_EPI_MESS, **_RIGID, "slab": ["1", "0.5", "0.3"], "base_dxyz": ["3"],
                                     "src_dxyz": ["3", "2.5", "3:3:4"]}, _RIGID_ARMS),
    "t1_warp_mess": ("warp", {**_T1_MESS, **_WARP, "dxyz": ["2"]}, _WARP_ARMS),
    "epi_warp_mess": ("warp", {**_EPI_MESS, **_WARP, "dxyz": ["3"], "cover": ["1", "0.6"]}, _WARP_ARMS),
    "moco_mess": ("moco", {
        "trace": ["random:tiny", "random:small", "random:large"], "readout": ["box", "kspace", "gauss"],
        "timing": ["volume", "slice"], "gain": ["0", "0.05"], "bias": ["0", "0.3"], "noise": ["0.01", "0.03", "0.06"],
        "artifact": ["none", "ghost", "stripe", "blob", "ghost+stripe+blob"]},
        [("heptic", "moco"), ("wsinc5", "moco -interp wsinc5"), ("fourier", "moco -interp fourier")]),
})  # fmt: skip
MAX_FACTORIAL = 2000

BUILDERS = {
    "allineate": build_allineate,
    "warp": build_warp,
    "moco": build_moco,
    "equivariance": build_equivariance,
}
TOOLS = {
    "allineate": ("allineate",),
    "warp": WARP_TOOLS,
    "moco": ("moco",),
    "equivariance": ("allineate",),
}
METRICS = {
    "allineate": ["err_mean_mm", "err_p95_mm", "err_max_mm", "start_mean_mm", "start_p95_mm", "start_max_mm"],
    "equivariance": ["err_mean_mm", "err_p95_mm", "err_max_mm", "start_mean_mm", "start_p95_mm",
                     "start_max_mm", "baseline_from_header_mm"],
    "warp": ["epe_mean_mm", "epe_median_mm", "epe_p95_mm", "epe_rms_mm", "true_mean_mm", "est_mean_mm",
             "recovered", "slope", "folds", "logjac_r", "logjac_err"],
    "moco": ["err_mean_mm", "err_p95_mm", "err_max_mm", "moved_mean_mm", "step_mean_mm", "fd_ratio", "fd_r",
             "left_mean_mm", "left_max_mm"],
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
    if suite == "moco":
        mats = adapters.fit_moco(pair.source, pair.source_header, args, device)
        dt = time.monotonic() - t0
        if keep is not None:
            keep["estimate"] = mats
        pts = mask_points(pair.mask)
        return score_series(mats, pair.truth, pair.source_grid, pts, pair.info["left_mm"]), dt
    field_est = adapters.fit_warp(tool, pair.base, pair.source, args, device)
    dt = time.monotonic() - t0
    if keep is not None:
        keep["estimate"] = field_est
    return score_field(field_est, pair.truth, pair.mask, pair.base_grid), dt
