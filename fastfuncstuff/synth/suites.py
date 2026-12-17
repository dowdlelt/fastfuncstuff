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
from .transforms import Affine, Sinusoid, VelocityField

# Bump when the same recipe would build a different pair: results across versions do not compare.
GENERATOR_VERSION = "3"  # 3: tissue contrast on the parent; 2: _seg is labels, not a mask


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
    "dropout": Axis([0.0], float, "EPI signal loss at the orbitofrontal and inferior temporal "
                    "regions, 0..1 (attached to the anatomy)"),
    "distort": Axis([0.0], float, "EPI susceptibility shift along -pe_axis, peak mm, same regions, "
                    "with Jacobian pile-up (scored against the rigid truth)"),
    "pe_axis": Axis(["j"], str, "phase-encode voxel axis of the source: i, j or k"),
    "bias": Axis([0.0], float, "source multiplicative bias swing (0.3 = 30 percent each way)"),
    "noise": Axis([0.02], float, "noise SD on each image, fraction of the brain p99"),
    "noise_kind": Axis(["gaussian"], str, "gaussian or rician"),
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
    applied before acquisition, and partial volume, distortion pile-up and dropout then
    act on the EPI-like intensities rather than being inverted by a later map."""
    return recontrast(parent.image, parent.mask, p.get("contrast", "none"), 1.0, "tissue")


def _degrade(img, mask, p: dict, scale: float, seed: int, grid: Grid, device, source: bool):
    """After acquisition: bias, noise, then the measured-signal histogram maps."""
    spec = p.get("contrast", "none") if source else "none"
    if source and p.get("bias", 0) > 0:
        img = img * bias_field(grid, p["bias"], seed + 1, device)
    noise_seed = seed + (2 if source else 3)
    img = add_noise(img, p.get("noise", 0.0), scale, noise_seed, p.get("noise_kind", "gaussian"))
    return recontrast(img, mask, spec, scale, "measured")


_PE = {"i": 0, "j": 1, "k": 2}


def _susceptibility_on(parent: Parent, grid: Grid, t: np.ndarray | None, device) -> torch.Tensor:
    """The susceptibility map at each target voxel's tissue (through the move ``t``)."""
    from .acquire import susceptibility

    lo, hi = _brain_box(parent)
    ijk = grid.ijk(0, grid.shape[0], torch.device("cpu"), torch.float64)
    a = torch.as_tensor(grid.affine)
    w = ijk @ a[:3, :3].T + a[:3, 3]
    if t is not None:
        w = Affine(t).forward(w)
    return susceptibility(w, lo, hi).float().to(device)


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
    dropout, distort = float(p.get("dropout", 0.0)), float(p.get("distort", 0.0))
    pe_axis = _PE[str(p.get("pe_axis", "j"))]
    sus = _susceptibility_on(parent, sg, moved, device) if (dropout or distort) else None
    pe = None
    if distort and sus is not None:
        pe = sus * (distort / float(sg.spacing[pe_axis]))  # mm -> voxels along the PE axis
    xf = None if moved is None else Affine(moved)
    kw = dict(device=device, pe_shift=pe, pe_axis=pe_axis)
    src = acquire(_source_tissue(parent, p), parent.grid, sg, xf, **kw)
    smask = acquire(parent.mask.float(), parent.grid, sg, xf, **kw) > 0.5
    if dropout and sus is not None:
        src = src * (1 - dropout * sus).clamp_min(0)
    scale = robust_scale(base, bmask)
    base = _degrade(base, bmask, p, scale, seed, bg, device, source=False)
    src = _degrade(src, smask, p, scale, seed, sg, device, source=True)
    return Pair(
        base=base, base_header=bg.header(), source=src, source_header=sh,
        base_grid=bg, source_grid=sg, mask=bmask.cpu(), truth=m_true,
        start=np.linalg.inv(sh["affine"]) @ bg.affine,
    )  # fmt: skip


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
            pair.base, pair.base_header, pair.source, pair.source_header, args, device
        )
        dt = time.monotonic() - t0
        if keep is not None:
            keep["estimate"] = m
        return score_linear(m, pair.truth, pair.start, pair.source_grid, mask_points(pair.mask)), dt
    field_est = adapters.fit_warp(tool, pair.base, pair.source, args, device)
    dt = time.monotonic() - t0
    if keep is not None:
        keep["estimate"] = field_est
    return score_field(field_est, pair.truth, pair.mask, pair.base_grid), dt
