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
GENERATOR_VERSION = "1"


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
    "slab": Axis([1.0], float, "fraction of the source's k axis acquired (partial coverage)"),
    "slab_offset": Axis([0.0], float, "slab centre offset, fraction of the full k extent"),
    "contrast": Axis(["none"], str, "source contrast: none, invert, gamma, flat"),
    "bias": Axis([0.0], float, "source multiplicative bias swing (0.3 = 30 percent each way)"),
    "noise": Axis([0.02], float, "noise SD on each image, fraction of the brain p99"),
    "noise_kind": Axis(["gaussian"], str, "gaussian or rician"),
}  # fmt: skip

WARP_AXES: dict[str, Axis] = {
    "family": Axis(["sinusoid"], str, "identity, sinusoid, svf (random velocity field)"),
    "amp": Axis([3.0], float, "sinusoid: peak of each shear, mm; svf: RMS displacement, mm"),
    "scale": Axis([48.0], float, "sinusoid: wavelength, mm; svf: correlation length, mm"),
    "dxyz": Axis(["2"], str, "voxel size of both images, mm (x or x:y:z)"),
    "contrast": Axis(["none"], str, "source contrast: none, invert, gamma, flat"),
    "bias": Axis([0.0], float, "source multiplicative bias swing (0.3 = 30 percent each way)"),
    "noise": Axis([0.02], float, "noise SD on each image, fraction of the brain p99"),
    "noise_kind": Axis(["gaussian"], str, "gaussian or rician"),
}  # fmt: skip

SUITES = {"allineate": ALLINEATE_AXES, "warp": WARP_AXES}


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


def _degrade(img, mask, p: dict, scale: float, seed: int, grid: Grid, device, source: bool):
    if source:
        img = recontrast(img, mask, p.get("contrast", "none"), scale)
        if p.get("bias", 0) > 0:
            img = img * bias_field(grid, p["bias"], seed + 1, device)
    return add_noise(
        img,
        p.get("noise", 0.0),
        scale,
        seed + (2 if source else 3),
        p.get("noise_kind", "gaussian"),
    )


def build_allineate(parent: Parent, p: dict, seed: int, device) -> Pair:
    bg = parent.grid.resized(parse_dxyz(p["base_dxyz"]))
    sg = parent.grid.resized(parse_dxyz(p["src_dxyz"]))
    if p["slab"] < 1:
        sg = sg.slab(2, p["slab"], p["slab_offset"])
    rng = np.random.default_rng(seed)
    t = random_rigid(rng, p["rot"], p["shift"], parent.centre)
    base = acquire(parent.image, parent.grid, bg, device=device)
    bmask = acquire(parent.mask.float(), parent.grid, bg, device=device) > 0.5
    if p["move"] == "data":
        src = acquire(parent.image, parent.grid, sg, Affine(t), device=device)
        smask = acquire(parent.mask.float(), parent.grid, sg, Affine(t), device=device) > 0.5
        sh, m_true = sg.header(), truth_matrix(bg, sg, t)
    elif p["move"] == "header":
        src = acquire(parent.image, parent.grid, sg, device=device)
        smask = acquire(parent.mask.float(), parent.grid, sg, device=device) > 0.5
        sh, m_true = sg.header(t @ sg.affine), truth_matrix(bg, sg, None)
    else:
        raise ValueError(f"move must be data or header, not {p['move']!r}")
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
    src = acquire(parent.image, parent.grid, g, t, device=device)
    smask = acquire(parent.mask.float(), parent.grid, g, t, device=device) > 0.5
    truth = torch.zeros((3, *g.shape)) if t is None else truth_field(t, g)
    scale = robust_scale(base, mask)
    base = _degrade(base, mask, p, scale, seed, g, device, source=False)
    src = _degrade(src, smask, p, scale, seed, g, device, source=True)
    return Pair(base, g.header(), src, g.header(), g, g, mask.cpu(), truth)


BUILDERS = {"allineate": build_allineate, "warp": build_warp}
METRICS = {
    "allineate": ["err_mean_mm", "err_p95_mm", "err_max_mm", "start_mean_mm", "start_p95_mm", "start_max_mm"],
    "warp": ["epe_mean_mm", "epe_median_mm", "epe_p95_mm", "epe_rms_mm", "true_mean_mm", "est_mean_mm",
             "recovered", "slope", "folds", "logjac_r", "logjac_err"],
}  # fmt: skip


def run_arm(suite: str, tool: str, args: str, pair: Pair, device) -> tuple[dict, float]:
    from . import adapters

    t0 = time.monotonic()
    if suite == "allineate":
        m = adapters.fit_allineate(
            pair.base, pair.base_header, pair.source, pair.source_header, args, device
        )
        dt = time.monotonic() - t0
        return score_linear(m, pair.truth, pair.start, pair.source_grid, mask_points(pair.mask)), dt
    field_est = adapters.fit_warp(tool, pair.base, pair.source, args, device)
    dt = time.monotonic() - t0
    return score_field(field_est, pair.truth, pair.mask, pair.base_grid), dt
