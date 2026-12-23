"""Lengths on the command line: ``3mm``, ``2vox``, or a bare number in the flag's own unit.

Brains are all about one size; voxels are not. A setting tuned in millimetres asks the
same anatomical question of a 0.7 mm and a 1.5 mm dataset, so lengths are worth stating
that way. The engines work in voxels: a :class:`Length` stays as typed until the grid is
known, then converts once.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from typing import Literal, NamedTuple

Unit = Literal["mm", "vox"]

_LENGTH = re.compile(r"^\s*([0-9.]+(?:[eE][-+]?\d+)?)\s*(mm|vox|voxels?)?\s*$")


def voxel_scale(voxdims: Sequence[float] | None) -> float:
    """One number for "how big is a voxel", for knobs that are isotropic in them.

    The geometric mean, because these knobs -- a cubic patch size, a spherical
    Gaussian sigma, a displacement magnitude -- act on a volume rather than along
    an axis, and the geometric mean is the edge of the cube of equal volume. On
    the near-isotropic anatomicals this is aimed at, every reasonable choice
    agrees to within a percent; it matters only if someone tunes on 2 mm-thick
    slices, where no single number is honest and the mean is at least the one
    whose error is symmetric.

    ``None`` means "not known", and yields 1.0 -- mm and voxels then coincide,
    which is exactly the old behaviour and the right fallback for a caller that
    has no image in hand.
    """
    if not voxdims:
        return 1.0
    dx, dy, dz = (abs(float(v)) for v in voxdims[:3])
    if min(dx, dy, dz) <= 0:
        return 1.0
    return (dx * dy * dz) ** (1.0 / 3.0)


def voxdims_from_affine(affine) -> tuple[float, float, float]:
    """(dx, dy, dz) in mm along the file axes, right for oblique grids too."""
    dx, dy, dz = (sum(float(affine[r][c]) ** 2 for r in range(3)) ** 0.5 for c in range(3))
    return dx, dy, dz


class Length(NamedTuple):
    value: float
    unit: Unit

    def voxels(self, voxdims: Sequence[float] | None) -> float:
        """In voxels of a grid with these voxel sizes (mm); ``None`` = 1 mm."""
        return self.value if self.unit == "vox" else self.value / voxel_scale(voxdims)

    def __str__(self) -> str:
        return f"{self.value:g}{self.unit}"


def parse_length(text: str | float, bare: Unit) -> Length:
    """``"3mm"`` / ``"2vox"`` / ``"3"``; a number without a unit is in ``bare``."""
    m = _LENGTH.match(str(text))
    if m is None:
        raise ValueError(f"{text!r} is not a length: use 3mm or 2vox")
    unit: Unit = bare if m[2] is None else ("mm" if m[2] == "mm" else "vox")
    return Length(float(m[1]), unit)


def length_arg(bare: Unit):
    """argparse ``type=`` for a single length."""

    def convert(text: str) -> Length:
        try:
            return parse_length(text, bare)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None

    return convert


def voxels_arg(text: str) -> Length | float:
    """argparse ``type=`` for the engines' voxel knobs: a number, unless typed in mm."""
    v = length_arg("vox")(text)
    return v if v.unit == "mm" else v.value


def blur_arg(text: str) -> Length | float:
    """:func:`voxels_arg`, plus the negative voxel counts AFNI reads as a median filter."""
    try:
        v = float(text)
    except ValueError:
        return voxels_arg(text)
    return v


# --- What the warp engines take -------------------------------------------------------
# A value that is already a plain number (a default, a preset) is in voxels.


def to_voxels(v: Length | float, voxdims: Sequence[float] | None) -> float:
    return v.voxels(voxdims) if isinstance(v, Length) else v


def to_radius(v: Length | float, voxdims: Sequence[float] | None) -> int:
    """A window half-width: whole voxels, and at least one when stated in mm."""
    n = round(to_voxels(v, voxdims))
    return max(1, n) if isinstance(v, Length) and v.unit == "mm" and v.value > 0 else n


def to_patch(v: Length | float, voxdims: Sequence[float] | None) -> int:
    """A patch width. In mm, the nearest odd width the qwarp basis allows (5 or more)."""
    vox = to_voxels(v, voxdims)
    if not isinstance(v, Length) or v.unit != "mm" or v.value == 0:
        return round(vox)
    return max(5, 2 * round((vox - 1) / 2) + 1)


def parse_schedule(spec: str, voxdims: Sequence[float] | None) -> tuple[float, ...]:
    """Per-level lengths, in voxels: ``3x2x1x0``, ``3x2x1x0vox`` or ``3x2x1x0mm``.

    One unit, at the end, for every level."""
    m = re.match(r"^\s*([0-9.eE+,x-]*[0-9.])\s*(mm|vox)?\s*$", spec)
    if m is None:
        raise ValueError(f"{spec!r} is not a schedule: use 3x2x1x0, or 3x2x1x0mm")
    unit: Unit = "mm" if m[2] == "mm" else "vox"
    return tuple(
        Length(float(p), unit).voxels(voxdims) for p in m[1].replace(",", "x").split("x") if p
    )


def parse_shrink(spec: str, voxdims: Sequence[float] | None) -> tuple[int, ...]:
    """Per-level shrink factors; in mm, the voxel size each level should work at."""
    return tuple(max(1, round(f)) for f in parse_schedule(spec, voxdims))


def parse_variance(spec: str | float, voxdims: Sequence[float] | None):
    """ANTs' smoothing VARIANCE in voxels^2, one or per level; in mm, a smoothing SIGMA."""
    if not isinstance(spec, str):
        return spec
    values = parse_schedule(spec, voxdims)
    if spec.strip().endswith("mm"):
        values = tuple(v * v for v in values)
    return values[0] if len(values) == 1 else values
