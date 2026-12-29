"""Where a finished white or pial surface does not fit its scan, patch by patch and in millimetres.

The surfaces make a claim about every voxel: white matter inside the one, gray between the two,
fluid outside. That claim is drawn as a scan would show it, and compared with the scan along the
line from each white vertex through its pial vertex. Drawing it takes care of what makes a single
profile hard to read: the other bank of a narrow sulcus is in the drawing too, so gray matter
beyond the pial surface counts against it only where no cortex is claimed to be.

Where a surface lies ``d`` mm off, scan and drawing differ by ``d`` times the slope of the drawing.
Summed over a patch of neighbours, that gives the distance, and says little where the drawing has
no edge to go by. What all of the brain shares (cortex is not one brightness, and a pial rule can
stop short everywhere) is taken off first: a fault is what a patch does and its surroundings do not.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import blake2b

import numpy as np
import torch
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree
from scipy.special import ndtr

from fastfuncstuff.surface.mesh import MeshTopology, vertex_areas, vertex_normals
from fastfuncstuff.surface.profiles import ProfileSpec, sample_profiles
from fastfuncstuff.surface.smooth import HeatSmoother, cotan_laplacian, factorized
from fastfuncstuff.surface.voxelize import winding_number

#: Kind of fault by surface and by the side on which the scan has its edge: -1 further in, +1 out.
KINDS = {
    ("pial", -1): "pial_out",
    ("pial", +1): "pial_short",
    ("white", -1): "white_shallow",
    ("white", +1): "white_deep",
}
_STEP = 0.25
_RIM_MM = 5.0
_SHEET_RIM_MM = 3.0  # a second sheet outside cortex is there to see closer to its end as well
_PER_MM = 2.0  # what a move of the pial surface must explain for every mm
_BRIGHTEST = 1.4  # where local gray is 0 and local white matter 1
_RISE = 0.1  # how much brighter again, where gray is 0 and white matter 1
#: And by this many times the local noise. A second scan that shows dura can confirm what the T1
#: only hints at, so where that one shows nothing the T1 has to be plainer. At 7T speckle in the temporal lobe got brighter
#: again by 3 times the noise, dura by 7; with 3 on a T1 alone, places a reader had approved were lost.
_NOISE, _NOISE_CONFIRMED = 2.0, 5.0
_FLUID = 0.5  # darker than gray by this much (white matter less gray is 1) is a gap for certain
_SHARP_MM = 0.25  # over which a clear edge is spread
_SHARE = 0.15  # of a patch that must get brighter again
_PLAIN = 0.5  # of a patch: from here on the sheet itself says how far, not the thickness
_TOO_THICK = 0.55  # mm more than usual for the region, over a patch
_TOO_THICK_ALONE = 0.8  # mm at which a vertex that sees no sheet no longer says it is fine
_CORE_MM2 = 5.0
_THIN_ENOUGH = 0.4  # mm cortex may differ from the usual with nothing wrong
_TOUCHING = 0.25  # mm between two banks that touch
_LEAST_MM = 0.8  # about a voxel; less is no fault anybody would mend
#: Dura in a scan that shows it darker than cortex, where local gray is 1: a fall of so much within
#: 1 mm, down to so little, and most of the fall there is. Signal that fades near air is not sharp.
_DARK_FALL, _DARK, _DARK_SHARE = 0.45, 0.65, 0.6
_FAINT = 0.15  # a fall this large begins to count as something, though it proves no dura
_BOTH_MM = 0.4  # mm off that a white place must also be by where its brightness is halfway
#: Share of a fault's size that is left after averaging over a patch, from surfaces moved by 0.7 to
#: 2.5 mm over 4 to 8 mm: ``scripts/surface_fault_bench.py`` damages them like that.
_LEFT = {"white": 0.29, "pial": 0.75}

#: Thickness of each Desikan-Killiany region against the hemisphere's median, mm, on a flat piece
#: that does not face the skull. From 10 people whose pial surface was checked against a T2: on
#: a T1 alone many surfaces hold dura, and a norm learned from them would call that usual.
USUAL_THICKNESS = {
    "bankssts": 0.27,
    "caudalanteriorcingulate": -0.09,
    "caudalmiddlefrontal": 0.09,
    "cuneus": -0.61,
    "entorhinal": 0.01,
    "frontalpole": -0.28,
    "fusiform": 0.09,
    "inferiorparietal": -0.01,
    "inferiortemporal": 0.15,
    "insula": 0.42,
    "isthmuscingulate": -0.33,
    "lateraloccipital": -0.34,
    "lateralorbitofrontal": 0.05,
    "lingual": -0.48,
    "medialorbitofrontal": -0.35,
    "middletemporal": 0.27,
    "paracentral": 0.06,
    "parahippocampal": -0.09,
    "parsopercularis": 0.16,
    "parsorbitalis": -0.07,
    "parstriangularis": -0.04,
    "pericalcarine": -0.52,
    "postcentral": -0.35,
    "posteriorcingulate": -0.03,
    "precentral": 0.21,
    "precuneus": -0.07,
    "rostralanteriorcingulate": 0.11,
    "rostralmiddlefrontal": -0.22,
    "superiorfrontal": 0.10,
    "superiorparietal": -0.21,
    "superiortemporal": 0.33,
    "supramarginal": 0.10,
    "temporalpole": 1.00,
    "transversetemporal": 0.21,
}
#: What shape adds (mm the white surface bulges out of its smoothed self), and facing the skull.
_BULGE = (-1.25, -0.75, -0.25, 0.25, 0.75, 1.25)
_BULGE_ADDS = (-0.27, -0.16, -0.03, 0.03, 0.03, -0.11)
_FACING = (0.0, 0.25, 0.55, 0.8, 1.0)
_FACING_ADDS = (0.0, 0.03, 0.13, 0.22, 0.37)


@dataclass
class Fault:
    kind: str
    vertices: np.ndarray
    mm: float  # how far off the patch lies, its middle counting most
    volume: float  # mm3 of tissue on the wrong side of the surface
    sure: float  # how many times the usual spread of such patches
    centre: np.ndarray  # scanner mm, mid cortex
    move: np.ndarray  # mm per vertex to where the edge should be, + = outward
    certain: np.ndarray  # share of that move which the scan shows plainly, per vertex


class _Mesh:
    """A mesh as a key, so that what every step needs of it is made once."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        self.vertices, self.faces = vertices, faces
        self._key = tuple(blake2b(np.ascontiguousarray(a)).digest() for a in (vertices, faces))

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other) -> bool:
        return isinstance(other, _Mesh) and self._key == other._key


@lru_cache(maxsize=4)
def _operator(mesh: _Mesh):
    return cotan_laplacian(mesh.vertices, mesh.faces), np.maximum(
        vertex_areas(mesh.vertices, mesh.faces), 1e-6
    )


@lru_cache(maxsize=8)
def _smoother(mesh: _Mesh, fwhm: float, n_steps: int) -> HeatSmoother:
    return HeatSmoother(mesh.vertices, mesh.faces, fwhm, n_steps=n_steps, operator=_operator(mesh))


def _smooth(vertices, topo: MeshTopology, fwhm: float, data, n_steps: int = 16) -> np.ndarray:
    mesh = _Mesh(vertices, topo.faces)
    return _smoother(mesh, fwhm, n_steps)(np.asarray(data, np.float32))


def _smoothed(vertices, topo: MeshTopology, fwhm: float) -> np.ndarray:
    """The surface smoothed along itself."""
    return _smooth(vertices, topo, fwhm, vertices).astype(np.float64)


def local_median(points: np.ndarray, values: np.ndarray, use: np.ndarray, radius: float):
    """Median of ``values`` at the ``use`` points within ``radius`` mm of every point."""
    # A level over centimetres needs neither every vertex nor an answer at every vertex.
    use = np.flatnonzero(use)[:: max(int(use.sum()) // 25000, 1)]
    cell = np.unique(np.floor(points / (radius / 2)).astype(np.int64), axis=0, return_index=True)[1]
    tree, have = KDTree(points[use]), values[use]
    anchors = points[cell]
    level = np.array(
        [
            np.median(have[i]) if len(i) >= 10 else np.nan
            for i in tree.query_ball_point(anchors, radius, workers=-1)
        ]
    )
    level = np.where(np.isfinite(level), level, np.median(have))
    far, near = KDTree(anchors).query(points, k=6)
    w = 1 / np.maximum(far, 0.5) ** 2
    return (w * level[near]).sum(1) / w.sum(1)


def thickness(white: np.ndarray, pial: np.ndarray) -> np.ndarray:
    """Mean of the way from each white vertex to the nearest pial one, and back."""
    out = KDTree(pial).query(white, workers=-1)[0]
    return (out + KDTree(white).query(pial, workers=-1)[0]) / 2


def _outward(white, pial, surface, topo) -> np.ndarray:
    """Normals of ``surface`` that point from white to pial."""
    n = vertex_normals(surface, topo)
    return n * np.sign(np.median(((pial - white) * n).sum(1)))


def excess_thickness(white, pial, topo: MeshTopology, cortex, facing, regions=None) -> np.ndarray:
    """How much thicker cortex is than usual for its region and shape, mm per vertex.

    Dura or the sagittal sinus inside the pial surface looks like cortex to a brightness rule, but
    makes a region thick that never is. Crowns are thicker than floors in everyone, so shape and
    ``facing`` (:func:`faces_out`) count too. Without ``regions`` (a name per vertex) the usual is
    the median within 25 mm.
    """
    middle = (white + pial) / 2
    flat = _smoothed(white, topo, 6.0)
    bulge = ((white - flat) * _outward(white, pial, white, topo)).sum(1)
    mm = thickness(white, pial) - np.interp(bulge, _BULGE, _BULGE_ADDS)
    mm -= np.interp(facing, _FACING, _FACING_ADDS)
    if regions is None:
        usual = local_median(middle, mm, cortex, 25.0)
    else:
        names, which = np.unique(regions, return_inverse=True)
        usual = np.array([USUAL_THICKNESS.get(str(n), 0.0) for n in names])[which]
        # The person's own level, from cortex that no dura can lie against.
        usual = usual + np.median((mm - usual)[cortex & (facing < 0.1)])
    return np.where(cortex, mm - usual, 0)


def faces_out(white, pial, topo: MeshTopology, brain, affine) -> np.ndarray:
    """Share of lines out of the pial surface that meet no cortex of this hemisphere for 8 mm.

    Dura and the sinus lie against the crowns that face the skull or the other hemisphere. Where a
    gyrus turns into its sulcus the next gyrus is in the way, and thick cortex is only cortex.
    """
    flat = _smoothed(pial, topo, 3.0)
    n = _outward(white, pial, flat, topo)
    a = np.cross(n, np.where(np.abs(n[:, :1]) < 0.7, [[1.0, 0, 0]], [[0, 1.0, 0]]))
    a /= np.maximum(np.linalg.norm(a, axis=1), 1e-6)[:, None]
    b = np.cross(n, a)
    inv = np.linalg.inv(affine)
    turn = np.arange(8) * np.pi / 4
    ways = [n] + [n + 0.7 * (np.cos(k) * a + np.sin(k) * b) for k in turn]
    free = np.zeros(len(pial))
    for d in ways:
        d = d / np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]
        hit = np.zeros(len(pial), bool)
        for mm in np.arange(2.0, 8.1, 1.0):
            q = (pial + d * mm) @ inv[:3, :3].T + inv[:3, 3]
            hit |= ndimage.map_coordinates(brain, q.T, order=1) > 0.5
        free += ~hit
    return free / len(ways)


def layers(white, pial, topo: MeshTopology, cortex, scan, affine):
    """What lies on top of cortex, read along straight lines through a smoothed pial surface.

    Cortex gets darker on the way out. Where the scan turns brighter again, something else has
    begun: dura, a vessel, the next bank. A sheet stays at one depth along such lines and does not
    follow the ripples of the pial surface, so a patch of neighbours can be averaged.

    Returns the share of each patch with a dark gap at its pial surface, how much brighter the
    scan gets again inside it (white matter less gray is 1), how many mm inside the pial surface
    that begins, over how many mm it stays vague where, and the noise in such a brightness.
    """
    at = np.arange(-4.0, 2.51, 0.25)
    flat = _smoothed(pial, topo, 3.0)
    normal = _outward(white, pial, flat, topo)
    inv = np.linalg.inv(affine)

    def read(p):
        q = p @ inv[:3, :3].T + inv[:3, 3]
        return ndimage.map_coordinates(scan, np.moveaxis(q, -1, 0), order=1)

    along = pial - white
    length = np.linalg.norm(along, axis=1)
    middle = (white + pial) / 2
    use = cortex & (length > 1.2)
    w = local_median(middle, read(white - along / np.maximum(length, 1e-3)[:, None]), use, 15.0)
    g = local_median(middle, read(middle), use, 15.0)
    apart = np.where(np.abs(w - g) > 1e-3, w - g, 1e-3)
    seen = read(flat[:, None] + normal[:, None] * at[None, :, None])
    seen = np.clip((seen - g[:, None]) / apart[:, None], -3, 1.5).astype(np.float32)
    seen = _smooth(flat, topo, 2.0, seen)
    here = ((pial - flat) * normal).sum(1)
    gap = np.zeros(len(pial), bool)
    for i in np.flatnonzero(np.abs(at) <= 1.01):
        dip = np.minimum(seen[:, i - 6 : i - 1].max(1), seen[:, i + 2 : i + 7].max(1)) - seen[:, i]
        gap |= (dip > 0.15) & (np.abs(at[i] - here) < 0.8)
    # The largest rise after the darkest point so far, on the way out from 1 mm above white matter.
    start = ((white - flat) * normal).sum(1) + 1.0
    n = len(pial)
    darkest, where = np.full(n, np.inf), np.zeros(n, int)
    rise, low, bottom, top = np.zeros(n), np.zeros(n), np.zeros(n, int), np.zeros(n, int)
    for i, mm in enumerate(at):
        inside = (mm >= start) & (mm <= here)
        more = inside & (seen[:, i] - darkest > rise)
        rise[more], low[more] = (seen[:, i] - darkest)[more], darkest[more]
        bottom[more], top[more] = where[more], i
        darker = inside & (seen[:, i] < darkest)
        darkest[darker], where[darker] = seen[darker, i], i
    # Fluid between the two marks the end of cortex by itself. Without it, flat gray has no darkest
    # point worth the name, and cortex ends halfway up the rise.
    fluid = np.clip(-low / _FLUID, 0, 1)
    steps = np.arange(len(at))
    dark = (steps >= bottom[:, None]) & (steps <= top[:, None])
    dark &= seen <= (low + rise / 2)[:, None] + 1e-6
    halfway = at[np.maximum(np.where(dark, steps, -1).max(1), 0)]
    ends = fluid * at[bottom] + (1 - fluid) * halfway
    inside = np.where(rise > 0, here - ends, 0)
    vague = np.where(rise > 0, (1 - fluid) * (halfway - at[bottom]), 0)
    # Averaged as finely as the profiles, less what a larger patch makes of it.
    gray = (read(middle) - g) / apart
    wide = _smooth(middle, topo, 5.0, np.stack([gray, gap], 1), 6)
    speckle = np.abs(_smooth(middle, topo, 2.0, gray) - wide[:, 0])
    noise = 1.4826 * local_median(middle, speckle, use, 15.0)
    return wide[:, 1], rise, inside, vague, noise


def dark_sheet(
    white, pial, topo: MeshTopology, cortex, scan, affine
) -> tuple[np.ndarray, np.ndarray]:
    """How many mm inside the pial surface something much darker than cortex begins, 0 for nowhere.

    And from 0 to 1, whether the scan gets darker there at all: the sheet between the hemispheres
    is thinner than a voxel and hardly dark, but is no cortex either.

    For a scan other than the one the surfaces came from: in the second inversion of an MP2RAGE or
    in a T2, dura is dark where a T1 shows it as gray as cortex. At 7T this alone marked 57% of the
    dura a T1 shows plainly, and 0.1% of cortex whose pial surface a T2 had checked.
    """
    at = np.arange(-4.0, 2.51, 0.25)
    flat = _smoothed(pial, topo, 3.0)
    normal = _outward(white, pial, flat, topo)
    inv = np.linalg.inv(affine)

    def read(p):
        q = p @ inv[:3, :3].T + inv[:3, 3]
        return ndimage.map_coordinates(scan, np.moveaxis(q, -1, 0), order=1)

    middle = (white + pial) / 2
    use = cortex & (np.linalg.norm(pial - white, axis=1) > 1.5)
    gray = np.maximum(local_median(middle, read(middle), use, 15.0), 1e-3)
    seen = read(flat[:, None] + normal[:, None] * at[None, :, None]) / gray[:, None]
    seen = _smooth(flat, topo, 2.0, seen)
    here = ((pial - flat) * normal).sum(1)[:, None]
    inside = (at >= ((white - flat) * normal).sum(1)[:, None] + 1.0) & (at <= here)
    # The steepest millimetre whose first half at least lies in what is claimed to be cortex.
    mm = 4
    fall = np.where(
        inside[:, :-mm] & inside[:, mm // 2 : -mm // 2], seen[:, :-mm] - seen[:, mm:], -1
    )
    row, first = np.arange(len(seen)), fall.argmax(1)
    high, low = seen[row, first], seen[row, first + mm]
    before = inside & (at <= at[first][:, None])
    most = np.where(before, seen, -np.inf).max(1) - low
    steep = seen[row[:, None], first[:, None] + np.arange(mm + 1)]
    half = (high + low) / 2
    k = np.maximum((steep < half[:, None]).argmax(1), 1)
    a, b = steep[row, k - 1], steep[row, k]
    begins = at[first] + 0.25 * (k - 1 + np.clip((a - half) / np.maximum(a - b, 1e-6), 0, 1))
    dark = (fall[row, first] > _DARK_FALL) & (low < _DARK) & (high - low > _DARK_SHARE * most)
    inside_mm = np.maximum(here[:, 0] - begins, 0)
    faint = np.clip((fall[row, first] - _FAINT) / 0.1, 0, 1)
    faint *= (high - low > 0.5 * most) & (inside_mm > 0.25)
    return np.where(cortex & dark, inside_mm, 0), np.where(cortex, faint, 0)


def _inside(surfaces, faces, affine, shape):
    """What lies inside each surface, on voxels of half the size, and the box of voxels they fill."""
    pial = surfaces[-1]
    inv = np.linalg.inv(affine)
    ijk = pial @ inv[:3, :3].T + inv[:3, 3]
    lo = np.maximum(np.floor(ijk.min(0)).astype(int) - 6, 0)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 7, shape)
    # Twice as fine, then averaged, for the share of each tissue in a voxel.
    fine = affine.copy()
    fine[:3, :3] = affine[:3, :3] / 2
    fine[:3, 3] = affine[:3, :3] @ (lo - 0.25) + affine[:3, 3]
    size = tuple(int(n) for n in 2 * (hi - lo))
    box = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    return [winding_number(v, faces, fine, size) > 0 for v in surfaces], box


def _per_voxel(fine: np.ndarray, box, shape, outside: float = 0.0) -> np.ndarray:
    x, y, z = (n // 2 for n in fine.shape)
    out = np.full(shape, outside, np.float32)
    out[box] = fine.astype(np.float32).reshape(x, 2, y, 2, z, 2).mean((1, 3, 5))
    return out


def draw(white, pial, faces, affine, shape, fluid: float) -> tuple[np.ndarray, np.ndarray]:
    """The scan the surfaces claim: 1 in white matter, 0 in cortex, ``fluid`` outside, blurred by a voxel.

    And the share of every voxel inside the pial surface, not blurred.
    """
    voxel = np.linalg.norm(affine[:3, :3], axis=0)
    inside, box = _inside((white, pial), faces, affine, shape)
    claim = np.where(inside[0], 1.0, np.where(inside[1], 0.0, fluid))
    out = _per_voxel(claim, box, shape, fluid)
    out[box] = ndimage.gaussian_filter(out[box], 0.4 * voxel.min() / voxel, mode="nearest")
    return out, _per_voxel(inside[1], box, shape)


def _around(prof, end: str, reach: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Every profile read in mm from its ``end`` (white or pial), from ``reach[0]`` to ``reach[1]``."""
    at = np.arange(reach[0], reach[1] + 1e-6, _STEP)
    t = prof.thickness[:, None]
    where = (at + t) if end == "pial" else np.broadcast_to(at, (len(t), len(at)))  # mm from white
    n_in = int((prof.kind < 0).sum())
    n_rib = int((prof.kind == 0).sum())
    inner, ribbon, outer = (
        where / _STEP + n_in,
        n_in + where / np.maximum(t, 1e-3) * (n_rib - 1),
        n_in + n_rib - 1 + (where - t) / _STEP,
    )
    column = np.where(where < 0, inner, np.where(where > t, outer, ribbon))
    column = np.clip(column, 0, prof.values.shape[1] - 1.001)
    i = column.astype(np.int64)
    part = (column - i).astype(np.float32)
    rows = np.arange(len(t))[:, None]
    return prof.values[rows, i] * (1 - part) + prof.values[rows, i + 1] * part, at


def _step(x: np.ndarray, blur: float) -> np.ndarray:
    return ndtr(x / blur).astype(np.float32)


def pial_costs(have, at, thickness, other, fluid, blur, noise, tries) -> np.ndarray:
    """``(V, D)``: how badly each profile fits a pial surface lying ``tries`` mm further out.

    Up to there it must be gray and just past it fluid, as far as ``other``, where the next
    bank's cortex begins: in a closed sulcus no fluid shows. What comes after may be dura, bone
    or fat; it is worth the same whatever it is. So a surface that ran out over fluid into dura
    is seen by the fluid inside the cortex it claims, not by what lies at the surface.
    """
    # Brighter than gray is not fluid, and that is all the pial surface has to know. Brighter than
    # white matter is a vessel or fat, and speaks for neither.
    neither = have > _BRIGHTEST
    have = np.clip(have, fluid[:, None], 0)
    cost = np.empty((len(have), len(tries)), np.float32)
    past = _step(at[None] - other[:, None], blur)
    for i, d in enumerate(tries):
        want = fluid[:, None] * np.clip(_step(at - d, blur)[None] - past, 0, 1)
        miss = np.where(neither, 1.5, np.minimum(((have - want) / noise) ** 2, 9.0))
        cost[:, i] = miss[:, at <= d + 0.75].sum(1) + 1.5 * (at > d + 0.75).sum()
    # The cortex must keep half a millimetre.
    least = np.searchsorted(tries, 0.5 - thickness)
    i = np.maximum(np.arange(len(tries))[None], np.minimum(least, len(tries) - 1)[:, None])
    # Nor is there more room than up to the next bank: gray seen past that is not this cortex.
    most = np.searchsorted(tries, np.maximum(other - _TOUCHING, 0), side="right") - 1
    i = np.minimum(i, np.maximum(most, np.minimum(least, len(tries) - 1))[:, None])
    return np.take_along_axis(cost, i, 1)


def _stands_out(mm: np.ndarray, middle: np.ndarray, cortex: np.ndarray) -> np.ndarray:
    """``mm`` less what is usual within 25 mm: a pial rule can stop short in a whole lobe."""
    return np.where(cortex, mm - local_median(middle, mm, cortex, 25.0), 0)


def misfit(
    white, pial, topo: MeshTopology, cortex, scan, affine, patch_mm: float = 6.0, beyond=None
):
    """How far the scan's edge lies outside each surface, ``{surface: mm per vertex}``.

    And the drawing's share of every voxel inside the pial surface. ``beyond`` marks voxels of other
    tissue (the other hemisphere, the cerebellum): cortex can no more run into those than into its
    own next bank.
    """
    middle = (white + pial) / 2
    spec = ProfileSpec(inside_mm=3.0, outside_mm=3.0, step_mm=_STEP, tube_radius=0.4)
    seen = sample_profiles(white, pial, scan, affine, spec)
    c, k, v = seen.columns, seen.kind, seen.values
    thick_enough = cortex & (seen.thickness > 1.2)
    w = v[:, (k < 0) & (c <= -0.75) & (c >= -1.5)].mean(1)
    g = np.median(v[:, (k == 0) & (c >= 0.3) & (c <= 0.7)], 1)
    w, g = (local_median(middle, x, thick_enough, 15.0) for x in (w, g))
    apart = np.where(np.abs(w - g) > 1e-3, w - g, 1e-3)
    seen.values = ((v - g[:, None]) / apart[:, None]).astype(np.float32)
    darkest = seen.values[:, (k > 0) & (c <= 2.0)].min(1)
    fluid = np.minimum(local_median(middle, darkest, cortex, 15.0), -0.2)
    drawn, brain = draw(white, pial, topo.faces, affine, scan.shape, float(np.median(fluid)))
    claim = sample_profiles(white, pial, drawn, affine, spec)
    filled = sample_profiles(white, pial, brain, affine, replace(spec, tube_radius=0.0))
    out = {}

    have, at = _around(seen, "white", (-1.5, 1.0))
    want, _ = _around(claim, "white", (-1.5, 1.0))
    off = np.clip(have - want, -1.5, 1.5)
    off -= np.median(off[thick_enough], 0)
    slope = np.where(have > _BRIGHTEST, 0, np.gradient(want, _STEP, axis=1))
    up = np.where(cortex, -(off * slope).sum(1), 0)
    weight = np.where(cortex, (slope**2).sum(1), 0)
    both = _smooth(middle, topo, patch_mm, np.stack([up, weight], 1), 6)
    mm = both[:, 0] / (both[:, 1] + 0.25 * float(np.median(weight[cortex])))
    out["white"] = _stands_out(mm, middle, cortex)

    have, at = _around(seen, "pial", (-3.0, 2.75))
    full, _ = _around(filled, "pial", (-3.0, 2.75))
    # The next bank's cortex begins where the claim is inside the pial surface again.
    left = np.minimum.accumulate(np.where(at > 0, full, 1), 1) < 0.5
    next_bank = (at[None] > 0.3) & left & (full > 0.5)
    if beyond is not None:
        tissue = sample_profiles(
            white, pial, beyond.astype(np.float32), affine, replace(spec, tube_radius=0.0)
        )
        next_bank |= (at[None] > 0.3) & (_around(tissue, "pial", (-3.0, 2.75))[0] > 0.5)
    other = np.where(next_bank.any(1), at[next_bank.argmax(1)], 99.0)
    core = have[:, (at <= -0.75) & (at >= -1.5)][seen.thickness > 2]
    noise = 1.4826 * float(np.median(np.abs(core - np.median(core))))
    blur = float(np.hypot(0.45 * np.cbrt(abs(np.linalg.det(affine[:3, :3]))), 0.2))
    tries = np.arange(-2.5, 2.01, _STEP)
    inner = np.broadcast_to(at[None] >= -seen.thickness[:, None] + 0.3, have.shape)
    cost = pial_costs(
        np.where(inner, have, 0), at, seen.thickness, other, fluid, blur, noise, tries
    )
    cost = _smooth(middle, topo, patch_mm, np.where(cortex[:, None], cost, cost[cortex].mean(0)), 6)
    # Where the scan does not say, as between touching banks, every place fits: the nearest one then.
    usual = tries[int(np.argmin(np.median(cost[cortex], 0)))]
    cost += _PER_MM * np.abs(tries - usual)[None]
    best = cost.argmin(1)
    # The lowest point of the parabola through the best position and its neighbours.
    i = np.clip(best, 1, len(tries) - 2)[:, None] + np.arange(-1, 2)
    left, mid, right = np.take_along_axis(cost, i, 1).T
    bend = np.maximum(left + right - 2 * mid, 1e-6)
    mm = tries[i[:, 1]] + _STEP * np.clip((left - right) / (2 * bend), -1, 1)
    out["pial"] = _stands_out(mm, middle, cortex)
    return out, brain


def white_edge(white, pial, topo: MeshTopology, cortex, scan, affine) -> np.ndarray:
    """How far outside the white surface the scan is halfway from white matter to gray, mm.

    The one nearest to the surface, read on a patch of neighbours; NaN where 3 mm hold none.
    """
    flat = _smoothed(white, topo, 2.0)
    normal = _outward(white, pial, flat, topo)
    inv = np.linalg.inv(affine)

    def read(p):
        return ndimage.map_coordinates(scan, (p @ inv[:3, :3].T + inv[:3, 3]).T, order=1)

    middle = (white + pial) / 2
    use = cortex & (np.linalg.norm(pial - white, axis=1) > 1.5)
    w = local_median(middle, read(white - 1.5 * normal), use, 15.0)
    g = local_median(middle, read(middle), use, 15.0)
    apart = np.where(np.abs(w - g) > 1e-3, w - g, 1e-3)
    at = np.arange(-3.0, 3.01, 0.25)
    seen = np.stack([(read(white + mm * normal) - g) / apart for mm in at], 1)
    seen = _smooth(white, topo, 3.0, np.clip(seen, -1, 2))
    before, after = seen[:, :-1], seen[:, 1:]
    falls = (before >= 0.5) & (after < 0.5)
    where = at[:-1] + 0.25 * (before - 0.5) / np.where(falls, before - after, 1)
    nearest = np.where(falls, np.abs(where), np.inf).argmin(1)[:, None]
    return np.where(falls.any(1), np.take_along_axis(where, nearest, 1)[:, 0], np.nan)


def dura_pull(
    middle, topo: MeshTopology, cortex, out, thick, over, facing, rise, inside, vague, dark=0.0
):
    """``(mm, certain)`` per pial vertex: how far in to leave the dura, and how much of that is sure.

    Dura and the sinus are gray too, but the scan gets brighter again on the way out to them. One
    vertex sees that badly, so neighbours decide together, on two questions kept apart: who lies
    in the sheet, where those who are fine vote as well, and how deep the sheet is, which only
    those who see it can say. Answered as one, the fine ones would leave the rest half way in.

    At 3T dura can touch cortex with hardly a gap. A bar low enough for that also pulls in healthy
    cortex (0.30 to 0.50 mm off the T2-checked pial, against 0.36 to 0.36 with the high one), so
    what lies between the two bars is for somebody to look at, not for moving unasked.

    ``dark`` is what :func:`dark_sheet` says of another scan. That is dura for certain, but not where
    cortex ends: the fluid between them can look like gray there, so the T1 goes first on that.
    """
    laplacian, mass = _operator(_Mesh(middle, topo.faces))
    skull = cortex & (out > 0.3)
    dark = np.where(skull, dark, 0.0)
    other = dark > 0.5
    vague = np.where(dark > inside, 0, vague)
    rise = np.where(other, np.maximum(rise, 2 * _RISE), rise)
    inside = np.where(other, np.maximum(inside, dark), inside)
    again = skull & (rise > _RISE) & (inside > 0.5)
    share = _smooth(middle, topo, 5.0, again, 6) / np.maximum(facing, 0.5)
    sees = np.where(skull & (inside > 0.5), np.clip(rise / _RISE - 0.5, 0, 1), 0)
    fine = np.where(skull, np.clip(1 - thick / _TOO_THICK_ALONE, 0, 1) * (1 - share), 1)
    fine = np.where(sees > 0, 0, np.maximum(fine, 0.02))
    # A sheet that most of a patch shows is followed all the way, a doubtful one surely only as far
    # as cortex is thicker than usual.
    plain = np.maximum(np.clip((share - _PLAIN) / 0.2, 0, 1), other)
    spare = _smooth(middle, topo, 2.5, thick)
    depths = np.stack([inside, np.minimum(inside, np.maximum(spare + 3 * plain, 0))], 1)

    def agreed(weight, says, reach_mm):
        a = sparse.diags(mass * weight) + reach_mm**2 * laplacian
        return factorized(a)((mass * weight)[:, None] * says)

    within = agreed(sees + fine, (sees > 0)[:, None], 2.5)[:, 0]
    # On depth, one who sees the edge sharply counts for more than many who guess.
    pull, sure = agreed(sees / (1 + (vague / _SHARP_MM) ** 2) + 1e-6, depths, 2.0).T
    pull = pull * np.clip((within - 0.12) / 0.1, 0, 1)
    sure = np.minimum(sure * np.clip((within - 0.2) / 0.3, 0, 1), pull)
    # A patch needs a core that is clearly off, and too thick for its region or in plain sight.
    # Its mean would not do: a wide shallow rim, as where dura lies on a right surface, hides it.
    clear = ((share > _SHARE) & (over > _TOO_THICK)) | (share > _PLAIN) | other
    core = skull & (pull >= _LEAST_MM) & clear
    on = np.flatnonzero(cortex & (pull > 0.15))
    n, part = connected_components(topo.adjacency()[on][:, on], directed=False)
    has_core = np.bincount(part, mass[on] * core[on], minlength=n) > _CORE_MM2
    keep = np.zeros(len(pull), bool)
    keep[on[has_core[part]]] = True
    return np.where(keep, pull, 0), sure / np.maximum(pull, 1e-6)


@dataclass
class _Dura:
    pull: np.ndarray  # mm the pial surface lies too far out, per vertex, 0 for nowhere
    certain: np.ndarray  # share of that which the scan shows plainly
    over: np.ndarray  # mm by which a patch is thicker than usual
    gap: np.ndarray  # share of a patch with fluid at its pial surface


def _dura(white, pial, topo: MeshTopology, cortex, scan, affine, brain, regions, others) -> _Dura:
    """Where the pial surface runs out into dura; ``brain`` is the share of voxels inside it."""
    middle = (white + pial) / 2
    # Five factorisations of 0.7 s each, side by side.
    with ThreadPoolExecutor(max(torch.get_num_threads(), 1)) as pool:
        for mesh, mm, steps in (
            (pial, 3.0, 16), (white, 6.0, 16), (middle, 5.0, 6), (middle, 2.0, 16), (middle, 2.5, 16)
        ):  # fmt: skip
            pool.submit(_smoother, _Mesh(mesh, topo.faces), mm, steps)
    out = faces_out(white, pial, topo, brain, affine)
    thick = excess_thickness(white, pial, topo, cortex, out, regions)
    out = np.clip(2 * out - 0.6, 0, 1)
    over, facing = _smooth(middle, topo, 5.0, np.stack([thick, out], 1), 6).T
    gap, rise, inside, vague, noise = layers(white, pial, topo, cortex, scan, affine)
    dark, times = np.zeros(len(white)), np.full(len(white), _NOISE)
    if len(others):
        sheets = [dark_sheet(white, pial, topo, cortex, *other) for other in others]
        dark = np.max([inside_mm for inside_mm, _ in sheets], 0)
        something = np.max([faint for _, faint in sheets], 0)
        times = _NOISE_CONFIRMED + (_NOISE - _NOISE_CONFIRMED) * something
    rise = rise * _RISE / np.maximum(times * noise, _RISE)
    pull, certain = dura_pull(
        middle, topo, cortex, out, thick, over, facing, rise, inside, vague, dark
    )
    return _Dura(pull, certain, over, gap)


def _to_end(middle: np.ndarray, cortex: np.ndarray) -> np.ndarray:
    if cortex.all():
        return np.full(len(middle), np.inf)
    return KDTree(middle[~cortex]).query(middle, workers=-1)[0]


def dura_depth(
    white, pial, topo: MeshTopology, cortex, scan, affine, regions=None, others=()
) -> np.ndarray:
    """How many mm the pial surface runs out into what is plainly dura or a sinus, per vertex.

    The part of :func:`find_faults` that mending takes, in a third of the time. ``others`` are more
    scans of this head, ``(values, affine)``, that show dura dark: a T2, or the second inversion
    of an MP2RAGE.
    """
    inside, box = _inside((pial,), topo.faces, affine, scan.shape)
    brain = _per_voxel(inside[0], box, scan.shape)
    found = _dura(white, pial, topo, cortex, scan, affine, brain, regions, others)
    _smoother.cache_clear()  # 0.2 GB each
    here = cortex & (_to_end((white + pial) / 2, cortex) > _SHEET_RIM_MM)
    return np.where(here, found.pull * found.certain, 0)


def find_faults(
    white,
    pial,
    topo: MeshTopology,
    cortex,
    scan,
    affine,
    regions=None,
    least_sure: float = 2.5,
    beyond=None,
    others=(),
) -> list[Fault]:
    """Patches of ``cortex`` where a surface misses its scan, those with the most tissue wrong first.

    ``others`` are more scans of this head, ``(values, affine)``, that show dura dark.
    """
    middle = (white + pial) / 2
    area = vertex_areas(middle, topo.faces)
    found = []
    # Where cortex ends there is no edge in the scan to hold a surface against.
    to_end = _to_end(middle, cortex)
    off, brain = misfit(white, pial, topo, cortex, scan, affine, beyond=beyond)
    off = {k: mm / _LEFT[k] for k, mm in off.items()}
    spreads = {k: max(1.4826 * float(np.median(np.abs(mm[cortex]))), 0.1) for k, mm in off.items()}
    dura = _dura(white, pial, topo, cortex, scan, affine, brain, regions, others)
    pull, certain, over = dura.pull, dura.certain, dura.over
    # Cortex that is thick already needs no pial surface further out, nor a white one.
    short = off["pial"] * np.clip(1.5 - 3 * dura.gap, 0, 1) * np.clip(1.5 - 3 * over, 0, 1)
    # A surface that stops short leaves cortex too thin by as much. Gray outside cortex of the
    # usual thickness is somebody else's: a bank whose fluid the voxels cannot show.
    short = np.minimum(short, np.maximum(_THIN_ENOUGH - over, 0))
    # The drawing alone does not show one that runs out: where it said so and no second sheet was
    # seen, a T2 agreed for 1%, and the rest was healthy gray in the dim temporal lobe.
    off["pial"] = np.where(pull > 0, -pull, np.maximum(short, 0))
    deep = off["white"] * np.clip(1.6 + 3 * over, 0, 1)
    off["white"] = np.where(off["white"] > 0, deep, off["white"] * np.clip(1.5 - 3 * over, 0, 1))
    # The drawing makes much of cortex that is a little brighter or darker than its surroundings.
    # Halfway in brightness is a second opinion: it passed 65 of 66 places planted 1 mm off or
    # more that the drawing had found, and 77 of 183 others.
    edge = white_edge(white, pial, topo, cortex, scan, affine)
    for surface, mm in off.items():
        spread = spreads[surface]
        for way in (-1, 1):
            # A pull comes with its own patches, and is 0 outside them.
            pulled = (surface, way) == ("pial", -1)
            least, rim = (0.0, _SHEET_RIM_MM) if pulled else (least_sure * spread, _RIM_MM)
            on = np.flatnonzero(cortex & (to_end > rim) & (way * mm > least))
            if not len(on):
                continue
            n, part = connected_components(topo.adjacency()[on][:, on], directed=False)
            for ids in np.split(
                on[np.argsort(part, kind="stable")], np.cumsum(np.bincount(part))[:-1]
            ):
                a = area[ids]
                size = float((np.abs(mm[ids]) * a).sum())
                # Weighted by itself, or the soft rim of a patch would hide how far off its middle is.
                typical = float((mm[ids] ** 2 * a).sum()) / size
                if typical < _LEAST_MM and not pulled:
                    continue
                # Where the scan shows no such edge at all it has no opinion.
                if surface == "white" and np.isfinite(edge[ids]).any():
                    count = np.where(np.isfinite(edge[ids]), np.abs(mm[ids]) * a, 0)
                    if way * (np.nan_to_num(edge[ids]) * count).sum() < _BOTH_MM * count.sum():
                        continue
                found.append(
                    Fault(
                        KINDS[surface, way],
                        ids,
                        typical,
                        size,
                        float(np.abs(mm[ids]).max() / spread),
                        middle[ids].mean(0),
                        mm[ids],
                        certain[ids] if pulled else np.ones(len(ids)),
                    )
                )
    _smoother.cache_clear()
    return sorted(found, key=lambda f: -f.volume)


__all__ = ["Fault", "KINDS", "dura_depth", "excess_thickness", "find_faults", "misfit"]
