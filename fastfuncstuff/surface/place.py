"""Placing the white and pial surfaces of a cortical hemisphere on a T1-weighted image.

Written from the published descriptions only: Dale, Fischl & Sereno 1999 (section 2.7) for
the energy -- a spring split into a part along the surface and a part across it, plus an
image term -- and for the rule that the mesh may never cross itself; Fischl & Dale 2000
(Methods) for the coarse-to-fine smoothing of the image, descent with momentum, and the
smoothness term that keeps a patch's curvature instead of flattening it. What the papers
leave open was settled by measuring finished surfaces; SOURCES.md has the origin of every
rule and constant.

The image term is a *place* here, not a brightness: each vertex looks along its normal for
the edge and is drawn to it. Near the edge the two are the same (a brightness difference
divided by the slope is a distance), but a distance does not depend on the contrast of the
scan, so one weight serves every image.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from numba import njit, prange
from torch import Tensor

from fastfuncstuff.memory import estimate_chunk_size
from fastfuncstuff.processing.interp import trilinear_interpolate
from fastfuncstuff.processing.weight import _gaussian_smooth_3d
from fastfuncstuff.surface.crossing import CrossingGuard, gap_ahead, uncross
from fastfuncstuff.surface.mesh import topology_of, vertex_normals
from fastfuncstuff.surface.reel import Watch

__all__ = [
    "PIAL",
    "WHITE",
    "BorderStats",
    "PlaceParams",
    "Round",
    "average_with_neighbours",
    "even_white",
    "held_near_subcortex",
    "place_surface",
    "smoothed_start",
]

#: aseg structures whose border with the white matter is no cortex edge: beside them the
#: white surface is a cut through the brain, not a boundary to be found in the image.
#: Lateral ventricle and its inferior horn, thalamus, caudate, third and fourth ventricle,
#: brainstem, accumbens, ventral diencephalon, choroid plexus, and the corpus callosum.
SUBCORTICAL = (4, 5, 10, 11, 14, 15, 16, 26, 28, 31, 43, 44, 49, 50, 58, 60, 63, *range(251, 256))

#: Hippocampus and amygdala: gray matter, but no cortex with a pial surface of its own to
#: find. The white has a border beside them, so only the pial is held there, on the white.
NO_PIAL = (17, 18, 53, 54)


#: Where BorderStats.measure reads the tissues, mm from the mesh along its normals.
WHITE_AT = (-1.5, -1.25)
GRAY_AT = (1.0, 1.25, 1.5)
#: The gray spread beside a first mesh, which PlaceParams.pial_level was set on, over that
#: beside the white placed from it.
BESIDE_WHITE = 1.08


@dataclass(frozen=True)
class BorderStats:
    """Brightness of the two tissues in this scan, read from mris_autodet_gwstats' file or measured."""

    white_mean: float
    gray_mean: float
    gray_std: float

    @classmethod
    def read(cls, path) -> BorderStats:
        values = {}
        with open(path) as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 2:
                    values[parts[0]] = parts[1]
        try:
            names = ("white_mean", "gray_mean", "gray_std")
            return cls(*(float(values[k]) for k in names))
        except KeyError as missing:
            raise ValueError(f"{path} has no {missing} line; is it autodet.gw.stats?") from None

    def sharing_spread(self, other: BorderStats) -> BorderStats:
        """These numbers with the gray spread averaged with that of the other hemisphere.

        Both are in one scan, and the pial hangs on the spread, so a chance difference
        between the sides would show as a difference in thickness.
        """
        return replace(self, gray_std=(self.gray_std + other.gray_std) / 2)

    def write(self, path) -> None:
        """Save them so that ``read`` gives them back."""
        with open(path, "w") as fh:
            for name, value in vars(self).items():
                fh.write(f"{name} {value:.6f}\n")

    @classmethod
    def measure(cls, vertices, faces, image, tkr) -> BorderStats:
        """The same three numbers read on either side of a first mesh, on any brightness scale.

        Medians, and a spread without what is brighter than halfway, so a mesh that is wrong in
        places, or runs through the middle of the brain, still gives the two tissues. For the
        white surface; the pial wants :meth:`measure_for_pial`.
        """
        from scipy.ndimage import map_coordinates

        x = np.asarray(vertices, np.float64)
        x = smoothed_start(x, faces, 5, np.ones(len(x), bool))
        normals = vertex_normals(x, topology_of(faces))
        inv = np.linalg.inv(tkr)

        def read(depths):
            p = np.concatenate([x + t * normals for t in depths]) @ inv[:3, :3].T + inv[:3, 3]
            return map_coordinates(np.asarray(image, np.float32), p.T, order=1)

        white = float(np.median(read(WHITE_AT)))
        beside = read(GRAY_AT)
        gray = float(np.median(beside))
        if not white > gray:
            raise ValueError(
                f"inside the mesh is no brighter ({white:.4g}) than outside ({gray:.4g}); "
                "is this a T1-weighted image, and does the mesh lie on it?"
            )
        # Brighter than halfway is white matter, where the mesh lies too deep.
        return cls(white, gray, float(beside[beside < (white + gray) / 2].std()))

    @classmethod
    def measure_for_pial(cls, white, faces, image, tkr) -> BorderStats:
        """The numbers for the pial, read beside the placed white surface.

        The gray spread decides how dark the pial has to go, and beside a first mesh it
        depends on how that mesh was made: 9-12% between two of the same brain, which made
        the cortex 0.1 mm too thin. Both lead to nearly the same white, and to one spread.
        """
        stats = cls.measure(white, faces, image, tkr)
        return replace(stats, gray_std=BESIDE_WHITE * stats.gray_std)


def even_white(vertices, faces, image, tkr, reach: float = 10.0, passes: int = 2) -> np.ndarray:
    """``image`` with the slow changes of white matter brightness along a first mesh divided out.

    BorderStats is one pair of numbers for a hemisphere, so shading left in the image moves
    the border, and the more so the lower the contrast of the scan. The white just inside the
    mesh is averaged with a Gaussian of SD ``reach`` mm; shorter changes stay, as white matter
    differs between regions for real. Measure the BorderStats on the image this returns, and
    place both surfaces on it.
    """
    from scipy.ndimage import gaussian_filter, map_coordinates

    image = np.asarray(image, np.float32)
    x = np.asarray(vertices, np.float64)
    x = smoothed_start(x, faces, 5, np.ones(len(x), bool))
    normals = vertex_normals(x, topology_of(faces))
    inv = np.linalg.inv(tkr)
    p = np.concatenate([x + t * normals for t in WHITE_AT]) @ inv[:3, :3].T + inv[:3, 3]
    p = p[((p >= 0) & (p <= np.array(image.shape) - 1)).all(1)]
    read = map_coordinates(image, p.T, order=1)
    stats = BorderStats.measure(vertices, faces, image, tkr)
    white, contrast = stats.white_mean, stats.white_mean - stats.gray_mean

    # The field is smooth, so a grid of some 4 mm holds it.
    step = np.maximum(np.round(4.0 / np.linalg.norm(tkr[:3, :3], axis=0)), 1)
    shape = np.ceil(np.array(image.shape) / step).astype(int) + 1
    at = p / step
    cell = tuple(np.round(at).astype(int).T)
    sd = reach / (step * np.linalg.norm(tkr[:3, :3], axis=0))
    gain = np.ones(shape)
    for _ in range(passes):
        # Gray matter, where the mesh lies too far out or cuts through the brain, and vessels
        # are no white; the second pass tells them apart with the shading already gone.
        now = read / map_coordinates(gain, at.T, order=1)
        ok = (now > white - contrast / 2) & (now < white + contrast)
        total, count = np.zeros(shape), np.zeros(shape)
        np.add.at(total, tuple(c[ok] for c in cell), read[ok])
        np.add.at(count, tuple(c[ok] for c in cell), 1.0)
        total, count = gaussian_filter(total, sd), gaussian_filter(count, sd)
        # Far from the mesh nothing was read: no change there.
        little = 1e-4 * count.max()
        gain = (total + little * white) / ((count + little) * white)

    field = gain
    for axis, n in enumerate(image.shape):
        where = np.arange(n) / step[axis]
        low = np.floor(where).astype(int)
        part = (where - low).reshape([-1 if k == axis else 1 for k in range(3)])
        field = field.take(low, axis) * (1 - part) + field.take(low + 1, axis) * part
    return (image / field).astype(np.float32)


@dataclass(frozen=True)
class Round:
    """One search for the border and the moves towards it."""

    sigma: float  # image smoothing, mm
    reach_in: float  # how far to look along the normal, mm
    reach_out: float
    iterations: int
    deeper: float = 0.0  # mm further inwards that the white is read, but no border looked for
    together: int = 0  # neighbour averagings of each step
    second_look: float = 0.0  # mm outwards, for a pial that finds no border within reach_out


@dataclass(frozen=True)
class PlaceParams:
    """Weights are fractions of the remaining distance moved per iteration."""

    kind: str  # "white" or "pial"
    rounds: tuple[Round, ...]
    image: float = 0.3
    tangential: float = 0.8
    curvature: float = 0.1
    bend_around: int = 4  # neighbour averagings of the bend that is left alone
    momentum: float = 0.3
    max_step: float = 0.3  # mm per iteration
    target_smooth: int = 2  # neighbour averagings of the distance to the border
    white_level: float = 0.55  # first guess of the white border: gray mean + this much contrast
    local_level: float = 0.5  # the border itself: this far from the gray around to the white
    level_range: tuple[float, float] = (0.45, 0.65)  # of the contrast; beyond, a misreading
    # Where gray matter is bright, as fractions of the contrast:
    drop: float = 0.25  # the first clear drop: this far below the brightest white inside
    white_reach: float = 4.0  # mm inwards of the first guess in which that white is looked for
    shelf: tuple[float, float] = (0.4, 0.5)  # gray past the drop this bright: no shelf, a shelf
    shelf_smooth: int = 10  # neighbour averagings of the white and the gray there
    second_fall: tuple[float, float] = (0.15, 0.3)  # steeper than the first: no shelf, a shelf
    shelf_vote: int = 3  # neighbour averagings of whether it is a shelf
    shelf_width: float = 3.0  # mm past the first drop within which the second fall begins
    see_out: float = 4.5  # mm outwards the brightness is read at least, to see the second fall
    shelf_top: float = 0.8  # highest level of the border on a shelf
    white_depth: float = 1.5  # mm inside the first guess where the white around is read
    gray_depth: float = 1.0  # mm outside it where the gray is read
    local_smooth: int = 30  # neighbour averagings of the two
    room: tuple[float, float] = (1.2, 1.6)  # mm of gray outside the white: too little, enough
    too_bright: float = 0.8  # this much contrast above the white mean is no brain, read as gray
    pial_level: float = 1.4  # pial border: this many gray SDs below the gray mean
    rise: float = 0.35  # rise that marks the far bank of a sulcus, of the contrast
    fill: int = 20  # neighbour averagings that carry the distance to where none was found
    min_depth: float = 0.8  # mm the pial keeps from the white
    no_rise: float = 0.1  # a second look ends where the brightness rises by this much contrast
    flat: float = 0.05  # floor of a sulcus: this close to its lowest point, of the contrast


WHITE = PlaceParams("white", (Round(0.0, 2.5, 2.5, 6, deeper=2.0), Round(0.0, 1.0, 1.0, 6)))
# Smoothing helps the long first search, but wipes out the thin dark line between cortex and
# dura, so the last two read the image as it is.
PIAL = PlaceParams(
    "pial",
    (
        Round(0.4, 0.0, 6.0, 20, together=8),
        # Some places come to a halt more than 1.5 mm short of the border in the first round.
        Round(0.0, 1.0, 1.5, 10, second_look=4.0),
        Round(0.0, 1.0, 1.5, 10),
    ),
)

_STEP = 0.1  # mm between samples along a normal


@njit(cache=True, parallel=True)
def _ring_mean(x, ring, count, out):
    for i in prange(len(ring)):  # ty: ignore[not-iterable]  # numba prange
        for c in range(x.shape[1]):
            total = np.float32(0)
            for k in range(count[i]):
                total += x[ring[i, k], c]
            # A vertex cut off from its neighbours, as at the rim of a repair, has no mean.
            out[i, c] = total / np.float32(count[i]) if count[i] else np.float32(np.nan)


@njit(cache=True, parallel=True)
def _patch_bend(x, n, patch, weight, out):
    for i in prange(len(patch)):  # ty: ignore[not-iterable]  # numba prange
        s0 = s1 = s2 = t0 = t1 = np.float32(0)
        for k in range(patch.shape[1]):
            if weight[i, k] == 0:
                continue
            j = patch[i, k]
            a, b, c = x[j, 0] - x[i, 0], x[j, 1] - x[i, 1], x[j, 2] - x[i, 2]
            h = a * n[i, 0] + b * n[i, 1] + c * n[i, 2]
            r2 = a * a + b * b + c * c - h * h
            s0 += np.float32(1)
            s1 += r2
            s2 += r2 * r2
            t0 += h
            t1 += h * r2
        det = s0 * s2 - s1 * s1
        out[i] = (t0 * s2 - t1 * s1) / det if det > 1e-6 else t0 / max(s0, np.float32(1))


class _Mesh:
    """The neighbour tables the forces need, padded, on the device."""

    def __init__(self, faces: np.ndarray, n: int, device: torch.device, second: int = 24):
        adj = topology_of(faces, n).adjacency().astype(np.float32).tocsr()
        adj.data[:] = 1
        two = (adj @ adj + adj).tocsr()
        two.setdiag(0)
        two.eliminate_zeros()
        self.faces = torch.as_tensor(np.asarray(faces, np.int64), device=device)
        self.n = n
        self.ring, self.ring_w = self._pad(adj, None, device)
        # Each vertex's triangles. Adding every triangle to its corners instead sums in
        # whatever order a GPU's threads arrive, and no two runs gave the same surface.
        corner = np.asarray(faces, np.int64).ravel()
        order = np.argsort(corner, kind="stable")
        count = np.bincount(corner, minlength=n)
        at = np.full((n, max(int(count.max()), 1)), len(faces), np.int64)
        slot = np.arange(len(corner)) - np.repeat(np.cumsum(count) - count, count)
        at[corner[order], slot] = order // 3
        self.fans = torch.as_tensor(at, device=device)  # the number past the last: no triangle
        self.patch, self.patch_w = self._pad(two, second, device)
        # On the CPU one plain loop is several times faster than gathering whole tables.
        self.loops = device.type == "cpu"
        if self.loops:
            self._ring, self._count = self.ring.numpy(), np.diff(adj.indptr)
            self._patch, self._patch_w = self.patch.numpy(), self.patch_w.numpy()

    @staticmethod
    def _pad(a, cap, device):
        deg = np.diff(a.indptr)
        k = int(deg.max()) if cap is None else int(min(cap, deg.max()))
        rows = np.repeat(np.arange(a.shape[0]), deg)
        # Past the cap, entries are taken evenly around the list, not from its start.
        slot = np.arange(len(rows)) - a.indptr[rows]
        slot = np.where(deg[rows] > k, slot * k // np.maximum(deg[rows], 1), slot)
        idx = np.tile(np.arange(a.shape[0])[:, None], (1, k))
        idx[rows, slot] = a.indices
        w = np.zeros(idx.shape, np.float32)
        w[rows, slot] = 1
        return torch.as_tensor(idx, device=device), torch.as_tensor(w, device=device)

    def mean(self, x: Tensor) -> Tensor:
        """Mean over the direct neighbours of a (V,) or (V, 3) field."""
        if self.loops and x.dtype == torch.float32:
            out = torch.empty_like(x, memory_format=torch.contiguous_format)
            field = x.contiguous().numpy().reshape(self.n, -1)
            _ring_mean(field, self._ring, self._count, out.numpy().reshape(self.n, -1))
            return out
        w = self.ring_w if x.ndim == 1 else self.ring_w[..., None]
        return (x[self.ring] * w).sum(1) / self.ring_w.sum(1).reshape(-1, *[1] * (x.ndim - 1))

    def normals(self, x: Tensor) -> Tensor:
        a, b, c = x[self.faces].unbind(1)
        fn = torch.linalg.cross(b - a, c - a)
        n = torch.cat([fn, torch.zeros_like(fn[:1])])[self.fans].sum(1)
        return n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def bend(self, x: Tensor, n: Tensor) -> Tensor:
        """Signed distance along the normal from each vertex to its patch's own curve.

        The patch (two rings) is fitted as height = c + k r^2 above the tangent plane, the
        centre vertex left out; c is where a surface of the patch's curvature passes the
        vertex. A sphere gives zero, so this does not shrink a gyrus as a spring does.
        """
        if self.loops and x.dtype == torch.float32:
            out = torch.empty(self.n, dtype=x.dtype)
            at, normal = x.contiguous().numpy(), n.contiguous().numpy()
            _patch_bend(at, normal, self._patch, self._patch_w, out.numpy())
            return out
        d = x[self.patch] - x[:, None]
        h = (d * n[:, None]).sum(-1)
        r2 = (d * d).sum(-1) - h * h
        w = self.patch_w
        s0, s1, s2 = w.sum(1), (w * r2).sum(1), (w * r2 * r2).sum(1)
        t0, t1 = (w * h).sum(1), (w * h * r2).sum(1)
        det = s0 * s2 - s1 * s1
        return torch.where(
            det > 1e-6, (t0 * s2 - t1 * s1) / det.clamp_min(1e-6), t0 / s0.clamp_min(1)
        )


def average_with_neighbours(vertices: np.ndarray, faces: np.ndarray, times: int) -> np.ndarray:
    """Each vertex replaced by the mean of itself and its neighbours, ``times`` over."""
    import scipy.sparse as sp

    n = len(vertices)
    a = topology_of(faces, n).adjacency().astype(np.float64)
    a.data[:] = 1
    a = a + sp.identity(n)
    w = sp.diags(1 / np.asarray(a.sum(1)).ravel()) @ a
    x = np.asarray(vertices, np.float64)
    for _ in range(times):
        x = w @ x
    return x


def smoothed_start(
    vertices: np.ndarray, faces: np.ndarray, times: int, free: np.ndarray | None = None
) -> np.ndarray:
    """:func:`average_with_neighbours` of the ``free`` vertices, without crossings.

    Crossings in the input are undone first: smoothing pulls such a knot tighter.
    """
    free = np.ones(len(vertices), bool) if free is None else np.asarray(free, bool)
    x = uncross(np.asarray(vertices, np.float32), faces, free)
    guard = CrossingGuard(faces, free)
    for _ in range(times):
        x, _ = guard.move(x, average_with_neighbours(x, faces, 1) - x)
    return x


def _to_voxels(x: Tensor, inv: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    p = x @ inv[:3, :3].T + inv[:3, 3]
    return p[..., 0], p[..., 1], p[..., 2]


def _along(volume: Tensor, inv: Tensor, x: Tensor, n: Tensor, t: Tensor) -> Tensor:
    """(V, T) samples of an (i, j, k) volume at distances ``t`` along the normals."""
    # Three coordinates, their grid twice over and the result, float32.
    step = max(1, estimate_chunk_size(len(x), len(t), 0, x.device, bytes_per_item=40 * len(t)))
    out = torch.empty((len(x), len(t)), dtype=torch.float32, device=x.device)
    for a in range(0, len(x), step):
        p, q = x[a : a + step], n[a : a + step]
        i, j, k = _to_voxels(p[:, None] + t[None, :, None] * q[:, None], inv)
        # trilinear_interpolate reads (z, y, x) volumes; ours is (i, j, k), so i is its z.
        out[a : a + step] = trilinear_interpolate(volume, k.ravel(), j.ravel(), i.ravel()).reshape(
            i.shape
        )
    return out


def held_near_subcortex(
    vertices: np.ndarray,
    faces: np.ndarray,
    seg: np.ndarray,
    tkr: np.ndarray,
    depth: float = 2.0,
    structures: tuple[int, ...] = SUBCORTICAL,
) -> np.ndarray:
    """(V,) bool: vertices with one of ``structures`` within ``depth`` mm outwards."""
    from scipy.ndimage import map_coordinates

    n = vertex_normals(vertices, topology_of(faces, len(vertices)))
    inv = np.linalg.inv(tkr)
    mask = np.isin(np.asarray(seg).astype(np.int32), structures).astype(np.uint8)
    held = np.zeros(len(vertices), bool)
    for t in np.arange(0.0, depth + 1e-6, 0.5):
        p = (vertices + t * n) @ inv[:3, :3].T + inv[:3, 3]
        held |= map_coordinates(mask, p.T, order=0) > 0
    return held


def _local_level(
    mesh: _Mesh,
    profile: Tensor,
    t: Tensor,
    level: Tensor,
    params: PlaceParams,
    reach: tuple[float, float],
) -> Tensor:
    """The white border's brightness from the white and gray matter around each vertex.

    Gray matter is not equally bright everywhere: the motor cortex is brighter than most,
    the frontal and temporal poles darker, and the border's brightness goes with it. Both
    tissues are read a fixed way to either side of the border at ``level`` and averaged over
    the surface, so that neighbours share one level.
    """
    s, found = _white_edge(profile, t, level, reach)
    w = found.to(profile.dtype)
    both = []
    for offset in (-params.white_depth, params.gray_depth):
        k = ((s + offset - t[0]) / _STEP).round().long().clamp(0, len(t) - 1)
        both.append(profile.gather(1, k[:, None])[:, 0] * w)
    white, gray = both
    for _ in range(params.local_smooth):
        white, gray, w = (0.5 * (a + mesh.mean(a)) for a in (white, gray, w))
    white, gray = white / w.clamp_min(1e-6), gray / w.clamp_min(1e-6)
    return torch.where(w > 1e-3, gray + params.local_level * (white - gray), level)


def _spread(mesh: _Mesh, times: int, w: Tensor, *fields: Tensor) -> list[Tensor]:
    """Weighted averages over the surface around each vertex."""
    fields = [torch.where(w > 0, a, 0.0) * w for a in fields]
    for _ in range(times):
        w, *fields = (0.5 * (a + mesh.mean(a)) for a in (w, *fields))
    return [a / w.clamp_min(1e-6) for a in fields]


def _shelf_level(
    mesh: _Mesh,
    profile: Tensor,
    t: Tensor,
    level: Tensor,
    params: PlaceParams,
    stats: BorderStats,
    reach: tuple[float, float],
    kept: dict[str, Tensor],
) -> Tensor:
    """``level``, raised where bright gray matter makes a shelf outside the white.

    In heavily myelinated cortex the brightness falls in two steps, white to bright gray and
    only a millimetre or more later to the dark; the ordinary level lies on the shelf between
    or on the second step. So the first clear drop is looked for from the white side, and
    where the gray just past it is still bright and then falls more steeply, the border is
    halfway down that drop.

    ``kept`` carries the white and the shelves from round to round: a later round looks less
    far inwards, and on a shelf would read the white too dark and let the vertex go back.
    """
    contrast = stats.white_mean - stats.gray_mean
    # Without a crossing in reach, as once a vertex has left the far end of a shelf, s is 0
    # and the white is read from where the vertex stands.
    s, _ = _white_edge(profile, t, level, reach)
    inside = (t[None] <= s[:, None]) & (t[None] >= s[:, None] - params.white_reach)
    top = torch.where(inside, profile, -torch.inf).max(1).values
    (top,) = _spread(mesh, params.shelf_smooth, torch.isfinite(top).to(t.dtype), top)
    if kept:
        top = top + kept["shelf"] * (kept["top"] - top).clamp_min(0)
    s, found = _white_edge(profile, t, top - params.drop * contrast, reach)
    k = ((s + params.gray_depth - t[0]) / _STEP).round().long().clamp(0, len(t) - 1)
    past = profile.gather(1, k[:, None])[:, 0]
    low, high = params.shelf
    bright = (past - stats.gray_mean) / contrast
    is_shelf = ((bright - low) / (high - low)).clamp(0, 1)
    # A shelf ends in a second fall, steeper than the first; a steady slope has none.
    mm = round(1 / _STEP)
    fall = profile[:, :-mm] - profile[:, mm:]
    at = ((s - t[0]) / _STEP).round().long()
    first_fall = fall.gather(1, (at - mm // 2).clamp(0, fall.shape[1] - 1)[:, None])[:, 0]
    order = torch.arange(fall.shape[1], device=t.device)[None]
    after = (order >= at[:, None] + mm // 2) & (
        order <= at[:, None] + round(params.shelf_width / _STEP)
    )
    later = torch.where(after, fall, -torch.inf).max(1).values
    low, high = params.second_fall
    steeper = ((later - first_fall) / contrast - low) / (high - low)
    is_shelf = is_shelf * steeper.clamp(0, 1)
    (past,) = _spread(mesh, params.shelf_smooth, found.to(t.dtype), past)
    (is_shelf,) = _spread(mesh, params.shelf_vote, found.to(t.dtype), is_shelf)
    first = past + params.local_level * (top - past)
    first = first.clamp(max=stats.gray_mean + params.shelf_top * contrast)
    kept.update(top=top, shelf=is_shelf)
    return level + is_shelf * (first - level).clamp_min(0)


def _white_edge(
    profile: Tensor, t: Tensor, level: Tensor, reach: tuple[float, float]
) -> tuple[Tensor, Tensor]:
    """Distance to the nearest place where the brightness falls through each ``level``."""
    level = level[:, None]
    a, b = profile[:, :-1], profile[:, 1:]
    falls = (a > level) & (b <= level) & (t[:-1] >= -reach[0] - 1e-4) & (t[1:] <= reach[1] + 1e-4)
    best, k = torch.where(falls, t[:-1].abs(), torch.inf).min(1)
    rows = torch.arange(len(k), device=k.device)
    a, b = a[rows, k], b[rows, k]
    part = ((a - level[:, 0]) / (a - b).clamp_min(1e-6)).clamp(0, 1)
    found = torch.isfinite(best)
    return torch.where(found, t[k] + part * _STEP, 0.0), found


def _pial_edge(
    profile: Tensor, t: Tensor, level: float, rise: float, flat: float
) -> tuple[Tensor, Tensor]:
    """Distance to where the brightness first falls to ``level``, or the floor of its dip.

    Where two banks touch, the brightness never falls that far: it dips and rises again,
    and the dip is the border: the middle of the stretch within ``flat`` of its lowest point,
    since gray matter on both sides can leave a floor with no lowest point of its own.
    """
    n_t = len(t)
    order = torch.arange(n_t, device=t.device)[None]
    risen = profile > torch.cummin(profile, 1).values + rise
    first_below = torch.where(profile < level, order, n_t).min(1).values
    first_risen = torch.where(risen, order, n_t).min(1).values
    before = torch.where(order <= first_risen[:, None], profile, torch.inf)
    floor = before <= before.min(1, keepdim=True).values + flat
    first = torch.where(floor, order, n_t).min(1).values
    last = torch.where(floor, order, -1).max(1).values
    k = torch.where(first_below <= first_risen, first_below.clamp(max=n_t - 1), (first + last) // 2)
    return t[k], (first_below < n_t) | (first_risen < n_t)


def _falls_to(profile: Tensor, t: Tensor, level: float, rise: float) -> tuple[Tensor, Tensor]:
    """Distance to where the brightness has fallen to ``level`` without rising on the way.

    A rise means something else begins, most often dura behind a dark line too thin to show
    as dark; the dark beyond it is not the edge of the cortex.
    """
    outside = t >= 0
    profile, t = profile[:, outside], t[outside]
    below = profile < level
    first = below.to(torch.int8).argmax(1)
    risen = profile > torch.cummin(profile, 1).values + rise
    order = torch.arange(len(t), device=t.device)[None]
    clear = ~(risen & (order <= first[:, None])).any(1)
    return t[first], below.any(1) & clear


def _around(vertices: np.ndarray, faces: np.ndarray, free: np.ndarray, reach: float):
    """Vertices within ``reach`` mm of a free one, and the faces wholly among them."""
    from scipy.spatial import KDTree

    near = free.copy()
    rest = np.flatnonzero(~free)
    d, _ = KDTree(vertices[free]).query(vertices[rest], distance_upper_bound=reach)
    near[rest[np.isfinite(d)]] = True
    kept = np.asarray(faces)[near[faces].all(axis=1)]
    number = np.cumsum(near) - 1
    return near, number[kept].astype(np.int32)


def place_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    image: np.ndarray,
    tkr: np.ndarray,
    stats: BorderStats,
    params: PlaceParams = WHITE,
    hold: np.ndarray | None = None,
    device: torch.device | None = None,
    log=None,
    white: np.ndarray | None = None,
    watch: Watch | None = None,
) -> np.ndarray:
    """Move ``vertices`` (tkregister mm) onto the white or pial border in ``image``.

    ``tkr`` takes voxel indices of ``image`` to the vertices' frame; ``hold`` marks vertices
    that may not move; ``white``, for a pial surface, holds the white vertices it must stay
    outside of. Held vertices come back exactly as they were given. The mesh keeps its vertices
    and faces. When few vertices are free, as in a repair, only their surroundings are
    worked on, with the same result. ``watch`` is shown the vertices after every step that
    moves them all.
    """
    from fastfuncstuff.processing.numba_kernels import numba_threads

    if params.kind == "white" and params.room[0] > 0:
        plain = replace(params, room=(0.0, 0.0))
        out = place_surface(
            vertices, faces, image, tkr, stats, plain, hold, device, log, None, watch
        )
        return _make_room(out, faces, image, tkr, stats, params, hold, device, log)
    device = device or torch.device("cpu")
    given = np.asarray(vertices, np.float64)
    may = np.ones(len(given), bool) if hold is None else ~np.asarray(hold, bool)
    if not may.any():
        return given.copy()
    args = (image, tkr, stats, params, device, log)
    with numba_threads():
        if may.mean() > 0.5:
            return _place(given, np.asarray(faces, np.int32), may, *args, white, watch)
        # Far enough for a far bank to be seen, and two rings of long triangles beyond.
        reach = 2 * max(r.reach_out for r in params.rounds) + 3.0
        near, sub = _around(given, faces, may, reach)
        out = given.copy()
        inner = None if white is None else white[near]
        moved = _place(given[near], sub, may[near], *args, inner)
        out[may] = moved[may[near]]
    return out


def _make_room(x, faces, image, tkr, stats, params, hold, device, log) -> np.ndarray:
    """Move the white inwards where it leaves too little gray matter for cortex.

    There it often stands on the far side of a shelf too narrow or too dark for
    :func:`_shelf_level`. These places are placed again as if on a shelf, with the gray read
    closer by, but a vertex goes in only until it has room enough: truly thin cortex looks
    the same, and would be pulled in too far.
    """
    from scipy.ndimage import map_coordinates

    mesh = topology_of(faces, len(x))
    n = vertex_normals(x, mesh)
    inv = np.linalg.inv(tkr)
    dark = stats.gray_mean - params.pial_level * stats.gray_std
    room = np.full(len(x), 4.0)
    for t in np.arange(4.0, -0.01, -_STEP):
        p = (x + t * n) @ inv[:3, :3].T + inv[:3, 3]
        room[map_coordinates(image, p.T, order=1) < dark] = t
    room = average_with_neighbours(room[:, None], faces, 3)[:, 0]
    may = np.ones(len(x), bool) if hold is None else ~np.asarray(hold, bool)
    free = (room < params.room[0]) & may
    if not free.any():
        return x
    adj = mesh.adjacency().tocsr()
    for _ in range(3):
        free |= (adj @ free.astype(np.float32)) > 0
    free &= may
    again = replace(
        params,
        rounds=tuple(replace(r, together=8) for r in params.rounds),
        room=(0.0, 0.0),
        shelf=(-9.0, -8.0),
        gray_depth=0.5,
        shelf_top=1.0,
    )
    step = place_surface(x, faces, image, tkr, stats, again, ~free, device) - x
    inwards = -(step * n).sum(1)
    lack = np.maximum(params.room[1] - room, 0)
    step *= np.where(inwards > lack, lack / np.maximum(inwards, 1e-6), 1.0)[:, None]
    out, _ = CrossingGuard(faces, free).move(x, step)
    if log is not None:
        log(f"too little gray matter outside: {int(free.sum())} vertices placed again")
    return out


def _place(
    x_np, faces_np, may, image, tkr, stats, params, device, log, white=None, watch=None
) -> np.ndarray:
    f32 = torch.float32
    x_np = uncross(x_np.astype(np.float32), faces_np, may)
    mesh = _Mesh(faces_np, len(x_np), device)
    vol = torch.as_tensor(np.asarray(image, np.float32), device=device)
    # Vessels and fat can outshine white matter, and would draw the white out to them.
    top = stats.white_mean + params.too_bright * (stats.white_mean - stats.gray_mean)
    vol = torch.where(vol > top, stats.gray_mean, vol)
    inv = torch.as_tensor(np.linalg.inv(tkr), dtype=f32, device=device)
    voxel = float(np.abs(np.linalg.det(tkr[:3, :3])) ** (1 / 3))
    free = torch.as_tensor(may, dtype=f32, device=device)
    contrast = stats.white_mean - stats.gray_mean
    guard = CrossingGuard(faces_np, may)
    if white is not None:
        base = torch.as_tensor(np.asarray(white), dtype=f32, device=device)
        base_n = mesh.normals(base)

    smooth, last_sigma = vol, 0.0
    kept: dict[str, Tensor] = {}
    velocity = torch.zeros((len(x_np), 3), dtype=f32, device=device)
    for r, look in enumerate(params.rounds):
        if look.sigma != last_sigma:
            smooth = _gaussian_smooth_3d(vol, look.sigma / voxel) if look.sigma > 0 else vol
            last_sigma = look.sigma
        inwards = look.reach_in + look.deeper
        outwards = max(look.reach_out, look.second_look)
        if params.kind == "white":
            outwards = max(outwards, params.see_out)
        t = torch.arange(round(-inwards / _STEP), round(outwards / _STEP) + 1)
        t = t.to(device, f32) * _STEP
        x = torch.as_tensor(x_np, dtype=f32, device=device)
        n = mesh.normals(x)
        prof = _along(smooth, inv, x, n, t)
        if params.kind == "white":
            level = torch.full_like(prof[:, 0], stats.gray_mean + params.white_level * contrast)
            level = _local_level(mesh, prof, t, level, params, (look.reach_in, look.reach_out))
            low, high = (stats.gray_mean + part * contrast for part in params.level_range)
            level = _shelf_level(
                mesh,
                prof,
                t,
                level.clamp(low, high),
                params,
                stats,
                (look.reach_in, look.reach_out),
                kept,
            )
            s, found = _white_edge(prof, t, level, (look.reach_in, look.reach_out))
        else:
            level = stats.gray_mean - params.pial_level * stats.gray_std
            near = int((t <= look.reach_out + 1e-4).sum())
            rise, flat = params.rise * contrast, params.flat * contrast
            s, found = _pial_edge(prof[:, :near], t[:near], level, rise, flat)
            if look.second_look > look.reach_out:
                far, seen = _falls_to(prof, t, level, params.no_rise * contrast)
                s, found = torch.where(found, s, far), found | seen
            # Neither bank may take more than half of the space between them.
            gap = gap_ahead(x_np, faces_np, n.cpu().numpy(), 2 * look.reach_out)
            half = torch.as_tensor(gap, dtype=f32, device=device) / 2
            s = torch.minimum(s, half)
        # The distance, averaged with the neighbours that found one.
        w = found.to(f32)
        s = s * w
        for _ in range(params.target_smooth):
            s, w = 0.5 * (s + mesh.mean(s)), 0.5 * (w + mesh.mean(w))
        for _ in range(params.fill):
            # Where nothing was found, carry the distance in from around the place.
            far_w, far_s = mesh.mean(w), mesh.mean(s)
            s, w = torch.where(w > 0.05, s, far_s), torch.where(w > 0.05, w, far_w)
        s = torch.where(w > 0, s / w.clamp_min(1e-6), 0.0)
        goal = x + s[:, None] * n
        # A distance carried in from around pulls weakly: at 0.25 to 1 of the full pull the
        # insula and temporal pole came out worse.
        sure = w.clamp(max=1.0)
        cut = 0
        for _ in range(look.iterations):
            n = mesh.normals(x)
            pull = ((goal - x) * n).sum(1) * sure
            m = mesh.mean(x) - x
            along = m - (m * n).sum(1, keepdim=True) * n
            # A wiggle bends against its neighbours, a crown bends with them. Flattening the
            # crown too held the white 0.2 mm inside its border there.
            bend = around = mesh.bend(x, n)
            for _ in range(params.bend_around):
                around = mesh.mean(around)
            f = params.image * pull + params.curvature * (bend - around)
            velocity = params.momentum * velocity + f[:, None] * n + params.tangential * along
            if white is not None:
                lack = params.min_depth - ((x + velocity - base) * base_n).sum(1, keepdim=True)
                velocity = velocity + params.image * lack.clamp_min(0) * base_n
            # On a long way out, vertices that each go their own way jam against their
            # neighbours and stop half-way in plain gray matter.
            for _ in range(look.together):
                velocity = velocity * free[:, None]
                velocity = 0.5 * (velocity + mesh.mean(velocity))
            size = velocity.norm(dim=1, keepdim=True).clamp_min(1e-12)
            velocity = velocity * (params.max_step / size).clamp(max=1.0) * free[:, None]
            new, short = guard.move(x_np, velocity.cpu().numpy())
            cut += short
            velocity = torch.as_tensor(new - x_np, dtype=f32, device=device)
            x_np = new
            if watch is not None:
                watch(x_np)
            x = torch.as_tensor(x_np, dtype=f32, device=device)
        if log is not None:
            left = float(((goal - x) * mesh.normals(x)).sum(1).abs().median())
            log(
                f"round {r + 1}/{len(params.rounds)}: border found at "
                f"{float(found.float().mean()):.1%}, median distance left {left:.3f} mm, "
                f"{cut} steps shortened"
            )
    return x_np
