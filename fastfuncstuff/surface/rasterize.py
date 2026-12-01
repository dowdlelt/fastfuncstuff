"""Triangles to pixels, in numpy: which triangle each pixel sees, and where in it.

The one rasterizer outside the OpenGL viewer. It draws for :mod:`viewer.chedi` (a
flattened patch, no depth) and for :mod:`surface.render` (a whole hemisphere seen
from a camera, nearest triangle wins), so both read data the same way: per pixel,
the triangle's three vertices and their barycentric weights, from which any
per-vertex field -- a curvature, a statistic, a normal -- is interpolated after.

No GPU and no display: QC figures are drawn on servers that have neither. A
hemisphere at figure size is ~10M (face, pixel) tests, which a compiled serial loop
does in tens of milliseconds.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Raster", "rasterize"]


class Raster:
    """Per pixel (row-major): the three vertices, their weights, and whether drawn."""

    __slots__ = ("corners", "height", "inside", "weights", "width")

    def __init__(self, corners, weights, inside, height: int, width: int) -> None:
        self.corners = corners  # (H*W, 3) int64 vertex ids
        self.weights = weights  # (H*W, 3) float64, rows sum to 1 where inside
        self.inside = inside  # (H*W,) bool
        self.height = height
        self.width = width

    def interpolate(self, values: np.ndarray, nearest: bool = False) -> np.ndarray:
        """A per-vertex field ``(V,)`` or ``(V, C)`` at every pixel, 0 outside.

        ``nearest`` takes the heaviest corner instead of blending: for labels, where
        the mean of two region numbers is a third region.
        """
        v = np.asarray(values)
        out = np.zeros((self.inside.size, *v.shape[1:]), np.float64)
        out[self.inside] = self.at_inside(v, nearest)
        return out

    def at_inside(self, values: np.ndarray, nearest: bool = False) -> np.ndarray:
        """:meth:`interpolate` at the drawn pixels only, in ``flatnonzero(inside)`` order.

        Stack the fields into one ``(V, C)`` array to pay for the gather once.
        """
        v = np.asarray(values)
        idx = np.flatnonzero(self.inside)
        c, w = self.corners[idx], self.weights[idx]
        if nearest:
            return v[c[np.arange(idx.size), w.argmax(axis=1)]].astype(np.float64)
        if v.ndim == 1:
            return np.einsum("pk,pk->p", v[c], w)
        return np.einsum("pkc,pk->pc", v[c], w)


def rasterize(
    xy: np.ndarray,
    tris: np.ndarray,
    width: int,
    height: int,
    depth: np.ndarray | None = None,
) -> Raster:
    """Draw ``tris`` (F, 3 vertex ids) placed at ``xy`` (V, 2) into a ``height x width`` grid.

    ``xy`` is in pixel units, x right and y down, pixel ``(r, c)`` centred at
    ``(c + 0.5, r + 0.5)``. A pixel is covered by a triangle when its centre lies
    inside (a shared edge is claimed by both; either is the same point). Where
    several triangles cover a pixel, ``depth`` (per vertex, larger = nearer the
    viewer) picks the nearest -- a z-buffer; without it the pixel takes the triangle
    it lies deepest inside, which is what a flattened patch wants where a fold the
    flattening could not open overlaps itself.
    """
    xy = np.ascontiguousarray(xy, np.float64)
    tris = np.ascontiguousarray(tris, np.int64)
    use_depth = depth is not None
    z = np.ascontiguousarray(depth if use_depth else np.zeros(len(xy)), np.float64)
    corners, weights, inside = _kernel()(xy, tris, z, use_depth, int(width), int(height))
    return Raster(corners, weights, inside, int(height), int(width))


_COMPILED = None


def _kernel():
    """The z-buffer loop, compiled on first use.

    Serial on purpose: a hemisphere at figure size is ~10M (face, pixel) tests, a
    few tens of ms in one thread, and a parallel numba kernel brings the OpenMP
    thread-count leak ``processing.numba_kernels.numba_threads`` exists to contain.
    The vectorised numpy form of the same tests was ~0.4 s a panel, almost all of
    it temporaries.
    """
    global _COMPILED
    if _COMPILED is None:
        import numba

        _COMPILED = numba.njit(cache=True, nogil=True)(_raster_loop)
    return _COMPILED


def _raster_loop(xy, tris, z, use_depth, width, height):
    n_pix = width * height
    corners = np.zeros((n_pix, 3), np.int64)
    weights = np.zeros((n_pix, 3), np.float64)
    inside = np.zeros(n_pix, np.bool_)
    best = np.full(n_pix, -np.inf)
    for f in range(tris.shape[0]):
        i0, i1, i2 = tris[f, 0], tris[f, 1], tris[f, 2]
        ax, ay = xy[i0, 0], xy[i0, 1]
        e1x, e1y = xy[i1, 0] - ax, xy[i1, 1] - ay
        e2x, e2y = xy[i2, 0] - ax, xy[i2, 1] - ay
        det = e1x * e2y - e1y * e2x
        if abs(det) <= 1e-12:
            continue
        inv = 1.0 / det
        xmin = min(ax, ax + e1x, ax + e2x)
        xmax = max(ax, ax + e1x, ax + e2x)
        ymin = min(ay, ay + e1y, ay + e2y)
        ymax = max(ay, ay + e1y, ay + e2y)
        c0 = max(int(np.ceil(xmin - 0.5)), 0)
        c1 = min(int(np.floor(xmax - 0.5)), width - 1)
        r0 = max(int(np.ceil(ymin - 0.5)), 0)
        r1 = min(int(np.floor(ymax - 0.5)), height - 1)
        z0, z1, z2 = z[i0], z[i1], z[i2]
        for r in range(r0, r1 + 1):
            py = r + 0.5 - ay
            for c in range(c0, c1 + 1):
                px = c + 0.5 - ax
                l1 = (px * e2y - py * e2x) * inv
                l2 = (e1x * py - e1y * px) * inv
                l0 = 1.0 - l1 - l2
                within = min(l0, l1, l2)
                if within < -1e-9:
                    continue
                prio = l0 * z0 + l1 * z1 + l2 * z2 if use_depth else within
                p = r * width + c
                if prio <= best[p]:
                    continue
                best[p] = prio
                inside[p] = True
                corners[p, 0], corners[p, 1], corners[p, 2] = i0, i1, i2
                w0, w1, w2 = max(l0, 0.0), max(l1, 0.0), max(l2, 0.0)
                s = max(w0 + w1 + w2, 1e-12)
                weights[p, 0], weights[p, 1], weights[p, 2] = w0 / s, w1 / s, w2 / s
    return corners, weights, inside
