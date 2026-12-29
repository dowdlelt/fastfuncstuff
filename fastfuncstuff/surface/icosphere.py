"""A regular icosphere that remembers how it was subdivided, and finds points on it.

Every subdivision splits a face ``(a, b, c)`` into four children stored at ``4f..4f+3``.
The children's new corners are normalised edge midpoints, which lie on the great circle
through the parent's two corners, so the four spherical children tile their parent's
spherical triangle exactly. Locating a direction is therefore an exact descent: the
icosahedron face it falls in (20 tests), then one of four children per level, each a
sign test against three great-circle planes. It is a handful of gathers per level, the
same on a GPU as on a CPU, with no search structure to build.

Within the located face the weights are the radial-projection barycentrics used by
``surface/remesh.py``: the direction written as ``w0 a + w1 b + w2 c`` and rescaled to sum
to one. They are differentiable functions of the query point, so a cost that samples a
field at moving points can be minimised by gradient descent; the face index is not
differentiable (and does not need to be).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from fastfuncstuff.utils import linalg_device

__all__ = ["Icosphere", "icosphere", "mean_spacing_mm"]

_PHI = (1.0 + 5.0**0.5) / 2.0


def _icosahedron() -> tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [
            [-1, _PHI, 0], [1, _PHI, 0], [-1, -_PHI, 0], [1, -_PHI, 0],
            [0, -1, _PHI], [0, 1, _PHI], [0, -1, -_PHI], [0, 1, -_PHI],
            [_PHI, 0, -1], [_PHI, 0, 1], [-_PHI, 0, -1], [-_PHI, 0, 1],
        ],
        np.float64,
    )  # fmt: skip
    f = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        np.int64,
    )  # fmt: skip
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v, f


def _subdivide(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One 4-way split; child ``k`` of face ``i`` is face ``4 i + k`` of the result."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = np.sort(e, axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    mid = v[uniq[:, 0]] + v[uniq[:, 1]]
    mid /= np.linalg.norm(mid, axis=1, keepdims=True)
    n = len(v)
    m = inv.reshape(3, len(f)).T + n  # midpoint ids of (ab, bc, ca) per face
    a, b, c = f[:, 0], f[:, 1], f[:, 2]
    ab, bc, ca = m[:, 0], m[:, 1], m[:, 2]
    child = np.stack(
        [
            np.stack([a, ab, ca], 1),
            np.stack([ab, b, bc], 1),
            np.stack([ca, bc, c], 1),
            np.stack([ab, bc, ca], 1),
        ],
        axis=1,
    ).reshape(-1, 3)
    return np.concatenate([v, mid]), child


def _cell(points, size: int):
    """Cell of a cube map, ``size`` cells a side, that each direction falls in."""
    import torch

    axis = points.abs().argmax(dim=1, keepdim=True)
    main = points.gather(1, axis)
    u = points.gather(1, (axis + 1) % 3) / main.abs()
    v = points.gather(1, (axis + 2) % 3) / main.abs()
    at = ((torch.cat([v, u], 1) + 1) * (size / 2)).long().clamp(0, size - 1)
    return ((2 * axis[:, 0] + (main[:, 0] < 0)) * size + at[:, 0]) * size + at[:, 1]


@dataclass
class Icosphere:
    """Unit icosphere of ``level`` subdivisions with every coarser level's faces.

    ``faces[l]`` are level ``l``'s faces; level ``l``'s vertices are the first
    ``10 * 4**l + 2`` rows of ``vertices`` (subdivision only appends), so a coarse
    icosphere's vertices are a prefix of every finer one's.
    """

    level: int
    vertices: np.ndarray  # (V, 3) unit
    faces: list[np.ndarray]  # per level, (20 * 4**l, 3)
    _torch: dict = field(default_factory=dict, repr=False)

    def n_vertices(self, level: int | None = None) -> int:
        lv = self.level if level is None else level
        return 10 * 4**lv + 2

    @property
    def top_faces(self) -> np.ndarray:
        return self.faces[self.level]

    def tensors(self, device, dtype=None):
        """``(vertices, [faces per level])`` as tensors on ``device`` (cached)."""
        import torch

        dtype = dtype or torch.float32
        key = (str(device), dtype)
        if key not in self._torch:
            v = torch.as_tensor(self.vertices, dtype=dtype, device=device)
            fs = [torch.as_tensor(f, dtype=torch.int64, device=device) for f in self.faces]
            self._torch[key] = (v, fs)
        return self._torch[key]

    def edge_normals(self, device, dtype=None):
        """Per level, (F, 3, 3): each face's three great-circle plane normals (cached).

        A direction is inside a face when its dot product with all three is >= 0, so
        the descent costs three dot products per candidate instead of three crosses.
        """
        import torch

        dtype = dtype or torch.float32
        key = ("normals", str(device), dtype)
        if key not in self._torch:
            v64 = torch.as_tensor(self.vertices, dtype=torch.float64)
            out = []
            for f in self.faces:
                c = v64[torch.as_tensor(f)]
                n = torch.stack(
                    [
                        torch.cross(c[:, 0], c[:, 1], dim=-1),
                        torch.cross(c[:, 1], c[:, 2], dim=-1),
                        torch.cross(c[:, 2], c[:, 0], dim=-1),
                    ],
                    1,
                )
                out.append(n.to(device=device, dtype=dtype))
            self._torch[key] = out
        return self._torch[key]

    # -- location -----------------------------------------------------------------
    def locate(self, points, level: int | None = None):
        """Face index (on ``level``, default the finest) containing each direction.

        ``points`` (N, 3) torch tensor, any non-zero length. Not differentiable: the
        weights come from :meth:`barycentric`.
        """
        import torch

        lv = self.level if level is None else level
        if lv < 3:
            return self._descend(points, lv)
        with torch.no_grad():
            p = points.detach()
            size, face_at, beside = self._map(p.device, lv)
            cand = beside[face_at[_cell(p, size)]]  # (N, 13)
            normals = self.edge_normals(p.device, p.dtype)[lv]
            s = torch.einsum("nd,njkd->njk", p, normals[cand]).amin(-1)
            return cand.gather(1, s.argmax(dim=1, keepdim=True))[:, 0]

    def _map(self, device, level: int):
        """A cube map of the sphere: cells a side, the face at each cell's middle, and the
        13 faces that share a corner with each face, itself included (cached).

        A cell reaches less far from its middle than a face is high, so a point in it lies
        in one of those 13. That saves the descent through all levels for every point.
        """
        import torch

        key = ("map", str(device), level)
        if key not in self._torch:
            size = 3 * 2**level
            at = (torch.arange(size, device=device, dtype=torch.float32) + 0.5) * 2 / size - 1
            v, u = torch.meshgrid(at, at, indexing="ij")
            one = torch.ones_like(u)
            sides = [
                torch.stack([x if a == axis else (u if a == (axis + 1) % 3 else v)
                             for a in range(3)], -1).reshape(-1, 3)
                for axis in range(3) for x in (one, -one)
            ]  # fmt: skip
            face_at = self._descend(torch.cat(sides), level)
            f = np.asarray(self.faces[level])
            order = np.argsort(f.ravel(), kind="stable") // 3
            count = np.bincount(f.ravel())
            first = np.cumsum(count) - count
            slot = np.minimum(np.arange(6), count[:, None] - 1)  # 12 corners have five faces
            near = np.sort(order[first[:, None] + slot][f].reshape(len(f), 18), axis=1)
            again = np.concatenate([np.zeros((len(f), 1), bool), near[:, 1:] == near[:, :-1]], 1)
            near = np.take_along_axis(near, np.argsort(again, axis=1, kind="stable"), 1)[:, :13]
            self._torch[key] = (size, face_at, torch.as_tensor(near, device=device))
        return self._torch[key]

    def _descend(self, points, lv: int):
        """:meth:`locate` from the 20 faces of level 0 down."""
        import torch

        with torch.no_grad():
            p = points.detach()
            normals = self.edge_normals(p.device, p.dtype)
            score = torch.einsum("nd,fkd->nfk", p, normals[0]).amin(-1)  # (N, 20)
            face = score.argmax(dim=1)
            kids = torch.arange(4, device=p.device)
            for lvl in range(1, lv + 1):
                cand = face[:, None] * 4 + kids  # (N, 4)
                s = torch.einsum("nd,njkd->njk", p, normals[lvl][cand]).amin(-1)
                face = cand.gather(1, s.argmax(dim=1, keepdim=True))[:, 0]
        return face

    def barycentric(self, points, face, level: int | None = None):
        """Radial-projection weights (N, 3) of ``points`` in ``face``; differentiable."""
        lv = self.level if level is None else level
        v, fs = self.tensors(points.device, points.dtype)
        tri = fs[lv][face]
        a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
        w0 = _det(points, b, c)
        w1 = _det(a, points, c)
        w2 = _det(a, b, points)
        w = __import__("torch").stack([w0, w1, w2], dim=1)
        # No clamp at zero: located points are inside to rounding, and a clamp kills
        # the gradient of a point sitting exactly on a vertex -- which is every grid
        # point of an identity warp, so registration would never start moving.
        return w / w.sum(dim=1, keepdim=True)

    def sample(self, values, points, level: int | None = None):
        """Per-vertex ``values`` (V_l, C) of ``level`` interpolated at ``points`` (N, 3)."""
        lv = self.level if level is None else level
        face = self.locate(points, lv)
        w = self.barycentric(points, face, lv)
        _, fs = self.tensors(points.device, points.dtype)
        tri = fs[lv][face]
        vals = values[tri]  # (N, 3, C)
        return (vals * w[..., None]).sum(dim=1)

    def upsample_weights(self, coarse: int, fine: int | None = None, device=None):
        """``(idx, w)`` (V_fine, 3): the coarse corners and weights of every fine vertex.

        ``(values[idx] * w[..., None]).sum(1)`` upsamples; a gather is cheaper than a
        sparse product on a GPU and differentiable the same way.
        """
        fine = self.level if fine is None else fine
        device = torch.device(device or "cpu")
        v, fs = self.tensors(linalg_device(device), torch.float64)
        pts = v[: self.n_vertices(fine)]
        face = self.locate(pts, coarse)
        w = self.barycentric(pts, face, coarse)
        return fs[coarse][face].to(device), w.to(torch.float32).to(device)

    def upsample_matrix(self, coarse: int, fine: int | None = None, device=None):
        """Sparse (V_fine, V_coarse) barycentric interpolation from ``coarse`` to ``fine``."""
        import torch

        fine = self.level if fine is None else fine
        v, fs = self.tensors(device or "cpu", torch.float64)
        pts = v[: self.n_vertices(fine)]
        face = self.locate(pts, coarse)
        w = self.barycentric(pts, face, coarse)
        cols = fs[coarse][face]
        rows = torch.arange(len(pts), device=pts.device)[:, None].expand(-1, 3)
        idx = torch.stack([rows.reshape(-1), cols.reshape(-1)])
        mat = torch.sparse_coo_tensor(
            idx, w.reshape(-1).to(torch.float32), (len(pts), self.n_vertices(coarse))
        )
        return mat.coalesce()


def _det(a, b, c):
    return (a * __import__("torch").cross(b, c, dim=-1)).sum(-1)


def _inside_score(p, corners):
    """Smallest of the three edge-plane signs: >= 0 inside the spherical triangle."""
    import torch

    a, b, c = corners[..., 0, :], corners[..., 1, :], corners[..., 2, :]
    s0 = (p * torch.cross(a, b, dim=-1)).sum(-1)
    s1 = (p * torch.cross(b, c, dim=-1)).sum(-1)
    s2 = (p * torch.cross(c, a, dim=-1)).sum(-1)
    return torch.minimum(torch.minimum(s0, s1), s2)


_CACHE: dict[int, Icosphere] = {}


def icosphere(level: int) -> Icosphere:
    """The unit icosphere of ``level`` subdivisions (12, 42, 162, ... vertices), cached."""
    if level < 0 or level > 8:
        raise ValueError(f"icosphere level {level} out of range 0-8")
    if level not in _CACHE:
        v, f = _icosahedron()
        faces = [f]
        for _ in range(level):
            v, f = _subdivide(v, f)
            faces.append(f)
        _CACHE[level] = Icosphere(level, v, faces)
    return _CACHE[level]


def mean_spacing_mm(level: int, radius: float = 100.0) -> float:
    """Mean edge length of a level-``level`` icosphere of ``radius`` (MSM's MVD)."""
    ico = icosphere(min(level, 7)) if level <= 7 else icosphere(level)
    v = ico.vertices[: ico.n_vertices(level)]
    f = ico.faces[level]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    return float(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1).mean() * radius)
