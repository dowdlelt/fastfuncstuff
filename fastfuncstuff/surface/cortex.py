"""Which vertices of a hemisphere are cortex, from a segmentation with FreeSurfer's numbers."""

from __future__ import annotations

import numpy as np

from fastfuncstuff.surface.mesh import topology_of, vertex_areas, vertex_normals

__all__ = ["CORTEX", "HIPPOCAMPUS_AMYGDALA", "cortex_vertices"]

#: Label numbers in aseg.presurf.mgz.
CORTEX = {"lh": (3,), "rh": (42,)}
HIPPOCAMPUS_AMYGDALA = {"lh": (17, 18), "rh": (53, 54)}


def cortex_vertices(
    white: np.ndarray,
    faces: np.ndarray,
    seg: np.ndarray,
    tkr: np.ndarray,
    structures: tuple[int, ...],
    depth: float = 1.0,
    silent: tuple[int, ...] = (0,),
) -> np.ndarray:
    """(V,) bool: vertices of the white surface with one of ``structures`` just outside.

    ``tkr`` takes voxel indices of ``seg`` to the vertices' frame and ``depth`` is how far out
    the segmentation is read, in mm. Labels in ``silent`` say nothing about cortex: there the
    nearest other label counts. Thin cortex beside the other half of the brain often has none,
    and such a strip, reaching the brain stem, took the cortex behind it away as well.

    The result is one connected piece with one gap, the largest: a hemisphere is without cortex
    only around the brain stem and the corpus callosum.
    """
    from scipy.ndimage import distance_transform_edt, map_coordinates
    from scipy.sparse.csgraph import connected_components

    x = np.asarray(white, np.float64)
    topo = topology_of(faces, len(x))
    inv = np.linalg.inv(tkr)
    p = (x + depth * vertex_normals(x, topo)) @ inv[:3, :3].T + inv[:3, 3]
    # Only the surroundings of the surface, which are a third of the volume.
    low = np.clip(np.floor(p.min(0)).astype(int) - 8, 0, np.array(seg.shape) - 1)
    high = np.ceil(p.max(0)).astype(int) + 9
    near = np.asarray(seg)[tuple(slice(a, b) for a, b in zip(low, high, strict=True))]
    near = near.astype(np.int32)
    mute = np.isin(near, silent)
    if mute.any() and not mute.all():
        size = np.sqrt((np.asarray(tkr)[:3, :3] ** 2).sum(0))
        where = distance_transform_edt(mute, size, return_distances=False, return_indices=True)
        near = near[tuple(np.asarray(where))]
    mask = np.isin(near, structures).astype(np.float32)
    cortex = map_coordinates(mask, (p - low).T, order=1) > 0.5
    if not cortex.any():
        raise ValueError(f"none of the labels {structures} lies along this surface")
    adjacency = topo.adjacency().tocsr()
    area = vertex_areas(x, faces, len(x))

    def pieces(which):
        ids = np.flatnonzero(which)
        label = connected_components(adjacency[ids][:, ids], directed=False)[1]
        return ids, label, np.bincount(label, area[ids])

    ids, label, size = pieces(cortex)
    cortex[ids[label != size.argmax()]] = False
    if not cortex.all():
        ids, label, size = pieces(~cortex)
        cortex[ids[label != size.argmax()]] = True
    return cortex
