"""Which vertices of a hemisphere are cortex, from a segmentation with FreeSurfer's numbers."""

from __future__ import annotations

import numpy as np

from fastfuncstuff.surface.mesh import MeshTopology, vertex_areas, vertex_normals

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
) -> np.ndarray:
    """(V,) bool: vertices of the white surface with one of ``structures`` just outside.

    ``tkr`` takes voxel indices of ``seg`` to the vertices' frame and ``depth`` is how far out
    the segmentation is read, in mm. The result is one connected piece with one gap, the
    largest: a hemisphere is without cortex only around the brain stem and the corpus callosum.
    """
    from scipy.ndimage import map_coordinates
    from scipy.sparse.csgraph import connected_components

    x = np.asarray(white, np.float64)
    topo = MeshTopology.from_faces(faces, len(x))
    inv = np.linalg.inv(tkr)
    p = (x + depth * vertex_normals(x, topo)) @ inv[:3, :3].T + inv[:3, 3]
    mask = np.isin(np.asarray(seg).astype(np.int32), structures).astype(np.float32)
    cortex = map_coordinates(mask, p.T, order=1) > 0.5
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
