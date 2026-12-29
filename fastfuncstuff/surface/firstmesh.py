"""From a T1 image to the first mesh of each hemisphere's white matter.

Segmentation gives the evened image and a warp to template space, a labelled average brain
gives the deep structures and the two sides, and brightness gives the white matter itself.
The tissue map of the segmentation is not used for that: it misses the thin white matter
of the insula and the occipital lobe, where the prior says gray.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Label numbers are those of FreeSurfer's public colour table.
SIDES = {
    "lh": (2, 3, 4, 5, 10, 11, 12, 13, 17, 18, 26, 28, 30, 31),
    "rh": (41, 42, 43, 44, 49, 50, 51, 52, 53, 54, 58, 60, 62, 63),
}
WHITE_LABEL = {"lh": 2, "rh": 41}
CORTEX_LABEL = {"lh": 3, "rh": 42}
#: Ventricles and deep gray matter, made part of the solid inside the white surface.
FILLED = {
    "lh": (4, 5, 10, 11, 12, 13, 26, 28, 31),
    "rh": (43, 44, 49, 50, 51, 52, 58, 60, 63),
}
VENTRICLES = (4, 5, 43, 44)
CHOROID = (31, 63)
MEDIAL_TEMPORAL = (17, 18, 53, 54)  # hippocampus and amygdala
AMYGDALA = {"lh": 18, "rh": 54}
CALLOSUM = (251, 252, 253, 254, 255)
THIRD_VENTRICLE = 14
NOT_CEREBRUM = (7, 8, 15, 16, 46, 47)  # cerebellum, fourth ventricle, brainstem


@dataclass
class Tissue:
    """What the later steps need of a scan; volumes share one grid, ``(i, j, k)`` order."""

    image: np.ndarray  #: T1 with even brightness, any scale
    brain: np.ndarray  #: bool, generous: gray, white and the fluid between
    labels: np.ndarray  #: aseg numbers
    white: float  #: brightness of white matter
    gray: float  #: brightness of cortex
    vessels: np.ndarray  #: bool, bright arteries, never white matter


def segment_t1(
    volume, affine, tpm_path, atlas, atlas_affine, device, dither=0.0, verbose=False, log=None
) -> Tissue:
    """Even the brightness, find the brain, and carry the atlas's labels over."""
    import torch

    from fastfuncstuff.processing.presurf import segment_image
    from fastfuncstuff.processing.segment import cast_labels_to_input, load_tpm
    from fastfuncstuff.processing.segment_affine import head_mask, skull_removed
    from fastfuncstuff.utils import linalg_device

    device = linalg_device(device)  # float64 throughout, which Metal does not have

    vol = torch.as_tensor(np.array(volume, np.float32).transpose(2, 1, 0), device=device)
    aff = torch.as_tensor(np.asarray(affine), dtype=torch.float64, device=device)
    prior, tpm_affine, low, high, _ = load_tpm(
        str(tpm_path), add_background="no", device=device, verbose=False
    )
    bare = skull_removed(
        vol, np.asarray(affine), prior, tpm_affine.cpu().numpy(), low, high, dither=dither
    )
    if bare and log is not None:
        log("the skull seems to be removed: the brain's outline guides the alignment")
    size = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    # The segmentation's usual field, 60 mm, cannot follow the rise near a surface coil;
    # one of 40 mm turns the brightest rims too dark.
    fit, out = segment_image(
        vol, aff, prior, tpm_affine, low, high,
        biasfwhm=45.0, biasreg=1e-3, dither=dither, device=device, verbose=verbose,
        brain_only=bare, fit_mask=head_mask(vol, size),
        # Brain and labels never come near the faces of the box this gives.
        look_in=prior[:3].exp().sum(dim=0) > 0.1,
    )  # fmt: skip
    tissue = out["posteriors"][:3].cpu().numpy().transpose(0, 3, 2, 1)
    image = out["corrected"].cpu().numpy().transpose(2, 1, 0).astype(np.float32)

    atlas = np.asarray(atlas).astype(np.int32)
    atlas = np.where(np.isin(atlas, CALLOSUM), CALLOSUM[0], atlas)
    at_affine = torch.as_tensor(np.asarray(atlas_affine), dtype=torch.float64, device=device)
    # The highest smoothly sampled share wins, so borders stay smooth.
    labels = cast_labels_to_input(
        torch.as_tensor(atlas.transpose(2, 1, 0).copy(), device=device),
        at_affine, tpm_affine, fit, tuple(vol.shape), box=out["box"],
    )  # fmt: skip
    found = measure_tissue(image, tissue, labels.cpu().numpy().transpose(2, 1, 0), size)
    return replace(found, labels=name_inferior_horns(found.labels, np.asarray(affine)))


def evened(image: np.ndarray, sure: np.ndarray, voxel_mm, reach_mm: float = 10.0) -> np.ndarray:
    """``image`` with slow changes of brightness over the white matter ``sure`` divided out.

    One cutoff serves the whole hemisphere, so shading the segmentation leaves behind moves
    the first mesh, and placement cannot come back from more than about a millimetre.
    """
    size = np.asarray(voxel_mm, float)
    step = np.maximum(np.round(3 / size), 1).astype(int)
    pad = [(0, -n % k) for n, k in zip(image.shape, step, strict=True)]

    def blocks(x):
        x = np.pad(x.astype(np.float32), pad)
        a, b, c = np.array(x.shape) // step
        x = x.reshape(a, step[0], b, step[1], c, step[2]).sum((1, 3, 5))
        return ndi.gaussian_filter(x, reach_mm / (step * size))

    white = float(np.median(image[sure]))
    count, total = blocks(sure), blocks(np.where(sure, image, 0))
    little = 1e-4 * count.max()  # far from white matter nothing changes
    gain = (total + little * white) / ((count + little) * white)
    for axis, (n, k) in enumerate(zip(image.shape, step, strict=True)):
        last = gain.shape[axis] - 1
        at = np.clip((np.arange(n) + 0.5) / k - 0.5, 0, last)
        low = at.astype(int)
        part = (at - low).astype(np.float32).reshape([-1 if i == axis else 1 for i in range(3)])
        high = np.minimum(low + 1, last)
        gain = gain.take(low, axis) * (1 - part) + gain.take(high, axis) * part
    return (image / gain).astype(np.float32)


def measure_tissue(image: np.ndarray, tissue: np.ndarray, labels: np.ndarray, voxel_mm) -> Tissue:
    """``tissue`` holds the shares of gray, white and fluid, ``(3, i, j, k)``."""
    sure_white = (tissue[1] > 0.9) & np.isin(labels, list(WHITE_LABEL.values()))
    sure_gray = (tissue[0] > 0.9) & np.isin(labels, list(CORTEX_LABEL.values()))
    if min(sure_white.sum(), sure_gray.sum()) < 1000:
        raise ValueError("hardly any gray or white matter found; is this a whole-brain T1?")
    image = evened(image, ndi.binary_erosion(sure_white), voxel_mm)
    white, gray = float(np.median(image[sure_white])), float(np.median(image[sure_gray]))
    if not white > gray:
        raise ValueError("white matter is no brighter than gray; is this T1-weighted?")
    brain = tissue.sum(0) > 0.3
    level = np.where(brain, (image - gray) / (white - gray), 0)
    # Past the reach of the widest filter in there, 4 SD of 3 mm, nothing outside counts.
    box = _box(brain | (labels > 0), voxel_mm, 14)
    level, share, labels, vessels = level[box], tissue[1][box], labels.copy(), np.zeros_like(brain)
    with ThreadPoolExecutor(1) as pool:
        found = pool.submit(arteries, level, share, voxel_mm)
        part = whole_ventricles(level, labels[box], brain[box], voxel_mm)
        labels[box] = gray_by_brightness(level, part, brain[box], voxel_mm)
        vessels[box] = found.result()
    return Tissue(image, brain, labels, white, gray, vessels)


def _box(mask: np.ndarray, voxel_mm, margin_mm: float) -> tuple[slice, ...]:
    """The part of the volume within ``margin_mm`` of ``mask``, as slices."""
    box = []
    for axis, (n, size) in enumerate(zip(mask.shape, voxel_mm, strict=True)):
        on = np.nonzero(mask.any(tuple(a for a in range(3) if a != axis)))[0]
        if not len(on):
            return (slice(0, 0),) * 3
        margin = int(np.ceil(margin_mm / size)) + 1
        box.append(slice(max(int(on[0]) - margin, 0), min(int(on[-1]) + margin + 1, n)))
    return tuple(box)


def _depth_near(mask: np.ndarray, voxel_mm, reach_mm: float) -> np.ndarray:
    """Distance to ``mask`` in mm where it is under ``reach_mm`` or so, elsewhere infinite."""
    far = np.full(mask.shape, np.inf)
    box = _box(mask, voxel_mm, reach_mm)
    if box[0].stop:
        far[box] = ndi.distance_transform_edt(~mask[box], sampling=voxel_mm)
    return far


def arteries(level: np.ndarray, white_share: np.ndarray, voxel_mm, reach_mm=1.5) -> np.ndarray:
    """Vessels as bright as white matter, which in some scans run through the sulci.

    ``level``: brightness with cortex at 0 and white matter at 1. Blood flowing in is
    brighter than white matter in the middle of a vessel, where the segmentation, which
    knows what to expect where, sees no white matter. The rim is no brighter, so what lies
    within ``reach_mm`` goes too, unless the segmentation calls it white.
    """
    pieces, n = ndi.label((level > 1.2) & (white_share < 0.1), np.ones((3, 3, 3)))
    if not n:
        return np.zeros(level.shape, bool)
    volume = np.bincount(pieces.ravel()) * float(np.prod(voxel_mm))
    volume[0] = 0
    bright = (volume > 5)[pieces]  # mm3; smaller specks are noise
    return (_depth_near(bright, voxel_mm, reach_mm) <= reach_mm) & (white_share < 0.5)


def whole_ventricles(
    level: np.ndarray, labels: np.ndarray, brain: np.ndarray, voxel_mm
) -> np.ndarray:
    """The labels with the lateral ventricles grown to their full extent in this scan.

    The average brain covers little more than half of them, and the white surface runs into
    the horns it misses. They are followed through dark voxels from the part it does cover,
    as long as white matter or deep structures, not cortex, enclose them.
    """
    size = np.asarray(voxel_mm, float)
    known = np.isin(labels, VENTRICLES)
    dark = level < -0.3
    deep = np.isin(labels, (*FILLED["lh"], *FILLED["rh"], *MEDIAL_TEMPORAL, CALLOSUM[0]))

    def around(x):
        return ndi.gaussian_filter(x.astype(np.float32), 3 / size)

    with ThreadPoolExecutor(2) as pool:  # scipy's filters release the GIL
        bright, all_but_dark = pool.map(around, ((level > 0.5) | deep, ~dark | deep))
    enclosed = bright > 0.65 * all_but_dark
    barred = np.isin(labels, (0, *NOT_CEREBRUM, THIRD_VENTRICLE))
    seed = known & dark
    grown = ndi.binary_propagation(seed, mask=seed | (dark & enclosed & brain & ~barred))
    # The rim, half fluid, unless it is called cortex or deep gray matter.
    rim = np.isin(labels, (*WHITE_LABEL.values(), *CHOROID)) & (level < 0.5)
    grown |= ndi.binary_dilation(grown) & rim
    out = labels.copy()
    new = grown & ~known
    # Fluid and callosum have no side of their own: that of the nearest label that has.
    box = _box(new, voxel_mm, 15)
    if not new.any():
        return out
    left, right = (np.isin(labels[box], SIDES[h]) for h in ("lh", "rh"))
    nearest = ndi.distance_transform_edt(
        ~(left | right), sampling=voxel_mm, return_distances=False, return_indices=True
    )
    left, new, inside = left[tuple(nearest)], new[box], out[box]
    inside[new & left], inside[new & ~left] = VENTRICLES[0], VENTRICLES[2]
    return out


def name_inferior_horns(labels: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """The labels with the lateral ventricle called its inferior horn in the temporal lobe.

    The average brain hardly has one. The horn is what lies nearer to hippocampus or
    amygdala than to thalamus or caudate, from 5 mm ahead of the hippocampus's back end.
    """
    from scipy.spatial import KDTree

    out = labels.copy()
    ids = np.flatnonzero(labels)  # most of the volume is empty
    kind = labels.ravel()[ids]
    for lateral, horn, hippocampus, amygdala, thalamus, caudate in (
        (4, 5, 17, 18, 10, 11),
        (43, 44, 53, 54, 49, 50),
    ):
        fluid, back, temporal, deep = (
            np.stack(np.unravel_index(ids[np.isin(kind, k)], labels.shape), axis=1)
            for k in ((lateral, horn), hippocampus, (hippocampus, amygdala), (thalamus, caudate))
        )
        if min(len(fluid), len(back), len(deep)) == 0:
            continue
        mm = [x @ affine[:3, :3].T + affine[:3, 3] for x in (fluid, back, temporal, deep)]
        there = mm[0][:, 1] > mm[1][:, 1].min() + 5
        near, far = (KDTree(x).query(mm[0][there])[0] for x in mm[2:])
        there[there] = near < far
        out[tuple(fluid.T)] = np.where(there, horn, lateral)
    return out


def gray_by_brightness(
    level: np.ndarray, labels: np.ndarray, brain: np.ndarray, voxel_mm, near_mm: float = 5.0
) -> np.ndarray:
    """The labels with dark "white matter" called cortex, away from the deep structures.

    The average brain's white matter reaches past the subject's own in thin strips, and
    those cut the cortex label into pieces.
    """
    deep = np.isin(labels, (*FILLED["lh"], *FILLED["rh"], CALLOSUM[0], THIRD_VENTRICLE))
    away = _depth_near(deep, voxel_mm, near_mm) > near_mm
    out = labels.copy()
    for hemi, white in WHITE_LABEL.items():
        out[(labels == white) & (level < 0.5) & brain & away] = CORTEX_LABEL[hemi]
    return out


def whiteness(tissue: Tissue, voxel_mm, faintest: float, reach_mm: float = 2.0) -> np.ndarray:
    """Brightness from 0 in cortex to 1 in the white matter nearby.

    A blade of white matter thinner than two voxels never reaches full brightness, so
    halfway to the scan's white level cuts it short. Halfway to the brightest point within
    ``reach_mm`` does not. That point counts as at least ``faintest``, or cortex far from
    any white matter would be measured against itself.
    """
    level = (tissue.image - tissue.gray) / (tissue.white - tissue.gray)
    level = np.where(tissue.brain, np.clip(level, 0, 1), 0).astype(np.float32)
    if faintest >= 1:
        return level
    size = np.asarray(voxel_mm, float)
    steps = [
        np.arange(-n, n + 1) * v
        for n, v in zip(np.ceil(reach_mm / size).astype(int), size, strict=True)
    ]
    ball = sum(g**2 for g in np.meshgrid(*steps, indexing="ij")) <= reach_mm**2
    peak = ndi.maximum_filter(ndi.gaussian_filter(level, 0.5 / size), footprint=ball)
    return np.minimum(level / np.clip(peak, faintest, 1), 1)


def white_solid(
    tissue: Tissue,
    hemi: str,
    voxel_mm,
    deep_mm: float = 2.5,
    near_mm: float = 5.0,
    faintest: float = 0.8,
    amygdala_mm: float = 5.0,
) -> np.ndarray:
    """A field above 0.5 inside the white surface of one hemisphere, without cavities.

    ``deep_mm``: whatever lies this far from cortex and everything outside the cerebrum
    counts as inside, which closes ventricles the atlas does not quite cover. Only within
    ``near_mm`` of a deep structure: elsewhere a misplaced atlas would fill sulci.
    ``amygdala_mm``: this much of the amygdala's front end is inside as well. Cortex wraps
    around it there, and a surface that stops behind it loses the entorhinal cortex. The
    volume's third axis must point to the front of the head.
    """
    lab = tissue.labels
    both = SIDES["lh"] + SIDES["rh"]
    known = np.isin(lab, both + NOT_CEREBRUM)
    at = ndi.distance_transform_edt(
        ~known, sampling=voxel_mm, return_distances=False, return_indices=True
    )
    side = np.isin(lab[tuple(at)], SIDES[hemi])
    middle = np.isin(lab, (CALLOSUM[0], THIRD_VENTRICLE))
    inside = (WHITE_LABEL[hemi], *FILLED[hemi])
    outside = (side & ~np.isin(lab, inside) & ~middle) | (~side & ~middle)
    fill = np.isin(lab, (*FILLED[hemi], CALLOSUM[0]))
    near = _depth_near(fill, voxel_mm, near_mm) < near_mm
    box = _box(near, voxel_mm, deep_mm)
    fill[box] |= near[box] & (
        ndi.distance_transform_edt(~outside[box], sampling=voxel_mm) > deep_mm
    )
    amygdala = lab == AMYGDALA[hemi]
    if amygdala.any():
        front = np.nonzero(amygdala.any((0, 1)))[0].max() - amygdala_mm / voxel_mm[2]
        fill |= amygdala & (np.arange(lab.shape[2]) > front)

    field = whiteness(tissue, voxel_mm, faintest)
    field[tissue.vessels] = 0
    field[fill] = 1
    field[~side] = 0
    solid = field > 0.5
    pieces, _ = ndi.label(solid)
    count = np.bincount(pieces[solid]) if solid.any() else np.zeros(1)
    if count.max() < 1000:
        raise ValueError(f"no white matter found in {hemi}")
    largest = pieces == count.argmax()
    field[solid & ~largest] = 0
    field[ndi.binary_fill_holes(largest) & ~largest] = 1
    # A value on the level itself puts several mesh vertices on one point.
    return np.where(field > 0.5, np.maximum(field, 0.52), np.minimum(field, 0.48))


def mesh_of(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The closed surface of ``field`` > 0.5 in voxel indices, triangles facing out.

    Marching cubes at times joins two sheets along one edge, which then has four
    triangles. The cell around such an edge is filled and the surface taken again.
    """
    from skimage.measure import marching_cubes

    field = np.pad(field, 1).astype(np.float32)
    for _ in range(50):
        v, f, _, _ = marching_cubes(field, 0.5)
        f = f.astype(np.int64)
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        key, times = np.unique(e[:, 0] * len(v) + e[:, 1], return_counts=True)
        bad = key[times != 2]
        if not len(bad):
            break
        cell = np.floor((v[bad // len(v)] + v[bad % len(v)]) / 2).astype(np.int64)
        for corner in np.ndindex(2, 2, 2):
            i = tuple((cell + corner).T)
            field[i] = np.maximum(field[i], 0.52)
    else:
        raise RuntimeError("could not make a closed first mesh")
    ones = np.ones(len(e), np.int8)
    piece = connected_components(coo_matrix((ones, (e[:, 0], e[:, 1])), (len(v), len(v))))[1]
    keep = piece == np.bincount(piece).argmax()
    index = np.cumsum(keep) - 1
    f = index[f[keep[f[:, 0]]]]
    v = v[keep].astype(np.float64) - 1
    a, b, c = v[f].transpose(1, 0, 2)
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        f = f[:, ::-1].copy()
    return v, f


def first_mesh(
    tissue: Tissue, hemi: str, to_mesh: np.ndarray, voxel_mm
) -> tuple[np.ndarray, np.ndarray]:
    """White matter of one hemisphere as a closed mesh, handles and all.

    ``to_mesh``: 4x4 from voxel indices to mesh coordinates.
    """
    where = np.nonzero(tissue.brain)
    # Distances over the empty part of the field of view would take most of the time.
    lo = [max(int(w.min()) - 3, 0) for w in where]
    box = tuple(slice(a, int(w.max()) + 4) for a, w in zip(lo, where, strict=True))
    part = Tissue(
        tissue.image[box],
        tissue.brain[box],
        tissue.labels[box],
        tissue.white,
        tissue.gray,
        tissue.vessels[box],
    )
    v, f = mesh_of(white_solid(part, hemi, voxel_mm))
    v = (v + lo) @ to_mesh[:3, :3].T + to_mesh[:3, 3]
    if np.linalg.det(to_mesh[:3, :3]) < 0:
        f = f[:, ::-1].copy()
    return v, f
