"""From a T1 image to the first mesh of each hemisphere's white matter.

Segmentation gives the evened image and a warp to template space, a labelled average brain
gives the deep structures and the two sides, and brightness gives the white matter itself.
The tissue map of the segmentation is not used for that: it misses the thin white matter
of the insula and the occipital lobe, where the prior says gray.
"""

from __future__ import annotations

from dataclasses import dataclass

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
    vessels: np.ndarray  #: bool, vessels and what lies beside fluid, never white matter


def segment_t1(volume, affine, tpm_path, atlas, atlas_affine, device, verbose=False) -> Tissue:
    """Even the brightness, find the brain, and carry the atlas's labels over."""
    import torch

    from fastfuncstuff.processing.presurf import segment_image
    from fastfuncstuff.processing.segment import cast_template_to_input, load_tpm
    from fastfuncstuff.utils import linalg_device

    device = linalg_device(device)  # float64 throughout, which Metal does not have

    vol = torch.as_tensor(np.array(volume, np.float32).transpose(2, 1, 0), device=device)
    aff = torch.as_tensor(np.asarray(affine), dtype=torch.float64, device=device)
    prior, tpm_affine, low, high, _ = load_tpm(
        str(tpm_path), add_background="no", device=device, verbose=False
    )
    fit, out = segment_image(vol, aff, prior, tpm_affine, low, high, device=device, verbose=verbose)
    tissue = out["posteriors"][:3].cpu().numpy().transpose(0, 3, 2, 1)
    image = out["corrected"].cpu().numpy().transpose(2, 1, 0).astype(np.float32)
    del out

    atlas = np.asarray(atlas).astype(np.int32)
    atlas = np.where(np.isin(atlas, CALLOSUM), CALLOSUM[0], atlas)
    at_affine = torch.as_tensor(np.asarray(atlas_affine), dtype=torch.float64, device=device)
    best = labels = None
    # One label at a time: the highest smoothly sampled share wins, so borders stay smooth.
    for i in np.unique(atlas):
        one = torch.as_tensor((atlas == i).transpose(2, 1, 0).astype(np.float32), device=device)
        share = cast_template_to_input(
            one, at_affine, tpm_affine, fit, tuple(vol.shape), device=device
        )
        if best is None or labels is None:
            best, labels = share, torch.full_like(share, int(i), dtype=torch.int32)
        else:
            more = share > best
            best[more] = share[more]
            labels[more] = int(i)
    assert labels is not None
    size = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    return measure_tissue(image, tissue, labels.cpu().numpy().transpose(2, 1, 0), size)


def _slow_gain(shares, voxel_mm, reach_mm: float) -> np.ndarray:
    """Local mean of the first of ``shares`` over the second, both summed voxel by voxel.

    A Gaussian of SD ``reach_mm``; 1 where there is nothing to go by.
    """
    size = np.asarray(voxel_mm, float)
    step = np.maximum(np.round(reach_mm / 3 / size), 1).astype(int)
    shape = shares[0].shape

    def blocks(x):
        x = np.pad(x.astype(np.float32), [(0, -n % k) for n, k in zip(shape, step, strict=True)])
        a, b, c = np.array(x.shape) // step
        x = x.reshape(a, step[0], b, step[1], c, step[2]).sum((1, 3, 5))
        return ndi.gaussian_filter(x, reach_mm / (step * size))

    total, count = blocks(shares[0]), blocks(shares[1])
    little = 1e-4 * count.max()
    gain = (total + little) / (count + little)
    for axis, (n, k) in enumerate(zip(shape, step, strict=True)):
        last = gain.shape[axis] - 1
        at = np.clip((np.arange(n) + 0.5) / k - 0.5, 0, last)
        low = at.astype(int)
        part = (at - low).astype(np.float32).reshape([-1 if i == axis else 1 for i in range(3)])
        high = np.minimum(low + 1, last)
        gain = gain.take(low, axis) * (1 - part) + gain.take(high, axis) * part
    return gain


def evened(
    image: np.ndarray, sure_white: np.ndarray, sure_gray: np.ndarray, voxel_mm
) -> np.ndarray:
    """``image`` with slow changes of brightness divided out.

    One cutoff serves the whole hemisphere, so shading the segmentation leaves behind moves
    the first mesh, and placement cannot come back from more than about a millimetre. First
    along deep white matter over 10 mm. Then over 6 mm with cortex as well: near a surface
    coil brightness rises steeply in the outer 10 mm, where hardly any white matter is
    sure. Cortex counts a fifth, as its own brightness differs between regions.
    """
    deep = ndi.binary_erosion(sure_white)
    out = image / _slow_gain(
        (np.where(deep, image / np.median(image[deep]), 0), deep), voxel_mm, 10
    )
    for _ in range(2):
        white, gray = float(np.median(out[sure_white])), float(np.median(out[sure_gray]))
        contrast = white - gray
        w = sure_white & (np.abs(out - white) < contrast)
        g = 0.2 * (sure_gray & (np.abs(out - gray) < 0.75 * contrast))
        gain = _slow_gain((w * out / white + g * out / gray, w + g), voxel_mm, 6) - 1
        # A few percent is cortex differing from cortex, not shading.
        out = out / (1 + np.sign(gain) * np.maximum(np.abs(gain) - 0.03, 0))
    return out.astype(np.float32)


def beside_fluid(level: np.ndarray, labels: np.ndarray, brain: np.ndarray, voxel_mm) -> np.ndarray:
    """Voxels too close to dark fluid to be white matter: vessels in the sulci.

    Cortex, some 2 mm of it, always lies between the two, except around the deep structures.
    """
    deep = np.isin(labels, (*FILLED["lh"], *FILLED["rh"], *MEDIAL_TEMPORAL, CALLOSUM[0]))
    fluid = ~brain | (level < -0.7)
    near = ndi.distance_transform_edt(~fluid, sampling=voxel_mm) <= 1.5
    return near & (ndi.distance_transform_edt(~deep, sampling=voxel_mm) > 5)


def measure_tissue(image: np.ndarray, tissue: np.ndarray, labels: np.ndarray, voxel_mm) -> Tissue:
    """``tissue`` holds the shares of gray, white and fluid, ``(3, i, j, k)``."""
    sure_white = (tissue[1] > 0.9) & np.isin(labels, list(WHITE_LABEL.values()))
    sure_gray = (tissue[0] > 0.9) & np.isin(labels, list(CORTEX_LABEL.values()))
    if min(sure_white.sum(), sure_gray.sum()) < 1000:
        raise ValueError("hardly any gray or white matter found; is this a whole-brain T1?")
    if not np.median(image[sure_white]) > np.median(image[sure_gray]):
        raise ValueError("white matter is no brighter than gray; is this T1-weighted?")
    image = evened(image, sure_white, sure_gray, voxel_mm)
    white, gray = float(np.median(image[sure_white])), float(np.median(image[sure_gray]))
    brain = tissue.sum(0) > 0.3
    level = np.where(brain, (image - gray) / (white - gray), 0)
    labels = whole_ventricles(level, labels, brain, voxel_mm)
    labels = gray_by_brightness(level, labels, brain, voxel_mm)
    vessels = arteries(level, tissue[1], voxel_mm) | beside_fluid(level, labels, brain, voxel_mm)
    return Tissue(image, brain, labels, white, gray, vessels)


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
    near = ndi.distance_transform_edt(~bright, sampling=voxel_mm) <= reach_mm
    return near & (white_share < 0.5)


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

    enclosed = around((level > 0.5) | deep) > 0.65 * around(~dark | deep)
    barred = np.isin(labels, (0, *NOT_CEREBRUM, THIRD_VENTRICLE))
    seed = known & dark
    grown = ndi.binary_propagation(seed, mask=seed | (dark & enclosed & brain & ~barred))
    # The rim, half fluid, unless it is called cortex or deep gray matter.
    rim = np.isin(labels, (*WHITE_LABEL.values(), *CHOROID)) & (level < 0.5)
    grown |= ndi.binary_dilation(grown) & rim
    side = np.isin(labels, SIDES["lh"])
    out = labels.copy()
    new = grown & ~known
    out[new & side], out[new & ~side] = VENTRICLES[0], VENTRICLES[2]
    return out


def gray_by_brightness(
    level: np.ndarray, labels: np.ndarray, brain: np.ndarray, voxel_mm, near_mm: float = 5.0
) -> np.ndarray:
    """The labels with dark "white matter" called cortex, away from the deep structures.

    The average brain's white matter reaches past the subject's own in thin strips, and
    those cut the cortex label into pieces.
    """
    deep = np.isin(labels, (*FILLED["lh"], *FILLED["rh"], CALLOSUM[0], THIRD_VENTRICLE))
    away = ndi.distance_transform_edt(~deep, sampling=voxel_mm) > near_mm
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
    near = ndi.distance_transform_edt(~fill, sampling=voxel_mm) < near_mm
    fill |= near & (ndi.distance_transform_edt(~outside, sampling=voxel_mm) > deep_mm)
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
