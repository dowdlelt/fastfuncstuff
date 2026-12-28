"""One T1 image to a folder of surfaces laid out as FreeSurfer lays out a subject.

Every step lives in its own module; this one puts them in order, writes the files and
keeps the time. Files use FreeSurfer's formats and names, so its viewer and every tool
that reads a subject folder can open them. ``mri/orig.mgz`` is the input with its axes
reordered and its voxels untouched: surfaces lie where the input scan lies.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

Log = Callable[[str], None]


class Steps:
    """Logs the seconds each step took."""

    def __init__(self, log: Log):
        self.log, self.last = log, time.perf_counter()

    def __call__(self, name: str, note: str = "") -> None:
        now = time.perf_counter()
        self.log(f"{name:<28s} {now - self.last:6.1f} s  {note}".rstrip())
        self.last = now


def as_stored(image):
    """The image in FreeSurfer's axis order (left, inferior, anterior), values untouched.

    The mesh coordinates of FreeSurfer's formats assume that order; with another one the
    surfaces come out mirrored in programs that ignore the header.
    """
    import nibabel as nib
    from nibabel import orientations as ori

    data = np.asarray(image.dataobj, np.float32)
    while data.ndim > 3 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"expected one 3-D image, got shape {data.shape}")
    turn = ori.ornt_transform(ori.io_orientation(image.affine), ori.axcodes2ornt("LIA"))
    affine = image.affine @ ori.inv_ornt_aff(turn, data.shape)
    data = np.nan_to_num(ori.apply_orientation(data, turn))
    return nib.MGHImage(np.ascontiguousarray(data, np.float32), affine)


def geometry(header, name: str = "orig.mgz") -> dict:
    """The volume a surface belongs to, as nibabel writes it into surface files."""
    axes = np.asarray(header["Mdc"], float)
    return {
        "head": np.array([2, 0, 20], np.int32),
        "valid": "1  # volume info valid",
        "filename": name,
        "volume": np.asarray(header["dims"][:3], int),
        "voxelsize": np.asarray(header["delta"], float),
        "xras": axes[0],
        "yras": axes[1],
        "zras": axes[2],
        "cras": np.asarray(header["Pxyz_c"], float),
    }


def prepare(t1, folder: Path, tpm, atlas, device, log: Log) -> None:
    """Write the volumes every later step reads."""
    from fastfuncstuff.surface.firstmesh import segment_t1

    step = Steps(log)
    orig = as_stored(t1)
    for sub in ("mri", "surf", "label", "scripts"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    data = np.asarray(orig.dataobj)
    size = np.asarray(orig.header.get_zooms()[:3])
    if size.max() > 1.5:
        log(f"warning: voxels of {size.max():.2f} mm are too coarse for good surfaces")
    tissue = segment_t1(data, orig.affine, tpm, atlas.dataobj, atlas.affine, device)
    write_volumes(orig, tissue, folder)
    step("brain, tissue, labels", f"white {tissue.white:.4g}, gray {tissue.gray:.4g}")


def write_volumes(orig, tissue, folder: Path) -> None:
    import nibabel as nib

    mri = folder / "mri"
    nib.save(orig, mri / "orig.mgz")
    # Brightness as FreeSurfer's volumes have it, white matter at 110, for the viewers.
    even = (tissue.image * (110 / tissue.white)).astype(np.float32)
    nib.save(nib.MGHImage(even, orig.affine), mri / "nu.mgz")
    nib.save(nib.MGHImage(np.where(tissue.brain, even, 0), orig.affine), mri / "brainmask.mgz")
    nib.save(nib.MGHImage(tissue.labels.astype(np.int32), orig.affine), mri / "aseg.presurf.mgz")
    gray = 110 * tissue.gray / tissue.white
    (folder / "scripts" / "tissue.dat").write_text(f"white 110\ngray {gray:.6f}\n")


def _read_volumes(folder: Path):
    import nibabel as nib

    from fastfuncstuff.surface.firstmesh import Tissue

    image = nib.load(folder / "mri" / "brainmask.mgz")
    assert isinstance(image, nib.MGHImage)
    labels = np.asarray(nib.load(folder / "mri" / "aseg.presurf.mgz").dataobj)  # ty: ignore
    level = dict(
        line.split() for line in (folder / "scripts" / "tissue.dat").read_text().splitlines()
    )
    data = np.asarray(image.dataobj, np.float32)
    return image.header, Tissue(data, data > 0, labels, float(level["white"]), float(level["gray"]))


def reconstruct_side(
    folder: Path, hemi: str, device, fsaverage: Path | None, threads: int, log: Log
) -> None:
    """All surfaces of one hemisphere, from the volumes in ``folder``."""
    import nibabel.freesurfer as nfs

    from fastfuncstuff.io.freesurfer import write_label
    from fastfuncstuff.surface.agreement import surface_faults, thickness
    from fastfuncstuff.surface.firstmesh import first_mesh
    from fastfuncstuff.surface.folding import inflate, mean_curvature
    from fastfuncstuff.surface.handles import euler_number, remove_handles, smooth_staircase
    from fastfuncstuff.surface.mesh import vertex_areas
    from fastfuncstuff.surface.place import (
        NO_PIAL,
        PIAL,
        SUBCORTICAL,
        WHITE,
        BorderStats,
        held_near_subcortex,
        place_surface,
        smoothed_start,
    )
    from fastfuncstuff.surface.retriangulate import even_triangles
    from fastfuncstuff.surface.sphere import to_sphere
    from fastfuncstuff.surface.tubes import remove_tubes

    step = Steps(lambda m: log(f"{hemi} {m}"))
    header, tissue = _read_volumes(folder)
    tkr = header.get_vox2ras_tkr()
    to_voxel = np.linalg.inv(tkr)
    size = np.asarray(header.get_zooms()[:3], float)
    volume = geometry(header)
    surf = folder / "surf"

    def save(name, vertices, faces):
        nfs.write_geometry(str(surf / f"{hemi}.{name}"), vertices, faces, "ffs_surffast", volume)

    def beside(vertices, faces, structures):
        return held_near_subcortex(vertices, faces, tissue.labels, tkr, structures=structures)

    deep = SUBCORTICAL + NO_PIAL
    v, f = first_mesh(tissue, hemi, tkr, size)
    handles = (2 - euler_number(f, len(v))) // 2
    step("first mesh", f"{len(v)} vertices, {handles} handles")
    fixed = remove_handles(v, f, tissue.image, to_voxel, threads=threads)
    step("handles")
    bare = remove_tubes(fixed.vertices, fixed.faces, tissue.labels, to_voxel, threads=threads)
    step("arteries and optic nerve", f"{len(bare.tubes)} taken off")
    v = smooth_staircase(bare.vertices, bare.faces, float(size.min()))
    v = smoothed_start(v, bare.faces, 3, beside(v, bare.faces, deep))
    even = even_triangles(v, bare.faces)
    v, f = even.vertices, even.faces
    save("orig", v, f)
    step("even triangles", f"{len(v)} vertices")

    stats = BorderStats.measure(v, f, tissue.image, tkr)
    stats.write(surf / f"autodet.gw.stats.{hemi}.dat")
    white = place_surface(v, f, tissue.image, tkr, stats, WHITE, beside(v, f, SUBCORTICAL), device)
    white = smoothed_start(white, f, 3, beside(white, f, deep))
    save("white", white, f)
    step("white", f"{surface_faults(white, f)['crossing']} crossing triangles")
    held = beside(white, f, deep)
    pial = place_surface(white, f, tissue.image, tkr, stats, PIAL, held, device, white=white)
    save("pial", pial, f)
    step("pial", f"{surface_faults(pial, f)['crossing']} crossing triangles")

    inflated, depth = inflate(white, f)
    bend = mean_curvature(white, f)
    cortex = ~beside(white, f, SUBCORTICAL)
    save("inflated", inflated, f)
    for name, values in (
        ("sulc", depth),
        ("curv", bend),
        ("thickness", np.where(cortex, thickness(white, pial, f), 0)),
        ("area", vertex_areas(white, f)),
    ):
        nfs.write_morph_data(str(surf / f"{hemi}.{name}"), np.asarray(values, np.float32), len(f))
    ids = np.nonzero(cortex)[0]
    write_label(
        folder / "label" / f"{hemi}.cortex.label", ids, white[ids], np.zeros(len(ids)), folder.name
    )
    step("inflated, folding, thickness")
    sphere = to_sphere(white, f)
    save("sphere", sphere.vertices, f)
    step("sphere", f"{sphere.folded} folded triangles")
    if fsaverage is not None:
        registered, folded = onto_fsaverage(
            white, pial, f, sphere.vertices, depth, bend, cortex, fsaverage, hemi, device
        )
        save("sphere.reg", registered, f)
        step("alignment to fsaverage", f"{folded} folded triangles")


def onto_fsaverage(
    white, pial, faces, sphere, depth, bend, cortex, fsaverage: Path, hemi: str, device
) -> tuple[np.ndarray, int]:
    """The sphere turned and warped onto fsaverage's, and how many triangles it folds."""
    import nibabel.freesurfer as nfs

    from fastfuncstuff.surface import spherewarp
    from fastfuncstuff.surface.folding import turn_onto
    from fastfuncstuff.surface.icosphere import icosphere
    from fastfuncstuff.surface.remesh import sphere_lookup

    def there(name):
        return str(fsaverage / "surf" / f"{hemi}.{name}")

    target, target_faces = nfs.read_geometry(there("sphere.reg"))[:2]
    target, target_faces = np.asarray(target, float), np.asarray(target_faces, np.int64)
    in_cortex = np.zeros(len(target), bool)
    in_cortex[nfs.read_label(str(fsaverage / "label" / f"{hemi}.cortex.label"))] = True
    names = ["sulc", "curv"]
    maps = np.stack([nfs.read_morph_data(there(f"avg_{n}")) for n in names], 1)
    coarse, fine = icosphere(6), icosphere(7)
    look = sphere_lookup(target, target_faces, coarse.vertices[: coarse.n_vertices(6)])
    template = spherewarp.TemplateData(
        names,
        look.interpolate(maps).astype(np.float32),
        None,
        look.nearest(in_cortex).astype(bool),
        6,
    )
    turn = turn_onto(white, sphere, nfs.read_geometry(there("white_avg"))[0], target)
    start = sphere @ turn.T
    start /= np.linalg.norm(start, axis=1, keepdims=True)
    look = sphere_lookup(start, faces, fine.vertices[: fine.n_vertices(7)])
    moving = spherewarp.MovingData(
        names,
        look.interpolate(np.stack([depth, bend], 1)).astype(np.float32),
        look.nearest(cortex).astype(bool),
        look.interpolate((white + pial) / 2).astype(np.float32),
        7,
    )
    warp = spherewarp.register(template, moving, rotation_search=True, device=device, verbose=False)
    out = spherewarp.apply_to_points(warp, start, "inverse")
    a, b, c = out[faces].transpose(1, 0, 2)
    folded = int((~(np.einsum("ij,ij->i", a, np.cross(b - a, c - a)) > 0)).sum())
    return 100 * out, folded
