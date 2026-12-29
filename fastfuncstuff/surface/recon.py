"""One head's scans to a folder of surfaces laid out as FreeSurfer lays out a subject.

Every step lives in its own module; this one puts them in order, writes the files and
keeps the time. Files use FreeSurfer's formats and names, so its viewer and every tool
that reads a subject folder can open them. ``mri/orig.mgz`` is the input with its axes
reordered and its voxels untouched: surfaces lie where the input scan lies.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fastfuncstuff.surface.reel import Reel

Log = Callable[[str], None]

#: Edge length of the final mesh. Placement smooths over counted neighbours, set on meshes
#: like FreeSurfer's: at half this triangle area the pial stops short on thick cortex, and
#: median thickness fell from 2.34 to 2.14 mm (FreeSurfer 2.37).
EDGE_MM = 0.87

#: Mean squared difference of the folds from fsaverage's after alignment, in SDs squared.
#: 0.52-0.69 where 81-94% of region labels agree with FreeSurfer's, in no clear order: some
#: brains fold unlike the average. 0.83-0.88 where the alignment failed, at 67-74%. Folded
#: triangles do not tell a failure.
SQUARINGS = 2  # labels on eight sides: 91.30% with 2, 91.28% with 3 and 4
POOR_MATCH = 0.75

#: Scans beside the T1 that show dura dark, by the names :mod:`~fastfuncstuff.surface.scans` gives
#: them, and their files in ``mri/``. On its voxels, as measured.
SHOW_DURA = {"T2": "T2.mgz", "inv2": "inv2.mgz"}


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


def step_between(values: np.ndarray) -> float:
    """The step all brightness values are whole multiples of apart, 0 if there is none.

    Many programs store as floating point what they read as whole numbers, so the file's
    type does not tell whether the scan needs the dither of ``quantisation_step``.
    """
    levels = np.unique(np.asarray(values, np.float64))
    if len(levels) < 2:
        return 0.0
    gaps = np.diff(levels)
    whole = np.round(gaps / gaps.min())
    if whole.sum() > 1e5:  # finer than 16-bit storage
        return 0.0
    step = float(gaps.sum() / whole.sum())
    off = (levels - levels[0]) / step - np.r_[0, np.cumsum(whole)]
    return step if np.abs(off).max() < 0.1 else 0.0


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


def prepare(t1, folder: Path, tpm, atlas, device, log: Log, others: dict | None = None) -> None:
    """Write the volumes every later step reads; ``others`` are more scans on the T1's voxels."""
    import nibabel as nib

    from fastfuncstuff.processing.presurf import quantisation_step
    from fastfuncstuff.surface.firstmesh import segment_t1

    step = Steps(log)
    orig = as_stored(t1)
    for sub in ("mri", "surf", "label", "scripts"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    data = np.asarray(orig.dataobj)
    size = np.asarray(orig.header.get_zooms()[:3])
    if size.max() > 1.5:
        log(f"warning: voxels of {size.max():.2f} mm are too coarse for good surfaces")
    dither = quantisation_step(t1.header) or step_between(data)
    tissue = segment_t1(
        data, orig.affine, tpm, atlas.dataobj, atlas.affine, device, dither, log=log
    )
    write_volumes(orig, tissue, folder)
    for name in SHOW_DURA.values():  # of an earlier run with other scans
        (folder / "mri" / name).unlink(missing_ok=True)
    for name, image in (others or {}).items():
        nib.save(as_stored(image), folder / "mri" / SHOW_DURA.get(name, f"{name}.mgz"))
    step("brain, tissue, labels", f"white {tissue.white:.4g}, gray {tissue.gray:.4g}")


def write_volumes(orig, tissue, folder: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import nibabel as nib

    # Brightness as FreeSurfer's volumes have it, white matter at 110, for the viewers.
    even = (tissue.image * (110 / tissue.white)).astype(np.float32)
    volumes = {
        "nu": even,
        "brainmask": np.where(tissue.brain, even, 0),
        "aseg.presurf": tissue.labels.astype(np.int32),
        "vessels": tissue.vessels.astype(np.uint8),
    }
    images = {name: nib.MGHImage(data, orig.affine) for name, data in volumes.items()}
    images["orig"] = orig

    def write(name: str) -> None:
        nib.save(images[name], folder / "mri" / f"{name}.mgz")

    with ThreadPoolExecutor(len(images)) as pool:  # nearly all of it is compression
        list(pool.map(write, images))
    gray = 110 * tissue.gray / tissue.white
    (folder / "scripts" / "tissue.dat").write_text(f"white 110\ngray {gray:.6f}\n")


def _read_volumes(folder: Path):
    import nibabel as nib

    from fastfuncstuff.surface.firstmesh import Tissue

    # With the skull: placement reads past the edge of a brain mask, which cuts cortex short.
    image = nib.load(folder / "mri" / "nu.mgz")
    brain = np.asarray(nib.load(folder / "mri" / "brainmask.mgz").dataobj) > 0  # ty: ignore
    assert isinstance(image, nib.MGHImage)
    labels = np.asarray(nib.load(folder / "mri" / "aseg.presurf.mgz").dataobj)  # ty: ignore
    vessels = np.asarray(nib.load(folder / "mri" / "vessels.mgz").dataobj) > 0  # ty: ignore
    level = dict(
        line.split() for line in (folder / "scripts" / "tissue.dat").read_text().splitlines()
    )
    data = np.asarray(image.dataobj, np.float32)
    return image.header, Tissue(
        data, brain, labels, float(level["white"]), float(level["gray"]), vessels
    )


@dataclass
class _Side:
    """What both halves of a hemisphere's work read and write."""

    folder: Path
    hemi: str

    def __post_init__(self):
        header, self.tissue = _read_volumes(self.folder)
        self.tkr = header.get_vox2ras_tkr()
        self.size = np.asarray(header.get_zooms()[:3], float)
        self.volume = geometry(header)
        self.brightness = self.folder / "surf" / f"autodet.gw.stats.{self.hemi}.dat"

    def path(self, name: str) -> str:
        return str(self.folder / "surf" / f"{self.hemi}.{name}")

    def save(self, name: str, vertices, faces) -> None:
        import nibabel.freesurfer as nfs

        nfs.write_geometry(self.path(name), vertices, faces, "ffs_surffast", self.volume)

    def beside(self, vertices, faces, structures) -> np.ndarray:
        from fastfuncstuff.surface.place import held_near_subcortex

        return held_near_subcortex(
            vertices, faces, self.tissue.labels, self.tkr, structures=structures
        )


def reconstruct_side(
    folder: Path,
    hemi: str,
    device,
    fsaverage: Path | None,
    threads: int,
    log: Log,
    mend: bool = False,
    film: bool = False,
) -> None:
    """All surfaces of one hemisphere, from the volumes in ``folder``.

    ``mend`` takes the pial surface back out of dura and sinus it ran into. ``film`` keeps
    states of the mesh on the way in ``scripts/?h.reel.npz``.
    """
    side = _Side(folder, hemi)
    reel = Reel() if film else None
    start_side(side, threads, log, reel)
    finish_side(side, device, fsaverage, log, mend, reel)
    if reel is not None:
        reel.write(reel_path(folder, hemi))


def reel_path(folder: Path, hemi: str) -> Path:
    return Path(folder) / "scripts" / f"{hemi}.reel.npz"


def start_side(side: _Side, threads: int, log: Log, reel: Reel | None = None) -> None:
    """The mesh the surfaces grow from, ``surf/?h.orig``."""
    from fastfuncstuff.surface.firstmesh import first_mesh
    from fastfuncstuff.surface.handles import euler_number, remove_handles, smooth_staircase
    from fastfuncstuff.surface.place import NO_PIAL, SUBCORTICAL, smoothed_start
    from fastfuncstuff.surface.retriangulate import even_triangles
    from fastfuncstuff.surface.tubes import remove_tubes

    hemi = side.hemi
    step = Steps(lambda m: log(f"{hemi} {m}"))
    tissue, to_voxel = side.tissue, np.linalg.inv(side.tkr)
    inner = np.where(tissue.brain, tissue.image, 0)
    v, f = first_mesh(tissue, hemi, side.tkr, side.size)
    handles = (2 - euler_number(f, len(v))) // 2
    step("first mesh", f"{len(v)} vertices, {handles} handles")
    if reel is not None:
        reel.show("first mesh", v, f)
    fixed = remove_handles(v, f, inner, to_voxel, threads=threads)
    step("handles")
    bare = remove_tubes(
        fixed.vertices, fixed.faces, tissue.labels, to_voxel, threads=threads, white=(2, 41)
    )
    step("arteries and optic nerve", f"{len(bare.tubes)} taken off")
    if reel is not None:
        reel.show("handles", fixed.vertices, fixed.faces)
        reel.show("arteries", bare.vertices, bare.faces)
    v = smooth_staircase(bare.vertices, bare.faces, float(side.size.min()))
    v = smoothed_start(v, bare.faces, 3, side.beside(v, bare.faces, SUBCORTICAL + NO_PIAL))
    even = even_triangles(v, bare.faces, edge_mm=EDGE_MM)
    side.save("orig", even.vertices, even.faces)
    if reel is not None:
        reel.show("even", even.vertices, even.faces)
    step("even triangles", f"{len(even.vertices)} vertices")


def mended_pial(side: _Side, white, pial, faces, cortex) -> tuple[np.ndarray, np.ndarray]:
    """``(pial, mm moved)`` with what ran out into dura brought back to where cortex ends."""
    import nibabel as nib

    from fastfuncstuff.surface.faults import dura_depth
    from fastfuncstuff.surface.mesh import MeshTopology
    from fastfuncstuff.surface.repair import pull_in

    def scan(name: str) -> np.ndarray:
        return np.asarray(nib.load(side.folder / "mri" / name).dataobj, np.float32)  # ty: ignore

    topo = MeshTopology.from_faces(faces, len(white))
    others = [n for n in SHOW_DURA.values() if (side.folder / "mri" / n).exists()]
    out_by = dura_depth(
        white,
        pial,
        topo,
        cortex,
        scan("orig.mgz"),
        side.tkr,
        others=[(scan(n), side.tkr) for n in others],
    )
    return pull_in(white, pial, topo, out_by)


def finish_side(
    side: _Side,
    device,
    fsaverage: Path | None,
    log: Log,
    mend: bool = False,
    reel: Reel | None = None,
) -> None:
    """Every other surface of one hemisphere, once its ``orig`` is there."""
    import nibabel.freesurfer as nfs

    from fastfuncstuff.io.freesurfer import write_label
    from fastfuncstuff.surface.agreement import gray_volume, surface_faults, thickness
    from fastfuncstuff.surface.cortex import CORTEX, cortex_vertices
    from fastfuncstuff.surface.firstmesh import WHITE_LABEL
    from fastfuncstuff.surface.folding import inflate, mean_curvature
    from fastfuncstuff.surface.mesh import vertex_areas
    from fastfuncstuff.surface.place import (
        NO_PIAL,
        PIAL,
        SUBCORTICAL,
        WHITE,
        BorderStats,
        even_white,
        place_surface,
        smoothed_start,
    )
    from fastfuncstuff.surface.sphere import to_sphere

    folder, hemi = side.folder, side.hemi
    step = Steps(lambda m: log(f"{hemi} {m}"))
    tkr, deep = side.tkr, SUBCORTICAL + NO_PIAL
    v, f = nfs.read_geometry(side.path("orig"))[:2]
    v, f = np.asarray(v, float), np.asarray(f, np.int64)
    image = even_white(v, f, side.tissue.image, tkr)
    stats = BorderStats.measure(v, f, image, tkr)
    near = side.beside(v, f, SUBCORTICAL)
    watch = reel.watch("white", f) if reel is not None else None
    white = place_surface(v, f, image, tkr, stats, WHITE, near, device, watch=watch)
    white = smoothed_start(white, f, 3, side.beside(white, f, deep))
    side.save("white", white, f)
    # The label of this side's own white matter outside its surface is a mistake of one of them.
    silent = 0, WHITE_LABEL[hemi]
    cortex = cortex_vertices(white, f, side.tissue.labels, tkr, CORTEX[hemi], silent=silent)
    ids = np.nonzero(cortex)[0]
    write_label(
        folder / "label" / f"{hemi}.cortex.label", ids, white[ids], np.zeros(len(ids)), folder.name
    )
    step("white, cortex label", f"{surface_faults(white, f)['crossing']} crossing triangles")
    held = side.beside(white, f, deep) | ~cortex
    stats = BorderStats.measure_for_pial(white, f, image, tkr)
    stats.write(side.brightness)
    watch = reel.watch("pial", f) if reel is not None else None
    pial = place_surface(white, f, image, tkr, stats, PIAL, held, device, white=white, watch=watch)
    side.save("pial", pial, f)
    step("pial", f"{surface_faults(pial, f)['crossing']} crossing triangles")
    # Before everything made from the pial: maps, tables, and the alignment, whose distortion is
    # counted halfway between the surfaces.
    for name in ("pial.unmended", "pial.moved"):
        Path(side.path(name)).unlink(missing_ok=True)
    if mend:
        side.save("pial.unmended", pial, f)
        pial, moved = mended_pial(side, white, pial, f, cortex)
        side.save("pial", pial, f)
        nfs.write_morph_data(side.path("pial.moved"), moved.astype(np.float32), len(f))
        area = vertex_areas(white, f)
        share = 100 * area[cortex & (moved > 0.3)].sum() / area[cortex].sum()
        step(
            "dura off the pial",
            f"{share:.1f}% of cortex, {surface_faults(pial, f)['crossing']} crossing triangles",
        )

    watch = reel.watch("inflated", f) if reel is not None else None
    inflated, depth = inflate(white, f, watch=watch)
    bend = mean_curvature(white, f)
    side.save("inflated", inflated, f)
    for name, values in (
        ("sulc", depth),
        ("curv", bend),
        ("thickness", np.where(cortex, thickness(white, pial, f), 0)),
        ("area", vertex_areas(white, f)),
        ("volume", np.where(cortex, gray_volume(white, pial, f), 0)),
    ):
        nfs.write_morph_data(side.path(name), np.asarray(values, np.float32), len(f))
    step("inflated and maps")
    # From the starting mesh, not the white: that is the same to the last bit in every run on
    # one device, and often between devices. Which vertex goes first when the mesh is thinned
    # hangs on the last bit, and another order gives another layout: 1e-5 mm on the white
    # moved the border of regions by 1 mm, and one small region's area by 24%.
    sphere = to_sphere(nfs.read_geometry(side.path("orig"))[0], f)
    side.save("sphere", sphere.vertices, f)
    step("sphere", f"{sphere.folded} folded triangles")
    if fsaverage is not None:
        registered, folded, mismatch = onto_fsaverage(
            white, pial, f, sphere.vertices, depth, bend, cortex, fsaverage, hemi, device
        )
        side.save("sphere.reg", registered, f)
        step("alignment to fsaverage", f"mismatch {mismatch:.2f}, {folded} folded triangles")
        if mismatch > POOR_MATCH:
            log(f"warning: {hemi} folds match fsaverage's poorly; check its region labels")
        maps = [nfs.read_morph_data(side.path(n)) for n in ("area", "volume", "thickness")]
        write_regions(folder, hemi, registered, cortex, maps, fsaverage)
        step("region labels and tables")


def write_regions(folder: Path, hemi: str, sphere, cortex, maps, fsaverage: Path) -> None:
    """fsaverage's region labels on this surface, and a table of each region's size."""
    import nibabel.freesurfer as nfs

    from fastfuncstuff.io.freesurfer import Annotation, read_annotation, write_annotation
    from fastfuncstuff.surface.regions import carry_labels, region_table, write_region_stats

    target = nfs.read_geometry(str(fsaverage / "surf" / f"{hemi}.sphere.reg"))[0]
    (folder / "stats").mkdir(exist_ok=True)
    for atlas in ("aparc", "aparc.a2009s"):
        source = fsaverage / "label" / f"{hemi}.{atlas}.annot"
        if not source.exists():
            continue
        there = read_annotation(source)
        labels = np.where(cortex, carry_labels(sphere, target, there.labels), -1)
        write_annotation(
            folder / "label" / f"{hemi}.{atlas}.annot",
            Annotation(labels, there.names, there.rgba),
        )
        table = region_table(labels, *maps)
        write_region_stats(
            folder / "stats" / f"{hemi}.{atlas}.stats", table, there.names, hemi, atlas
        )


def _aligned(template, moving, device):
    """``spherewarp.register`` with its default levels, the first three on a coarser grid.

    Those compare folds smoothed over 6 mm and more, for which the full grid is a waste: on
    a CPU they take most of the time. Distortion still counts from the turned sphere, not
    from what the first levels made of it.
    """
    from dataclasses import replace

    from fastfuncstuff.surface import spherewarp
    from fastfuncstuff.surface.icosphere import icosphere

    fine, coarse = template.grid_level, template.grid_level - 1
    grid = icosphere(fine)
    n, m = grid.n_vertices(coarse), icosphere(moving.grid_level).n_vertices(moving.grid_level - 1)
    first = spherewarp.register(
        replace(template, mean=template.mean[:n], mask=template.mask[:n], grid_level=coarse),
        replace(
            moving,
            data=moving.data[:m],
            mask=moving.mask[:m],
            anat=moving.anat[:m],
            grid_level=moving.grid_level - 1,
        ),
        levels=spherewarp.DEFAULT_LEVELS[:3],
        rotation_search=True,
        squarings=SQUARINGS,
        device=device,
        verbose=False,
    )
    corners, share = (np.asarray(x) for x in grid.upsample_weights(coarse, fine))

    def finer(x):
        x = (x[corners] * share[..., None]).sum(1)
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)

    return spherewarp.register(
        template,
        moving,
        levels=spherewarp.DEFAULT_LEVELS[3:],
        start=finer(first.forward),
        start_inverse=finer(first.inverse),
        strain_reference=finer(first.start),
        squarings=SQUARINGS,
        device=device,
        verbose=False,
    )


def onto_fsaverage(
    white, pial, faces, sphere, depth, bend, cortex, fsaverage: Path, hemi: str, device
) -> tuple[np.ndarray, int, float]:
    """The sphere warped onto fsaverage's, triangles still folded, and the folds' mismatch."""
    import nibabel as nib
    import nibabel.freesurfer as nfs

    from fastfuncstuff.surface import spherewarp
    from fastfuncstuff.surface.folding import turn_onto
    from fastfuncstuff.surface.icosphere import icosphere
    from fastfuncstuff.surface.mesh import vertex_areas
    from fastfuncstuff.surface.remesh import sphere_lookup
    from fastfuncstuff.surface.sphere import match_density, unfold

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
    usual = np.asarray(nib.MGHImage.from_filename(there("white.avg.area.mgh")).dataobj).ravel()
    start = match_density(start, vertex_areas(white, faces), target, usual)
    look = sphere_lookup(start, faces, fine.vertices[: fine.n_vertices(7)])
    moving = spherewarp.MovingData(
        names,
        look.interpolate(np.stack([depth, bend], 1)).astype(np.float32),
        look.nearest(cortex).astype(bool),
        look.interpolate((white + pial) / 2).astype(np.float32),
        7,
    )
    warp = _aligned(template, moving, device)
    out = spherewarp.apply_to_points(warp, start, "inverse")
    # The warp lives on a grid coarser than a sub-millimetre mesh, and folds a few triangles.
    return *unfold(100 * out, faces), float(warp.history[-1]["data_after"])
