"""Mending a finished pial surface where :mod:`~fastfuncstuff.surface.faults` says it lies too far out.

Only the faulty patches move, along the line from each pial vertex to
its white one, and in short steps that let neither surface cut the other or itself. Every other
vertex and all vertex numbers stay, so whatever was mapped onto the mesh still fits it.
"""

from __future__ import annotations

import shutil
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.freesurfer import (
    read_annot,
    read_geometry,
    read_label,
    read_morph_data,
    write_morph_data,
)
from scipy import ndimage, sparse

from fastfuncstuff.external import (
    ExternalToolError,
    run_autoflatten,
    update_freesurfer_tables,
)
from fastfuncstuff.io.freesurfer import write_surface_like
from fastfuncstuff.surface.crossing import CrossingGuard
from fastfuncstuff.surface.fault_figure import Place, draw_places
from fastfuncstuff.surface.faults import Fault, find_faults, thickness
from fastfuncstuff.surface.mesh import MeshTopology
from fastfuncstuff.surface.pial_files import update_maps, update_volumes

_STEP_MM = 0.25  # a step no longer than a short edge leaves little for the crossing check to undo
_KEEP = 0.3  # share of the way from white to pial that is never given up
_STILL_MM = 0.02
_FAIRING = 3  # halves the worst ripples, and moves the surface by 0.1 mm in the middle
_FREE_MM = 0.5  # moved by this much, a vertex takes part in that fully
_THICKEST_MM = 5.0  # where FreeSurfer cuts its thickness maps off
#: aseg labels that no pial surface may lie in: cerebellum, brainstem, and the other hemisphere.
_OTHERS = (7, 8, 46, 47, 16)
_OTHER_SIDE = {"lh": (41, 42), "rh": (2, 3)}
BEFORE = "unmended"

_NOTE = """\
The pial surfaces in this copy are mended, and these files brought along with them, as far as the
subject had them:
{done}
Still from the old pial surface: ?h.w-g.pct.mgh, and whatever other programs have made from it.
"""


@dataclass
class FinishedSide:
    """One hemisphere of a finished subject, its surfaces in scanner mm."""

    white: np.ndarray
    pial: np.ndarray
    topo: MeshTopology
    cortex: np.ndarray
    scan: np.ndarray
    affine: np.ndarray
    to_scanner: np.ndarray  # from the frame of the surface files
    regions: np.ndarray | None  # Desikan-Killiany name per vertex
    beyond: np.ndarray | None  # voxels of other tissue


def read_side(subject: str | Path, hemi: str) -> FinishedSide:
    subject = Path(subject)
    head = nib.load(subject / "mri" / "orig.mgz")
    to_scanner = head.header.get_vox2ras() @ np.linalg.inv(head.header.get_vox2ras_tkr())
    surfaces = []
    for name in ("white", "pial"):
        v, faces = read_geometry(subject / "surf" / f"{hemi}.{name}")
        surfaces.append(v @ to_scanner[:3, :3].T + to_scanner[:3, 3])
    n = len(surfaces[0])
    cortex = np.zeros(n, bool)
    labelled = read_label(subject / "label" / f"{hemi}.cortex.label")
    if labelled.max() >= n or len(surfaces[1]) != n:
        raise ValueError(
            f"{subject}: the {hemi} white, pial and cortex.label files are of different runs: "
            f"{n} and {len(surfaces[1])} vertices, labels up to number {labelled.max()}"
        )
    cortex[labelled] = True
    regions = beyond = None
    if (annot := subject / "label" / f"{hemi}.aparc.annot").exists():
        of, _, names = read_annot(annot)
        # -1, a vertex without a region, picks the name added at the end.
        regions = np.array([x.decode() for x in names] + ["unknown"])[of]
    if (aseg := subject / "mri" / "aseg.presurf.mgz").exists():
        labels = np.asarray(nib.load(aseg).dataobj).astype(int)
        beyond = np.isin(labels, _OTHER_SIDE[hemi] + _OTHERS)
    return FinishedSide(
        *surfaces,
        MeshTopology.from_faces(faces.astype(np.int64), n),
        cortex,
        np.asarray(head.dataobj, np.float32),
        head.affine,
        to_scanner,
        regions,
        beyond,
    )


def inward(faults: Sequence[Fault], n: int, doubtful: bool = False) -> np.ndarray:
    """What the ``pial_out`` places among ``faults`` ask of ``n`` vertices, mm towards the white surface.

    Only as far as the scan shows plainly, unless ``doubtful`` asks for the likely part as well.
    """
    want = np.zeros(n)
    for f in faults:
        if f.kind == "pial_out":
            want[f.vertices] = np.maximum(-f.move, 0) * (1 if doubtful else f.certain)
    return want


def pull_in(
    white: np.ndarray, pial: np.ndarray, topo: MeshTopology, want: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(new pial, mm moved per vertex)`` with each vertex ``want`` mm nearer to its white one."""
    along = white - pial
    length = np.linalg.norm(along, axis=1)
    want = np.minimum(want, (1 - _KEEP) * length)
    want = np.where(want < _STILL_MM, 0, want)
    if not want.any():
        return pial.copy(), np.zeros(len(pial))
    n = len(pial)
    # Both surfaces as one mesh, the white part of it standing still, and what is far from a patch.
    near = topo.adjacency().astype(np.float64)
    near = sparse.diags(1 / np.maximum(np.asarray(near.sum(1)).ravel(), 1)) @ near
    may = np.r_[want > 0, np.zeros(len(white), bool)]
    guard = CrossingGuard(np.concatenate([topo.faces, topo.faces + n]), may)
    at = np.concatenate([pial, white]).astype(np.float64)
    way = along / np.maximum(length, 1e-6)[:, None]
    steps = int(np.ceil(want.max() / _STEP_MM))

    def moved_by(step):
        both = np.zeros_like(at)
        both[:n] = step
        return guard.move(at, both)[0]

    for _ in range(steps):
        at = moved_by(way * (want / steps)[:, None])
    # What moved kept the ripples of the dura it lay on. Alternating signs flatten those without
    # shrinking the gyrus (Taubin 1995); what did not move stays where it was.
    free = np.clip(np.linalg.norm(at[:n] - pial, axis=1) / _FREE_MM, 0, 1)[:, None]
    for share in (0.5, -0.53) * _FAIRING:
        at = moved_by(share * free * (near @ at[:n] - at[:n]))
    # The guard rounds every position as a file does; what nobody moved stays the same exactly.
    new = np.where(want[:, None] > 0, at[:n], pial)
    return new, np.linalg.norm(new - pial, axis=1)


_HEAD = "hemi\trank\tkind\tregion\tmm_off\tmm3\tmm_mended\tx\ty\tz\tvertex"


def _edges(scan: np.ndarray, affine: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Rank of the edge strength at ``points``, fat and vessels cut off."""
    top = np.percentile(scan[scan > 0], 98)
    voxel = np.linalg.norm(affine[:3, :3], axis=0)
    strength = ndimage.gaussian_gradient_magnitude(np.minimum(scan, top), 1 / voxel)
    inv = np.linalg.inv(affine)

    def at(q):
        ijk = q @ inv[:3, :3].T + inv[:3, 3]
        return ndimage.map_coordinates(strength, np.moveaxis(ijk, -1, 0), order=1)

    return at(points).argsort(-1).argsort(-1).astype(np.float64)


def off_by(side: FinishedSide, scan: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """How far (mm) to shift a second scan so that its edges fall best on the subject's, 0 if lined up.

    Tried is 1.5 mm each way along each axis, so more than about 0.75 mm off is noticed. Of a scan
    that is off, one side of the head would be taken for dura.
    """
    rng = np.random.default_rng(0)
    at = side.pial[rng.integers(0, len(side.pial), 20000)] + rng.normal(0, 2.5, (20000, 3))
    ways = np.concatenate([np.zeros((1, 3)), 1.5 * np.eye(3), -1.5 * np.eye(3)])
    own = _edges(side.scan, side.affine, at)
    # Moving the scan one way is reading it the other way.
    other = _edges(scan, affine, at[None] - ways[:, None])
    return ways[np.argmax([np.corrcoef(own, o)[0, 1] for o in other])]


def _find(
    source: Path, hemi: str, inv2: str | Path | None = None
) -> tuple[FinishedSide, list[Fault]]:
    side = read_side(source, hemi)
    others = []
    if inv2 is not None:
        image = nib.load(inv2)
        values = np.squeeze(np.asarray(image.dataobj, np.float32))
        if values.ndim != 3:
            raise ValueError(f"{inv2} is not one 3-D scan: its shape is {values.shape}")
        if (off := off_by(side, values, image.affine)).any():
            raise ValueError(
                f"{inv2} does not lie on the subject's own scan: shifted by {off.tolist()} mm "
                "it fits better. Line it up first."
            )
        others.append((values, image.affine))
    return side, find_faults(
        side.white,
        side.pial,
        side.topo,
        side.cortex,
        side.scan,
        side.affine,
        side.regions,
        beyond=side.beyond,
        others=others,
    )


def _rows(side: FinishedSide, faults: Sequence[Fault], hemi: str, moved: np.ndarray) -> list[str]:
    rows = []
    for rank, f in enumerate(faults, 1):
        region = "unknown"
        if side.regions is not None:
            names, count = np.unique(side.regions[f.vertices], return_counts=True)
            region = names[count.argmax()]
        middle = (side.white + side.pial)[f.vertices] / 2
        nearest = f.vertices[np.linalg.norm(middle - f.centre, axis=1).argmin()]
        mended = moved[f.vertices].max() if f.kind == "pial_out" else 0.0
        x, y, z = f.centre
        rows.append(
            f"{hemi}\t{rank}\t{f.kind}\t{region}\t{f.mm:.2f}\t{f.volume:.0f}\t{mended:.2f}"
            f"\t{x:.1f}\t{y:.1f}\t{z:.1f}\t{nearest}"
        )
    return rows


def _list_side(source: Path, hemi: str, inv2: str | Path | None = None) -> list[str]:
    side, faults = _find(source, hemi, inv2)
    return _rows(side, faults, hemi, np.zeros(len(side.pial)))


def list_faults(
    source: str | Path,
    listed: str | Path,
    hemis: Sequence[str] = ("lh", "rh"),
    workers: int = 2,
    inv2: str | Path | None = None,
) -> Path:
    """Write only the list that :func:`mend_subject` leaves in its copy, mending nothing."""
    listed = Path(listed)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(_list_side, Path(source).resolve(), h, inv2) for h in hemis]
        rows = [row for job in jobs for row in job.result()]
    listed.write_text("\n".join([_HEAD, *rows]) + "\n")
    return listed


def draw_faults(
    listed: str | Path, source: str | Path, picture: str | Path, count: int = 10
) -> Path | None:
    """The ``count`` largest places of a list as pictures, mended ones with both pial surfaces.

    ``source`` is the subject or its mended copy; None when the list is empty.
    """
    source, sides, places = Path(source), {}, []
    rows = [line.split("\t") for line in Path(listed).read_text().splitlines()[1:]]
    for row in sorted(rows, key=lambda r: -float(r[5]))[:count]:
        hemi, rank, kind, region, mm, _, mended = row[:7]
        if hemi not in sides:
            side, was = read_side(source, hemi), None
            if (path := source / "surf" / f"{hemi}.pial.{BEFORE}").exists():
                was = read_geometry(path)[0] @ side.to_scanner[:3, :3].T + side.to_scanner[:3, 3]
            sides[hemi] = side, was
        side, was = sides[hemi]
        done = f"moved {mended} mm" if float(mended) > 0 else "only listed"
        places.append(
            Place(
                f"{hemi} {rank} {region}, {kind} {mm} mm, {done}",
                int(row[10]),
                side.white,
                side.pial if was is None else was,
                side.topo,
                None if was is None else side.pial,
            )
        )
    if not places:
        return None
    side = next(iter(sides.values()))[0]
    draw_places(places, side.scan, side.affine, picture)
    return Path(picture)


def _mend_side(source: Path, out: Path, hemi: str, doubtful: bool, inv2: str | Path | None = None):
    """``(rows of the list, files written, sides for the volumes)``"""
    side, faults = _find(source, hemi, inv2)
    want = inward(faults, len(side.pial), doubtful)
    pial, moved = pull_in(side.white, side.pial, side.topo, want)
    surf = out / "surf"
    # FreeSurfer 8 makes ?h.pial a link to ?h.pial.T1: writing through it would change that file.
    for name in ("pial", "thickness"):
        (surf / f"{hemi}.{name}").rename(surf / f"{hemi}.{name}.{BEFORE}")
    old = read_geometry(surf / f"{hemi}.pial.{BEFORE}")[0]
    # As a displacement, so that a vertex nobody moved stays the same to the last bit.
    back = np.linalg.inv(side.to_scanner[:3, :3])
    new = old + (pial - side.pial) @ back.T
    write_surface_like(surf / f"{hemi}.pial", surf / f"{hemi}.pial.{BEFORE}", new)
    # The file is cut off, so its change must be the change of cut-off values.
    now, then = (np.minimum(thickness(side.white, p), _THICKEST_MM) for p in (pial, side.pial))
    was = read_morph_data(surf / f"{hemi}.thickness.{BEFORE}")
    faces = len(side.topo.faces)
    write_morph_data(surf / f"{hemi}.thickness", np.maximum(was + now - then, 0), faces)
    write_morph_data(surf / f"{hemi}.pial.moved", moved, faces)
    white = read_geometry(surf / f"{hemi}.white")[0]
    done = [f"{hemi}.pial", f"{hemi}.thickness"]
    done += update_maps(out, hemi, white, old, new, side.topo)
    return _rows(side, faults, hemi, moved), done, (hemi, side.pial, pial, side.topo.faces)


def _tables(out: Path, hemis: Sequence[str], workers: int, whole_brain: bool) -> str:
    """A line for the note; without FreeSurfer the old tables stay, and it says so."""
    if not (out / "stats").is_dir():
        return ""
    try:
        done = update_freesurfer_tables(out, hemis, 2 * workers, whole_brain)
    except ExternalToolError as problem:
        warnings.warn(f"stats/ is still from the old pial surface: {problem}", stacklevel=3)
        return "\nStill from the old pial surface as well: the tables in stats/.\n"
    said = "\nCounted again by FreeSurfer, in stats/: " + ", ".join(done) + "\n" if done else ""
    if not whole_brain:
        said += "Still from the old pial surface as well: aseg.stats and wmparc.stats.\n"
    return said


def _flatten(out: Path, hemis: Sequence[str], workers: int) -> str:
    """A line for the note; a flat map that fails is no reason to lose the mended subject."""
    try:
        maps = run_autoflatten(out, hemis, threads=4 * workers, verb=0)
    except ExternalToolError as problem:
        warnings.warn(f"no flat maps: {problem}", stacklevel=3)
        return f"\nNo flat maps: {str(problem).splitlines()[0]}\n"
    return "\nFlat maps by autoflatten, from the mended surface: " + ", ".join(maps) + "\n"


def mend_subject(
    source: str | Path,
    out: str | Path,
    hemis: Sequence[str] = ("lh", "rh"),
    workers: int = 2,
    doubtful: bool = False,
    flatten: bool = False,
    whole_brain_tables: bool = True,
    inv2: str | Path | None = None,
) -> Path:
    """Copy a finished subject to ``out`` with its pial surfaces mended; ``source`` is only read.

    The copy keeps the old files as ``?h.pial.unmended`` and ``?h.thickness.unmended``, and gains
    ``?h.pial.moved`` (mm per vertex) and ``faults.tsv``, the places found with those with the most
    tissue wrong first. What FreeSurfer made from the pial surface, maps, ribbon and label volumes,
    follows it; ``MENDED.txt`` names what does and what does not. A place with 0 under
    ``mm_mended`` is only listed: another kind of fault, or dura that is likely but not plain,
    which ``doubtful`` moves too. Returns the path of that list.

    ``inv2`` is the second inversion of the MP2RAGE the subject was made from. Dura is dark in it,
    so more of it is certain, and less that only looks like dura is moved.

    ``flatten`` adds flat maps with autoflatten, which took 12 minutes a side where the rest took
    40 s in all. Maps the subject has stay good: they are laid out by vertex number. Without
    ``whole_brain_tables``, aseg.stats and wmparc.stats stay old: FreeSurfer needs a minute or two.
    """
    source, out = Path(source).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"{out} exists; a mended subject is always a new copy")
    if source in out.parents:
        raise ValueError(f"{out} lies inside the subject it would be a copy of")
    shutil.copytree(source, out, symlinks=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(_mend_side, source, out, h, doubtful, inv2) for h in hemis]
        sides = [job.result() for job in jobs]
    rows = [row for side in sides for row in side[0]]
    done = [name for side in sides for name in side[1]]
    done += update_volumes(out, [side[2] for side in sides])
    more = _tables(out, hemis, workers, whole_brain_tables) + (
        _flatten(out, hemis, workers) if flatten else ""
    )
    listed = out / "faults.tsv"
    listed.write_text("\n".join([_HEAD, *rows]) + "\n")
    (out / "MENDED.txt").write_text(_NOTE.format(done="  " + "\n  ".join(done)) + more)
    return listed


__all__ = [
    "BEFORE",
    "FinishedSide",
    "draw_faults",
    "inward",
    "list_faults",
    "mend_subject",
    "off_by",
    "pull_in",
    "read_side",
]
