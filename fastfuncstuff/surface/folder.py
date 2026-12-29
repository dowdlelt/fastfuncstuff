"""The rest of a FreeSurfer-like folder, once both surfaces of each side are there.

Everything is worked out from what the folder already holds, so this also completes a
folder whose pial was changed afterwards. What each file means was read from finished
folders: the volume measures below give the numbers in their tables to the last digit.
"""

from __future__ import annotations

import os
import subprocess
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fastfuncstuff.io.freesurfer import NOT_A_REGION
from fastfuncstuff.surface.cortex import CORTEX
from fastfuncstuff.surface.firstmesh import CALLOSUM, WHITE_LABEL

__all__ = ["complete_folder", "corrected_labels", "ribbon_labels", "to_mni305", "volume_measures"]

Log = Callable[[str], None]

HEMIS = ("lh", "rh")
#: Added to a region's place in the atlas's own list: cortex, and the white matter under it.
FIRST = {
    "aparc": {"lh": 1000, "rh": 2000},
    "aparc.a2009s": {"lh": 11100, "rh": 12100},
    "aparc.DKTatlas": {"lh": 1000, "rh": 2000},
}
UNDER = {"lh": 3000, "rh": 4000}
DEEP_WHITE = {"lh": 5001, "rh": 5002}
FILLED_WITH = {"lh": 255, "rh": 127}
#: Cortex beats these where a voxel's centre lies between the surfaces. Deep structures stay.
GIVES_WAY = (0, 2, 3, 41, 42, 7, 8, 46, 47, 24, 30, 62, 77, 78, 79, 80, 81, 82, 85)
#: Dark spots in white matter. The labels come from an average brain, which cannot know
#: where this one has them: up to 1400 mm^3 were marked in people with none. Not reported.
DARK_SPOTS = (77, 78, 79, 80, 81, 82)
BRAINSTEM, CEREBELLUM = (16,), (7, 8, 46, 47)
LATERAL_VENTRICLES = (4, 5, 31, 43, 44, 63)
ALL_FLUID = (*LATERAL_VENTRICLES, 14, 15, 24, 72)
DEEP_GRAY = (9, 10, 11, 12, 13, 17, 18, 26, 28, 48, 49, 50, 51, 52, 53, 54, 58, 60)
CEREBELLAR_CORTEX = (8, 47)
#: Moves without crossings run in compiled threads of their own. Numba's only thread layer on
#: a Mac stops the program when two of ours enter it at once.
_ONE_AT_A_TIME = threading.Lock()
#: mm^3. Head size is this over the determinant of the transform to MNI305 space
#: (Buckner et al. 2004); every finished folder's table and transform multiply to it.
MNI305_HEAD = 1948106.0


def ribbon_labels(inside_white: dict, inside_pial: dict) -> np.ndarray:
    """2 and 41 inside the white surfaces, 3 and 42 between white and pial, else 0.

    Both arguments map ``lh`` and ``rh``, or one of them, to bool volumes.
    """
    out = np.zeros(next(iter(inside_white.values())).shape, np.uint8)
    for h in inside_white:
        out[inside_pial[h] & (out == 0)] = CORTEX[h][0]
    for h in inside_white:  # after both cortices: a white surface is the surer of the two
        out[inside_white[h]] = WHITE_LABEL[h]
    return out


def corrected_labels(labels: np.ndarray, ribbon: np.ndarray, hemis: Iterable[str]) -> np.ndarray:
    """``aseg``: the segmentation with cortex and white matter as the surfaces have them.

    A side without surfaces keeps its segmentation.
    """
    out = np.asarray(labels).astype(np.int32)
    give = np.isin(out, GIVES_WAY)
    for h in hemis:
        cortex, white = CORTEX[h][0], WHITE_LABEL[h]
        out[np.isin(labels, (cortex, white)) & (ribbon == 0)] = 0
        out[give & (ribbon == cortex)] = cortex
        out[give & (ribbon == white)] = white
    return _callosum_in_five(out)


def _callosum_in_five(labels: np.ndarray) -> np.ndarray:
    """251 (back) to 255 (front): five stretches of equal length along the callosum."""
    at = np.argwhere(np.isin(labels, CALLOSUM))
    if len(at) < 5:
        return labels
    # The third axis points to the front; the long axis lies in the plane of the last two.
    x = at[:, 1:] - at[:, 1:].mean(0)
    axis = np.linalg.eigh(x.T @ x)[1][:, -1]
    along = x @ (axis * np.sign(axis[1]))
    share = (along - along.min()) / max(np.ptp(along), 1e-9)
    labels[tuple(at.T)] = CALLOSUM[0] + np.minimum((5 * share).astype(int), 4)
    return labels


def to_mni305(points: np.ndarray, average: np.ndarray) -> np.ndarray:
    """(4, 4) affine that best takes ``points`` to the average brain's, pair by pair."""
    x = np.c_[np.asarray(points, np.float64), np.ones(len(points))]
    out = np.eye(4)
    out[:3] = np.linalg.lstsq(x, np.asarray(average, np.float64), rcond=None)[0].T
    return out


def to_mni305_from_one_side(points: np.ndarray, average: np.ndarray) -> np.ndarray:
    """:func:`to_mni305` for one hemisphere, which alone says little about the other half.

    Its mirror image stands in. The average brain's midplane is x = 0; where this brain's
    lies follows from the fit, so both are found in turns, from a turn, shift and one scale.
    """
    x, y = np.asarray(points, np.float64), np.asarray(average, np.float64)
    x0, y0 = x.mean(0), y.mean(0)
    u, s, vt = np.linalg.svd((y - y0).T @ (x - x0))
    turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    fit = np.eye(4)
    fit[:3, :3] = turn * s.sum() / ((x - x0) ** 2).sum()
    fit[:3, 3] = y0 - fit[:3, :3] @ x0
    flip = np.diag([-1.0, 1, 1, 1])
    for _ in range(3):
        across = np.linalg.inv(fit) @ flip @ fit
        other = x @ across[:3, :3].T + across[:3, 3]
        fit = to_mni305(np.r_[x, other], np.r_[y, y * [-1, 1, 1]])
    return fit


def volume_measures(
    aseg: np.ndarray,
    voxel_mm3: float,
    cortex_mm3: dict[str, float],
    mask_mm3: float,
    head_mm3: float | None = None,
) -> list[tuple[str, str, str, float]]:
    """The whole-brain measures of ``aseg.stats``: (name, field, description, mm^3)."""
    ids, counts = np.unique(aseg, return_counts=True)
    size = dict(zip(ids.tolist(), (counts * voxel_mm3).tolist(), strict=True))

    def total(*which):
        return sum(size.get(i, 0.0) for i in which)

    brain = sum(v for k, v in size.items() if k) - total(*BRAINSTEM)
    above, fluid = brain - total(*CEREBELLUM), total(*ALL_FLUID)
    middle = total(*CALLOSUM) / 2
    white = {h: total(WHITE_LABEL[h]) + middle for h in HEMIS}
    cortex = {h: cortex_mm3.get(h, total(CORTEX[h][0])) for h in HEMIS}
    both, deep = sum(cortex.values()), total(*DEEP_GRAY)
    side = {"lh": "Left", "rh": "Right"}
    out = [
        ("BrainSeg", "BrainSegVol", "Brain Segmentation Volume", brain),
        ("BrainSegNotVent", "BrainSegVolNotVent",
         "Brain Segmentation Volume Without Ventricles", brain - fluid),
        ("VentricleChoroidVol", "VentricleChoroidVol",
         "Volume of ventricles and choroid plexus", total(*LATERAL_VENTRICLES)),
        *((f"{h}Cortex", f"{h}CortexVol",
           f"{side[h]} hemisphere cortical gray matter volume", cortex[h]) for h in HEMIS),
        ("Cortex", "CortexVol", "Total cortical gray matter volume", both),
        *((f"{h}CerebralWhiteMatter", f"{h}CerebralWhiteMatterVol",
           f"{side[h]} hemisphere cerebral white matter volume", white[h]) for h in HEMIS),
        ("CerebralWhiteMatter", "CerebralWhiteMatterVol",
         "Total cerebral white matter volume", sum(white.values())),
        ("SubCortGray", "SubCortGrayVol", "Subcortical gray matter volume", deep),
        ("TotalGray", "TotalGrayVol", "Total gray matter volume",
         both + deep + total(*CEREBELLAR_CORTEX)),
        ("SupraTentorial", "SupraTentorialVol", "Supratentorial volume", above),
        ("SupraTentorialNotVent", "SupraTentorialVolNotVent", "Supratentorial volume",
         above - fluid),
        ("Mask", "MaskVol", "Mask Volume", mask_mm3),
        # The next two FreeSurfer's programs look for by name; here they are the same thing.
        ("SupraTentorialNotVentVox", "SupraTentorialVolNotVentVox",
         "Supratentorial volume voxel count", above - fluid),
        ("BrainSegNotVentSurf", "BrainSegVolNotVentSurf",
         "Brain Segmentation Volume Without Ventricles from Surf", brain - fluid),
    ]  # fmt: skip
    if head_mm3:
        name = "EstimatedTotalIntraCranialVol"
        out.append((name, "eTIV", "Estimated Total Intracranial Volume", head_mm3))
    return out


def _segment_table(labels, image, voxel_mm3: float, names: dict[int, str], empty: bool) -> list:
    """Rows of ``aseg.stats``: number, voxels, mm^3, name, then mean, SD, min, max, range."""
    at = np.flatnonzero(labels)
    ids, inverse = np.unique(labels.ravel()[at], return_inverse=True)
    values = image.ravel()[at].astype(np.float64)
    n = np.bincount(inverse, minlength=len(ids))
    mean = np.bincount(inverse, values, len(ids)) / np.maximum(n, 1)
    spread = np.sqrt(np.bincount(inverse, (values - mean[inverse]) ** 2) / np.maximum(n - 1, 1))
    low, high = np.full(len(ids), np.inf), np.full(len(ids), -np.inf)
    np.minimum.at(low, inverse, values)
    np.maximum.at(high, inverse, values)
    found = {int(k): i for i, k in enumerate(ids)}
    rows = []
    for k, name in names.items():
        i = found.get(k)
        if i is not None:
            rows.append((k, int(n[i]), n[i] * voxel_mm3, name, mean[i], spread[i], low[i],
                         high[i], high[i] - low[i]))  # fmt: skip
        elif empty:
            rows.append((k, 0, 0.0, name, 0.0, 0.0, 0.0, 0.0, 0.0))
    return rows


def _measure_lines(measures) -> list[str]:
    return [f"# Measure {a}, {b}, {c}, {v:.6f}, mm^3" for a, b, c, v in measures]


def _write_segment_stats(path: Path, subject: str, seg: str, rows, measures, voxel_mm3) -> None:
    columns = "Index SegId NVoxels Volume_mm3 StructName normMean normStdDev normMin normMax"
    lines = [
        "# Title Segmentation Statistics",
        "#",
        "# generating_program ffs_surffast",
        "# anatomy_type volume",
        f"# subjectname {subject}",
        *_measure_lines(measures),
        f"# SegVolFile mri/{seg}.mgz",
        "# InVolFile  mri/norm.mgz",
        f"# VoxelVolume_mm3 {voxel_mm3:g}",
        f"# NRows {len(rows)}",
        "# NTableCols 10",
        f"# ColHeaders  {columns} normRange",
    ]
    for i, (k, n, mm3, name, *values) in enumerate(rows, 1):
        numbers = " ".join(f"{v:10.4f}" for v in values)
        lines.append(f"{i:3d} {k:4d} {n:9d} {mm3:11.1f}  {name:<32s} {numbers}")
    path.write_text("\n".join(lines) + "\n")


def _names(home: Path | None, table: str, used: np.ndarray, keep) -> dict[int, str]:
    """Structure names from FreeSurfer's own list for this table, else for what is there."""
    from fastfuncstuff.io.freesurfer import read_color_lut

    listed = read_color_lut(home / table) if home else {}
    if listed:
        return {k: name for k, (name, _) in listed.items() if k}
    every = read_color_lut()
    return {int(k): every.get(int(k), (f"Label-{k}",))[0] for k in np.unique(used) if keep(k)}


@dataclass
class _Side:
    """One hemisphere's surfaces and regions, as read back from the folder."""

    folder: Path
    hemi: str
    tkr: np.ndarray
    shape: tuple[int, int, int]
    device: object
    regions: dict = field(default_factory=dict)

    def path(self, name: str) -> str:
        return str(self.folder / "surf" / f"{self.hemi}.{name}")

    def load(self) -> _Side:
        import nibabel.freesurfer as nfs

        from fastfuncstuff.surface.voxelize import winding_number

        self.white, faces, self.volume = nfs.read_geometry(self.path("white"), read_metadata=True)[
            :3
        ]
        self.faces = np.asarray(faces, np.int64)
        self.pial = nfs.read_geometry(self.path("pial"))[0]
        self.in_white, self.in_pial = (
            winding_number(v, self.faces, self.tkr, self.shape, self.device) > 0
            for v in (self.white, self.pial)
        )
        return self

    def _save(self, name: str, vertices) -> None:
        import nibabel.freesurfer as nfs

        nfs.write_geometry(self.path(name), vertices, self.faces, "ffs_surffast", self.volume)

    def write_smooth(self) -> None:
        from fastfuncstuff.surface.place import smoothed_start

        with _ONE_AT_A_TIME:
            smooth = smoothed_start(self.white, self.faces, 3)
        self._save("smoothwm", smooth)

    def write_surfaces(self) -> None:
        """The surfaces and maps other programs expect beside the main ones."""
        import nibabel.freesurfer as nfs

        from fastfuncstuff.surface.folding import mean_curvature
        from fastfuncstuff.surface.mesh import vertex_areas

        self._save("white.preaparc", self.white)
        # What the T1 alone gave, where a second scan has moved the pial since.
        first = Path(self.path("pial.unmended"))
        self._save("pial.T1", nfs.read_geometry(str(first))[0] if first.exists() else self.pial)
        area = vertex_areas(self.pial, self.faces)
        inner = nfs.read_morph_data(self.path("area"))
        for name, values in (
            ("area.pial", area),
            ("area.mid", (area + inner) / 2),
            ("curv.pial", mean_curvature(self.pial, self.faces)),
        ):
            nfs.write_morph_data(self.path(name), np.asarray(values, np.float32), len(self.faces))

    def read_regions(self) -> None:
        from fastfuncstuff.io.freesurfer import read_annotation

        for atlas in FIRST:
            path = self.folder / "label" / f"{self.hemi}.{atlas}.annot"
            if path.exists():
                note = read_annotation(path)
                named = [name not in NOT_A_REGION for name in note.names]
                known = np.array([*named, False])  # the last one for -1, no label at all
                self.regions[atlas] = np.where(known[note.labels], note.labels, -1)

    def at_voxels(self, voxels: np.ndarray, atlas: str, reach=np.inf) -> np.ndarray:
        """Region at the nearest labelled vertex, -1 beyond ``reach`` mm.

        White matter belongs to the white surface above it, cortex to the middle of cortex.
        The nearer of its two surfaces is what FreeSurfer's own volumes follow (98.8% of
        voxels on its surfaces, the middle 96.5%), but on ours the middle agreed better, by
        0.2-0.4 points in 12 comparisons of 12.
        """
        from scipy.spatial import KDTree

        labels = self.regions[atlas]
        ids = np.flatnonzero(labels >= 0)
        surface = self.white if np.isfinite(reach) else (self.white + self.pial) / 2
        points = voxels @ self.tkr[:3, :3].T + self.tkr[:3, 3]
        near = KDTree(surface[ids]).query(points, distance_upper_bound=reach, workers=-1)[1]
        return np.append(labels[ids], -1)[near]


def _dkt_regions(folder: Path, hemi: str, home: Path) -> str | None:
    """The DKT atlas's regions, by FreeSurfer's own program; what went wrong, if anything.

    The atlas comes only as that program's trained classifier.
    """
    program = home / "bin" / "mris_ca_label"
    atlases = sorted((home / "average").glob(f"{hemi}.DKTaparc.atlas.*.gcs"))
    if not program.exists() or not atlases:
        return "FreeSurfer's mris_ca_label or its DKT atlas is not installed"
    label = folder.resolve() / "label"
    out = label / f"{hemi}.aparc.DKTatlas.annot"
    out.unlink(missing_ok=True)
    run = subprocess.run(
        [str(program), "-seed", "1234", "-l", str(label / f"{hemi}.cortex.label"),
         "-aseg", str(folder.resolve() / "mri" / "aseg.presurf.mgz"),
         folder.name, hemi, "sphere.reg", str(atlases[-1]), str(out)],
        env={**os.environ, "FREESURFER_HOME": str(home), "SUBJECTS_DIR": str(folder.resolve().parent)},
        capture_output=True, text=True,
    )  # fmt: skip
    if run.returncode or not out.exists():
        said = (run.stderr or run.stdout).strip().splitlines()
        return f"mris_ca_label stopped: {said[-1] if said else run.returncode}"
    return None


def _dkt_table(side: _Side) -> None:
    import nibabel.freesurfer as nfs

    from fastfuncstuff.io.freesurfer import read_annotation
    from fastfuncstuff.surface.regions import region_table, write_region_stats

    atlas = "aparc.DKTatlas"
    note = read_annotation(side.folder / "label" / f"{side.hemi}.{atlas}.annot")
    maps = [nfs.read_morph_data(side.path(n)) for n in ("area", "volume", "thickness")]
    path = side.folder / "stats" / f"{side.hemi}.{atlas}.stats"
    write_region_stats(path, region_table(note.labels, *maps), note.names, side.hemi, atlas)


def _transform_to_average(sides: list[_Side], fsaverage: Path) -> np.ndarray:
    """Scanner coordinates to MNI305 space, from the same folds in both brains.

    The pial gave head sizes nearer FreeSurfer's than the white did, in four of four.
    """
    import nibabel.freesurfer as nfs

    from fastfuncstuff.io.freesurfer import read_scanner_surface
    from fastfuncstuff.surface.regions import carry_labels

    here, there = [], []
    for s in sides:
        surf = fsaverage / "surf"
        average = read_scanner_surface(surf / f"{s.hemi}.pial")[0]
        target = nfs.read_geometry(str(surf / f"{s.hemi}.sphere.reg"))[0]
        sphere = nfs.read_geometry(s.path("sphere.reg"))[0]
        here.append(read_scanner_surface(s.path("pial"))[0])
        there.append(average[carry_labels(sphere, target, np.arange(len(target)))])
    if len(sides) == 1:
        return to_mni305_from_one_side(here[0], there[0])
    return to_mni305(np.concatenate(here), np.concatenate(there))


def _write_xfm(path: Path, matrix: np.ndarray) -> None:
    rows = [" ".join(f"{v:13.8f}" for v in row) for row in matrix[:3]]
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        "MNI Transform File\n% written by ffs_surffast\n\nTransform_Type = Linear;\n"
        "Linear_Transform =\n" + "\n".join(rows) + ";\n"
    )


def complete_folder(
    folder: Path, hemis: Iterable[str], device, fsaverage: Path | None, home: Path | None,
    log: Log, scan=None,
) -> None:  # fmt: skip
    """Write what FreeSurfer's folders hold besides the main surfaces.

    ``home``: FreeSurfer's folder, for the names of structures and for the one atlas that
    needs its program. ``scan``: the image given, kept as ``rawavg.mgz`` and ``orig/001.mgz``.
    """
    import nibabel as nib
    import nibabel.freesurfer as nfs

    from fastfuncstuff.surface.recon import Steps

    folder, hemis = Path(folder), tuple(hemis)
    step, mri, stats = Steps(log), folder / "mri", folder / "stats"
    stats.mkdir(exist_ok=True)
    (mri / "orig").mkdir(exist_ok=True)  # SUMA's converter stops without it, even if empty
    orig = nib.load(mri / "nu.mgz")
    assert isinstance(orig, nib.MGHImage)
    affine, shape = orig.affine, orig.shape[:3]
    mm3 = float(np.prod(orig.header.get_zooms()[:3]))
    with ThreadPoolExecutor(8) as pool:
        written = []

        def save(name, data, kind):
            image = nib.MGHImage(np.asarray(data).astype(kind), affine)
            written.append(pool.submit(nib.save, image, mri / f"{name}.mgz"))

        whole = pool.submit(lambda: np.asarray(orig.dataobj, np.float32))
        masked = pool.submit(lambda: np.asarray(nib.load(mri / "brainmask.mgz").dataobj))  # ty: ignore
        presurf = np.asarray(nib.load(mri / "aseg.presurf.mgz").dataobj)  # ty: ignore
        tkr = orig.header.get_vox2ras_tkr()
        sides = [_Side(folder, h, tkr, shape, device) for h in hemis]
        for side in sides:  # in turn: two threads in Metal end in a crash inside torch
            side.load()
        smooth = [pool.submit(s.write_smooth) for s in sides]

        def dkt_regions(side, ready):
            ready.result()
            return _dkt_regions(folder, side.hemi, home)

        dkt = []  # by far the slowest part, so it starts first and runs beside the rest
        if fsaverage is not None and home is not None:
            dkt = [pool.submit(dkt_regions, *x) for x in zip(sides, smooth, strict=True)]
        surfaces = [pool.submit(s.write_surfaces) for s in sides]

        image = np.clip(np.rint(whole.result()), 0, 255).astype(np.uint8)
        brain = np.clip(np.rint(masked.result()), 0, 255).astype(np.uint8)
        save("T1", image, np.uint8)
        for name in ("brain", "norm", "brain.finalsurfs"):
            save(name, brain, np.uint8)
        if scan is not None:
            data = np.squeeze(np.asarray(scan.dataobj, np.float32))
            raw = nib.MGHImage(data, scan.affine)
            for path in (mri / "rawavg.mgz", mri / "orig" / "001.mgz"):
                written.append(pool.submit(nib.save, raw, path))
        ribbon = ribbon_labels(
            {s.hemi: s.in_white for s in sides}, {s.hemi: s.in_pial for s in sides}
        )
        save("ribbon", ribbon, np.uint8)
        for h in hemis:
            save(f"{h}.ribbon", ribbon == CORTEX[h][0], np.uint8)
        aseg = corrected_labels(presurf, ribbon, hemis)
        save("aseg", aseg, np.int32)
        filled = np.zeros(shape, np.uint8)
        for h in hemis:
            filled[ribbon == WHITE_LABEL[h]] = FILLED_WITH[h]
        save("filled", filled, np.uint8)
        white = np.isin(aseg, (*WHITE_LABEL.values(), *CALLOSUM))
        save("wm", np.where(filled > 0, np.where(white, np.clip(image, 1, 249), 250), 0), np.uint8)
        for job in (*smooth, *surfaces):
            job.result()
        step("ribbon and aseg")

        head = under = None
        if fsaverage is not None:
            matrix = _transform_to_average(sides, fsaverage)
            _write_xfm(mri / "transforms" / "talairach.xfm", matrix)
            head = MNI305_HEAD / float(np.linalg.det(matrix[:3, :3]))
            missing = next((m for m in [job.result() for job in dkt] if m), "")
            if home is None:
                missing = "no FreeSurfer install is known"
            if missing:
                log(f"left out: DKT atlas regions ({missing})")
            for s in sides:
                s.read_regions()
                if "aparc.DKTatlas" in s.regions:
                    _dkt_table(s)
            step("DKT atlas regions")
            cortex = {s.hemi: np.argwhere(aseg == CORTEX[s.hemi][0]) for s in sides}
            for atlas, first in FIRST.items():
                if not all(atlas in s.regions for s in sides):
                    continue
                out = aseg.copy()
                for s in sides:
                    at = cortex[s.hemi]
                    out[tuple(at.T)] = first[s.hemi] + s.at_voxels(at, atlas)
                save(f"{atlas}+aseg", out, np.int32)
                if atlas == "aparc":
                    under = out
                    for s in sides:
                        at = np.argwhere(aseg == WHITE_LABEL[s.hemi])
                        region = s.at_voxels(at, atlas, reach=5.0)
                        deep = DEEP_WHITE[s.hemi]
                        under[tuple(at.T)] = np.where(region < 0, deep, UNDER[s.hemi] + region)
                    save("wmparc", under, np.int32)
            step("region volumes")

        surface_volume = {s.hemi: float(nfs.read_morph_data(s.path("volume")).sum()) for s in sides}
        measures = volume_measures(
            aseg, mm3, surface_volume, float((masked.result() > 0).sum()) * mm3, head
        )
        (stats / "brainvol.stats").write_text("\n".join(_measure_lines(measures)) + "\n")
        names = _names(home, "ASegStatsLUT.txt", aseg, lambda k: k > 0)
        # Cortex and white matter are among the measures, from the surfaces.
        for k in (*WHITE_LABEL.values(), *(CORTEX[h][0] for h in HEMIS), *DARK_SPOTS):
            names.pop(k, None)
        rows = _segment_table(aseg, brain, mm3, names, empty=True)
        _write_segment_stats(stats / "aseg.stats", folder.name, "aseg", rows, measures, mm3)
        if under is not None:
            names = _names(home, "WMParcStatsLUT.txt", under, lambda k: 3000 <= k <= 5002)
            rows = _segment_table(under, brain, mm3, names, empty=False)
            _write_segment_stats(stats / "wmparc.stats", folder.name, "wmparc", rows, measures, mm3)
        for job in written:
            job.result()
        step("tables and files")
