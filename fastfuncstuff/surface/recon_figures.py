"""Pages to check a finished subject folder by: ``ffs_surffast -qc_plots``.

They need the folder alone, so they can be drawn again at any time.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from fastfuncstuff.qc import render, style
from fastfuncstuff.qc.record import QC_ORDER, QCRecord, clean_label
from fastfuncstuff.surface.fault_figure import AFTER, WHITE, Place, Window, draw_places

#: Wider than other pages: a surface half a millimetre off has to show.
_WIDE = 2400
_THICK = (1.0, 4.5)  # mm, the range of the thickness colours
_PLACES = 6
#: Sixteen good runs had a mismatch of 0.51 to 0.65 and a mean thickness of 2.1 to 2.6 mm.
_MISMATCH, _THIN = 0.75, 1.9

#: Labels of ``aseg.presurf`` by kind, and the colour each kind is drawn in.
TISSUES = (
    ((2, 41, 77, 251, 252, 253, 254, 255), (244, 228, 160)),
    ((3, 42), (222, 120, 96)),
    ((4, 5, 14, 15, 24, 31, 43, 44, 63), (70, 140, 235)),
    ((9, 10, 11, 12, 13, 17, 18, 26, 28, 48, 49, 50, 51, 52, 53, 54, 58, 60), (60, 180, 130)),
    ((7, 8, 16, 46, 47), (160, 130, 220)),
)


def read_log(folder: Path) -> dict[str, tuple[float, list[str]]]:
    """Per step of the log: seconds (the slower side) and what it says of each side."""
    out: dict[str, tuple[float, list[str]]] = {}
    path = folder / "scripts" / "ffs_surffast.log"
    for line in path.read_text().splitlines() if path.exists() else ():
        m = re.match(r"(?:lh |rh )?(\S.*?)\s{2,}([\d.]+) s(?:\s+(.*))?$", line)
        if m:
            seconds, notes = out.get(m[1], (0.0, []))
            out[m[1]] = max(seconds, float(m[2])), notes + [m[3] or ""]
    return out


def _read_volume(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Values, and voxel to surface millimetres."""
    import nibabel as nib

    image = nib.load(path)
    assert isinstance(image, nib.MGHImage)
    return np.asarray(image.dataobj, np.float32), image.header.get_vox2ras_tkr()


class _Folder:
    """What the pages show, read once."""

    def __init__(self, folder: Path):
        import nibabel.freesurfer as nfs

        self.path = folder
        self.even, self.tkr = _read_volume(folder / "mri" / "nu.mgz")
        self.labels = _read_volume(folder / "mri" / "aseg.presurf.mgz")[0].astype(int)
        self.hemis = [h for h in ("lh", "rh") if (folder / "surf" / f"{h}.pial").exists()]
        read = {}
        for h in self.hemis:
            for name in ("white", "pial", "inflated"):
                v, f = nfs.read_geometry(str(folder / "surf" / f"{h}.{name}"))[:2]
                read[h, name] = np.asarray(v, float)
                read[h, "faces"] = np.asarray(f, np.int64)
        self.surfaces = read
        points = np.concatenate([read[h, "pial"] for h in self.hemis])
        self.low, self.high = points.min(0), points.max(0)
        white = np.isin(self.labels, TISSUES[0][0])
        self.top = 1.15 * float(np.median(self.even[white])) if white.any() else 1.0

    def morph(self, hemi: str, name: str) -> np.ndarray:
        import nibabel.freesurfer as nfs

        return np.nan_to_num(nfs.read_morph_data(str(self.path / "surf" / f"{hemi}.{name}")))

    def has(self, name: str) -> bool:
        return all((self.path / "surf" / f"{h}.{name}").exists() for h in self.hemis)

    def cortex(self, hemi: str) -> np.ndarray:
        import nibabel.freesurfer as nfs

        out = np.zeros(len(self.surfaces[hemi, "white"]), bool)
        out[nfs.read_label(str(self.path / "label" / f"{hemi}.cortex.label"))] = True
        return out

    def windows(self, axis: int, count: int, wide: int, edge: float = 0.12) -> list[Window]:
        """``count`` evenly spread planes across ``axis``, each the whole brain, ``wide`` pixels."""
        across, up = ((1, 2), (0, 2), (0, 1))[axis]
        size = self.high - self.low
        middle = (self.high + self.low) / 2
        mm = 1.06 * size[across] / wide
        tall = round(1.06 * size[up] / mm)
        at = self.low[axis] + size[axis] * np.linspace(edge, 1 - edge, count)
        around = float(middle[across]), float(middle[up])
        return [Window(axis, float(a), across, up, around, mm, (wide, tall)) for a in at]

    def sample(self, volume: np.ndarray, window: Window) -> np.ndarray:
        """The nearest voxels: what the scan has, not what a smooth zoom makes of it."""
        inv = np.linalg.inv(self.tkr)
        i = np.rint(window.points() @ inv[:3, :3].T + inv[:3, 3]).astype(int)
        inside = ((i >= 0) & (i < volume.shape)).all(-1)
        i = np.where(inside[..., None], i, 0)
        return volume[tuple(np.moveaxis(i, -1, 0))] * inside


def _sheet(pictures: Sequence, columns: int):
    """PIL pictures of one size in rows, at full size."""
    from PIL import Image

    gap = 6
    w, h = pictures[0].size
    rows = -(-len(pictures) // columns)
    out = Image.new("RGB", (columns * (w + gap) - gap, rows * (h + gap) - gap), style.SURFACE)
    for k, p in enumerate(pictures):
        out.paste(p, (k % columns * (w + gap), k // columns * (h + gap)))
    return out


def _lined_page(s: _Folder, axis: int):
    """Slices of the evened scan with both surfaces."""
    from PIL import Image, ImageDraw

    columns = 4
    wide = (_WIDE - 6 * (columns - 1)) // columns
    finer = 2
    out = []
    windows = s.windows(axis, 12, finer * wide)
    # From the front of the head backwards, and from its top down, as the pages are read.
    for window in windows[::-1]:
        grey = np.clip(s.sample(s.even, window) / s.top, 0, 1) ** 0.9 * 255
        img = Image.fromarray(np.repeat(grey.astype(np.uint8)[..., None], 3, 2))
        draw = ImageDraw.Draw(img)
        for name, colour in (("white", WHITE), ("pial", AFTER)):
            for h in s.hemis:
                lines = window.lines(s.surfaces[h, name], s.surfaces[h, "faces"])
                for line in lines.tolist():
                    draw.line(line, fill=colour, width=3)
        size = window.size[0] // finer, window.size[1] // finer
        out.append(img.resize(size, Image.Resampling.BOX))
        words = f"{'xyz'[axis]} = {window.at:.0f} mm"
        ImageDraw.Draw(out[-1]).text((8, 6), words, font=style.pil_font(15), fill=style.INK2)
    return _sheet(out, columns)


def _volume_page(s: _Folder):
    """What the surfaces were made from: scan, evened scan, brain mask, tissue."""
    from PIL import Image

    raw = _read_volume(s.path / "mri" / "orig.mgz")[0]
    mask = _read_volume(s.path / "mri" / "brainmask.mgz")[0] > 0
    kind = np.zeros(int(s.labels.max()) + 1, np.uint8)
    for k, (ids, _) in enumerate(TISSUES, 1):
        kind[[i for i in ids if i < len(kind)]] = k
    kind = kind[s.labels]
    colours = np.array([(0, 0, 0), *(c for _, c in TISSUES)], np.float32)
    raw_top = 1.15 * float(np.median(raw[kind == 1]))
    rows: list[tuple[str, list]] = [(name, []) for name in ("scan", "evened", "brain", "tissue")]
    for window in s.windows(2, 6, 380, 0.16)[::-1]:
        grey = [
            np.repeat((np.clip(s.sample(v, window) / top, 0, 1) ** 0.9 * 255)[..., None], 3, 2)
            for v, top in ((raw, raw_top), (s.even, s.top))
        ]
        lined = grey[1].copy()
        inside = s.sample(mask, window)
        rim = np.zeros_like(inside)
        for way in (0, 1):
            step = np.diff(inside.astype(np.int8), axis=way) != 0
            rim[: step.shape[0], : step.shape[1]] |= step
            if way == 0:
                rim[1:] |= step
            else:
                rim[:, 1:] |= step
        lined[rim] = style.hex_rgb(style.ORANGE)
        tissue = s.sample(kind, window)
        tint = colours[tissue] * (0.35 + 0.65 * grey[1] / 255)
        coloured = np.where((tissue > 0)[..., None], tint, grey[1])
        for (_, row), picture in zip(rows, (*grey, lined, coloured), strict=True):
            row.append(Image.fromarray(picture.astype(np.uint8)))
    return render.montage(rows)


def _scenes(s: _Folder, shape: str, views, overlay, borders=None) -> dict:
    from fastfuncstuff.surface.render import HemiScene, underlay_field

    out = {}
    for h in s.hemis:
        v, f = s.surfaces[h, shape], s.surfaces[h, "faces"]
        out[h] = HemiScene(
            hemi=h,
            positions=dict.fromkeys(views, v),
            faces=dict.fromkeys(views, f),
            underlay=underlay_field(s.morph(h, "curv"), "binary", len(v)),
            overlay=overlay[h],
            borders=borders[h] if borders else None,
            closed=dict.fromkeys(views, True),
        )
    return out


def _render(scenes: dict, views: list[str], width: int = style.WIDTH):
    from fastfuncstuff.surface.render import render_figure

    back = style.hex_rgb(style.SURFACE)
    return render_figure(scenes, views, width, background=back).convert("RGB")


def _thickness_page(s: _Folder):
    from fastfuncstuff.surface.render import Overlay

    table = render.lut("viridis")
    data = {h: Overlay(s.morph(h, "thickness"), s.cortex(h), table, *_THICK) for h in s.hemis}
    views = ["lateral", "medial", "ventral"]
    bar = render.colorbar(
        table, *_THICK, "thickness", ticks=(1, 2, 3, 4), fmt="{:g} mm",
        note="on the inflated white surface",
    )  # fmt: skip
    return render.vstack([_render(_scenes(s, "inflated", views, data), views), bar])


def _region_page(s: _Folder):
    from fastfuncstuff.io.freesurfer import read_annotation
    from fastfuncstuff.surface.render import Overlay

    data = {}
    for h in s.hemis:
        a = read_annotation(s.path / "label" / f"{h}.aparc.annot")
        table = np.zeros((256, 3), np.uint8)
        table[: len(a.rgba)] = np.asarray(a.rgba)[:, :3]
        data[h] = Overlay(np.maximum(a.labels, 0), a.labels > 0, table, 0, 255, nearest=True)
    views = ["lateral", "medial", "dorsal", "ventral"]
    return _render(_scenes(s, "pial", views, data), views)


def _dura_page(s: _Folder):
    """The pial, coloured where it was drawn back, and how far."""
    from fastfuncstuff.surface.render import Overlay

    table = render.ramp_lut("#5a2c00", style.ORANGE, "#ffd27a")
    data = {}
    for h in s.hemis:
        moved = s.morph(h, "pial.moved")
        data[h] = Overlay(moved, moved > 0.3, table, 0.3, 2.5)
    views = ["lateral", "medial", "dorsal", "posterior"]
    note = "how far the pial was drawn back; less than 0.3 mm is not coloured"
    bar = render.colorbar(table, 0.3, 2.5, "moved", fmt="{:g} mm", note=note)
    return render.vstack([_render(_scenes(s, "pial", views, data), views), bar])


def _dura_places(s: _Folder) -> list[Place]:
    """The largest pieces drawn back, at most :data:`_PLACES`, no two of them close together."""
    import nibabel.freesurfer as nfs

    from fastfuncstuff.surface.mesh import MeshTopology, vertex_areas

    found = []
    for h in s.hemis:
        moved = s.morph(h, "pial.moved")
        faces = s.surfaces[h, "faces"]
        topo = MeshTopology.from_faces(faces, len(moved))
        near = topo.adjacency().tocsr()
        weight = moved * vertex_areas(s.surfaces[h, "white"], faces)
        for _ in range(15):  # about a centimetre
            weight = near @ weight / np.maximum(near.sum(1).A1 if hasattr(near.sum(1), "A1")
                                                else np.asarray(near.sum(1)).ravel(), 1)  # fmt: skip
        before = np.asarray(
            nfs.read_geometry(str(s.path / "surf" / f"{h}.pial.unmended"))[0], float
        )
        white, pial = s.surfaces[h, "white"], s.surfaces[h, "pial"]
        weight[moved < 0.6] = 0
        while weight.max() > 0 and sum(p[1].white is white for p in found) < _PLACES:
            at = int(weight.argmax())
            found.append((float(weight[at]), Place("", at, white, before, topo, pial)))
            weight[np.linalg.norm(white - white[at], axis=1) < 25] = 0
    found.sort(key=lambda p: -p[0])
    places = [p for _, p in found[:_PLACES]]
    side = {id(s.surfaces[h, "white"]): name for h, name in zip(("lh", "rh"), ("left", "right"),
            strict=True) if h in s.hemis}  # fmt: skip
    for k, p in enumerate(places, 1):
        p.title = f"{k}, {side[id(p.white)]}"
    return places


def _average_page(s: _Folder, fsaverage: Path) -> tuple:
    """This brain's sulci put on the average brain, and how alike they are, by side."""
    import nibabel.freesurfer as nfs
    from scipy.spatial import KDTree

    from fastfuncstuff.surface.render import HemiScene, underlay_field

    views = ["lateral", "medial"]
    theirs, ours, alike = {}, {}, {}
    for h in s.hemis:

        def surf(name: str, hemi=h):
            v, f = nfs.read_geometry(str(fsaverage / "surf" / f"{hemi}.{name}"))[:2]
            return np.asarray(v, float), np.asarray(f, np.int64)

        ball, faces = surf("sphere.reg")
        mine = nfs.read_geometry(str(s.path / "surf" / f"{h}.sphere.reg"))[0]
        nearest = KDTree(mine).query(ball)[1]
        shape = surf("inflated")[0]
        average = nfs.read_morph_data(str(fsaverage / "surf" / f"{h}.sulc"))
        cortex = np.zeros(len(ball), bool)
        cortex[nfs.read_label(str(fsaverage / "label" / f"{h}.cortex.label"))] = True
        depth = s.morph(h, "sulc")[nearest]
        alike[h] = float(np.corrcoef(depth[cortex], average[cortex])[0, 1])
        for out, values in ((theirs, average), (ours, depth)):
            out[h] = HemiScene(
                hemi=h,
                positions=dict.fromkeys(views, shape),
                faces=dict.fromkeys(views, faces),
                underlay=underlay_field(values, "sulc", len(ball)),
                underlay_mode="sulc",
                closed=dict.fromkeys(views, True),
            )
    rows = [
        (f"{view}\n{who}", [_render(scenes, [view])])
        for view in views
        for who, scenes in (("average", theirs), ("this brain", ours))
    ]
    return render.montage(rows), alike


def _measures(path: Path) -> dict[str, float]:
    """The numbers above the table of a ``.stats`` file."""
    out = {}
    for line in path.read_text().splitlines() if path.exists() else ():
        if line.startswith("# Measure "):
            parts = [p.strip() for p in line[10:].split(",")]
            out[parts[1]] = float(parts[-2])
    return out


def _numbers(rec: QCRecord, s: _Folder) -> None:
    brain = _measures(s.path / "stats" / "aseg.stats")
    for name, key, what in (
        ("eTIV", "eTIV", "volume inside the skull, estimated"),
        ("cortex", "CortexVol", "gray matter between the surfaces"),
        ("white", "CerebralWhiteMatterVol", "white matter of the two halves"),
    ):
        if key in brain:
            rec.metric(name, round(brain[key] / 1000, 1), "ml", what)
    log = read_log(s.path)

    def per_side(step: str, pattern: str) -> list[float]:
        notes = log.get(step, (0.0, []))[1]
        return [float(m[1]) for n in notes if (m := re.search(pattern, n))]

    for h in s.hemis:
        table = _measures(s.path / "stats" / f"{h}.aparc.stats")
        if "MeanThickness" in table:
            value = round(table["MeanThickness"], 2)
            what = f"mean thickness of cortex, {h}"
            rec.metric(f"thickness_{h}", value, "mm", what, warn_lt=_THIN)
    for name, step, pattern, unit, what, limit in (
        ("handles", "first mesh", r"(\d+) handles", "", "cut from the first mesh, both sides", None),
        ("crossing", "pial", r"(\d+) crossing", "", "triangles of the pial that cross", 0),
        ("mended", "dura off the pial", r"([\d.]+)%", "%", "of cortex drawn out of dura", None),
        ("folded", "alignment to fsaverage", r"(\d+) folded", "", "triangles of the sphere", 20),
        ("mismatch", "alignment to fsaverage", r"mismatch ([\d.]+)", "", "folds against the "
         "average brain's, the worse side", _MISMATCH),
    ):  # fmt: skip
        values = per_side(step, pattern)
        if values:
            total = {"mended": np.mean, "mismatch": max}.get(name, sum)(values)
            rec.metric(name, round(float(total), 2), unit, what, warn_gt=limit)


def write_pages(
    folder: str | Path, qc_dir: str | Path, label: str = "", fsaverage: str | Path | None = None
) -> QCRecord:
    """Draw every page a folder has the files for; the returned record is written as well."""
    folder = Path(folder)
    Path(qc_dir).mkdir(parents=True, exist_ok=True)
    label = label or folder.name
    rec = QCRecord(Path(qc_dir), "surffast", clean_label(label), QC_ORDER["surffast"])
    s = _Folder(folder)
    _numbers(rec, s)

    def stat(name: str, words: str) -> tuple[str, str | None]:
        m = rec.metrics[name]
        state = None if m.warn is None else render.stat_status(m.flagged())
        return words.format(m.value), state

    def save(step: int, check: str, title: str, body, look_for: str, stats=()) -> None:
        shown = [stat(name, words) for name, words in stats if name in rec.metrics]
        page = render.compose(body, title, label, shown, look_for, body.width)
        path = rec.figure_path(step, check)
        render.save_png(page, path)
        rec.add_figure(step, check, title, path)

    save(1, "volumes", "Scan, brain and tissue", _volume_page(s),
         "Look for: shading that is still there in the second row; the orange line cutting into "
         "brain or running far outside it; white matter (cream) missing at the tips of gyri, or "
         "cortex (red) in dura and skull. What is wrong here is wrong in the surfaces as well.",
         [("eTIV", "eTIV {:.0f} ml"), ("cortex", "cortex {:.0f} ml"), ("white", "white {:.0f} ml")])  # fmt: skip
    look = ("Yellow: white surface. Green: pial surface. Look for: yellow leaving out a gyrus or "
            "running through gray matter; green in dura, a sinus or the skull, or short of the "
            "edge of cortex. The scan is the evened one, its voxels as they are.")  # fmt: skip
    sides = [("thickness_lh", "thickness lh {:.2f} mm"), ("thickness_rh", "rh {:.2f} mm")]
    save(2, "coronal", "Surfaces, from the front", _lined_page(s, 1), look, sides)
    save(3, "axial", "Surfaces, from above", _lined_page(s, 2), look, sides)
    save(4, "thickness", "Thickness of cortex", _thickness_page(s),
         "Expected: thick crowns and thin sulcal floors, a thin strip along the central sulcus "
         "and at the back of the head, thick temporal poles and insula. Look for: a bright patch "
         "with a sharp edge (the pial ran into dura or a sinus), or a dark one (a surface is "
         "missing something).", sides)  # fmt: skip
    if s.has("pial.moved") and s.has("pial.unmended"):
        save(5, "dura", "Where the pial was drawn out of dura", _dura_page(s),
             "Most of this lies on outer crowns, along the sinuses and under the temporal lobes. "
             "The next page shows the largest pieces in the scan.",
             [("mended", "{:.1f}% of cortex")])  # fmt: skip
        places = _dura_places(s)
        if places:
            path = rec.figure_path(6, "places")
            draw_places(places, s.even, s.tkr, path)
            rec.add_figure(6, "places", "The largest pieces drawn out of dura", path)
    if s.has("sphere.reg") and fsaverage is not None:
        page, alike = _average_page(s, Path(fsaverage))
        for h, r in alike.items():
            rec.metric(f"sulc_r_{h}", round(r, 2), "", f"depth of sulci against the average, {h}")
        save(7, "average", "Lined up with the average brain", page,
             "Dark: sulci. Look for: the large sulci (central, Sylvian, calcarine, cingulate) at "
             "the same places in both. The small ones differ from person to person.",
             [("mismatch", "mismatch {:.2f}"), ("sulc_r_lh", "r lh {:.2f}"),
              ("sulc_r_rh", "rh {:.2f}")])  # fmt: skip
    if all((folder / "label" / f"{h}.aparc.annot").exists() for h in s.hemis):
        save(8, "regions", "Region names", _region_page(s),
             "Desikan-Killiany regions on the pial surface. Look for: borders that do not follow "
             "the sulci they are named by.")  # fmt: skip
    rec.write(verb=0)
    return rec


__all__ = ["TISSUES", "read_log", "write_pages"]
