"""A movie of one head's surfaces being made: ``ffs_surffast -movie``.

Large, the brain as it was at that moment; beside it two slices of the scan with the same
surfaces. The states are those of the run itself, kept by :class:`~fastfuncstuff.surface.reel.Reel`.
Two stretches are only drawn between their two ends: unfolding the inflated brain to a sphere,
whose own steps work on a mesh of a few hundred vertices, and folding it back at the close.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from numba import njit

from fastfuncstuff.qc import style
from fastfuncstuff.surface.fault_figure import AFTER, WHITE, Window
from fastfuncstuff.surface.rasterize import rasterize
from fastfuncstuff.surface.recon_figures import TISSUES, read_log
from fastfuncstuff.surface.reel import Take, read

FPS = 25
SIZE = (1280, 720)
_BIG = (820, 600)
_SIDE = (424, 296)
_TOP, _GAP = 60, 12
_FADE = 10  # frames that one step takes to pass into the next
_TURN = 7.0  # degrees a second

_CREAM = np.array([0.94, 0.87, 0.72])
_ROSE = np.array([0.86, 0.70, 0.64])
_AMBER = np.array([1.0, 0.45, 0.05])
_GYRUS, _SULCUS = 0.72, 0.38
_THICK_MM = 5.0


def _ease(u: float) -> float:
    """0 to 1 without a jerk at either end."""
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def camera(turn: float, tilt: float) -> np.ndarray:
    """``(3, 3)`` rows: the screen's right, up and toward-viewer axes. 90 looks at the face."""
    a, e = np.radians(turn), np.radians(tilt)
    toward = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    return np.stack([right, np.cross(toward, right), toward])


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation ``(3, 3)`` that takes points ``a`` nearest to ``b``, both about zero."""
    u, _, vt = np.linalg.svd(b.T @ a)
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


@dataclass
class Shape:
    """One hemisphere in one frame."""

    vertices: np.ndarray  # (V, 3) mm
    faces: np.ndarray
    colour: np.ndarray  # (V, 3), 0 to 1
    middle: np.ndarray  # what lies at ``at`` on the screen
    at: tuple[float, float] = (0.5, 0.5)  # share of the picture's width and height


@njit(cache=True, nogil=True)
def _normals(v, f, view):
    """Unit normals of the vertices, and which triangles face the viewer."""
    n = np.zeros((len(v), 3))
    seen = np.zeros(len(f), np.bool_)
    s = np.empty(3)
    for t in range(len(f)):
        i, j, k = f[t]
        for c in range(3):
            a, b = (c + 1) % 3, (c + 2) % 3
            s[c] = (v[j, a] - v[i, a]) * (v[k, b] - v[i, b])
            s[c] -= (v[j, b] - v[i, b]) * (v[k, a] - v[i, a])
        for c in range(3):
            n[i, c] += s[c]
            n[j, c] += s[c]
            n[k, c] += s[c]
        seen[t] = s[0] * view[2, 0] + s[1] * view[2, 1] + s[2] * view[2, 2] > 0
    for i in range(len(n)):
        size = max(np.sqrt(n[i, 0] ** 2 + n[i, 1] ** 2 + n[i, 2] ** 2), 1e-12)
        for c in range(3):
            n[i, c] /= size
    return n, seen


@njit(cache=True, nogil=True)
def _light(corners, weights, inside, n, colour, light, shine, back, w, h, finer):
    """The lit picture, each pixel the mean of ``finer`` x ``finer`` fine ones."""
    out = np.empty((h, w, 3), np.uint8)
    m, c = np.empty(3), np.empty(3)
    for y in range(h):
        for x in range(w):
            r = g = b = 0.0
            for q in range(finer * finer):
                p = (y * finer + q // finer) * w * finer + x * finer + q % finer
                if not inside[p]:
                    r, g, b = r + back[0], g + back[1], b + back[2]
                    continue
                m[:], c[:] = 0.0, 0.0
                for k in range(3):
                    for d in range(3):
                        m[d] += weights[p, k] * n[corners[p, k], d]
                        c[d] += weights[p, k] * colour[corners[p, k], d]
                size = max(np.sqrt(m[0] ** 2 + m[1] ** 2 + m[2] ** 2), 1e-12)
                lit = (m[0] * light[0] + m[1] * light[1] + m[2] * light[2]) / size
                gloss = (m[0] * shine[0] + m[1] * shine[1] + m[2] * shine[2]) / size
                lit = 0.34 + 0.66 * max(lit, 0.0)
                gloss = 0.16 * max(gloss, 0.0) ** 28
                r += 255 * min(max(c[0] * lit + gloss, 0.0), 1.0)
                g += 255 * min(max(c[1] * lit + gloss, 0.0), 1.0)
                b += 255 * min(max(c[2] * lit + gloss, 0.0), 1.0)
            for d, value in enumerate((r, g, b)):
                out[y, x, d] = int(value / (finer * finer) + 0.5)
    return out


def draw_shapes(
    shapes: list[Shape], view: np.ndarray, px_per_mm: float, size: tuple[int, int], finer: int = 2
) -> np.ndarray:
    """``(H, W, 3)`` uint8: the shapes lit from above the viewer, on the QC pages' background."""
    w, h = size[0] * finer, size[1] * finer
    xy, tris, depth, normals, colours, start = [], [], [], [], [], 0
    for s in shapes:
        v = np.ascontiguousarray(s.vertices, np.float64)
        f = np.ascontiguousarray(s.faces, np.int64)
        n, seen = _normals(v, f, view)
        p = (v - s.middle) @ view.T
        scale = px_per_mm * finer
        xy.append(np.stack([s.at[0] * w + p[:, 0] * scale, s.at[1] * h - p[:, 1] * scale], 1))
        depth.append(p[:, 2])
        normals.append(n)
        colours.append(np.ascontiguousarray(s.colour, np.float64))
        tris.append(f[seen] + start)
        start += len(v)
    r = rasterize(np.concatenate(xy), np.concatenate(tris), w, h, np.concatenate(depth))
    light = view[2] + 0.45 * view[1] - 0.35 * view[0]
    light /= np.linalg.norm(light)
    shine = light + view[2]
    shine /= np.linalg.norm(shine)
    look = np.concatenate(normals), np.concatenate(colours), light, shine
    back = np.array(style.hex_rgb(style.SURFACE), float)
    return _light(r.corners, r.weights, r.inside, *look, back, *size, finer)


# ------------------------------------------------------------------ what the run left behind


@dataclass
class _Hemi:
    """One hemisphere: its takes, its finished surfaces, and what they are coloured by."""

    takes: dict[str, Take]
    faces: np.ndarray
    white: np.ndarray
    pial: np.ndarray
    unmended: np.ndarray | None
    folds: np.ndarray  # (V, 3) grey of gyri and sulci
    shade: np.ndarray  # (V, 1) darker in sulci
    thickness: np.ndarray  # (V,) mm, 0 outside cortex
    home: np.ndarray  # middle of the white
    inflated: np.ndarray  # (n, V, 3), about zero, as large as the sphere at the end
    sphere: np.ndarray  # turned to lie as the inflated brain does
    turn: np.ndarray | None = None  # from there onto the average's
    registered: np.ndarray | None = None
    average: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None  # vertices, faces, folds
    regions: np.ndarray | None = None  # (V, 3)


def _fold_grey(curv: np.ndarray) -> np.ndarray:
    into = 0.5 + 0.5 * np.tanh(np.nan_to_num(np.asarray(curv, float)) / 0.03)
    return np.repeat((_GYRUS + (_SULCUS - _GYRUS) * into)[:, None], 3, 1)


def _area(v: np.ndarray, f: np.ndarray) -> float:
    return float(np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])).sum())


def _read_hemi(folder: Path, hemi: str, reel: Path, fsaverage: Path | None) -> _Hemi:
    import nibabel.freesurfer as nfs

    from fastfuncstuff.io.freesurfer import read_annotation

    def surf(name: str) -> np.ndarray:
        return np.asarray(nfs.read_geometry(str(folder / "surf" / f"{hemi}.{name}"))[0], float)

    def there(name: str) -> bool:
        return (folder / "surf" / f"{hemi}.{name}").exists()

    def morph(name: str) -> np.ndarray:
        return nfs.read_morph_data(str(folder / "surf" / f"{hemi}.{name}"))

    takes = read(reel)
    f = np.asarray(nfs.read_geometry(str(folder / "surf" / f"{hemi}.white"))[1], np.int64)
    white, sulc = surf("white"), morph("sulc")
    deep = np.clip(sulc / max(float(np.percentile(sulc, 95)), 1e-6), 0, 1)
    states = takes["inflated"].vertices.astype(float)
    states = np.concatenate([(white - white.mean(0))[None], states])
    states -= states.mean(1, keepdims=True)
    size = np.sqrt([_area(states[0], f) / _area(x, f) for x in states])
    # Drawn smaller towards the end, or the two long halves would not fit beside each other.
    largest = size[-1] * np.linalg.norm(states[-1], axis=1).max()
    size *= np.linspace(1, 100 / largest, len(size))
    states *= size[:, None, None]
    ball = surf("sphere")
    ball *= 96 / np.linalg.norm(ball, axis=1, keepdims=True)
    out = _Hemi(
        takes, f, white, surf("pial"),
        surf("pial.unmended") if there("pial.unmended") else None,
        _fold_grey(morph("curv")), (1 - 0.45 * deep)[:, None], morph("thickness"),
        white.mean(0), states, ball @ rotation_between(ball[::7], states[-1][::7]).T,
    )  # fmt: skip
    if fsaverage is None or not there("sphere.reg"):
        return out
    out.registered = surf("sphere.reg")
    out.registered *= 96 / np.linalg.norm(out.registered, axis=1, keepdims=True)
    out.turn = rotation_between(out.sphere[::7], out.registered[::7])
    v, g = nfs.read_geometry(str(fsaverage / "surf" / f"{hemi}.sphere.reg"))[:2]
    folds = _fold_grey(nfs.read_morph_data(str(fsaverage / "surf" / f"{hemi}.avg_curv")))
    out.average = 0.96 * np.asarray(v, float), np.asarray(g, np.int64), folds
    note = folder / "label" / f"{hemi}.aparc.annot"
    if note.exists():
        a = read_annotation(note)
        colours = np.asarray(a.rgba)[:, :3] / 255
        out.regions = np.where(
            (a.labels >= 0)[:, None], 0.15 + 0.85 * colours[np.maximum(a.labels, 0)], 0.45
        )
    return out


def _total(notes: list[str], what: str) -> int:
    """The numbers before (or after nothing but a comma from) ``what``, added over the sides."""
    return sum(int(n) for note in notes for n in re.findall(rf"(\d+) {what}", note))


_CLOSE_MM = 46.0


class _Slices:
    """The scan in planes: from the front, from the side, and close up around ``place``."""

    def __init__(self, folder: Path, middle: np.ndarray, reach: np.ndarray, side: float, place):
        import nibabel as nib

        image = nib.load(folder / "mri" / "nu.mgz")
        assert isinstance(image, nib.MGHImage)
        self.inv = np.linalg.inv(image.header.get_vox2ras_tkr())
        self.even = np.asarray(image.dataobj, np.float32)
        self.raw = np.asarray(nib.load(folder / "mri" / "orig.mgz").dataobj, np.float32)  # ty: ignore
        labels = np.asarray(nib.load(folder / "mri" / "aseg.presurf.mgz").dataobj)  # ty: ignore
        kind = np.zeros(int(labels.max()) + 1, np.uint8)
        for k, (ids, _) in enumerate(TISSUES, 1):
            kind[[i for i in ids if i < len(kind)]] = k
        self.kind = kind[labels.astype(int)]
        self.colours = np.array([(0, 0, 0), *(c for _, c in TISSUES)], np.float32)
        white = self.kind == 1
        self.top = [1.15 * float(np.median(v[white])) for v in (self.raw, self.even)]
        self.middle, self.reach = middle, reach
        front = self._whole(1, place[1], 0, 2, _SIDE)
        across = _CLOSE_MM / (2 * _SIDE[0])
        close = replace(front, middle=(place[0], place[2]), mm=across)
        self.windows = {"front": front, "side": self._whole(0, side, 1, 2, _SIDE), "close": close}
        self.layers = {name: self._layers(w) for name, w in self.windows.items()}

    def _whole(self, axis: int, at: float, across: int, up: int, size) -> Window:
        """The whole brain in a plane."""
        w, h = 2 * size[0], 2 * size[1]
        mm = 2.12 * max(self.reach[across] / w, self.reach[up] / h)
        return Window(axis, at, across, up, (self.middle[across], self.middle[up]), mm, (w, h))

    def _layers(self, window: Window):
        """Raw scan, evened scan and tissue in a window."""
        i = np.rint(window.points() @ self.inv[:3, :3].T + self.inv[:3, 3]).astype(int)
        inside = ((i >= 0) & (i < self.raw.shape)).all(-1)
        i = np.where(inside[..., None], i, 0)
        at = tuple(np.moveaxis(i, -1, 0))
        raw, even = (
            np.clip(v[at] / top, 0, 1) ** 0.9 * 255 * inside
            for v, top in zip((self.raw, self.even), self.top, strict=True)
        )
        kind = self.kind[at] * inside
        tint = self.colours[kind] * (0.35 + 0.65 * even[..., None] / 255)
        return raw, even, tint, kind > 0

    @staticmethod
    def _picture(layers, evened: float, coloured: float) -> np.ndarray:
        """``evened`` wipes the shading off from the left, 0 to 1."""
        raw, even, tint, known = layers
        edge = int(evened * raw.shape[1])
        grey = raw.copy()
        grey[:, :edge] = even[:, :edge]
        out = np.repeat(grey[..., None], 3, 2)
        if coloured > 0:
            out[known] += coloured * (tint[known] - out[known])
        if 0 < edge < raw.shape[1]:
            out[:, max(edge - 2, 0) : edge + 2] = 255, 217, 46
        return out.astype(np.uint8)

    def beside(self, names, evened=1.0, coloured=0.0, lines=()) -> list[np.ndarray]:
        """The windows ``names``, with ``lines``: (vertices, faces, colour) of the surfaces."""
        from PIL import Image, ImageDraw

        out = []
        for name in names:
            window = self.windows[name]
            img = Image.fromarray(self._picture(self.layers[name], evened, coloured))
            draw = ImageDraw.Draw(img)
            thick = 5 if name == "close" else 3
            for v, f, colour in lines:
                for line in window.lines(v, f).tolist():
                    draw.line(line, fill=colour, width=thick)
            if "close" in names and name != "close":
                # Where the close-up is.
                close, (x0, y0) = self.windows["close"], window.corner
                w, h = (close.mm * n / 2 for n in close.size)
                x, y = close.middle
                box = (x - w - x0, y0 - y - h, x + w - x0, y0 - y + h)
                draw.rectangle([b / window.mm for b in box], outline="white", width=3)
            out.append(np.asarray(img.resize(_SIDE, Image.Resampling.BOX)))
        return out

    def sweep(self, u: float, evened: float, coloured: float) -> np.ndarray:
        """A horizontal plane, from the base of the brain (0) to its top (1), for the large view."""
        z = self.middle[2] + (1.7 * u - 0.85) * self.reach[2]
        big = self._picture(self._layers(self._whole(2, z, 0, 1, _BIG)), evened, coloured)
        return big.reshape(_BIG[1], 2, _BIG[0], 2, 3).mean((1, 3)).astype(np.uint8)


def _worth_a_look(hemis: list[_Hemi], middle: np.ndarray) -> np.ndarray:
    """Where the close-up is taken: at the largest piece of dura, or at the side of the head."""
    from scipy.spatial import KDTree

    best, place = 0, None
    for h in hemis:
        if h.unmended is None:
            continue
        far = np.linalg.norm(h.unmended - h.pial, axis=1) > 0.8
        n, _ = _normals(h.pial, h.faces, np.eye(3))
        p = h.pial[far & (np.abs(n[:, 1]) < 0.4)]  # the surface stands upright in the slice
        if len(p) > 50:
            count = KDTree(p).query_ball_point(p, 7.0, return_length=True)
            if count.max() > best:
                best, place = int(count.max()), p[count.argmax()]
    if place is not None:
        return place
    p = hemis[0].pial
    p = p[np.abs(p[:, 1] - middle[1] + 4) < 1.5]
    out = p[np.abs(p[:, 0] - middle[0]).argmax()]
    return out + [10 * np.sign(middle[0] - out[0]), 0, 0]


# ---------------------------------------------------------------------------- the scenes


@dataclass
class _Scene:
    """One step: ``paint(u, view)`` gives the large picture and the two beside it, u in 0..1."""

    step: str  # on the strip at the bottom
    title: str
    note: str
    seconds: float
    paint: Callable[[float, np.ndarray], tuple[np.ndarray, list[np.ndarray]]]
    clock: tuple[float, float]  # seconds into the run at either end
    beside: tuple[str, str] = ("from the front", "close up")
    scale: tuple[str, str] | None = None  # ends of a thickness colour bar


def _between(states: np.ndarray, u: float) -> np.ndarray:
    """The mesh at ``u`` of the way through ``states``."""
    x = min(max(u, 0.0), 1.0) * (len(states) - 1)
    k = min(int(x), len(states) - 2) if len(states) > 1 else 0
    if len(states) == 1:
        return states[0].astype(float)
    return states[k] + (x - k) * (states[k + 1].astype(float) - states[k])


def _gone(before: Take, after: Take) -> np.ndarray:
    """Per vertex of ``before``, 0 to 1: does ``after`` lack this place, or one beside it?"""
    from scipy.spatial import KDTree

    v = before.vertices[-1]
    lost = KDTree(after.vertices[-1]).query(v, distance_upper_bound=0.8)[0] > 0.6
    if not lost.any():
        return np.zeros(len(v))
    # Most handles are a few vertices, too few to see: a millimetre around them glows too.
    return np.clip(2.5 - KDTree(v[lost]).query(v, distance_upper_bound=2.5)[0], 0, 1)


@dataclass
class _Studio:
    """Everything the scenes draw from."""

    hemis: dict[str, _Hemi]
    slices: _Slices
    log: dict[str, tuple[float, list[str]]]
    began: float
    middle: np.ndarray
    table: np.ndarray = field(repr=False)  # (256, 3) thickness colours, 0 to 1

    def shapes(self, states: list[tuple], apart: float = 0.0) -> list[Shape]:
        """``states``: vertices, faces, colour for each hemisphere; ``apart`` parts them, 0..1."""
        out = []
        for h, (v, f, c) in zip(self.hemis.values(), states, strict=True):
            left = h.home[0] < self.middle[0]
            colour = np.broadcast_to(c, (len(v), 3))
            middle = (1 - apart) * self.middle + apart * h.home
            alone = len(self.hemis) == 1
            at = 0.5 if alone else 0.5 + (-0.25 if left else 0.25) * apart
            out.append(Shape(v, f, colour, middle, (at, 0.5)))
        return out

    def brain(self, states, view, apart: float = 0.0) -> np.ndarray:
        """The large picture; the two halves of a parted brain turn each about itself."""
        x, y, z = self.slices.reach
        near = 0.46 * min(_BIG[0] / max(x, y), _BIG[1] / (z + 0.2 * y))
        far = 0.24 * _BIG[0] / 100
        return draw_shapes(self.shapes(states, apart), view, near * (far / near) ** apart, _BIG)

    def beside(self, lines) -> list[np.ndarray]:
        return self.slices.beside(("front", "close"), lines=lines)

    def lines(self, whites=None, pials=None) -> list[tuple]:
        """Surfaces for the slices; the halves in the order of ``hemis``."""
        out = []
        for vs, colour in ((whites, WHITE), (pials, AFTER)):
            for h, v in zip(self.hemis.values(), vs or (), strict=False):
                faces = h.faces
                if isinstance(v, tuple):
                    v, faces = v
                out.append((v, faces, colour))
        return out

    def when(self, name: str, last: bool = True) -> float:
        """Seconds into the run at which a take of the slower side ended (or began)."""
        t = [h.takes[name].times[-1 if last else 0] for h in self.hemis.values()]
        return max(float(x) for x in t) - self.began

    def notes(self, step: str) -> list[str]:
        return self.log.get(step, (0.0, []))[1]


def _scenes(s: _Studio) -> list[_Scene]:
    hs = list(s.hemis.values())
    out: list[_Scene] = []
    lined = s.log.get("scans lined up", (0.0, []))[0]
    known = lined + s.log.get("brain, tissue, labels", (0.0, []))[0]

    sides = ("from the front", "from the side")

    def volume(start: float, stop: float, evened, coloured):
        def paint(u, view):
            e, c = evened(u), coloured(u)
            sweep = s.slices.sweep(start + (stop - start) * u, e, c)
            return sweep, s.slices.beside(("front", "side"), e, c)

        return paint

    out.append(_Scene("scan", "The scan", "as the tool was given it, before any correction", 3.0,
                      volume(0.12, 0.42, lambda u: 0.0, lambda u: 0.0), (0, lined),
                      beside=sides))  # fmt: skip
    out.append(_Scene("brightness", "Brightness evened",
                      "the coil's shading is fitted together with the tissue and divided out", 2.6,
                      volume(0.42, 0.62, lambda u: _ease(1.2 * u), lambda u: 0.0),
                      (lined, (lined + known) / 2), beside=sides))  # fmt: skip
    out.append(_Scene("tissue", "Tissue and deep structures",
                      "white matter, cortex, fluid, deep gray matter, cerebellum and brainstem", 3.0,
                      volume(0.62, 0.9, lambda u: 1.0, lambda u: 0.75 * _ease(2 * u)),
                      ((lined + known) / 2, known), beside=sides))  # fmt: skip

    def still(name: str, fades: str | None):
        """One mesh turning; what the next one no longer has glows in the second half."""
        takes = [h.takes[name] for h in hs]
        gone = [_gone(t, h.takes[fades]) if fades else None for t, h in zip(takes, hs, strict=True)]

        def paint(u, view):
            states = []
            for t, g in zip(takes, gone, strict=True):
                c = np.tile(_CREAM, (len(t.vertices[-1]), 1))
                if g is not None:
                    c += _ease(3 * u - 1) * g[:, None] * (_AMBER - c)
                states.append((t.vertices[-1], t.faces.astype(np.int64), c))
            whites = [(t.vertices[-1].astype(float), t.faces.astype(np.int64)) for t in takes]
            return s.brain(states, view), s.beside(s.lines(whites))

        return paint

    first = s.notes("first mesh")
    out.append(_Scene("first mesh", "First mesh of the white matter",
                      f"{_total(first, 'vertices'):,} vertices and {_total(first, 'handles'):,} "
                      "handles and holes that no brain has (amber)", 3.2,
                      still("first mesh", "handles"), (known, s.when("first mesh"))))  # fmt: skip
    tubes = _total(s.notes("arteries and optic nerve"), "taken off")
    out.append(_Scene("vessels", "Handles cut; vessels come off",
                      f"one closed sheet a side now; {tubes} arteries and nerves still hang on it "
                      "(amber)", 3.0,
                      still("handles", "arteries"), (s.when("first mesh"), s.when("arteries"))))  # fmt: skip

    def to_white(u, view):
        whites = [_between(h.takes["white"].vertices, _ease(1.1 * u)) for h in hs]
        states = [(v, h.faces, _CREAM * h.shade) for v, h in zip(whites, hs, strict=True)]
        return s.brain(states, view), s.beside(s.lines(whites))

    points = _total(s.notes("even triangles"), "vertices")
    out.append(_Scene("white", "White surface",
                      f"{points:,} vertices move to the border of white and gray matter", 3.6,
                      to_white, (s.when("arteries"), s.when("white"))))  # fmt: skip

    def to_pial(u, view):
        pials = [_between(np.concatenate([h.white[None], h.takes["pial"].vertices]), _ease(1.1 * u))
                 for h in hs]  # fmt: skip
        states = []
        for v, h in zip(pials, hs, strict=True):
            mm = np.linalg.norm(v - h.white, axis=1)
            c = s.table[np.clip(255 * mm / _THICK_MM, 0, 255).astype(int)]
            states.append((v, h.faces, c))
        return s.brain(states, view), s.beside(s.lines([h.white for h in hs], pials))

    out.append(_Scene("pial", "Pial surface",
                      "from there outwards to the fluid; the way it has gone is about the thickness of "
                      "cortex", 4.4, to_pial, (s.when("white"), s.when("pial")),
                      scale=("0", f"{_THICK_MM:g} mm")))  # fmt: skip

    parts = [float(n.split("%")[0]) for n in s.notes("dura off the pial") if "%" in n]
    share = np.mean(parts) if parts else 0.0
    if all(h.unmended is not None for h in hs) and share >= 0.1:

        def mend(u, view):
            now = [h.unmended + _ease(2 * u - 0.7) * (h.pial - h.unmended) for h in hs]
            states = []
            for v, h in zip(now, hs, strict=True):
                left = np.clip(np.linalg.norm(h.pial - h.unmended, axis=1) / 0.6, 0, 1)
                c = _ROSE * h.shade
                c = c + (_ease(4 * u) * left)[:, None] * (_AMBER - c)
                states.append((v, h.faces, c))
            return s.brain(states, view), s.beside(s.lines([h.white for h in hs], now))

        after = s.when("pial") + s.log.get("dura off the pial", (0.0, []))[0]
        out.append(_Scene("dura", "Out of the dura",
                          "where the other scans show that it ran into dura or a sinus (amber, "
                          f"{share:.1f}% of cortex), it is drawn back", 3.8, mend, (s.when("pial"), after)))  # fmt: skip

    def blow(u, view):
        e = _ease(1.4 * u - 0.3)  # first parted, so that the halves do not swell into each other
        # It starts as the pial it was, and draws back to the white, which is what is inflated.
        out_there, plain = 1 - _ease(4 * u), _ease(4 * u)
        states = [
            (
                h.home + _between(h.inflated, e) + out_there * (h.pial - h.white),
                h.faces,
                _ROSE * h.shade + plain * (h.folds - _ROSE * h.shade),
            )
            for h in hs
        ]
        return s.brain(states, view, _ease(2.4 * u)), ending

    ending = s.beside(s.lines([h.white for h in hs], [h.pial for h in hs]))
    out.append(_Scene("inflate", "Inflated", "every vertex goes to the middle of its neighbours; "
                      "sulci stay dark", 3.6, blow,
                      (s.when("inflated", False), s.when("inflated"))))  # fmt: skip
    done = s.when("inflated") + s.log.get("sphere", (0.0, []))[0]

    def ball(h: _Hemi, u: float) -> np.ndarray:
        v = h.inflated[-1] + u * (h.sphere - h.inflated[-1])
        # Half-way the straight path runs through the middle; keep the size it should have.
        far = np.linalg.norm(v, axis=1, keepdims=True)
        want = (1 - u) * np.linalg.norm(h.inflated[-1], axis=1, keepdims=True) + u * 96
        return v * (1 + u * (want / np.maximum(far, 1e-6) - 1))

    def unfold(u, view):
        states = [(h.home + ball(h, _ease(1.1 * u)), h.faces, h.folds) for h in hs]
        return s.brain(states, view, 1.0), ending

    out.append(_Scene("sphere", "A sphere", "laid out with as little stretching as possible", 2.8,
                      unfold, (s.when("inflated"), done)))  # fmt: skip
    ends_at = done
    if all(h.average is not None for h in hs):
        out += _on_the_average(s, done)
        ends_at = out[-1].clock[1]
    total = ends_at + s.log.get("region labels and tables", (0.0, []))[0]
    named = [h.folds if h.regions is None else h.regions for h in hs]
    last = out[-1].step

    def back(u, view):
        states = []
        for h, colour in zip(hs, named, strict=True):
            if u < 0.45:
                start = h.sphere if h.registered is None else h.registered
                v = start + _ease(u / 0.45) * (h.inflated[-1] - start)
            else:
                v = _between(h.inflated, 1 - _ease((u - 0.45) / 0.55))
                v = v + _ease((u - 0.6) / 0.4) * (h.pial - h.white)
            states.append((h.home + v, h.faces, colour * (1 - _ease(2 * u - 1) * (1 - h.shade))))
        return s.brain(states, view, 1 - _ease(2.2 * u - 1.0)), ending

    out.append(_Scene(last, "And back", "every vertex kept its place in cortex", 3.6, back,
                      (total, total)))  # fmt: skip

    def finished(u, view):
        states = [(h.pial, h.faces, c * h.shade) for h, c in zip(hs, named, strict=True)]
        return s.brain(states, view), ending

    mm = np.concatenate([h.thickness[h.thickness > 0] for h in hs])
    out.append(_Scene(last, "Done", f"cortex is {np.median(mm):.2f} mm thick in the middle; "
                      "yellow the white surface, green the pial", 4.0, finished,
                      (total, total)))  # fmt: skip
    return out


def _on_the_average(s: _Studio, begins: float) -> list[_Scene]:
    """Lining up with the average brain, and its region names."""
    from scipy.spatial.transform import Rotation, Slerp

    hs = list(s.hemis.values())
    paths = [Slerp([0, 1], Rotation.from_matrix([np.eye(3), h.turn])) for h in hs]

    def average(view) -> list[np.ndarray]:
        pictures = []
        for h in hs:
            assert h.average is not None
            v, f, c = h.average
            shape = Shape(v, f, c, np.zeros(3))
            pictures.append(draw_shapes([shape], view, 0.47 * _SIDE[1] / 98, _SIDE))
        return pictures

    def on_average(h: _Hemi, path, u: float) -> np.ndarray:
        assert h.registered is not None
        turned = h.sphere @ path(_ease(2 * u)).as_matrix().T
        v = turned + _ease(2 * u - 1) * (h.registered - turned)
        return v * (96 / np.linalg.norm(v, axis=1, keepdims=True))

    def align(u, view):
        states = [(h.home + on_average(h, p, 1.05 * u), h.faces, h.folds)
                  for h, p in zip(hs, paths, strict=True)]  # fmt: skip
        return s.brain(states, view, 1.0), average(view)

    ends = begins + s.log.get("alignment to fsaverage", (0.0, []))[0]
    names = ("the average brain, left", "the average brain, right")
    if len(hs) == 1:
        names = ("the average brain", "")
    out = [_Scene("average", "Lined up with the average brain",
                  "turned, then warped until its folds lie on those of fsaverage (right)", 4.0,
                  align, (begins, ends), beside=names)]  # fmt: skip
    if any(h.regions is None for h in hs):
        return out

    def colour(u, view):
        states = [(h.home + h.registered, h.faces, h.folds + _ease(1.4 * u) * (h.regions - h.folds))
                  for h in hs]  # fmt: skip
        return s.brain(states, view, 1.0), average(view)

    out.append(_Scene("regions", "Region names from the average brain",
                      "34 a side, and 74 of a finer atlas", 2.2, colour, (ends, ends),
                      beside=names))  # fmt: skip
    return out


# ------------------------------------------------------------------------ putting it together


def _caption(frame: np.ndarray, scenes: list[_Scene], k: int, u: float, table) -> np.ndarray:
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    scene = scenes[k]

    def text(xy, words, size, fill=style.INK, bold=False, anchor="la"):
        draw.text(xy, words, font=style.pil_font(size, bold), fill=fill, anchor=anchor)

    text((20, 12), scene.title, 24, bold=True)
    text((20, 43), scene.note, 13, style.INK2)
    now = scene.clock[0] + min(1.0, u) * (scene.clock[1] - scene.clock[0])
    text((SIZE[0] - 20, 12), f"{int(now) // 60}:{int(now) % 60:02d}", 24, bold=True, anchor="ra")
    text((SIZE[0] - 20, 43), "into the run", 13, style.INK2, anchor="ra")
    x = SIZE[0] - _GAP - _SIDE[0]
    for m, words in enumerate(scene.beside):
        at = (x + 8, _TOP + 7 + m * (_SIDE[1] + 8))
        if words:
            draw.rectangle(draw.textbbox(at, words, font=style.pil_font(12)), fill=style.SURFACE)
        text(at, words, 12, style.INK2)
    if scene.scale:
        bar = (255 * table[np.linspace(0, 255, 180).astype(int)]).astype(np.uint8)
        y = _TOP + _BIG[1] - 26
        img.paste(Image.fromarray(np.repeat(bar[None], 10, 0)), (48, y))
        text((40, y - 2), scene.scale[0], 12, style.INK2, anchor="ra")
        text((236, y - 2), scene.scale[1], 12, style.INK2)
    steps = list(dict.fromkeys(s.step for s in scenes))
    here = steps.index(scene.step)
    same = [j for j, s in enumerate(scenes) if s.step == scene.step]
    part = (same.index(k) + min(u, 1.0)) / len(same)
    wide = (SIZE[0] - 40) / len(steps)
    y = SIZE[1] - 34
    for j, name in enumerate(steps):
        x0 = 20 + j * wide
        draw.rectangle((x0, y, x0 + wide - 6, y + 4), fill=style.GRID)
        full = 1.0 if j < here else part if j == here else 0.0
        if full > 0:
            draw.rectangle((x0, y, x0 + full * (wide - 6), y + 4), fill=style.YELLOW)
        text((x0, y + 9), name, 12, style.INK if j == here else style.MUTED, bold=j == here)
    return np.asarray(img)


def _paint(scenes: list[_Scene], k: int, u: float, seconds: float, tilt: float) -> np.ndarray:
    view = camera(200.0 - _TURN * seconds, tilt)
    big, beside = scenes[k].paint(u, view)
    out = np.empty((SIZE[1], SIZE[0], 3), np.uint8)
    out[:] = style.hex_rgb(style.SURFACE)
    out[_TOP : _TOP + _BIG[1], _GAP : _GAP + _BIG[0]] = big
    x = SIZE[0] - _GAP - _SIDE[0]
    for m, picture in enumerate(beside):
        y = _TOP + m * (_SIDE[1] + 8)
        out[y : y + _SIDE[1], x : x + _SIDE[0]] = picture
    return out


def frames(
    folder: str | Path,
    reels: dict[str, Path],
    fsaverage: str | Path | None = None,
    threads: int = 4,
    every: int = 1,
) -> Iterator[np.ndarray]:
    """``(720, 1280, 3)`` uint8 pictures, one after the other; ``every`` skips some, to look."""
    from fastfuncstuff.qc.render import lut

    folder = Path(folder)
    average = Path(fsaverage) if fsaverage else None
    with ThreadPoolExecutor(max(1, len(reels))) as pool:
        read_all = {h: pool.submit(_read_hemi, folder, h, p, average) for h, p in reels.items()}
        hemis = {h: job.result() for h, job in read_all.items()}
    every_point = np.concatenate([h.pial for h in hemis.values()])
    low, high = every_point.min(0), every_point.max(0)
    middle = (low + high) / 2
    sides = list(hemis.values())
    place = _worth_a_look(sides, middle)
    slices = _Slices(folder, middle, (high - low) / 2, sides[0].home[0], place)
    log = read_log(folder)
    # The run began as long before the first mesh as the log says its steps took until there.
    until = ("scans lined up", "brain, tissue, labels", "first mesh")
    began = min(float(h.takes["first mesh"].times[0]) for h in hemis.values())
    began -= sum(log.get(step, (0.0, []))[0] for step in until)
    table = lut("viridis").astype(float) / 255
    studio = _Studio(hemis, slices, log, began, middle, table)
    scenes = _scenes(studio)
    plan, seconds = [], 0.0
    for k, scene in enumerate(scenes):
        n = round(scene.seconds * FPS)
        plan += [(k, i, n, seconds + i / FPS) for i in range(n)]
        seconds += scene.seconds

    def make(k: int, i: int, n: int, at: float) -> np.ndarray:
        # Level when it starts, seen a little from above as the brain takes shape.
        tilt = 12.0 + 8.0 * np.sin(at / 9.0)
        out = _paint(scenes, k, i / (n - 1), at, tilt)
        if k and i < _FADE:
            share = (i + 1) / (_FADE + 1)
            before = _paint(scenes, k - 1, 1.0, at, tilt)
            out = (before + share * (out.astype(np.float32) - before)).astype(np.uint8)
        return out

    waiting: deque = deque()
    with ThreadPoolExecutor(max(1, threads)) as pool:
        for k, i, n, at in plan[::every]:
            waiting.append((k, i / (n - 1), pool.submit(make, k, i, n, at)))
            # Letters are put on here, one frame at a time: fonts are not for several threads.
            while len(waiting) > 2 * threads:
                j, u, job = waiting.popleft()
                yield _caption(job.result(), scenes, j, u, table)
        while waiting:
            j, u, job = waiting.popleft()
            yield _caption(job.result(), scenes, j, u, table)


def write(
    folder: str | Path,
    reels: dict[str, Path],
    path: str | Path,
    fsaverage: str | Path | None = None,
    threads: int = 4,
) -> str:
    """Draw the movie into ``path``; returns where it went, a small GIF if there is no ffmpeg."""
    from fastfuncstuff.viz.encode import find_ffmpeg, write_movie

    path = Path(path)
    if find_ffmpeg() is not None:
        drawn = frames(folder, reels, fsaverage, threads)
        return write_movie(drawn, str(path.with_suffix(".mp4")), FPS, "mp4")
    every = 4
    small = (f[::2, ::2] for f in frames(folder, reels, fsaverage, threads, every))
    return write_movie(small, str(path.with_suffix(".gif")), FPS // every, "gif")


__all__ = ["FPS", "Shape", "camera", "draw_shapes", "frames", "rotation_between", "write"]
