"""Whole-cortex figures: hemispheres from named views, data over a folding underlay.

Every panel is one hemisphere seen from one view, orthographic, and every panel in a
figure shares one millimetre-per-pixel scale (a flat map, unfolded, has its own).
Panels sit in two columns, left hemisphere left, about a centre seam. Lateral,
ventral, dorsal and flat put the two occipital poles together at the seam, so a row
reads as one brain opened out; medial, with each hemisphere kept in its own column,
cannot (a hemisphere seen from its other side is mirrored), and has the frontal
poles there instead.

Colour is decided per pixel, not per vertex. The rasterizer hands back each pixel's
triangle and barycentric weights; the curvature, the data, its keep mask and the
normal are interpolated there, and only then binarised, thresholded or shaded -- so
a gyral crown or a cluster edge follows the interpolated line through the triangle
instead of a vertex staircase.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rasterize import Raster, rasterize

__all__ = [
    "VIEWS",
    "Borders",
    "HemiScene",
    "Overlay",
    "render_figure",
    "render_panel",
    "underlay_field",
    "view_basis",
]

_X, _Y, _Z = np.eye(3)

#: (right, up) on screen for each view and hemisphere, in scanner RAS. The camera
#: looks along -(right x up). Lateral, ventral and dorsal put each hemisphere's
#: posterior toward the centre seam (lh's to the right, rh's to the left), so
#: occipital poles meet; ventral and dorsal keep that by turning the hemisphere a
#: quarter -- its lateral edge up from below, its medial edge up from above. Medial
#: is lateral's camera moved to the other side, so there the frontal poles meet.
#: Anterior and posterior are the plain front and back views.
_AXES: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {
    ("lateral", "lh"): (-_Y, _Z),
    ("lateral", "rh"): (_Y, _Z),
    ("medial", "lh"): (_Y, _Z),
    ("medial", "rh"): (-_Y, _Z),
    ("ventral", "lh"): (-_Y, -_X),
    ("ventral", "rh"): (_Y, _X),
    ("dorsal", "lh"): (-_Y, _X),
    ("dorsal", "rh"): (_Y, -_X),
    ("anterior", "lh"): (-_X, _Z),
    ("anterior", "rh"): (-_X, _Z),
    ("posterior", "lh"): (_X, _Z),
    ("posterior", "rh"): (_X, _Z),
    # A flat patch is laid in the axial plane by viewer.surface3d.flat_layout,
    # posterior already toward the other hemisphere: look straight down at it.
    ("flat", "lh"): (_X, _Y),
    ("flat", "rh"): (_X, _Y),
}

#: Views a figure can have, in the order -help lists them.
VIEWS = ("lateral", "medial", "ventral", "dorsal", "anterior", "posterior", "flat")


def view_basis(view: str, hemi: str) -> np.ndarray:
    """``(3, 3)`` rows: the screen's right, up and toward-camera axes in scanner RAS."""
    try:
        right, up = _AXES[(view, hemi)]
    except KeyError:
        raise ValueError(f"no view {view!r} for {hemi!r}; views are {', '.join(VIEWS)}") from None
    return np.stack([right, up, np.cross(right, up)])


def underlay_field(curv: np.ndarray | None, mode: str, n: int) -> np.ndarray:
    """Per-vertex folding in [-1, 1], positive = sulcal (FreeSurfer's sign).

    ``binary`` keeps the raw curvature: it is binarised per pixel, after
    interpolation, so the gyral/sulcal line is smooth. ``curv`` and ``sulc`` are
    scaled to their 98th percentile so subjects look alike.
    """
    if mode == "off" or curv is None:
        return np.zeros(n, np.float32)
    v = np.nan_to_num(np.asarray(curv, np.float64))
    if mode == "binary":
        return v.astype(np.float32)
    top = float(np.percentile(np.abs(v), 98)) or 1.0
    return np.clip(v / top, -1.0, 1.0).astype(np.float32)


@dataclass
class Overlay:
    """Per-vertex data drawn over the underlay."""

    values: np.ndarray  # (V,)
    keep: np.ndarray  # (V,) bool: drawn where True
    table: np.ndarray  # (256, 3) uint8
    lo: float
    hi: float
    alpha: float = 1.0
    nearest: bool = False  # heaviest corner per pixel (labels), not a blend
    outline: bool = False  # a dark line round every kept region


@dataclass
class Borders:
    """ROI outlines: a label per vertex (0 = none), drawn where the label changes."""

    labels: np.ndarray  # (V,) int
    colours: dict[int, tuple[int, int, int]] = field(default_factory=dict)
    default: tuple[int, int, int] = (255, 255, 255)  # labels without a colour
    names: dict[int, str] = field(default_factory=dict)
    show_names: bool = False
    width: float = 1.0  # line width, output pixels

    def lut(self) -> np.ndarray:
        n = int(max(self.labels.max(initial=0), max(self.colours, default=0))) + 1
        out = np.tile(np.asarray(self.default, np.float64), (n, 1))
        for k, c in self.colours.items():
            out[k] = c
        return out


@dataclass
class HemiScene:
    """One hemisphere as drawn: a shape, its folding, optional data."""

    hemi: str
    positions: dict[str, np.ndarray]  # view -> (V, 3); "flat" may differ from the rest
    faces: dict[str, np.ndarray]  # view -> (F, 3); a flat patch draws only its own faces
    underlay: np.ndarray  # (V,) from underlay_field
    underlay_mode: str = "binary"
    contrast: float = 1.0
    overlay: Overlay | None = None
    borders: Borders | None = None
    #: Faces wound outward (FreeSurfer surfaces): back faces can be skipped.
    #: Never for a flat patch, whose layout may be a reflection.
    closed: dict[str, bool] = field(default_factory=dict)
    _normals: dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    def normals(self, view: str) -> np.ndarray:
        """Vertex normals of the shape ``view`` draws, once per shape (views share one)."""
        pos, faces = self.positions[view], self.faces[view]
        key = id(pos) ^ (id(faces) << 1)
        if key not in self._normals:
            self._normals[key] = _vertex_normals(
                np.asarray(pos, np.float64), np.asarray(faces, np.int64)
            )
        return self._normals[key]


def _face_normals(p: np.ndarray, f: np.ndarray) -> np.ndarray:
    return np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])


def _vertex_normals(p: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = _face_normals(p, f)
    flat = f.ravel()
    n = np.stack(
        [np.bincount(flat, weights=np.repeat(fn[:, c], 3), minlength=len(p)) for c in range(3)], 1
    )
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _used(faces: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(np.asarray(faces).ravel(), minlength=n).astype(bool)


def panel_extent(scene: HemiScene, view: str) -> tuple[float, float, float, float]:
    """``(u_min, u_max, v_min, v_max)`` of the drawn faces on screen, mm."""
    basis = view_basis(view, scene.hemi)
    pos = scene.positions[view]
    p = pos[_used(scene.faces[view], len(pos))].astype(np.float64)
    u, v = p @ basis[0], p @ basis[1]
    return float(u.min()), float(u.max()), float(v.min()), float(v.max())


def _grey(field: np.ndarray, mode: str, contrast: float) -> np.ndarray:
    """Underlay grey level per pixel from the interpolated folding field."""
    if mode == "binary":
        # FreeSurfer's binary colour: gyri light, sulci dark.
        return 0.54 - 0.12 * contrast * np.sign(field)
    if mode == "off":
        return np.full(field.shape, 0.6)
    return 0.56 - 0.2 * contrast * field


def render_panel(
    scene: HemiScene,
    view: str,
    px_per_mm: float,
    supersample: int = 2,
    background: tuple[int, int, int] | None = (0, 0, 0),
    extent: tuple[float, float, float, float] | None = None,
    anchors: list | None = None,
) -> np.ndarray:
    """``(H, W, 4)`` uint8 RGBA image of one hemisphere from ``view``.

    ``background`` None leaves it transparent (alpha = the drawn share of each
    pixel); a colour is composited in and alpha is 255. ``anchors``, when given, is
    extended with ``(x, y, name)`` where each named ROI should be labelled.

    The panel spans ``extent`` (screen mm, :func:`panel_extent` by default) at
    ``px_per_mm``, drawn ``supersample`` times larger and box-filtered down, which is
    the antialiasing.
    """
    basis = view_basis(view, scene.hemi)
    pos = scene.positions[view].astype(np.float64)
    faces = np.asarray(scene.faces[view], np.int64)
    u0, u1, v0, v1 = extent if extent is not None else panel_extent(scene, view)
    ss = max(int(supersample), 1)
    scale = px_per_mm * ss
    width = max(int(np.ceil((u1 - u0) * px_per_mm)), 1) * ss
    height = max(int(np.ceil((v1 - v0) * px_per_mm)), 1) * ss
    u, v, z = pos @ basis[0], pos @ basis[1], pos @ basis[2]
    xy = np.stack([(u - u0) * scale, (v1 - v) * scale], axis=1)
    if scene.closed.get(view, False):
        faces = faces[_face_normals(pos, faces) @ basis[2] > 0]
    r: Raster = rasterize(xy, faces, width, height, depth=z)

    # Everything per pixel is computed at the drawn pixels only, from one gather.
    ov = scene.overlay
    fields = [scene.normals(view), scene.underlay[:, None]]
    if ov is not None and not ov.nearest:
        fields += [ov.keep[:, None], np.nan_to_num(ov.values)[:, None]]
    at = r.at_inside(np.concatenate(fields, axis=1).astype(np.float64))
    n = at[:, :3] / np.maximum(np.linalg.norm(at[:, :3], axis=1, keepdims=True), 1e-12)
    n *= np.where(n @ basis[2] < 0, -1.0, 1.0)[:, None]  # light the side the camera sees
    light = basis[2] + 0.35 * basis[1] - 0.25 * basis[0]
    light /= np.linalg.norm(light)
    diffuse = np.clip(n @ light, 0.0, 1.0)
    grey = _grey(at[:, 3], scene.underlay_mode, scene.contrast)
    col = np.repeat((grey * (0.45 + 0.55 * diffuse))[:, None], 3, axis=1) * 255.0
    kept = np.zeros(len(at), bool)
    if ov is not None:
        if ov.nearest:
            pair = r.at_inside(np.stack([ov.keep, np.nan_to_num(ov.values)], 1), nearest=True)
            keep, vals = pair[:, 0], pair[:, 1]
        else:
            keep, vals = at[:, 4], at[:, 5]
        kept = keep >= 0.5
        if kept.any():
            span = ov.hi - ov.lo if ov.hi != ov.lo else 1.0
            idx = np.round(np.clip((vals[kept] - ov.lo) / span, 0, 1) * 255).astype(int)
            c = ov.table[idx].astype(np.float64) * (0.6 + 0.4 * diffuse[kept])[:, None]
            col[kept] = ov.alpha * c + (1.0 - ov.alpha) * col[kept]
    img = np.zeros((height * width, 3), np.float64)
    img[r.inside] = col
    img = img.reshape(height, width, 3)
    if ov is not None and ov.outline and kept.any():
        k = np.zeros(height * width, bool)
        k[np.flatnonzero(r.inside)[kept]] = True
        k = k.reshape(height, width)
        pad = np.pad(k, 1, mode="edge")
        interior = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
        img[k & ~interior] = 20.0
    names = []
    if scene.borders is not None and scene.borders.labels.any():
        names = _draw_borders(img, r, scene.borders, ss)
    # Box filter: colour averaged over the drawn subpixels only, and the drawn share
    # as alpha, so an edge pixel is the surface's colour at partial cover -- right
    # over any background, including none.
    blocks = (height // ss, ss, width // ss, ss)
    cover = r.inside.reshape(height, width).astype(np.float64).reshape(blocks).mean(axis=(1, 3))
    rgb = img.reshape(*blocks, 3).sum(axis=(1, 3)) / np.maximum(cover * ss * ss, 1e-12)[..., None]
    if background is not None:
        rgb = rgb * cover[..., None] + np.asarray(background, np.float64) * (1.0 - cover[..., None])
        cover = np.ones_like(cover)
    out = np.concatenate([rgb, cover[..., None] * 255.0], axis=-1)
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    if anchors is not None:
        anchors.extend(names)
    return out


def _draw_borders(img: np.ndarray, r: Raster, b: Borders, ss: int) -> list:
    """Paint ROI borders into the supersampled ``img`` in place; return name anchors.

    A pixel is on a border when a pixel within the line's half-width carries another
    label (both drawn; the edge of the surface is not a border). It takes its own
    label's colour, or its neighbour's where it has none, so a region's outline is in
    its colour all the way round. Labels per pixel are the heaviest corner's, never
    a blend.
    """
    h, w = img.shape[:2]
    lab = np.full(h * w, -1, np.int64)
    lab[r.inside] = r.at_inside(b.labels.astype(np.float64), nearest=True).astype(np.int64)
    lab = lab.reshape(h, w)
    rad = max(1, int(round(b.width * ss / 2)))
    pad = np.pad(lab, rad, constant_values=-1)
    edge = np.zeros((h, w), bool)
    colour_of = np.where(lab > 0, lab, 0)
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            if (dy, dx) == (0, 0) or abs(dy) + abs(dx) > rad:
                continue
            nb = pad[rad + dy : rad + dy + h, rad + dx : rad + dx + w]
            hit = (lab >= 0) & (nb >= 0) & (nb != lab)
            edge |= hit
            colour_of = np.where(hit & (colour_of == 0) & (nb > 0), nb, colour_of)
    edge &= colour_of > 0
    img[edge] = b.lut()[colour_of[edge]]
    if not (b.show_names and b.names):
        return []
    from scipy.ndimage import distance_transform_edt

    # Each region named once, at its pixel deepest inside (a ring's centre -- V2
    # around V1 -- lies in its neighbour), if it shows enough of itself here.
    small = lab[::ss, ::ss]
    out = []
    for k, name in b.names.items():
        m = small == k
        if m.sum() < 60:
            continue
        ys, xs = np.nonzero(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        d = distance_transform_edt(np.pad(m[y0:y1, x0:x1], 1))[1:-1, 1:-1]
        iy, ix = np.unravel_index(int(np.argmax(d)), d.shape)
        out.append((int(x0 + ix), int(y0 + iy), name))
    return out


def render_figure(
    scenes: dict[str, HemiScene],
    views: list[str],
    width: int = 1600,
    supersample: int = 2,
    background: tuple[int, int, int] | None = (0, 0, 0),
    label_color: tuple[int, int, int] = (143, 142, 136),
    gap_px: int = 12,
    row_labels: bool = True,
):
    """An RGBA PIL image: one row per view, lh left of the centre seam, rh right of it.

    ``background`` None makes everything but the hemispheres (and row labels)
    transparent.

    One scale for every folded view, chosen so the widest panel fills its side of the
    seam; a flat row has its own, at most as wide (see below). A
    hemisphere missing from ``scenes`` leaves its side of every row empty.
    """
    from PIL import Image, ImageDraw

    from fastfuncstuff.qc import style

    hemis = [h for h in ("lh", "rh") if h in scenes]
    if not hemis:
        raise ValueError("nothing to draw: no hemisphere")
    ext = {(v, h): panel_extent(scenes[h], v) for v in views for h in hemis}
    margin = 16
    usable = width - 2 * margin - gap_px

    def fit(vs: list[str]) -> float:
        half_mm = max(ext[(v, h)][1] - ext[(v, h)][0] for v in vs for h in hemis)
        return usable / (2.0 * half_mm)  # widest panel fills one side of the seam

    folded = [v for v in views if v != "flat"]
    scale = {v: fit(folded) for v in folded}
    if "flat" in views:
        # A flat map is unfolded cortex, several times wider than any folded view:
        # on the shared scale it would shrink every other row. It gets its own, no
        # wider than the folded rows -- comparable within the flat row, not across.
        cap = (
            max(ext[(v, h)][1] - ext[(v, h)][0] for v in folded for h in hemis) * scale[folded[0]]
            if folded
            else usable / 2.0
        )
        flat_half = max(ext[("flat", h)][1] - ext[("flat", h)][0] for h in hemis)
        scale["flat"] = cap / flat_half
    seam = width // 2
    fill = (0, 0, 0, 0) if background is None else (*background, 255)
    rows = []
    for view in views:
        px_per_mm = scale[view]
        marks: dict[str, list] = {h: [] for h in hemis}
        tiles = {
            h: render_panel(
                scenes[h], view, px_per_mm, supersample, background, ext[(view, h)], marks[h]
            )
            for h in hemis
        }
        # Panels of a row share a vertical extent so the hemispheres sit level.
        top = max(ext[(view, h)][3] for h in hemis)
        bottom = min(ext[(view, h)][2] for h in hemis)
        row_h = int(np.ceil((top - bottom) * px_per_mm)) + 2 * gap_px
        canvas = Image.new("RGBA", (width, row_h), fill)
        for h, tile in tiles.items():
            y = gap_px + int(round((top - ext[(view, h)][3]) * px_per_mm))
            x = seam - gap_px // 2 - tile.shape[1] if h == "lh" else seam + gap_px // 2
            canvas.alpha_composite(Image.fromarray(tile, "RGBA"), (x, y))
            if marks[h]:
                draw = ImageDraw.Draw(canvas)
                font = style.pil_font(11, True)
                for mx, my, name in marks[h]:
                    # Kept whole inside the figure: a region at a panel's edge would
                    # otherwise lose the start or end of its name.
                    half = draw.textlength(name, font=font) / 2 + 3
                    cx = min(max(x + mx, half), width - half)
                    draw.text((cx, y + my), name, font=font, fill=(255, 255, 255),
                              anchor="mm", stroke_width=2, stroke_fill=(0, 0, 0))  # fmt: skip
        if row_labels:
            draw = ImageDraw.Draw(canvas)
            draw.text((margin, 6), view, font=style.pil_font(13, False), fill=label_color)
        rows.append(canvas)
    out = Image.new("RGBA", (width, sum(r.height for r in rows)), fill)
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    return out
