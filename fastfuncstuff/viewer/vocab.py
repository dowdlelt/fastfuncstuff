"""The command vocabulary and its handlers.

This is the table AFNI grew as ``afni_driver.c``. Names echo AFNI's where the
concept survived (``SET_IJK``, ``SET_THRESHOLD``) and diverge where the data
model did: there is no ``SET_UNDERLAY`` because there is no underlay role, only
a layer at the bottom of the stack.

Handlers return the aspects they actually dirtied, which is usually narrower
than what the command declares -- a crosshair move onto the same voxel dirties
nothing, and the UI is then free to skip the repaint entirely.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from fastfuncstuff.unique import sorted_unique
from fastfuncstuff.viewer import align
from fastfuncstuff.viewer.commands import Aspect, Command, CommandBus, command
from fastfuncstuff.viewer.layers import AlphaMode, Layer, SignMode
from fastfuncstuff.viewer.state import DisplayGrid, Plane, ViewerState
from fastfuncstuff.viewer.viewports import MAX_STRIP, ViewKind, clamp_grid

# ---------------------------------------------------------------------------
# navigation
# ---------------------------------------------------------------------------


@command
@dataclass(frozen=True)
class SetIJK(Command):
    """Move the crosshair to a display-grid voxel."""

    name = "SET_IJK"
    aspects = Aspect.CROSSHAIR | Aspect.GRAPH
    i: int
    j: int
    k: int


@command
@dataclass(frozen=True)
class SetXYZ(Command):
    """Move the crosshair to a scanner-millimetre location."""

    name = "SET_XYZ"
    aspects = Aspect.CROSSHAIR | Aspect.GRAPH
    x: float
    y: float
    z: float


@command
@dataclass(frozen=True)
class JumpBack(Command):
    """Swap the crosshair with where it was before its last jump (AFNI's Jumpback)."""

    name = "JUMP_BACK"
    aspects = Aspect.CROSSHAIR | Aspect.GRAPH


@command
@dataclass(frozen=True)
class SetIndex(Command):
    """Set the time index (volume) shown across the stack."""

    name = "SET_INDEX"
    aspects = Aspect.TIME | Aspect.SLICES | Aspect.GRAPH
    index: int


# ---------------------------------------------------------------------------
# viewports: the open windows
#
# Every one of these names a window. That is the whole point of the group --
# zoom, pan and "what am I locked to" were state on the viewer until there was
# more than one window, at which point they stopped describing anything.
# ---------------------------------------------------------------------------


@command
@dataclass(frozen=True)
class Denoise(Command):
    """Project a design's nuisance regressors out of a layer, as a new layer.

    ``matrix`` is an ``.xmat.1D`` (whose ColumnGroups say which columns are
    nuisance) or a plain 1D file (all of whose columns are). ``polort`` adds
    Legendre drift on top and defaults to off, because an xmat already carries
    its own.
    """

    name = "DENOISE"
    aspects = Aspect.LAYERS | Aspect.SLICES | Aspect.GRAPH
    major = True
    key: str
    matrix: str = ""
    polort: int = -1
    keep_mean: bool = True


@command
@dataclass(frozen=True)
class NewPaintLayer(Command):
    """An empty label layer on the display grid, to paint into."""

    name = "NEW_PAINT_LAYER"
    aspects = Aspect.LAYERS | Aspect.SLICES
    major = True
    key: str
    label: str = ""


@command
@dataclass(frozen=True)
class PaintStroke(Command):
    """One stroke of the paint brush: ``value`` (0 erases) at each centre, in mm.

    Recorded once per stroke, after the fact (the window paints as the mouse
    moves), with every brush centre the stroke passed through.
    """

    name = "PAINT_STROKE"
    aspects = Aspect.SLICES
    # Major so a run of strokes is never collapsed into its last one.
    major = True
    key: str
    value: int
    radius: float
    brush: str
    plane: str
    overwrite: bool
    points: str


@command
@dataclass(frozen=True)
class PaintUndo(Command):
    """Undo the last stroke on a painted layer."""

    name = "PAINT_UNDO"
    aspects = Aspect.SLICES
    major = True
    key: str


@command
@dataclass(frozen=True)
class SetTheme(Command):
    """Switch the interface palette. ``dark`` or ``light``."""

    name = "SET_THEME"
    aspects = Aspect.THEME
    theme: str


@command
@dataclass(frozen=True)
class OpenView(Command):
    """Open an image or graph window.

    The id is given rather than returned because a command has to be fully
    determined to replay: a script that says ``OPEN_VIEW V2 image axial``
    rebuilds the same window, where one that minted an id at replay time would
    drift from every later line that addresses it.
    """

    name = "OPEN_VIEW"
    aspects = Aspect.VIEWPORTS
    major = True
    view: str
    kind: str = "image"
    plane: str = "axial"


@command
@dataclass(frozen=True)
class CloseView(Command):
    name = "CLOSE_VIEW"
    aspects = Aspect.VIEWPORTS
    major = True
    view: str


@command
@dataclass(frozen=True)
class SetViewPlane(Command):
    """Point a window at a different plane, without opening another."""

    name = "SET_VIEW_PLANE"
    aspects = Aspect.VIEWPORTS | Aspect.SLICES
    view: str
    plane: str


@command
@dataclass(frozen=True)
class SetViewSolo(Command):
    """Draw only the selected layer in this window, instead of the stack."""

    name = "SET_VIEW_SOLO"
    aspects = Aspect.VIEWPORTS | Aspect.SLICES
    view: str
    on: bool


@command
@dataclass(frozen=True)
class SetViewSlab(Command):
    """Project this window's overlays across a slab ``mm`` thick (0 = off).

    ``mode`` is how a slab reduces: ``mip`` keeps, per pixel, the slice whose
    threshold statistic is largest (and its value, so colour and cut agree),
    ``minip`` the smallest, ``mean`` the average. The base layer stays one slice.
    """

    name = "SET_VIEW_SLAB"
    aspects = Aspect.VIEWPORTS | Aspect.SLICES
    view: str
    mm: float
    mode: str = "mip"


@command
@dataclass(frozen=True)
class SetViewTiles(Command):
    """One tile per visible image in this window, sharing its slice, zoom and pan."""

    name = "SET_VIEW_TILES"
    aspects = Aspect.VIEWPORTS | Aspect.SLICES
    view: str
    on: bool


@command
@dataclass(frozen=True)
class SetViewLocked(Command):
    """Whether this window follows the shared crosshair and time index.

    ``zoom`` (with ``on``) is LOCK: the window also takes the zoom of every
    other zoom-linked image window, centred on the point they share.
    """

    name = "SET_VIEW_LOCKED"
    aspects = Aspect.VIEWPORTS | Aspect.SLICES
    view: str
    on: bool
    zoom: bool = False


@command
@dataclass(frozen=True)
class SetViewPosition(Command):
    """Park an unlocked window on one slice. ``-`` puts it back on follow."""

    name = "SET_VIEW_POSITION"
    aspects = Aspect.VIEWPORTS | Aspect.SLICES
    view: str
    position: int | None = None


@command
@dataclass(frozen=True)
class SetViewGrid(Command):
    """Cells per side in a graph window: 1 -> 1 voxel, 3 -> 9, 4 -> 16."""

    name = "SET_VIEW_GRID"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    n: int


@command
@dataclass(frozen=True)
class SetViewTraces(Command):
    """Which layers a graph window plots, as comma-separated layer keys.

    Empty (or ``-``) means every time-linked layer, which is both the sensible
    default and the only selection that keeps meaning something as the stack
    grows. Naming keys is what lets a graph stay on the functional while the
    images show a stat map on an anatomy.
    """

    name = "SET_VIEW_TRACES"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    keys: str = ""


@command
@dataclass(frozen=True)
class SetViewHidden(Command):
    """Which lines a graph window leaves out, as comma-separated identities.

    A layer key, or ``mode:<key>`` for a line the mode adds (``mode:spectrum``).
    ``-`` or empty draws everything.
    """

    name = "SET_VIEW_HIDDEN"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    keys: str = ""


@command
@dataclass(frozen=True)
class SetViewRegressors(Command):
    """Design columns a graph window keeps, as comma-separated ``run:col:path``.

    Run is 1-based, as the xmat's ``Run#1Pol#0`` counts; column is the xmat's
    own 0-based index, because labels repeat (``motion[0]`` once per run).
    ``-`` or empty pins nothing.
    """

    name = "SET_VIEW_REGRESSORS"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    pins: str = ""


@command
@dataclass(frozen=True)
class SetViewTint(Command):
    """Colour a graph's cells by the overlay at their voxel."""

    name = "SET_VIEW_TINT"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    on: bool


@command
@dataclass(frozen=True)
class SetViewSharedScale(Command):
    name = "SET_VIEW_SHARED_SCALE"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    on: bool


@command
@dataclass(frozen=True)
class SetCarpetOrder(Command):
    """How a carpet's rows are sorted -- see :mod:`viewer.carpet`."""

    name = "SET_CARPET_ORDER"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    order: str


@command
@dataclass(frozen=True)
class SetViewDetrend(Command):
    """Legendre drift projected out before a carpet or a matrix is built.

    Not carpet-specific, which is why it is not called that: a correlation
    between two undetrended runs is mostly a correlation between two drifts,
    so a matrix window needs the same control for a stronger reason than the
    carpet does.
    """

    name = "SET_VIEW_DETREND"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    detrend: int


@command
@dataclass(frozen=True)
class SetViewScaling(Command):
    name = "SET_VIEW_SCALING"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    scaling: str


@command
@dataclass(frozen=True)
class SetMatrixOrder(Command):
    """How a correlation matrix's nodes are ordered -- see :mod:`viewer.matrix`.

    The most consequential control on the window. A connectivity matrix in
    atlas order is a picture of the atlas's numbering; seriated, the same
    numbers become blocks on the diagonal and the blocks are the networks.
    """

    name = "SET_MATRIX_ORDER"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    order: str


@command
@dataclass(frozen=True)
class SetViewRois(Command):
    """Which ROI layer supplies a matrix window's nodes, by layer key.

    ``-`` means the topmost ROI layer, and no ROI layer at all means the
    matrix falls back to bins of voxels grouped by how they move.
    """

    name = "SET_VIEW_ROIS"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    key: str = ""


@command
@dataclass(frozen=True)
class SetViewPanel(Command):
    """Which of the active mode's named panels a trace window shows."""

    name = "SET_VIEW_PANEL"
    aspects = Aspect.VIEWPORTS | Aspect.GRAPH
    view: str
    panel: str


@command
@dataclass(frozen=True)
class SetViewGeometry(Command):
    """Where a window sits on screen, so a saved session comes back tiled."""

    name = "SET_VIEW_GEOMETRY"
    aspects = Aspect.VIEWPORTS
    view: str
    x: int
    y: int
    w: int
    h: int


@command
@dataclass(frozen=True)
class SetZoom(Command):
    """Zoom one window. Zoom is per window; there is no viewer-wide zoom."""

    name = "SET_ZOOM"
    aspects = Aspect.VIEWPORTS | Aspect.SLICES
    view: str
    zoom: float


@command
@dataclass(frozen=True)
class SetViewTilt(Command):
    """Tilt one image window's slice about the crosshair: a 3x3 rotation, row-major, in mm."""

    name = "SET_VIEW_TILT"
    aspects = Aspect.VIEWPORTS | Aspect.SLICES
    view: str
    tilt: tuple[float, ...] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@command
@dataclass(frozen=True)
class SetViewStrip(Command):
    """An image window's neighbour strip: count (even, 0 = off), step in slices (0 = auto), zoom."""

    name = "SET_VIEW_STRIP"
    aspects = Aspect.VIEWPORTS | Aspect.SLICES
    view: str
    count: int
    step: int = 0
    zoom: float = 4.0


@command
@dataclass(frozen=True)
class SetPan(Command):
    name = "SET_PAN"
    aspects = Aspect.VIEWPORTS | Aspect.SLICES
    view: str
    x: float
    y: float


# ---------------------------------------------------------------------------
# the data selector
#
# These are the core of the viewer. Everything else -- panes, graphs, modes --
# is modular on top of picking a directory, a base image and what goes over it.
# ---------------------------------------------------------------------------


@command
@dataclass(frozen=True)
class Read(Command):
    """Read a directory into the catalog the pickers draw from."""

    name = "READ"
    aspects = Aspect.NOTHING
    major = True
    directory: str
    recursive: bool = False


@command
@dataclass(frozen=True)
class ReadFiles(Command):
    """Fill the catalog from named files, without opening their directories."""

    name = "READ_FILES"
    aspects = Aspect.NOTHING
    major = True
    paths: tuple[str, ...]


@command
@dataclass(frozen=True)
class Load(Command):
    """Read a dataset into the stack, on top.

    The one load verb. There used to be three -- SET_UNDERLAY, SET_OVERLAY and
    ADD_OVERLAY -- because the viewer inherited AFNI's idea that a dataset
    arrives as one of two kinds of thing. It does not: a layer is a layer, and
    which one is at the bottom is an arrangement, not an identity. The three
    are still understood so that recorded scripts replay, but nothing in the
    interface issues them.
    """

    name = "LOAD"
    aspects = Aspect.LAYERS | Aspect.SLICES | Aspect.GRID
    major = True
    path: str
    key: str = ""


@command
@dataclass(frozen=True)
class LoadSurfaces(Command):
    """Read a FreeSurfer subject's surfaces and outline them on the slices.

    ``hemis`` is comma-separated. The meshes are placed in scanner RAS from
    the geometry each surface file carries, so they land on whatever anatomy
    shares that space -- no SUMA spec, no surface volume to align.
    """

    name = "LOAD_SURFACES"
    aspects = Aspect.SLICES
    major = True
    subject_dir: str
    hemis: str = "lh,rh"
    #: A template mesh to show the subject on (``onavg-ico64``: placed through
    #: sphere.reg, view-only); empty or ``native`` is the subject's own mesh.
    space: str = ""


@command
@dataclass(frozen=True)
class ShowSurfaces(Command):
    """Which surfaces are outlined, comma-separated (``white,pial``); empty hides all."""

    name = "SHOW_SURFACES"
    aspects = Aspect.SLICES
    names: str = ""


@command
@dataclass(frozen=True)
class SetOutlineWidth(Command):
    """Width of the surface outlines on the slices, in screen pixels."""

    name = "SET_OUTLINE_WIDTH"
    aspects = Aspect.SLICES
    width: float = 1.25


@command
@dataclass(frozen=True)
class SetSurfaceEditing(Command):
    """Presses near a white/pial outline grab it rather than move the crosshair."""

    name = "SET_SURFACE_EDITING"
    aspects = Aspect.SLICES
    on: bool


@command
@dataclass(frozen=True)
class SetSurfaceBrush(Command):
    """The editing brush: radius (mm), snap (0-1), smoothing, search (mm), edge sign."""

    name = "SET_SURFACE_BRUSH"
    aspects = Aspect.NOTHING
    radius: float
    snap: float = 1.0
    smooth: float = 0.2
    search: float = 1.5
    edge_sign: int = -1


@command
@dataclass(frozen=True)
class SetSurfaceSnapGate(Command):
    """Snap to edges at the boundary's expected intensity (on) or the strongest edge (off)."""

    name = "SET_SURFACE_SNAP_GATE"
    aspects = Aspect.NOTHING
    on: bool = True


@command
@dataclass(frozen=True)
class SetSurfaceStep(Command):
    """How far one nudge or one move of the marked cortex goes, mm."""

    name = "SET_SURFACE_STEP"
    aspects = Aspect.NOTHING
    mm: float = 0.25


@command
@dataclass(frozen=True)
class SetSurfaceFree(Command):
    """Hand edits follow the drag (on) or each vertex's normal (off)."""

    name = "SET_SURFACE_FREE"
    aspects = Aspect.NOTHING
    on: bool = False


@command
@dataclass(frozen=True)
class SetSurfaceSnap(Command):
    """Which layer edits snap to; empty means the bottom of the stack."""

    name = "SET_SURFACE_SNAP"
    aspects = Aspect.NOTHING
    key: str = ""


@command
@dataclass(frozen=True)
class EditSurface(Command):
    """One committed drag on a surface.

    Carries the gesture, not the result: the press (vertex, and where in mm),
    the drag vector and the brush. Replayed on the same image it reproduces
    the same displacement, so a script rebuilds an edited surface from a few
    lines instead of embedding 100k coordinates.
    """

    name = "EDIT_SURFACE"
    aspects = Aspect.SLICES
    major = True
    hemi: str
    surface: str
    vertex: int
    at: tuple[float, float, float]
    drag: tuple[float, float, float]
    radius: float
    snap: float
    smooth: float
    search: float
    edge_sign: int
    snap_key: str = ""
    gate: bool = True
    free: bool = False


@command
@dataclass(frozen=True)
class EditSurfaceStroke(Command):
    """A stretch of outline redrawn on one slice; the surface around follows.

    ``axis``/``position`` name the display-grid slice; ``stroke`` is the drawn
    line in scanner mm as ``x,y,z;x,y,z;...``. Like EDIT_SURFACE it records
    the gesture, so a replay on the same image rebuilds the same surface.
    """

    name = "EDIT_SURFACE_STROKE"
    aspects = Aspect.SLICES
    major = True
    hemi: str
    surface: str
    axis: int
    position: float
    stroke: str
    radius: float
    snap: float
    smooth: float
    search: float
    edge_sign: int
    snap_key: str = ""
    gate: bool = True
    #: The display grid the slice was cut in, when an oblique window tilted
    #: it -- 12 numbers, the affine's top three rows; empty is the shared grid.
    grid: str = ""
    #: Hand redraws move the outline square to itself in the slice, not along
    #: the surface normals (``SnapParams.free``).
    free: bool = False

    @staticmethod
    def encode(points) -> str:
        return ";".join(",".join(f"{v:.4f}" for v in p) for p in np.asarray(points))

    @staticmethod
    def encode_grid(affine) -> str:
        return ",".join(f"{v:.9g}" for v in np.asarray(affine, float)[:3].ravel())

    def grid_affine(self) -> np.ndarray | None:
        if not self.grid:
            return None
        m = np.eye(4)
        m[:3] = np.array([float(v) for v in self.grid.split(",")]).reshape(3, 4)
        return m

    def points(self) -> np.ndarray:
        return np.array([[float(v) for v in p.split(",")] for p in self.stroke.split(";") if p])


@command
@dataclass(frozen=True)
class SelectSurfaceVertex(Command):
    """Select a vertex for the point tool (vertex -1 clears the selection)."""

    name = "SELECT_SURFACE_VERTEX"
    aspects = Aspect.SLICES
    hemi: str
    vertex: int


@command
@dataclass(frozen=True)
class DeleteSurfaceVertex(Command):
    """Delete a vertex from every surface and per-vertex file of its hemisphere.

    An edge collapse into its nearest valid neighbour, which becomes the
    selection. Refused when it would pinch the mesh or turn a triangle over
    on any surface.
    """

    name = "DELETE_SURFACE_VERTEX"
    aspects = Aspect.SLICES | Aspect.LAYERS
    major = True
    hemi: str
    vertex: int


@command
@dataclass(frozen=True)
class SplitSurfaceEdge(Command):
    """Add a vertex at the middle of edge (a, b) on every surface; it becomes the selection."""

    name = "SPLIT_SURFACE_EDGE"
    aspects = Aspect.SLICES | Aspect.LAYERS
    major = True
    hemi: str
    a: int
    b: int


@command
@dataclass(frozen=True)
class SetSurfaceTool(Command):
    """What a press near an outline does while editing: grab, draw, point or nudge."""

    name = "SET_SURFACE_TOOL"
    aspects = Aspect.SLICES
    tool: str = "grab"


def encode_ids(ids) -> str:
    """Vertex ids as ranges, ``"3-9,12,40-41"``: a painted patch is mostly runs."""
    ids = sorted_unique(np.asarray(ids, np.int64))
    if not ids.size:
        return ""
    breaks = np.flatnonzero(np.diff(ids) != 1)
    starts = np.r_[ids[0], ids[breaks + 1]]
    ends = np.r_[ids[breaks], ids[-1]]
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in zip(starts, ends, strict=True))


def decode_ids(text: str) -> np.ndarray:
    out: list[np.ndarray] = []
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        out.append(np.arange(int(a), int(b or a) + 1))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


@command
@dataclass(frozen=True)
class HighlightSurface(Command):
    """Add, remove or set highlighted vertices of a hemisphere (``ids`` as ranges); clear all."""

    name = "HIGHLIGHT_SURFACE"
    aspects = Aspect.SLICES | Aspect.VIEWPORTS
    hemi: str = ""
    ids: str = ""
    mode: str = "add"


@command
@dataclass(frozen=True)
class MoveSurfaceHighlight(Command):
    """Move the highlighted vertices of one surface by ``shift`` mm along their normals."""

    name = "MOVE_SURFACE_HIGHLIGHT"
    aspects = Aspect.SLICES
    major = True
    hemi: str
    surface: str
    shift: float
    radius: float = 4.0
    #: Only highlighted vertices also in these (ranges, as ``ids``) move;
    #: empty moves every one. CHEDI passes what is on screen.
    within: str = ""
    #: Fraction of each vertex's local height (spikes) taken out as well;
    #: see surface.edit.HighlightEdit.
    flatten: float = 0.0
    #: Snap to the image's edge as well (0 = by hand), gated or not, in the
    #: layer ``snap_key`` (empty: the base).
    snap: float = 0.0
    gate: bool = True
    snap_key: str = ""
    #: Sweeps of sliding the vertices within the surface to even out their
    #: spacing (0: none); see surface.edit.HighlightEdit. Last, so recorded
    #: scripts from before it still parse.
    even: int = 0


@command
@dataclass(frozen=True)
class HighlightToRoi(Command):
    """The cortex under the highlight, white to pial, as a mask layer on the anatomy's grid."""

    name = "HIGHLIGHT_TO_ROI"
    aspects = Aspect.LAYERS | Aspect.SLICES


@command
@dataclass(frozen=True)
class SaveSurfaceRoi(Command):
    """Write the highlight as an ROI: ``PATH.?h.label`` per hemisphere, and with
    ``volume`` the cortex it spans, white to pial, as ``PATH.?h.nii.gz`` on the base grid."""

    name = "SAVE_SURFACE_ROI"
    aspects = Aspect.NOTHING
    path: str
    volume: bool = True


@command
@dataclass(frozen=True)
class LoadSurfaceRoi(Command):
    """Highlight the vertices of a FreeSurfer ``.label`` (``mode`` add / set / remove)."""

    name = "LOAD_SURFACE_ROI"
    aspects = Aspect.SLICES | Aspect.VIEWPORTS
    path: str
    mode: str = "add"


@command
@dataclass(frozen=True)
class UndoSurfaceEdit(Command):
    """Put the last committed surface edit back."""

    name = "UNDO_SURFACE_EDIT"
    aspects = Aspect.SLICES


@command
@dataclass(frozen=True)
class SaveSurfaces(Command):
    """Write every edited surface as ``?h.<surface>.<suffix>`` beside its original."""

    name = "SAVE_SURFACES"
    aspects = Aspect.NOTHING
    major = True
    suffix: str = "ffsedit"


@command
@dataclass(frozen=True)
class LoadMesh(Command):
    """Add a white or pial surface file to the mesh list, last: shown for comparison, not in use.

    No subject needed: for a hemisphere not loaded yet the file *becomes* it,
    in use, and the white/pial partner it lacks fills in when loaded.
    """

    name = "LOAD_MESH"
    aspects = Aspect.SLICES
    path: str
    hemi: str
    kind: str


@command
@dataclass(frozen=True)
class UseMesh(Command):
    """Put a listed mesh in use for its hemi and kind: edits and depth sampling act on it."""

    name = "USE_MESH"
    aspects = Aspect.SLICES
    key: str


@command
@dataclass(frozen=True)
class SetMesh(Command):
    """Show/hide (``shown`` 1/0, -1 = unchanged), recolour (``rgb`` "r,g,b") or relabel a mesh."""

    name = "SET_MESH"
    aspects = Aspect.SLICES
    key: str
    shown: int = -1
    rgb: str = ""
    hemi: str = ""
    kind: str = ""


@command
@dataclass(frozen=True)
class RemoveMesh(Command):
    name = "REMOVE_MESH"
    aspects = Aspect.SLICES
    key: str


@command
@dataclass(frozen=True)
class SaveMesh(Command):
    """Write one listed mesh to ``path``, a copy of the file it came from."""

    name = "SAVE_MESH"
    aspects = Aspect.NOTHING
    major = True
    key: str
    path: str
    overwrite: bool = False


@command
@dataclass(frozen=True)
class SetSurfaceShape(Command):
    """Draw a surface window's hemispheres as another shape (mid, inflated, flat...)."""

    name = "SET_SURFACE_SHAPE"
    aspects = Aspect.VIEWPORTS
    view: str
    shape: str


@command
@dataclass(frozen=True)
class SetSurfaceDepth(Command):
    """Cortical depth a surface window samples: white=0 .. pial=1, and how many samples."""

    name = "SET_SURFACE_DEPTH"
    aspects = Aspect.VIEWPORTS
    view: str
    lo: float
    hi: float
    samples: int = 1


@command
@dataclass(frozen=True)
class SetPatchSize(Command):
    """Half-width of a CHEDI window's flattened patch, in mm."""

    name = "SET_PATCH_SIZE"
    aspects = Aspect.VIEWPORTS
    view: str
    mm: float


@command
@dataclass(frozen=True)
class SetPatchLayer(Command):
    """Which layer a CHEDI window's grey wall samples, by key; empty is the underlay."""

    name = "SET_PATCH_LAYER"
    aspects = Aspect.VIEWPORTS
    view: str
    key: str = ""


@command
@dataclass(frozen=True)
class SetPatchOverlays(Command):
    """Which layers a CHEDI window colours over its wall, as comma-separated keys.

    Empty puts it back on automatic (the top visible layers above the
    underlay); ``-`` is none.
    """

    name = "SET_PATCH_OVERLAYS"
    aspects = Aspect.VIEWPORTS
    view: str
    keys: str = ""


@command
@dataclass(frozen=True)
class SetViewSampling(Command):
    """How a window reads voxels onto what it draws: nearest, linear or cubic."""

    name = "SET_VIEW_SAMPLING"
    aspects = Aspect.VIEWPORTS
    view: str
    mode: str


@command
@dataclass(frozen=True)
class SetSurfaceEquivolume(Command):
    """Sample depth by equal volume (on) or equal distance (off) between white and pial."""

    name = "SET_SURFACE_EQUIVOLUME"
    aspects = Aspect.VIEWPORTS
    view: str
    on: bool = True


@command
@dataclass(frozen=True)
class SetSurfaceDepthStat(Command):
    """How a surface window reduces its depth samples: mean, median, max, min, max_abs, nzmean."""

    name = "SET_SURFACE_DEPTH_STAT"
    aspects = Aspect.VIEWPORTS
    view: str
    stat: str = "mean"


@command
@dataclass(frozen=True)
class SetSurfaceMap(Command):
    """Paint a per-vertex map under the overlay: thickness, sulc, curv, annot, or none."""

    name = "SET_SURFACE_MAP"
    aspects = Aspect.VIEWPORTS
    view: str
    map: str = ""


@command
@dataclass(frozen=True)
class SetSurfaceFolding(Command):
    """The folding shade under a surface window's overlays: curv, sulc, binary, off."""

    name = "SET_SURFACE_FOLDING"
    aspects = Aspect.VIEWPORTS
    view: str
    mode: str = "curv"


@command
@dataclass(frozen=True)
class SetSurfaceHemis(Command):
    """Which hemispheres a surface window draws, and how far apart (mm)."""

    name = "SET_SURFACE_HEMIS"
    aspects = Aspect.VIEWPORTS
    view: str
    hemis: str = "lh,rh"
    split: float = 0.0


@command
@dataclass(frozen=True)
class SetSurfaceHinge(Command):
    """Swing a surface window's hemispheres open: + nose to nose, - occipital to occipital."""

    name = "SET_SURFACE_HINGE"
    aspects = Aspect.VIEWPORTS
    view: str
    degrees: float = 0.0


@command
@dataclass(frozen=True)
class SetDepthView(Command):
    """A depth window's region: source (disc / annot / layer), disc radius (mm),
    the layer profiled ("" = auto) and the ROI layer a ``layer`` region uses."""

    name = "SET_DEPTH_VIEW"
    aspects = Aspect.VIEWPORTS
    view: str
    source: str = "disc"
    radius: float = 5.0
    layer: str = ""
    roi: str = ""


@command
@dataclass(frozen=True)
class SetProfileView(Command):
    """A profile window's depth axis (fraction / mm), flag, and tube radius (mm)."""

    name = "SET_PROFILE_VIEW"
    aspects = Aspect.VIEWPORTS
    view: str
    mode: str = "fraction"
    score: str = "worst"
    tube: float = 0.5


@command
@dataclass(frozen=True)
class SetAtlas(Command):
    """Name regions from this parcellation (``aparc``, ``aparc.a2009s``...) and label
    volume (``aparc+aseg``, ``aseg``...); empty turns either off."""

    name = "SET_ATLAS"
    aspects = Aspect.CROSSHAIR
    annot: str = "aparc"
    volume: str = "aparc+aseg"


@command
@dataclass(frozen=True)
class SetUnderlay(Command):
    """Replace the base image, keeping whatever is stacked over it.

    Legacy: a recorded script's spelling of LOAD-then-make-it-the-bottom.
    """

    name = "SET_UNDERLAY"
    aspects = Aspect.LAYERS | Aspect.SLICES | Aspect.GRID
    major = True
    path: str
    key: str = ""


@command
@dataclass(frozen=True)
class SetOverlay(Command):
    """Replace the primary overlay. Extra overlays are left alone.

    Legacy; see :class:`Load`.
    """

    name = "SET_OVERLAY"
    aspects = Aspect.LAYERS | Aspect.SLICES
    major = True
    path: str
    key: str = ""


@command
@dataclass(frozen=True)
class AddOverlay(Command):
    """Push another overlay on top of the stack.

    Legacy; see :class:`Load`, which is what the interface issues.
    """

    name = "ADD_OVERLAY"
    aspects = Aspect.LAYERS | Aspect.SLICES
    major = True
    path: str
    key: str = ""


@command
@dataclass(frozen=True)
class SetInput(Command):
    """Name the layer the active mode reads. Empty key restores the default.

    Separate from SET_SELECTED because they answer different questions: what
    the controls act on, and what the fit is computed from. Tying them together
    meant adjusting an anatomical's colour scale re-pointed the GLM at it.
    """

    name = "SET_INPUT"
    aspects = Aspect.LAYERS | Aspect.GRAPH
    major = True
    key: str = ""


@command
@dataclass(frozen=True)
class SetMode(Command):
    """Switch where the overlay comes from."""

    name = "SET_MODE"
    aspects = Aspect.LAYERS | Aspect.SLICES | Aspect.GRAPH
    major = True
    mode: str


@command
@dataclass(frozen=True)
class SetModeParam(Command):
    """Set one parameter of the active mode.

    The value is carried as text so the vocabulary stays closed over scalars and
    a recorded script keeps round-tripping; the mode coerces it to its control's
    declared type.
    """

    name = "SET_MODE_PARAM"
    aspects = Aspect.LAYERS | Aspect.SLICES
    param: str
    value: str


@command
@dataclass(frozen=True)
class ModeAction(Command):
    """Press one of the active mode's buttons -- KEEP, APPLY."""

    name = "MODE_ACTION"
    aspects = Aspect.LAYERS | Aspect.SLICES
    major = True
    action: str


# ---------------------------------------------------------------------------
# layers
# ---------------------------------------------------------------------------


@command
@dataclass(frozen=True)
class ReloadLayer(Command):
    """Re-read a loaded layer's file in place, keeping how it is drawn.

    For a dataset overwritten on disk while it was on screen. The key, stack
    position, colour map, range and threshold stay; the voxels, header and
    sub-brick labels are read again.
    """

    name = "RELOAD_LAYER"
    aspects = Aspect.LAYERS | Aspect.SLICES | Aspect.GRAPH | Aspect.THRESHOLD
    major = True
    key: str


@command
@dataclass(frozen=True)
class AddLayer(Command):
    """Load a dataset and push it onto the stack.

    Major: this is one of the points a replay should be able to stop at.
    """

    name = "ADD_LAYER"
    aspects = Aspect.LAYERS | Aspect.SLICES | Aspect.GRID
    major = True
    path: str
    key: str = ""


@command
@dataclass(frozen=True)
class RemoveLayer(Command):
    name = "REMOVE_LAYER"
    aspects = Aspect.LAYERS | Aspect.SLICES
    key: str


@command
@dataclass(frozen=True)
class MoveLayer(Command):
    """Reorder a layer; 0 is the bottom of the stack."""

    name = "MOVE_LAYER"
    aspects = Aspect.LAYERS | Aspect.SLICES
    key: str
    to: int


@command
@dataclass(frozen=True)
class SelectLayer(Command):
    """Aim the controls at one layer -- and say what a soloed window draws."""

    name = "SELECT_LAYER"
    aspects = Aspect.LAYERS
    key: str


@command
@dataclass(frozen=True)
class SetLayerVisible(Command):
    name = "SET_LAYER_VISIBLE"
    aspects = Aspect.SLICES
    key: str
    on: bool


@command
@dataclass(frozen=True)
class SetLayerOpacity(Command):
    name = "SET_LAYER_OPACITY"
    aspects = Aspect.SLICES
    key: str
    opacity: float


@command
@dataclass(frozen=True)
class SetLayerXform(Command):
    """Draw a layer (and its followers) through a world transform.

    The top three rows of a 4x4 in RAS millimetres, taking where the header
    puts a point to where it is drawn. The identity puts it back.
    """

    name = "SET_LAYER_XFORM"
    # Not LAYERS: that drops the on-device volumes, and a drag sends one of
    # these per mouse move. Moving a layer changes where it is sampled, never
    # what it holds.
    aspects = Aspect.SLICES | Aspect.CROSSHAIR | Aspect.GRAPH
    key: str
    m00: float
    m01: float
    m02: float
    m03: float
    m10: float
    m11: float
    m12: float
    m13: float
    m20: float
    m21: float
    m22: float
    m23: float

    @classmethod
    def of(cls, key: str, xform) -> SetLayerXform:
        m = np.asarray(xform, dtype=float)
        return cls(key, *(float(v) for v in m[:3, :4].ravel()))

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :4] = np.array(
            [getattr(self, f"m{r}{c}") for r in range(3) for c in range(4)]
        ).reshape(3, 4)
        return m


@command
@dataclass(frozen=True)
class SetLayerFollows(Command):
    """Make one layer share another's transform; an empty parent detaches it."""

    name = "SET_LAYER_FOLLOWS"
    aspects = Aspect.LAYERS | Aspect.SLICES
    key: str
    parent: str


@command
@dataclass(frozen=True)
class SetVolume(Command):
    """Choose which sub-brick a layer displays."""

    name = "SET_VOLUME"
    aspects = Aspect.SLICES | Aspect.GRAPH
    key: str
    index: int


@command
@dataclass(frozen=True)
class SetThresholdIndex(Command):
    """Which sub-brick supplies the threshold statistic.

    ``-`` thresholds on the sub-brick being displayed, which is what a plain
    intensity map wants. Naming a different one is the stats case: colour by
    the coefficient, threshold on its t.
    """

    name = "SET_THRESHOLD_INDEX"
    aspects = Aspect.THRESHOLD | Aspect.SLICES
    key: str
    index: int | None = None


@command
@dataclass(frozen=True)
class SetTimeLinked(Command):
    """Whether the global time index drives this layer.

    The override for when a 4-D file's own header cannot say whether its
    sub-bricks are time points or unrelated contrasts.
    """

    name = "SET_TIME_LINKED"
    aspects = Aspect.SLICES | Aspect.GRAPH | Aspect.TIME
    key: str
    on: bool


@command
@dataclass(frozen=True)
class SetLayerRoi(Command):
    """Whether this layer's values are region identities rather than magnitudes.

    Guessed on load for a 3-D volume of small integers, and this is how the
    guess is corrected in either direction -- on for a 4-D stack of masks,
    whose frames cannot be told from a stats bucket's sub-bricks, and off for
    the rare integer picture that only looks like an atlas. Off also clears
    :attr:`Layer.integer_labels`, so the corrected picture is interpolated
    like any other.
    """

    name = "SET_LAYER_ROI"
    aspects = Aspect.SLICES | Aspect.LAYERS
    key: str
    on: bool


# ---------------------------------------------------------------------------
# colour and threshold
# ---------------------------------------------------------------------------


@command
@dataclass(frozen=True)
class SetColormap(Command):
    name = "SET_COLORMAP"
    aspects = Aspect.COLORMAP
    key: str
    colormap: str


@command
@dataclass(frozen=True)
class SetColormapReversed(Command):
    """Run the colour scale top to bottom. Set, not toggled, so a script replays."""

    name = "SET_COLORMAP_REVERSED"
    aspects = Aspect.COLORMAP
    key: str
    on: bool


@command
@dataclass(frozen=True)
class SetPanes(Command):
    """Number of discrete colour panes; 0 for a continuous scale."""

    name = "SET_PANES"
    aspects = Aspect.COLORMAP
    key: str
    panes: int


@command
@dataclass(frozen=True)
class SetSign(Command):
    """Show both signs, positive only, or negative only."""

    name = "SET_SIGN"
    aspects = Aspect.COLORMAP
    key: str
    mode: str


@command
@dataclass(frozen=True)
class SetRange(Command):
    name = "SET_RANGE"
    aspects = Aspect.COLORMAP
    key: str
    lo: float
    hi: float


@command
@dataclass(frozen=True)
class SetThreshold(Command):
    name = "SET_THRESHOLD"
    aspects = Aspect.THRESHOLD
    key: str
    value: float


@command
@dataclass(frozen=True)
class SetLayerTimeView(Command):
    """View a time series detrended (order >= 0) and/or as percent signal change.

    Display only: the slices, the 3-D surface and the readout show the
    transformed frame; nothing is written, and graphs keep their own detrend.
    """

    name = "SET_LAYER_TIME_VIEW"
    # LAYERS: the cached on-device frames hold the old view.
    aspects = Aspect.LAYERS | Aspect.SLICES
    key: str
    detrend: int
    psc: bool


@command
@dataclass(frozen=True)
class SetRangeMirror(Command):
    """Hold a layer's min at the negation of its max."""

    name = "SET_RANGE_MIRROR"
    aspects = Aspect.COLORMAP
    key: str
    on: bool


@command
@dataclass(frozen=True)
class SetRangeFixed(Command):
    """Keep a layer's colour scale when its displayed values change."""

    name = "SET_RANGE_FIXED"
    aspects = Aspect.COLORMAP
    key: str
    on: bool


@command
@dataclass(frozen=True)
class SetThresholdFollow(Command):
    """How the threshold sub-brick moves with the displayed one.

    ``same`` thresholds on the shown sub-brick; ``next`` on the one after it,
    so stepping through ``Faces#0_Coef`` keeps thresholding on ``Faces#0_Tstat``;
    ``next2`` on the one two after (a Coef / Tstat / Zstat triplet, cut on the z);
    ``fixed`` keeps the current threshold sub-brick while the overlay changes.
    """

    name = "SET_THRESHOLD_FOLLOW"
    aspects = Aspect.THRESHOLD | Aspect.SLICES
    key: str
    mode: str


@command
@dataclass(frozen=True)
class SetAlpha(Command):
    """Set the sub-threshold fade mode (off / linear / quadratic)."""

    name = "SET_ALPHA"
    aspects = Aspect.THRESHOLD
    key: str
    mode: str


@command
@dataclass(frozen=True)
class SetBoxed(Command):
    """Outline suprathreshold voxels."""

    name = "SET_BOXED"
    aspects = Aspect.THRESHOLD
    key: str
    on: bool


@command
@dataclass(frozen=True)
class SetEdges(Command):
    """Draw a layer as its edges rather than its intensities."""

    name = "SET_EDGES"
    aspects = Aspect.SLICES
    key: str
    on: bool


@command
@dataclass(frozen=True)
class SetResample(Command):
    """How a layer is painted into the display grid: auto, nearest, linear or cubic.

    Display only. Nothing about the layer's voxels, what a graph plots, what a
    mode reads or what a cluster table counts depends on it -- which is why it
    dirties SLICES and nothing else.
    """

    name = "SET_RESAMPLE"
    aspects = Aspect.SLICES
    key: str
    how: str = "auto"


@command
@dataclass(frozen=True)
class SetGridRes(Command):
    """Display voxel size in mm; 0 draws on the underlay's own voxels.

    Resizes the underlay's grid -- same field of view, same orientation --
    finer or coarser. Finer draws an overlay finer than the anatomy on its own
    voxels, with the anatomy interpolated; coarser shows the anatomy at a
    run's resolution. Display only, like SET_RESAMPLE, which still decides
    how each layer is painted into the grid. The crosshair, seed, pan and
    parked slices are carried across in millimetres.
    """

    name = "SET_GRID_RES"
    aspects = Aspect.GRID | Aspect.CROSSHAIR | Aspect.SLICES
    mm: float = 0.0


# ---------------------------------------------------------------------------
# instacorr
# ---------------------------------------------------------------------------


@command
@dataclass(frozen=True)
class SetSeed(Command):
    """Set the InstaCorr seed voxel."""

    name = "SET_SEED"
    aspects = Aspect.LAYERS | Aspect.SLICES
    major = True
    i: int
    j: int
    k: int


# ---------------------------------------------------------------------------
# installation
# ---------------------------------------------------------------------------

OpenLayer = Callable[[str, str], Layer]


def _zoom_linked(st: ViewerState) -> list:
    """The image windows on LOCK: locked, and sharing zoom and a centre."""
    return [v for v in st.viewports if v.is_image and v.locked and v.zoom_linked]


def _sync_zoom_links(st: ViewerState, source: str) -> Aspect:
    """Carry one LOCK window's zoom and centre to every other LOCK window.

    The centre is shared as a point, not as a pan: a pan is counted along a
    window's own rows and columns, so an axial pan copied onto a sagittal
    window would move it along the wrong axes. The source sets the two
    coordinates in its plane and keeps the third; each other window is panned
    to put the point at its middle -- exactly, for windows on the same plane.
    """
    from fastfuncstuff.viewer.compose import plane_view

    vp = st.viewports.find(source)
    if vp is None or not (vp.is_image and vp.locked and vp.zoom_linked) or st.grid is None:
        return Aspect.NOTHING
    view = plane_view(st, vp)
    assert view is not None
    if st.lock_centre_mm is not None:
        point = list(st.grid.mm_to_ijk(st.lock_centre_mm))
    else:
        point = [float(c) for c in st.crosshair]
    point[view.layout.row], point[view.layout.col] = view.centre()
    st.lock_centre_mm = st.grid.ijk_to_mm((point[0], point[1], point[2]))
    dirty = Aspect.NOTHING
    for other in _zoom_linked(st):
        if other.id == vp.id:
            continue
        theirs = plane_view(st, other.with_(zoom=vp.zoom))
        assert theirs is not None
        pan = theirs.pan_for(point)
        if other.zoom != vp.zoom or other.pan != pan:
            st.viewports.update(other.id, zoom=vp.zoom, pan=pan)
            dirty = Aspect.VIEWPORTS | Aspect.SLICES
    return dirty


def _carry_to_grid(st: ViewerState, old: DisplayGrid | None, was: tuple[int, int, int]) -> None:
    """Re-express everything held in display-grid indices after the grid changed.

    The anatomical location is what the user is looking at, so each one goes
    across in millimetres: the crosshair and seed, every parked slice, and
    every pan (in grid voxels along a pane's rows and columns, so a finer grid
    needs proportionally more of them to stay put).
    """
    from fastfuncstuff.viewer.slicing import plane_layout

    new = st.grid
    if old is None or new is None:
        return

    def carry(ijk: tuple[int, int, int]) -> tuple[int, int, int]:
        v = new.mm_to_ijk(old.ijk_to_mm(ijk))
        return new.clamp((round(v[0]), round(v[1]), round(v[2])))

    st.crosshair = carry(was)
    if st.seed is not None:
        st.seed = carry(st.seed)
    old_mm = np.linalg.norm(np.asarray(old.affine)[:3, :3], axis=0)
    new_mm = np.linalg.norm(np.asarray(new.affine)[:3, :3], axis=0)
    for vp in list(st.viewports):
        before, after = plane_layout(old.affine, vp.plane), plane_layout(new.affine, vp.plane)
        changes: dict[str, object] = {}
        if vp.position is not None:
            parked = list(was)
            parked[before.fixed] = int(vp.position)
            changes["position"] = carry((parked[0], parked[1], parked[2]))[after.fixed]
        if vp.pan != (0.0, 0.0):
            changes["pan"] = (
                float(vp.pan[0]) * old_mm[before.row] / new_mm[after.row],
                float(vp.pan[1]) * old_mm[before.col] / new_mm[after.col],
            )
        if changes:
            st.viewports.update(vp.id, **changes)


#: Values SET_RESAMPLE takes, in the order the DRAW key cycles them.
RESAMPLE_MODES = ("auto", "nearest", "linear", "cubic")

#: Values SET_THRESHOLD_FOLLOW takes.
THRESHOLD_FOLLOW = ("same", "next", "next2", "fixed")

#: How far after the shown sub-brick a following threshold reads: ``next`` is a
#: 3dDeconvolve-style ``_Coef`` / ``_Tstat`` pair, ``next2`` a triplet with a
#: third map between (``_Coef`` / ``_Tstat`` / ``_Zstat`` from the NORDIC
#: autoproc path, cut on the z).
FOLLOW_OFFSET = {"next": 1, "next2": 2}


def _next_brick(layer: Layer, index: int, offset: int = 1) -> int:
    """The sub-brick ``offset`` after ``index``: a coefficient's statistic in a bucket."""
    return min(index + offset, layer.n_volumes - 1)


def brick_stops(layer: Layer) -> list[int]:
    """The sub-bricks `,` and `.` visit on a layer that does not follow time.

    Every one, unless the threshold follows the shown brick at an offset: then
    one per group -- each ``_Coef`` of a Coef/Tstat bucket -- keeping the phase
    the layer is on (a leading Full_Fstat stays out of step), and only where
    the statistic it cuts on exists.
    """
    offset = FOLLOW_OFFSET.get(layer.threshold_follow, 0)
    stride = offset + 1
    return list(range(layer.volume_index % stride, layer.n_volumes - offset, stride))


def _p_of_threshold(layer: Layer, value: float) -> float | None:
    """The p ``value`` stands for on the layer's threshold sub-brick, or None."""
    from fastfuncstuff.stats.fdr import stat_value_to_pvalue

    spec = layer.stat_spec()
    if spec is None or value <= 0:
        return None
    try:
        return stat_value_to_pvalue(value, spec[0], spec[1])
    except ValueError:
        return None


def _threshold_at_p(layer: Layer, p: float | None) -> float | None:
    """The threshold giving ``p`` on the layer's threshold sub-brick, or None."""
    from fastfuncstuff.stats.fdr import pvalue_to_stat

    spec = layer.stat_spec()
    if spec is None or p is None:
        return None
    try:
        value = pvalue_to_stat(p, spec[0], spec[1])
    except ValueError:
        return None
    return value if np.isfinite(value) else None


def _hold_p(layer: Layer, changes: dict[str, object]) -> None:
    """When ``changes`` move the threshold to another sub-brick, keep its p.

    An F of 10 and a t of 10 are different cuts; p 0.001 on both is the same
    one. A move onto a sub-brick that is not a statistic keeps the value as it
    is, and the p waits for the next statistic.
    """
    import dataclasses

    after = dataclasses.replace(layer, **changes)  # type: ignore[arg-type]
    if after.threshold_brick == layer.threshold_brick:
        return
    value = _threshold_at_p(after, layer.threshold_p)
    if value is not None:
        changes["threshold"] = value


def install(
    bus: CommandBus,
    *,
    open_layer: OpenLayer | None = None,
    session: Any = None,
) -> CommandBus:
    """Register every handler on ``bus``.

    ``open_layer(path, key) -> Layer`` performs the actual load. It is injected
    rather than imported so the core stays testable without touching a disk, and
    so the UI can route loading through a worker thread without the vocabulary
    knowing that happened.

    ``session`` is optional and only the catalog and mode commands need it; the
    layer and navigation vocabulary works against bare state, which is what
    keeps most of the test suite free of a session.
    """

    def _load(path: str, key: str) -> Layer:
        if open_layer is None:
            raise RuntimeError("no loader installed: cannot open a dataset")
        return open_layer(path, key)

    def _adopt_grid_preserving_position(st: ViewerState, layer: Layer) -> Aspect:
        """Move the display grid to a new underlay, staying at the same place.

        Swapping the base image must not teleport the crosshair. The anatomical
        location is what the user is looking at, so it is carried across in
        millimetres and re-expressed in the new grid.
        """
        old, was = st.grid, st.crosshair
        st.adopt_grid(layer.shape, layer.affine)
        _carry_to_grid(st, old, was)
        return Aspect.GRID | Aspect.CROSSHAIR

    @bus.handle(Read.name)
    def _read(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, Read)
        if session is None:
            raise RuntimeError("READ needs a session")
        session.read_directory(cmd.directory, recursive=bool(cmd.recursive))
        return Aspect.NOTHING

    @bus.handle(ReadFiles.name)
    def _read_files(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, ReadFiles)
        if session is None:
            raise RuntimeError("READ_FILES needs a session")
        session.read_files(cmd.paths)
        return Aspect.NOTHING

    @bus.handle(ReloadLayer.name)
    def _reload_layer(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, ReloadLayer)
        old = st.layers.get(cmd.key)
        if session is not None:
            session.drop_layer_data(cmd.key)
        fresh = _load(old.path, cmd.key)
        last = fresh.n_volumes - 1
        # Everything about how it is drawn carries over; everything read from
        # the file is taken from the new header.
        st.layers.update(
            cmd.key,
            name=fresh.name,
            shape=fresh.shape,
            n_volumes=fresh.n_volumes,
            affine=fresh.affine,
            stataux=fresh.stataux,
            labels=fresh.labels,
            volume_index=min(old.volume_index, last),
            threshold_index=None if old.threshold_index is None else min(old.threshold_index, last),
        )
        dirty = ReloadLayer.aspects
        base = st.layers.base
        regridded = old.shape != fresh.shape or bool((abs(old.affine - fresh.affine) > 1e-6).any())
        if base is not None and base.key == cmd.key and regridded:
            dirty |= _adopt_grid_preserving_position(st, fresh)
        return dirty

    @bus.handle(LoadSurfaces.name)
    def _load_surfaces(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, LoadSurfaces)
        if session is None:
            raise RuntimeError("LOAD_SURFACES needs a session")
        hemis = tuple(h for h in cmd.hemis.split(",") if h)
        session.surfaces.load(cmd.subject_dir, hemis, space=cmd.space or "native")
        st.surface_subject = cmd.subject_dir
        return LoadSurfaces.aspects

    @bus.handle(ShowSurfaces.name)
    def _show_surfaces(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, ShowSurfaces)
        st.surfaces_shown = tuple(n for n in cmd.names.split(",") if n)
        return ShowSurfaces.aspects

    @bus.handle(SetOutlineWidth.name)
    def _set_outline_width(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetOutlineWidth)
        st.surface_outline_width = float(min(max(cmd.width, 0.25), 6.0))
        return SetOutlineWidth.aspects

    @bus.handle(SetAtlas.name)
    def _set_atlas(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetAtlas)
        st.surface_annot = cmd.annot
        st.volume_atlas = cmd.volume
        return SetAtlas.aspects

    @bus.handle(SetSurfaceEditing.name)
    def _set_surface_editing(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceEditing)
        st.surface_editing = bool(cmd.on)
        if not st.surface_editing and session is not None:
            session.surfaces.cancel()
        return SetSurfaceEditing.aspects

    @bus.handle(SetSurfaceBrush.name)
    def _set_surface_brush(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceBrush)
        if cmd.radius <= 0 or cmd.search <= 0 or not 0 <= cmd.snap <= 1 or cmd.smooth < 0:
            raise ValueError("brush: radius, search > 0; snap in [0, 1]; smooth >= 0")
        if cmd.edge_sign not in (-1, 1):
            raise ValueError("brush edge_sign must be -1 (T1) or 1 (T2)")
        st.surface_brush = (cmd.radius, cmd.snap, cmd.smooth, cmd.search, cmd.edge_sign)
        return SetSurfaceBrush.aspects

    @bus.handle(SetSurfaceSnapGate.name)
    def _set_surface_snap_gate(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceSnapGate)
        st.surface_snap_gate = bool(cmd.on)
        return SetSurfaceSnapGate.aspects

    @bus.handle(SetSurfaceStep.name)
    def _set_surface_step(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceStep)
        if not 0.0 < cmd.mm <= 5.0:
            raise ValueError("a surface step is between 0 and 5 mm")
        st.surface_step = float(cmd.mm)
        return SetSurfaceStep.aspects

    @bus.handle(SetSurfaceFree.name)
    def _set_surface_free(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceFree)
        st.surface_free = bool(cmd.on)
        return SetSurfaceFree.aspects

    @bus.handle(SetSurfaceSnap.name)
    def _set_surface_snap(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceSnap)
        if cmd.key and st.layers.find(cmd.key) is None:
            raise KeyError(f"no layer {cmd.key!r} to snap to")
        st.surface_snap_key = cmd.key or None
        return SetSurfaceSnap.aspects

    @bus.handle(EditSurface.name)
    def _edit_surface(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, EditSurface)
        if session is None:
            raise RuntimeError("EDIT_SURFACE needs a session")
        from fastfuncstuff.surface.edit import SnapParams
        from fastfuncstuff.viewer.surfaces import Grab

        grab = Grab(cmd.hemi, cmd.surface, int(cmd.vertex), tuple(cmd.at))
        params = SnapParams(
            radius=cmd.radius,
            snap=cmd.snap,
            smooth=cmd.smooth,
            search=cmd.search,
            edge_sign=int(cmd.edge_sign),
            gate=bool(cmd.gate),
            free=bool(cmd.free),
        )
        sampler = session.surface_sampler(cmd.snap_key or None)
        session.surfaces.apply(grab, tuple(cmd.drag), sampler, params)
        return EditSurface.aspects

    @bus.handle(EditSurfaceStroke.name)
    def _edit_surface_stroke(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, EditSurfaceStroke)
        if session is None or st.grid is None:
            raise RuntimeError("EDIT_SURFACE_STROKE needs a session and a display grid")
        from fastfuncstuff.surface.edit import SnapParams

        params = SnapParams(
            radius=cmd.radius,
            snap=cmd.snap,
            smooth=cmd.smooth,
            search=cmd.search,
            edge_sign=int(cmd.edge_sign),
            gate=bool(cmd.gate),
            free=bool(cmd.free),
        )
        tilted = cmd.grid_affine()
        session.surfaces.apply_stroke(
            cmd.hemi,
            cmd.surface,
            st.grid.affine if tilted is None else tilted,
            int(cmd.axis),
            float(cmd.position),
            cmd.points(),
            session.surface_sampler(cmd.snap_key or None),
            params,
        )
        return EditSurfaceStroke.aspects

    @bus.handle(SelectSurfaceVertex.name)
    def _select_surface_vertex(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SelectSurfaceVertex)
        if cmd.vertex < 0:
            st.surface_selected = None
        else:
            if session is None or cmd.hemi not in session.surfaces.hemis:
                raise KeyError(f"no hemisphere {cmd.hemi!r} loaded")
            if cmd.vertex >= session.surfaces.hemis[cmd.hemi].n_vertices:
                raise ValueError(f"{cmd.hemi} has no vertex {cmd.vertex}")
            st.surface_selected = (cmd.hemi, int(cmd.vertex))
        return SelectSurfaceVertex.aspects

    @bus.handle(DeleteSurfaceVertex.name)
    def _delete_surface_vertex(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, DeleteSurfaceVertex)
        if session is None:
            raise RuntimeError("DELETE_SURFACE_VERTEX needs a session")
        kept = session.surfaces.delete_vertex(cmd.hemi, int(cmd.vertex))
        st.surface_selected = (cmd.hemi, int(kept))
        return DeleteSurfaceVertex.aspects

    @bus.handle(SplitSurfaceEdge.name)
    def _split_surface_edge(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SplitSurfaceEdge)
        if session is None:
            raise RuntimeError("SPLIT_SURFACE_EDGE needs a session")
        new = session.surfaces.split_edge(cmd.hemi, int(cmd.a), int(cmd.b))
        st.surface_selected = (cmd.hemi, int(new))
        return SplitSurfaceEdge.aspects

    @bus.handle(SetSurfaceTool.name)
    def _set_surface_tool(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceTool)
        if cmd.tool not in ("grab", "draw", "point", "nudge", "mark"):
            raise ValueError("surface tool is grab, draw, point, nudge or mark")
        st.surface_tool = cmd.tool
        return SetSurfaceTool.aspects

    @bus.handle(HighlightSurface.name)
    def _highlight_surface(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, HighlightSurface)
        if session is None:
            raise RuntimeError("HIGHLIGHT_SURFACE needs a session")
        session.surfaces.set_highlight(cmd.hemi, decode_ids(cmd.ids), cmd.mode)
        return HighlightSurface.aspects

    @bus.handle(MoveSurfaceHighlight.name)
    def _move_surface_highlight(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, MoveSurfaceHighlight)
        if session is None:
            raise RuntimeError("MOVE_SURFACE_HIGHLIGHT needs a session")
        from fastfuncstuff.surface.edit import SnapParams

        if cmd.surface not in ("white", "pial"):
            raise ValueError("move white or pial")
        _, _, smooth, search, sign = st.surface_brush
        params = SnapParams(
            radius=cmd.radius,
            snap=float(cmd.snap),
            smooth=smooth,
            search=search,
            edge_sign=sign,
            gate=bool(cmd.gate),
        )
        session.surfaces.move_highlight(
            cmd.hemi,
            cmd.surface,
            float(cmd.shift),
            session.surface_sampler(cmd.snap_key or None),
            params,
            within=decode_ids(cmd.within) if cmd.within else None,
            flatten=float(np.clip(cmd.flatten, 0.0, 1.0)),
            even=max(int(cmd.even), 0),
        )
        return MoveSurfaceHighlight.aspects

    @bus.handle(HighlightToRoi.name)
    def _highlight_to_roi(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, HighlightToRoi)
        if session is None:
            raise RuntimeError("HIGHLIGHT_TO_ROI needs a session")
        base = st.layers.base
        if base is None:
            raise ValueError("load the anatomy first: the ROI is drawn on its grid")
        mask = session.surfaces.highlight_mask(base.affine, base.shape)
        if not mask.any():
            raise ValueError("nothing is highlighted")
        name = f"surface ROI ·{int(mask.sum()):,} vox"
        _key, dirty = session.install_selection("surface-highlight", mask, like=base, name=name)
        return dirty

    @bus.handle(SaveSurfaceRoi.name)
    def _save_surface_roi(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SaveSurfaceRoi)
        if session is None:
            raise RuntimeError("SAVE_SURFACE_ROI needs a session")
        base = st.layers.base
        grid = (base.affine, base.shape) if cmd.volume and base is not None else None
        session.surfaces.save_roi(cmd.path, grid)
        return SaveSurfaceRoi.aspects

    @bus.handle(LoadSurfaceRoi.name)
    def _load_surface_roi(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, LoadSurfaceRoi)
        if session is None:
            raise RuntimeError("LOAD_SURFACE_ROI needs a session")
        session.surfaces.load_roi(cmd.path, cmd.mode)
        return LoadSurfaceRoi.aspects

    @bus.handle(UndoSurfaceEdit.name)
    def _undo_surface_edit(cmd: Command, st: ViewerState) -> Aspect:
        if session is None:
            raise RuntimeError("UNDO_SURFACE_EDIT needs a session")
        if not session.surfaces.undo():
            return Aspect.NOTHING
        sel = st.surface_selected
        if sel is not None and (
            sel[0] not in session.surfaces.hemis
            or sel[1] >= session.surfaces.hemis[sel[0]].n_vertices
        ):
            st.surface_selected = None
        return UndoSurfaceEdit.aspects | Aspect.LAYERS

    def _surfaces_of(what: str):
        if session is None:
            raise RuntimeError(f"{what} needs a session")
        return session.surfaces

    @bus.handle(LoadMesh.name)
    def _load_mesh(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, LoadMesh)
        _surfaces_of(LoadMesh.name).load_mesh(cmd.path, cmd.hemi, cmd.kind)
        return LoadMesh.aspects

    @bus.handle(UseMesh.name)
    def _use_mesh(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, UseMesh)
        _surfaces_of(UseMesh.name).use_mesh(cmd.key)
        return UseMesh.aspects

    @bus.handle(SetMesh.name)
    def _set_mesh(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetMesh)
        rgb = None
        if cmd.rgb:
            parts = [float(x) for x in cmd.rgb.split(",")]
            if len(parts) != 3:
                raise ValueError("rgb is three numbers 0-1, comma-separated")
            rgb = (parts[0], parts[1], parts[2])
        _surfaces_of(SetMesh.name).set_mesh(
            cmd.key,
            shown=None if cmd.shown < 0 else bool(cmd.shown),
            rgb=rgb,
            hemi=cmd.hemi or None,
            kind=cmd.kind or None,
        )
        return SetMesh.aspects

    @bus.handle(RemoveMesh.name)
    def _remove_mesh(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, RemoveMesh)
        _surfaces_of(RemoveMesh.name).remove_mesh(cmd.key)
        return RemoveMesh.aspects

    @bus.handle(SaveMesh.name)
    def _save_mesh(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SaveMesh)
        _surfaces_of(SaveMesh.name).save_mesh(cmd.key, cmd.path, cmd.overwrite)
        return SaveMesh.aspects

    @bus.handle(SaveSurfaces.name)
    def _save_surfaces(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SaveSurfaces)
        if session is None:
            raise RuntimeError("SAVE_SURFACES needs a session")
        session.surfaces.save(cmd.suffix)
        return SaveSurfaces.aspects

    @bus.handle(Load.name)
    def _load_layer(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, Load)
        first = not len(st.layers)
        layer = _load(cmd.path, cmd.key or st.layers.mint_key("L"))
        st.layers.add(layer)
        if session is not None and not first:
            # The first thing loaded is the picture; everything after it is
            # over something, so it needs a threshold to be seen through.
            session.apply_overlay_defaults(layer.key)
        # Selected, because loading a dataset is how you say which one you are
        # about to adjust -- otherwise the first threshold drag moves whatever
        # was selected before, which is usually the anatomy.
        st.selected = layer.key
        dirty = Load.aspects
        if first:
            # The bottom of the stack defines the display grid, and the first
            # layer is the bottom of the stack.
            st.adopt_grid(layer.shape, layer.affine)
            dirty |= Aspect.GRID | Aspect.CROSSHAIR
        return dirty

    @bus.handle(SetUnderlay.name)
    def _set_underlay(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetUnderlay)
        old = st.layers.base
        layer = _load(cmd.path, cmd.key or st.layers.mint_key("U"))
        st.layers.set_underlay(layer)
        if old is not None and session is not None:
            session.forget(old.key)
        # The underlay defines the display grid: it is the base image everything
        # else is resampled onto, so a new one re-establishes the space.
        return Aspect.LAYERS | Aspect.SLICES | _adopt_grid_preserving_position(st, layer)

    @bus.handle(SetOverlay.name)
    def _set_overlay(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetOverlay)
        old = st.layers.overlay
        layer = _load(cmd.path, cmd.key or st.layers.mint_key("O"))
        st.layers.set_overlay(layer)
        if old is not None and old.key != layer.key and session is not None:
            session.forget(old.key)
        if session is not None:
            session.apply_overlay_defaults(layer.key)
        # An overlay is picked in order to be adjusted, so the controls land on
        # it -- otherwise the first threshold drag moves whatever was selected
        # before, which is usually the anatomy.
        st.selected = layer.key
        dirty = SetOverlay.aspects
        if st.grid is None:
            dirty |= _adopt_grid_preserving_position(st, layer)
        return dirty

    @bus.handle(AddOverlay.name)
    def _add_overlay(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, AddOverlay)
        layer = _load(cmd.path, cmd.key or st.layers.mint_key("O"))
        st.layers.add_overlay(layer)
        if session is not None:
            session.apply_overlay_defaults(layer.key)
        st.selected = layer.key
        dirty = AddOverlay.aspects
        if st.grid is None:
            dirty |= _adopt_grid_preserving_position(st, layer)
        return dirty

    @bus.handle(SetInput.name)
    def _set_input(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetInput)
        if session is None:
            raise RuntimeError("SET_INPUT needs a session")
        return session.set_input(cmd.key)

    @bus.handle(SetMode.name)
    def _set_mode(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetMode)
        if session is None:
            raise RuntimeError("SET_MODE needs a session")
        return session.set_mode(cmd.mode)

    @bus.handle(SetModeParam.name)
    def _set_mode_param(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetModeParam)
        if session is None:
            raise RuntimeError("SET_MODE_PARAM needs a session")
        return session.set_mode_param(cmd.param, cmd.value)

    @bus.handle(ModeAction.name)
    def _mode_action(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, ModeAction)
        if session is None:
            raise RuntimeError("MODE_ACTION needs a session")
        return session.mode_action(cmd.action)

    @bus.handle(SetIJK.name)
    def _set_ijk(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetIJK)
        target = (cmd.i, cmd.j, cmd.k)
        if st.grid is not None:
            target = st.grid.clamp(target)
        if target == st.crosshair:
            return Aspect.NOTHING
        st.crosshair = target
        return SetIJK.aspects

    @bus.handle(SetXYZ.name)
    def _set_xyz(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetXYZ)
        if st.grid is None:
            return Aspect.NOTHING
        ijk = st.grid.mm_to_ijk((cmd.x, cmd.y, cmd.z))
        target = st.grid.clamp((round(ijk[0]), round(ijk[1]), round(ijk[2])))
        if target == st.crosshair:
            return Aspect.NOTHING
        st.crosshair = target
        return SetXYZ.aspects

    @bus.handle(JumpBack.name)
    def _jump_back(cmd: Command, st: ViewerState) -> Aspect:
        if st.grid is None or st.crosshair_back is None:
            return Aspect.NOTHING
        ijk = st.grid.mm_to_ijk(st.crosshair_back)
        target = st.grid.clamp((round(ijk[0]), round(ijk[1]), round(ijk[2])))
        # A swap, so a second `j` comes back: flipping between two places is
        # what checking one against the other actually looks like.
        st.crosshair_back = st.crosshair_mm
        if target == st.crosshair:
            return Aspect.NOTHING
        st.crosshair = target
        return JumpBack.aspects

    @bus.handle(SetIndex.name)
    def _set_index(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetIndex)
        hi = st.max_time_index()
        target = max(0, min(cmd.index, hi))
        if target == st.time_index:
            return Aspect.NOTHING
        st.time_index = target
        return SetIndex.aspects

    def _set_view(st: ViewerState, vid: str, aspects: Aspect, **changes: object) -> Aspect:
        """Apply changes to one viewport, reporting nothing when unchanged.

        Every viewport command routes through here so that "did this actually
        change" is answered once. A drag that re-sends the value it already has
        must not repaint every window.
        """
        current = st.viewports.get(vid)
        if all(getattr(current, k) == v for k, v in changes.items()):
            return Aspect.NOTHING
        st.viewports.update(vid, **changes)
        return aspects

    @bus.handle(Denoise.name)
    def _denoise(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, Denoise)
        if session is None:
            raise RuntimeError("DENOISE needs a session")
        return session.denoise(
            cmd.key,
            matrix=cmd.matrix,
            polort=int(cmd.polort),
            keep_mean=bool(cmd.keep_mean),
        )

    @bus.handle(NewPaintLayer.name)
    def _new_paint_layer(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, NewPaintLayer)
        if session is None:
            raise RuntimeError("NEW_PAINT_LAYER needs a session")
        session.painter.new_layer(cmd.key, cmd.label)
        return NewPaintLayer.aspects

    @bus.handle(PaintStroke.name)
    def _paint_stroke(cmd: Command, st: ViewerState) -> Aspect:
        from fastfuncstuff.viewer.paint import decode_points

        assert isinstance(cmd, PaintStroke)
        if session is None:
            raise RuntimeError("PAINT_STROKE needs a session")
        session.painter.apply(
            cmd.key,
            int(cmd.value),
            decode_points(cmd.points),
            radius_mm=float(cmd.radius),
            brush=cmd.brush,
            plane=Plane(cmd.plane),
            overwrite=bool(cmd.overwrite),
        )
        session.painter.close_stroke(cmd.key)
        return PaintStroke.aspects

    @bus.handle(PaintUndo.name)
    def _paint_undo(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, PaintUndo)
        if session is None:
            raise RuntimeError("PAINT_UNDO needs a session")
        return PaintUndo.aspects if session.painter.undo(cmd.key) else Aspect.NOTHING

    @bus.handle(SetTheme.name)
    def _set_theme(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetTheme)
        if cmd.theme not in ("dark", "light"):
            raise KeyError(f"unknown theme {cmd.theme!r}")
        if st.theme == cmd.theme:
            return Aspect.NOTHING
        st.theme = cmd.theme
        return SetTheme.aspects

    @bus.handle(OpenView.name)
    def _open_view(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, OpenView)
        if st.viewports.find(cmd.view) is not None:
            return Aspect.NOTHING  # replaying a script that already opened it
        st.viewports.open(ViewKind(cmd.kind), Plane(cmd.plane), vid=cmd.view)
        return OpenView.aspects

    @bus.handle(CloseView.name)
    def _close_view(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, CloseView)
        if st.viewports.find(cmd.view) is None:
            return Aspect.NOTHING
        st.viewports.close(cmd.view)
        return CloseView.aspects

    @bus.handle(SetViewPlane.name)
    def _set_view_plane(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewPlane)
        return _set_view(st, cmd.view, SetViewPlane.aspects, plane=Plane(cmd.plane))

    @bus.handle(SetDepthView.name)
    def _set_depth_view(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetDepthView)
        if cmd.source not in ("disc", "annot", "layer"):
            raise ValueError("depth region source is disc, annot or layer")
        if not 0.25 <= cmd.radius <= 100.0:
            raise ValueError("depth disc radius is 0.25-100 mm")
        for key in (cmd.layer, cmd.roi):
            if key and st.layers.find(key) is None:
                raise KeyError(f"no layer {key!r}")
        return _set_view(
            st,
            cmd.view,
            SetDepthView.aspects,
            depth_source=cmd.source,
            radius=float(cmd.radius),
            depth_layer=cmd.layer,
            depth_roi_layer=cmd.roi,
        )

    @bus.handle(SetProfileView.name)
    def _set_profile_view(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetProfileView)
        from fastfuncstuff.surface.profiles import SCORES

        if cmd.mode not in ("fraction", "mm"):
            raise ValueError("profile mode is 'fraction' or 'mm'")
        if cmd.score not in SCORES:
            raise ValueError(f"unknown profile score {cmd.score!r}; one of {', '.join(SCORES)}")
        if not 0.0 <= cmd.tube <= 5.0:
            raise ValueError("tube radius is 0-5 mm")
        return _set_view(
            st,
            cmd.view,
            SetProfileView.aspects,
            profile_mode=cmd.mode,
            profile_score=cmd.score,
            tube=float(cmd.tube),
        )

    @bus.handle(SetSurfaceShape.name)
    def _set_surface_shape(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceShape)
        from fastfuncstuff.viewer.surface3d import SHAPES

        if cmd.shape not in SHAPES:
            raise ValueError(f"unknown surface shape {cmd.shape!r}; one of {', '.join(SHAPES)}")
        return _set_view(st, cmd.view, SetSurfaceShape.aspects, shape=cmd.shape)

    @bus.handle(SetSurfaceDepth.name)
    def _set_surface_depth(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceDepth)
        lo, hi = float(cmd.lo), float(cmd.hi)
        if not (-0.5 <= lo <= 1.5 and -0.5 <= hi <= 1.5):
            raise ValueError("surface depth is a fraction from white (0) to pial (1)")
        samples = int(min(max(cmd.samples, 1), 16))
        return _set_view(st, cmd.view, SetSurfaceDepth.aspects, depth=(lo, hi), samples=samples)

    @bus.handle(SetPatchSize.name)
    def _set_patch_size(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetPatchSize)
        mm = float(np.clip(cmd.mm, 3.0, 100.0))
        return _set_view(st, cmd.view, SetPatchSize.aspects, patch_mm=round(mm, 2))

    @bus.handle(SetPatchLayer.name)
    def _set_patch_layer(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetPatchLayer)
        if cmd.key and st.layers.find(cmd.key) is None:
            raise ValueError(f"no layer {cmd.key!r}")
        return _set_view(st, cmd.view, SetPatchLayer.aspects, patch_layer=cmd.key)

    @bus.handle(SetPatchOverlays.name)
    def _set_patch_overlays(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetPatchOverlays)
        if not cmd.keys:
            return _set_view(st, cmd.view, SetPatchOverlays.aspects, patch_overlays=None)
        keys = tuple(k for k in cmd.keys.split(",") if k and k != "-")
        for key in keys:
            if st.layers.find(key) is None:
                raise ValueError(f"no layer {key!r}")
        return _set_view(st, cmd.view, SetPatchOverlays.aspects, patch_overlays=keys)

    @bus.handle(SetViewSampling.name)
    def _set_view_sampling(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewSampling)
        from fastfuncstuff.surface.sampling import MODES

        if cmd.mode not in MODES:
            raise ValueError(f"sampling is one of {', '.join(MODES)}, not {cmd.mode!r}")
        return _set_view(st, cmd.view, SetViewSampling.aspects, sampling=cmd.mode)

    @bus.handle(SetSurfaceEquivolume.name)
    def _set_surface_equivolume(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceEquivolume)
        return _set_view(st, cmd.view, SetSurfaceEquivolume.aspects, equivolume=bool(cmd.on))

    @bus.handle(SetSurfaceDepthStat.name)
    def _set_surface_depth_stat(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceDepthStat)
        from fastfuncstuff.viewer.surface3d import DEPTH_STATS

        if cmd.stat not in DEPTH_STATS:
            raise ValueError(
                f"unknown depth statistic {cmd.stat!r}; one of {', '.join(DEPTH_STATS)}"
            )
        return _set_view(st, cmd.view, SetSurfaceDepthStat.aspects, depth_stat=cmd.stat)

    @bus.handle(SetSurfaceMap.name)
    def _set_surface_map(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceMap)
        from fastfuncstuff.viewer.surface3d import VERTEX_MAPS

        if cmd.map not in VERTEX_MAPS:
            raise ValueError(
                f"unknown surface map {cmd.map!r}; one of {', '.join(m for m in VERTEX_MAPS if m)}"
            )
        return _set_view(st, cmd.view, SetSurfaceMap.aspects, vertex_map=cmd.map)

    @bus.handle(SetSurfaceFolding.name)
    def _set_surface_folding(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceFolding)
        from fastfuncstuff.viewer.surface3d import FOLDING

        if cmd.mode not in FOLDING:
            raise ValueError(f"unknown folding {cmd.mode!r}; one of {', '.join(FOLDING)}")
        return _set_view(st, cmd.view, SetSurfaceFolding.aspects, folding=cmd.mode)

    @bus.handle(SetSurfaceHemis.name)
    def _set_surface_hemis(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceHemis)
        return _set_view(
            st, cmd.view, SetSurfaceHemis.aspects, hemis=cmd.hemis, split=float(cmd.split)
        )

    @bus.handle(SetSurfaceHinge.name)
    def _set_surface_hinge(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSurfaceHinge)
        degrees = float(min(max(cmd.degrees, -180.0), 180.0))
        return _set_view(st, cmd.view, SetSurfaceHinge.aspects, hinge=degrees)

    @bus.handle(SetViewTilt.name)
    def _set_view_tilt(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewTilt)
        r = np.asarray(cmd.tilt, float)
        if r.size != 9:
            raise ValueError("a tilt is 9 numbers: a 3x3 rotation, row-major")
        r = r.reshape(3, 3)
        if not np.allclose(r @ r.T, np.eye(3), atol=1e-4) or np.linalg.det(r) <= 0:
            raise ValueError("a tilt must be a rotation")
        return _set_view(st, cmd.view, SetViewTilt.aspects, tilt=tuple(float(x) for x in r.ravel()))

    @bus.handle(SetViewStrip.name)
    def _set_view_strip(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewStrip)
        count, step = int(cmd.count), int(cmd.step)
        # Even, because the strip is symmetric about the main view: as many
        # slices on one side as the other.
        if count < 0 or count > MAX_STRIP or count % 2:
            raise ValueError(f"a strip shows an even number of slices, 0 to {MAX_STRIP}")
        if step < 0:
            raise ValueError("strip step is in slices, 0 for auto")
        return _set_view(
            st,
            cmd.view,
            SetViewStrip.aspects,
            strip=count,
            strip_step=step,
            strip_zoom=float(np.clip(cmd.zoom, 1.0, 32.0)),
        )

    @bus.handle(SetViewSolo.name)
    def _set_view_solo(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewSolo)
        return _set_view(st, cmd.view, SetViewSolo.aspects, solo=bool(cmd.on))

    @bus.handle(SetViewSlab.name)
    def _set_view_slab(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewSlab)
        from fastfuncstuff.viewer.compose import SLAB_MODES

        if cmd.mode not in SLAB_MODES:
            raise ValueError(f"slab mode is one of {', '.join(SLAB_MODES)}, not {cmd.mode!r}")
        mm = max(0.0, float(cmd.mm))
        return _set_view(st, cmd.view, SetViewSlab.aspects, slab_mm=mm, slab_mode=cmd.mode)

    @bus.handle(SetViewTiles.name)
    def _set_view_tiles(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewTiles)
        return _set_view(st, cmd.view, SetViewTiles.aspects, tiles=bool(cmd.on))

    @bus.handle(SetViewLocked.name)
    def _set_view_locked(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewLocked)
        linked = bool(cmd.on) and bool(cmd.zoom)
        dirty = _set_view(
            st, cmd.view, SetViewLocked.aspects, locked=bool(cmd.on), zoom_linked=linked
        )
        if dirty and linked:
            # Joining takes the group's zoom and centre; the first to join
            # brings its own, which every later one then takes.
            others = [v for v in _zoom_linked(st) if v.id != cmd.view]
            dirty |= _sync_zoom_links(st, others[0].id if others else cmd.view)
        return dirty

    @bus.handle(SetViewPosition.name)
    def _set_view_position(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewPosition)
        pos = None if cmd.position is None else int(cmd.position)
        return _set_view(st, cmd.view, SetViewPosition.aspects, position=pos)

    @bus.handle(SetViewGrid.name)
    def _set_view_grid(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewGrid)
        return _set_view(st, cmd.view, SetViewGrid.aspects, grid_n=clamp_grid(cmd.n))

    @bus.handle(SetViewTraces.name)
    def _set_view_traces(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewTraces)
        keys = tuple(k for k in (cmd.keys or "").split(",") if k and k != "-")
        return _set_view(st, cmd.view, SetViewTraces.aspects, traces=keys)

    @bus.handle(SetViewHidden.name)
    def _set_view_hidden(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewHidden)
        keys = tuple(k for k in (cmd.keys or "").split(",") if k and k != "-")
        return _set_view(st, cmd.view, SetViewHidden.aspects, hidden=keys)

    @bus.handle(SetViewRegressors.name)
    def _set_view_regressors(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewRegressors)
        from fastfuncstuff.viewer.design import Pin

        pins = tuple(p for p in (cmd.pins or "").split(",") if p and p != "-")
        for p in pins:
            Pin.decode(p)  # a malformed spec fails here, not at paint time
        return _set_view(st, cmd.view, SetViewRegressors.aspects, regressors=pins)

    @bus.handle(SetViewTint.name)
    def _set_view_tint(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewTint)
        return _set_view(st, cmd.view, SetViewTint.aspects, tint=bool(cmd.on))

    @bus.handle(SetViewSharedScale.name)
    def _set_view_shared(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewSharedScale)
        return _set_view(st, cmd.view, SetViewSharedScale.aspects, shared_scale=bool(cmd.on))

    @bus.handle(SetCarpetOrder.name)
    def _set_carpet_order(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetCarpetOrder)
        from fastfuncstuff.viewer.carpet import ORDERINGS

        if cmd.order not in ORDERINGS:
            raise KeyError(f"unknown carpet ordering {cmd.order!r}; have {ORDERINGS}")
        return _set_view(st, cmd.view, SetCarpetOrder.aspects, order=cmd.order)

    @bus.handle(SetViewDetrend.name)
    def _set_carpet_detrend(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewDetrend)
        return _set_view(st, cmd.view, SetViewDetrend.aspects, detrend=int(cmd.detrend))

    @bus.handle(SetMatrixOrder.name)
    def _set_matrix_order(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetMatrixOrder)
        from fastfuncstuff.viewer.matrix import ORDERINGS

        if cmd.order not in ORDERINGS:
            raise KeyError(f"unknown matrix ordering {cmd.order!r}; have {ORDERINGS}")
        return _set_view(st, cmd.view, SetMatrixOrder.aspects, matrix_order=cmd.order)

    @bus.handle(SetViewRois.name)
    def _set_view_rois(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewRois)
        key = "" if cmd.key in ("", "-") else cmd.key
        return _set_view(st, cmd.view, SetViewRois.aspects, rois=key)

    @bus.handle(SetViewScaling.name)
    def _set_carpet_scaling(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewScaling)
        if cmd.scaling not in ("z", "psc"):
            raise KeyError(f"unknown carpet scaling {cmd.scaling!r}")
        return _set_view(st, cmd.view, SetViewScaling.aspects, scaling=cmd.scaling)

    @bus.handle(SetViewPanel.name)
    def _set_view_panel(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewPanel)
        return _set_view(st, cmd.view, SetViewPanel.aspects, panel=str(cmd.panel))

    @bus.handle(SetViewGeometry.name)
    def _set_view_geometry(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetViewGeometry)
        rect = (int(cmd.x), int(cmd.y), int(cmd.w), int(cmd.h))
        return _set_view(st, cmd.view, SetViewGeometry.aspects, geometry=rect)

    @bus.handle(SetZoom.name)
    def _set_zoom(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetZoom)
        dirty = _set_view(st, cmd.view, SetZoom.aspects, zoom=max(0.05, float(cmd.zoom)))
        return dirty | (_sync_zoom_links(st, cmd.view) if dirty else Aspect.NOTHING)

    @bus.handle(SetPan.name)
    def _set_pan(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetPan)
        dirty = _set_view(st, cmd.view, SetPan.aspects, pan=(float(cmd.x), float(cmd.y)))
        return dirty | (_sync_zoom_links(st, cmd.view) if dirty else Aspect.NOTHING)

    @bus.handle(SelectLayer.name)
    def _select_layer(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SelectLayer)
        if st.layers.find(cmd.key) is None:
            raise KeyError(f"no layer {cmd.key!r}")
        if st.selected == cmd.key:
            return Aspect.NOTHING
        st.selected = cmd.key
        # SLICES as well as LAYERS: a soloed window draws the selected layer,
        # so changing the selection changes what is on screen.
        return SelectLayer.aspects | Aspect.SLICES

    @bus.handle(AddLayer.name)
    def _add_layer(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, AddLayer)
        key = cmd.key or st.layers.mint_key()
        layer = _load(cmd.path, key)
        st.layers.add(layer)
        dirty = Aspect.LAYERS | Aspect.SLICES
        if st.grid is None:
            st.adopt_grid(layer.shape, layer.affine)
            dirty |= Aspect.GRID | Aspect.CROSSHAIR
        return dirty

    def _regrid_if_base_changed(st: ViewerState, was: str | None) -> Aspect:
        """Follow the underlay's grid when the bottom of the stack changes.

        "The underlay defines the display grid" is the rule everything else
        rests on, so a layer arriving at index 0 by being moved there has to
        bring its grid with it exactly as one arriving by SET_UNDERLAY does.
        Without this, promoting a 2 mm functional under a 1 mm anatomy left
        every pane resampling the functional into the anatomy's grid and
        quietly claiming a resolution that is not there.
        """
        base = st.layers.base
        if base is None or base.key == was:
            return Aspect.NOTHING
        return _adopt_grid_preserving_position(st, base)

    @bus.handle(RemoveLayer.name)
    def _remove_layer(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, RemoveLayer)
        was = st.layers.base.key if st.layers.base is not None else None
        st.layers.remove(cmd.key)
        # Followers stay where they were drawn; they just stop following.
        for follower in align.followers(st.layers, cmd.key):
            align.set_follows(st.layers, follower.key, None)
        if session is not None:
            # Release the voxels too. forget() declines for anything the active
            # mode is using or has displaced, which is the one case where the
            # data has to outlive the layer.
            session.forget(cmd.key)
        return RemoveLayer.aspects | _regrid_if_base_changed(st, was)

    @bus.handle(MoveLayer.name)
    def _move_layer(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, MoveLayer)
        was = st.layers.base.key if st.layers.base is not None else None
        before = st.layers.index_of(cmd.key)
        after = st.layers.move(cmd.key, cmd.to)
        if before == after:
            return Aspect.NOTHING
        return MoveLayer.aspects | _regrid_if_base_changed(st, was)

    @bus.handle(SetColormap.name)
    def _set_colormap(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetColormap)
        if st.layers.get(cmd.key).colormap == cmd.colormap:
            return Aspect.NOTHING
        st.layers.update(cmd.key, colormap=cmd.colormap)
        return SetColormap.aspects

    @bus.handle(SetColormapReversed.name)
    def _set_colormap_reversed(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetColormapReversed)
        if st.layers.get(cmd.key).colormap_reversed == bool(cmd.on):
            return Aspect.NOTHING
        st.layers.update(cmd.key, colormap_reversed=bool(cmd.on))
        return SetColormapReversed.aspects

    @bus.handle(SetThreshold.name)
    def _set_threshold(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetThreshold)
        value = float(cmd.value)
        layer = st.layers.get(cmd.key)
        if layer.threshold == value:
            return Aspect.NOTHING
        p = _p_of_threshold(layer, value)
        st.layers.update(
            cmd.key, threshold=value, threshold_p=layer.threshold_p if p is None else p
        )
        return SetThreshold.aspects

    @bus.handle(SetLayerVisible.name)
    def _set_visible(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetLayerVisible)
        if st.layers.get(cmd.key).visible == bool(cmd.on):
            return Aspect.NOTHING
        st.layers.update(cmd.key, visible=bool(cmd.on))
        return SetLayerVisible.aspects

    @bus.handle(SetLayerOpacity.name)
    def _set_opacity(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetLayerOpacity)
        value = max(0.0, min(1.0, float(cmd.opacity)))
        if st.layers.get(cmd.key).opacity == value:
            return Aspect.NOTHING
        st.layers.update(cmd.key, opacity=value)
        return SetLayerOpacity.aspects

    @bus.handle(SetVolume.name)
    def _set_volume(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetVolume)
        layer = st.layers.get(cmd.key)
        value = max(0, min(int(cmd.index), layer.n_volumes - 1))
        if layer.volume_index == value:
            return Aspect.NOTHING
        changes: dict[str, object] = {"volume_index": value}
        if layer.threshold_follow in FOLLOW_OFFSET:
            changes["threshold_index"] = _next_brick(
                layer, value, FOLLOW_OFFSET[layer.threshold_follow]
            )
        _hold_p(layer, changes)
        if (
            session is not None
            and not layer.time_linked
            and (layer.source == "file" or layer.source.startswith("surface:"))
            and not layer.range_fixed
        ):
            # A bucket's sub-bricks are different quantities: an F's range is
            # no range for a beta, and a signed map drawn in "hot" hides half
            # of itself. So the colour scale is re-derived for the new one.
            changes.update(session.overlay_look(cmd.key, value, colormap=layer.colormap))
            if layer.range_mirror and "range_hi" in changes:
                top = max(abs(float(changes["range_lo"])), abs(float(changes["range_hi"])))  # type: ignore[arg-type]
                changes.update(range_lo=-top, range_hi=top)
        st.layers.update(cmd.key, **changes)
        return SetVolume.aspects | Aspect.COLORMAP | Aspect.THRESHOLD

    @bus.handle(SetThresholdIndex.name)
    def _set_threshold_index(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetThresholdIndex)
        layer = st.layers.get(cmd.key)
        value = None if cmd.index is None else max(0, min(int(cmd.index), layer.n_volumes - 1))
        # Naming a sub-brick is choosing it: it stops following the overlay.
        follow = "same" if value is None else "fixed"
        if (layer.threshold_index, layer.threshold_follow) == (value, follow):
            return Aspect.NOTHING
        changes: dict[str, object] = {"threshold_index": value, "threshold_follow": follow}
        _hold_p(layer, changes)
        st.layers.update(cmd.key, **changes)
        return SetThresholdIndex.aspects

    @bus.handle(SetLayerTimeView.name)
    def _set_time_view(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetLayerTimeView)
        order, psc = max(-1, int(cmd.detrend)), bool(cmd.psc)
        layer = st.layers.get(cmd.key)
        if (layer.time_detrend, layer.time_psc) == (order, psc):
            return Aspect.NOTHING
        st.layers.update(cmd.key, time_detrend=order, time_psc=psc)
        return SetLayerTimeView.aspects

    @bus.handle(SetRangeMirror.name)
    def _set_range_mirror(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetRangeMirror)
        layer = st.layers.get(cmd.key)
        on = bool(cmd.on)
        if layer.range_mirror == on:
            return Aspect.NOTHING
        changes: dict[str, object] = {"range_mirror": on}
        if on and layer.range_hi is not None:
            top = max(abs(layer.range_hi), abs(layer.range_lo or 0.0))
            changes.update(range_lo=-top, range_hi=top)
        st.layers.update(cmd.key, **changes)
        return SetRangeMirror.aspects

    @bus.handle(SetRangeFixed.name)
    def _set_range_fixed(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetRangeFixed)
        if st.layers.get(cmd.key).range_fixed == bool(cmd.on):
            return Aspect.NOTHING
        st.layers.update(cmd.key, range_fixed=bool(cmd.on))
        return SetRangeFixed.aspects

    @bus.handle(SetThresholdFollow.name)
    def _set_threshold_follow(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetThresholdFollow)
        if cmd.mode not in THRESHOLD_FOLLOW:
            raise ValueError(
                f"threshold follow must be one of {THRESHOLD_FOLLOW}, not {cmd.mode!r}"
            )
        layer = st.layers.get(cmd.key)
        index = {
            "same": None,
            "next": _next_brick(layer, layer.volume_index, 1),
            "next2": _next_brick(layer, layer.volume_index, 2),
            "fixed": layer.threshold_brick,
        }[cmd.mode]
        if (layer.threshold_index, layer.threshold_follow) == (index, cmd.mode):
            return Aspect.NOTHING
        changes: dict[str, object] = {"threshold_index": index, "threshold_follow": cmd.mode}
        _hold_p(layer, changes)
        st.layers.update(cmd.key, **changes)
        return SetThresholdFollow.aspects

    @bus.handle(SetPanes.name)
    def _set_panes(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetPanes)
        value = max(0, int(cmd.panes))
        if st.layers.get(cmd.key).n_panes == value:
            return Aspect.NOTHING
        st.layers.update(cmd.key, n_panes=value)
        return SetPanes.aspects

    @bus.handle(SetSign.name)
    def _set_sign(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSign)
        mode = SignMode(cmd.mode)
        if st.layers.get(cmd.key).sign_mode == mode:
            return Aspect.NOTHING
        st.layers.update(cmd.key, sign_mode=mode)
        return SetSign.aspects

    @bus.handle(SetRange.name)
    def _set_range(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetRange)
        lo, hi = float(cmd.lo), float(cmd.hi)
        if hi < lo:
            lo, hi = hi, lo
        layer = st.layers.get(cmd.key)
        if layer.range_mirror:
            hi = max(abs(lo), abs(hi))
            lo = -hi
        if (layer.range_lo, layer.range_hi) == (lo, hi):
            return Aspect.NOTHING
        st.layers.update(cmd.key, range_lo=lo, range_hi=hi)
        return SetRange.aspects

    @bus.handle(SetAlpha.name)
    def _set_alpha(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetAlpha)
        mode = AlphaMode(cmd.mode)
        if st.layers.get(cmd.key).alpha_mode == mode:
            return Aspect.NOTHING
        st.layers.update(cmd.key, alpha_mode=mode)
        return SetAlpha.aspects

    @bus.handle(SetBoxed.name)
    def _set_boxed(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetBoxed)
        if st.layers.get(cmd.key).boxed == bool(cmd.on):
            return Aspect.NOTHING
        st.layers.update(cmd.key, boxed=bool(cmd.on))
        return SetBoxed.aspects

    @bus.handle(SetLayerXform.name)
    def _set_layer_xform(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetLayerXform)
        align.set_xform(st.layers, cmd.key, cmd.matrix())
        return SetLayerXform.aspects

    @bus.handle(SetLayerFollows.name)
    def _set_layer_follows(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetLayerFollows)
        align.set_follows(st.layers, cmd.key, cmd.parent or None)
        return SetLayerFollows.aspects

    @bus.handle(SetEdges.name)
    def _set_edges(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetEdges)
        if st.layers.get(cmd.key).edges == bool(cmd.on):
            return Aspect.NOTHING
        st.layers.update(cmd.key, edges=bool(cmd.on))
        return SetEdges.aspects

    @bus.handle(SetResample.name)
    def _set_resample(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetResample)
        how = str(cmd.how)
        if how not in RESAMPLE_MODES:
            raise ValueError(f"resample must be one of {RESAMPLE_MODES}, not {how!r}")
        if st.layers.get(cmd.key).resample == how:
            return Aspect.NOTHING
        st.layers.update(cmd.key, resample=how)
        return SetResample.aspects

    @bus.handle(SetGridRes.name)
    def _set_grid_res(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetGridRes)
        mm = max(0.0, float(cmd.mm))
        if mm == st.grid_mm:
            return Aspect.NOTHING
        st.grid_mm = mm
        base = st.layers.base
        if base is None:
            return Aspect.NOTHING
        return SetGridRes.aspects | _adopt_grid_preserving_position(st, base)

    @bus.handle(SetTimeLinked.name)
    def _set_time_linked(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetTimeLinked)
        if st.layers.get(cmd.key).time_linked == bool(cmd.on):
            return Aspect.NOTHING
        st.layers.update(cmd.key, time_linked=bool(cmd.on))
        return SetTimeLinked.aspects

    @bus.handle(SetLayerRoi.name)
    def _set_layer_roi(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetLayerRoi)
        layer, on = st.layers.get(cmd.key), bool(cmd.on)
        if layer.roi == on and (on or not layer.integer_labels):
            return Aspect.NOTHING
        # Off is the correction "this is a picture, not labels", so it also
        # drops the load-time guess that pins the layer to nearest sampling.
        st.layers.update(cmd.key, roi=on, **({} if on else {"integer_labels": False}))
        if session is not None:
            # The description was built from the old answer to "is this
            # labels?", and a stale one would keep colouring the layer after
            # the flag that asked for it was turned off.
            session.forget_rois(cmd.key)
        return SetLayerRoi.aspects

    @bus.handle(SetSeed.name)
    def _set_seed(cmd: Command, st: ViewerState) -> Aspect:
        assert isinstance(cmd, SetSeed)
        target = (cmd.i, cmd.j, cmd.k)
        if st.grid is not None:
            target = st.grid.clamp(target)
        if st.seed == target:
            return Aspect.NOTHING
        st.seed = target
        return SetSeed.aspects

    return bus
