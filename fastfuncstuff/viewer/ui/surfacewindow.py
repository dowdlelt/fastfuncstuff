"""The 3-D surface window: hemispheres as meshes, data sampled between white and pial.

Rendering is Qt's own RHI through ``QRhiWidget`` -- Vulkan or OpenGL here,
Metal on a Mac, D3D on Windows -- with shaders precompiled by ``pyside6-qsb``
into ``viewer/shaders/*.qsb``. So no extra GPU library: the seam the viewer
architecture reserved for wgpu turned out to be served by what PySide6 ships.

Two PySide6 traps, both silent:

* ``QRhiResourceUpdateBatch.uploadStaticBuffer(buf, QByteArray)`` uploads
  nothing; the ``(buf, offset, bytes)`` overload works.
* ``QRhi.beginOffscreenFrame`` returns its command buffer through a C++
  out-parameter that never reaches Python, so a standalone offscreen QRhi is
  unusable; ``QRhiWidget.grabFramebuffer`` renders without the widget shown.

And one Qt one: a hidden ``QRhiWidget`` makes a fresh ``QRhi`` for every
``grabFramebuffer`` but calls ``initialize`` only the first time, so the second
grab rendered with textures owned by a destroyed QRhi. :meth:`render` checks
the QRhi it is handed and re-initialises when it changed.

Everything not GPU-specific -- shapes, layout, camera, picking, the uniform
block, the colouring arithmetic -- is in :mod:`viewer.surface3d`.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import shiboken6
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtGui import (
    QRhiBuffer,
    QRhiCommandBuffer,
    QRhiDepthStencilClearValue,
    QRhiGraphicsPipeline,
    QRhiSampler,
    QRhiShaderStage,
    QRhiTexture,
    QRhiTextureSubresourceUploadDescription,
    QRhiTextureUploadDescription,
    QRhiTextureUploadEntry,
    QRhiVertexInputAttribute,
    QRhiVertexInputBinding,
    QRhiVertexInputLayout,
    QRhiViewport,
    QShader,
)
from PySide6.QtGui import QRhiShaderResourceBinding as Binding

from fastfuncstuff.io.freesurfer import available_annotations, available_volume_atlases
from fastfuncstuff.surface.mesh import MeshTopology, vertex_normals
from fastfuncstuff.viewer import surface3d as s3
from fastfuncstuff.viewer.commands import Aspect, Command, timing_threshold_ms
from fastfuncstuff.viewer.ui import theme
from fastfuncstuff.viewer.ui.shortcuts import Binding as Key
from fastfuncstuff.viewer.ui.shortcuts import (
    ShortcutHelp,
    double_tap,
    jump_back_key,
    keep_keys_for_shortcuts,
)
from fastfuncstuff.viewer.viewports import Viewport
from fastfuncstuff.viewer.vocab import (
    SetAtlas,
    SetSurfaceDepth,
    SetSurfaceDepthStat,
    SetSurfaceEquivolume,
    SetSurfaceFolding,
    SetSurfaceHemis,
    SetSurfaceHinge,
    SetSurfaceMap,
    SetSurfaceShape,
)

_STAGE = Binding.StageFlag
_ATTRS = ("posA", "posB", "nrmA", "nrmB", "white", "pial", "curv", "vcolor", "areas", "mark")
#: Bytes per vertex and vertex format of each attribute; Float3 unless listed.
_STRIDE = {"curv": 4, "vcolor": 4, "areas": 8, "mark": 4}


_SLOW_FRAME_MS = timing_threshold_ms()


def _shader(name: str) -> QShader:
    data = resources.files("fastfuncstuff.viewer.shaders").joinpath(f"{name}.qsb").read_bytes()
    return QShader.fromSerialized(QtCore.QByteArray(data))


def _qmatrix(m: QtGui.QMatrix4x4) -> np.ndarray:
    # data() is column-major.
    return np.array(m.data(), np.float64).reshape(4, 4).T


@dataclass
class OverlaySlot:
    """One overlay layer as the canvas needs it.

    ``key`` identifies the voxels: the textures re-upload only when it changes,
    so a threshold drag or a colormap change touches uniforms and the LUT, not
    a 100 MB volume.
    """

    key: tuple
    value: np.ndarray  # (nz, ny, nx) float32, see surface3d.texture_data
    value_frame: np.ndarray  # mm -> texture
    stat: np.ndarray | None
    stat_frame: np.ndarray | None
    shade: s3.ShadeParams
    lut: np.ndarray | None = None  # (256, 4) uint8
    palette: np.ndarray | None = None  # (rows, PALETTE_W, 4) uint8


class _HemiGPU:
    """One hemisphere's buffers and bindings."""

    def __init__(self) -> None:
        self.buffers: dict[str, QRhiBuffer] = {}
        self.index_full: QRhiBuffer | None = None
        self.index_flat: QRhiBuffer | None = None
        self.n_full = 0
        self.n_flat = 0
        self.ubuf: QRhiBuffer | None = None
        self.srb = None


class _Overlay(QtWidgets.QWidget):
    """The paint brush's outline at the cursor, over the render.

    Screen-space on purpose: it is where the next stroke lands, not a thing in
    the scene. The crosshair is scene geometry and hides behind the brain; see
    :func:`viewer.surface3d.crosshair_geometry`.
    """

    def __init__(self, canvas: SurfaceCanvas) -> None:
        super().__init__(canvas)
        self.canvas = canvas
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_NoSystemBackground)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802 (Qt)
        c = self.canvas
        if not (c.paint_mode and c.brush_mm > 0 and c._hover is not None):
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        r = c.brush_mm * c.camera.px_per_mm(self.height())
        # A dark halo under the line, so it reads over any overlay colour; Qt
        # counts dashes in pen widths, so in pixels halo and line agree.
        for col, width in (
            (QtGui.QColor(0, 0, 0, 170), 3.7),
            (QtGui.QColor(255, 255, 255, 220), 1.2),
        ):
            pen = QtGui.QPen(col, width)
            pen.setDashPattern([6.0 / width, 3.6 / width])
            p.setPen(pen)
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.drawEllipse(c._hover, r, r)
        p.end()


class SurfaceCanvas(QtWidgets.QRhiWidget):
    """The GPU side. Holds CPU copies of what it uploads, and uploads on render."""

    #: A click on the surface, in scanner mm.
    located = QtCore.Signal(float, float, float)
    #: Ctrl+click on the surface, in scanner mm: the InstaCorr seed.
    seeded = QtCore.Signal(float, float, float)
    #: Shift+wheel: move the sampled depth by this fraction.
    depth_scrolled = QtCore.Signal(float)
    #: Ctrl+drag sideways: open the hinge by this many degrees.
    hinged = QtCore.Signal(float)
    #: Ctrl+shift+drag sideways: push the hemispheres apart by this many mm.
    spread = QtCore.Signal(float)
    #: Paint mode: a drag over (hemi, vertex); the bool is "erase" (right button).
    painted = QtCore.Signal(str, int, bool)
    #: A vertex picked while tracing an outline (shown as it is drawn).
    traced = QtCore.Signal(str, int)
    #: A finished outline: hemisphere, picked vertex ids in order, erase.
    outlined = QtCore.Signal(str, object, bool)

    #: Radians turned by a drag the height of the window. pi read as sluggish:
    #: a half turn to see the other side took two strokes.
    ORBIT = 2.0 * np.pi

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSampleCount(4)
        self.camera = s3.Camera()
        self.morph = 1.0
        #: Left-drag paints the highlight instead of turning the view.
        self.paint_mode = False
        # Shadows QPaintDevice.depth(); Qt reaches that through C++ metric(), not here.
        self.depth: tuple[float, float] = (0.5, 0.5)  # ty: ignore[incompatible-attribute-override]
        self.samples = 1
        #: Folding shade strength under the overlays.
        self.fold_contrast = 0.16
        self.equivolume = True
        self.depth_stat = "mean"
        self.map_opacity = 0.85
        #: Overlay layers, bottom to top (at most MAX_LAYERS are drawn).
        self.overlays: list[OverlaySlot] = []
        self.cross: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        #: The crosshair as the overlay draws it: (hemi, nearest vertex, scanner
        #: mm or None on a laid-out shape), or None when hidden.
        self.cross_at: tuple[str, int, np.ndarray | None] | None = None
        #: "lines" (axes through it), "dot", or "off"; see SurfaceWindow.CROSS_STYLES.
        self.cross_style = "lines"
        #: A vertex graph's patch, outlined on the surface: (hemi, vertex id pairs).
        self.outline: tuple[str, np.ndarray] | None = None
        #: Paint brush radius to outline at the cursor, mm; 0 shows none.
        self.brush_mm = 0.0
        self._hover: QtCore.QPointF | None = None
        #: nearest / linear / cubic, as surface.sampling.MODES. Nearest by
        #: default: the voxels themselves.
        self.sampling = "nearest"
        #: Per hemisphere: arrays waiting to upload, and what is drawn.
        self._pending: dict[str, dict[str, np.ndarray]] = {}
        self._faces: dict[str, dict[str, np.ndarray]] = {}
        self._flat: dict[str, bool] = {}
        self._visible: set[str] = set()
        self._model: dict[str, np.ndarray] = {}
        #: Each hemisphere's own turn about its centre (alt+drag), on top of
        #: the layout. View state like the camera, so not recorded.
        self.hemi_rotation: dict[str, np.ndarray] = {}
        self._grabbed: str | None = None
        #: An outline being traced in paint mode: (hemi, picks, erase).
        self._outline: tuple[str | None, list[int], bool] | None = None
        #: CPU copies for picking: drawn positions A/B, white, pial, faces.
        self._cpu: dict[str, dict[str, np.ndarray]] = {}
        #: Bumped when positions upload, so lookups cached against them expire.
        self._cpu_version = 0
        self._nearest_hit: tuple | None = None
        #: Per drawn slot: the key its textures hold, and those textures.
        self._uploaded: list[tuple | None] = [None] * s3.MAX_LAYERS
        self._slot_tex: list[tuple[QRhiTexture, QRhiTexture] | None] = [None] * s3.MAX_LAYERS
        self._lut_bytes: bytes | None = None
        self._palette_bytes: bytes | None = None
        self._palette_rows: list[int] = [0] * s3.MAX_LAYERS
        self._rebind = True
        self._gpu: dict[str, _HemiGPU] = {}
        self._rhi_ready = False
        #: The crosshair's buffers and pipeline, made on first use per RHI.
        self._marker: dict | None = None
        self._press: QtCore.QPointF | None = None
        self._last: QtCore.QPointF | None = None
        self._moved = False
        self._anim = QtCore.QVariantAnimation(self)
        self._anim.setDuration(450)
        self._anim.setEasingCurve(QtCore.QEasingCurve.Type.InOutCubic)
        self._anim.valueChanged.connect(self._on_morph)
        self._overlay = _Overlay(self)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:  # noqa: N802 (Qt)
        self._overlay.resize(event.size())
        super().resizeEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:  # noqa: N802 (Qt)
        self._hover = None
        self._overlay.update()
        super().leaveEvent(event)

    def set_paint_mode(self, on: bool) -> None:
        self.paint_mode = bool(on)
        # Hover moves only matter for the brush outline.
        self.setMouseTracking(self.paint_mode)
        if not self.paint_mode:
            self._hover = None
        self._overlay.update()

    def cross_marker(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The crosshair as drawn (world point) and the scanner axes there (columns).

        On an anatomical shape it is the crosshair itself, which is usually off
        the surface; on a laid-out one (or mid-morph) its nearest vertex, since
        scanner mm means nothing on an inflated or flat brain.
        """
        if self.cross_at is None:
            return None
        hemi, k, mm = self.cross_at
        m = self.model(hemi)
        if mm is not None and self.morph >= 1.0:
            return m[:3, :3] @ np.asarray(mm, np.float64) + m[:3, 3], m[:3, :3]
        drawn = self.drawn_positions(hemi)
        if drawn is None or k >= len(drawn):
            return None
        return drawn[k].astype(np.float64), m[:3, :3]

    # -- content -----------------------------------------------------------
    def set_hemisphere(
        self,
        hemi: str,
        *,
        pos_a: np.ndarray | None,
        pos_b: np.ndarray | None,
        nrm_a: np.ndarray | None,
        nrm_b: np.ndarray | None,
        white: np.ndarray | None = None,
        pial: np.ndarray | None = None,
        curv: np.ndarray | None = None,
        vcolor: np.ndarray | None = None,
        areas: np.ndarray | None = None,
        mark: np.ndarray | None = None,
        faces: np.ndarray | None = None,
        flat_faces: np.ndarray | None = None,
    ) -> None:
        """Queue a hemisphere's arrays; only those given are re-uploaded."""
        given = {
            "posA": pos_a,
            "posB": pos_b,
            "nrmA": nrm_a,
            "nrmB": nrm_b,
            "white": white,
            "pial": pial,
            "curv": curv,
            "vcolor": vcolor,
            "areas": areas,
            "mark": mark,
        }
        pend = self._pending.setdefault(hemi, {})
        cpu = self._cpu.setdefault(hemi, {})
        if white is not None or pial is not None or pos_a is not None or pos_b is not None:
            self._cpu_version += 1
        for k, v in given.items():
            if v is not None:
                kind = np.uint8 if k in ("vcolor", "mark") else np.float32
                arr = np.ascontiguousarray(v, dtype=kind)
                pend[k] = arr
                cpu[k] = arr
        if faces is not None:
            self._faces.setdefault(hemi, {})["full"] = np.ascontiguousarray(faces, np.uint32)
            pend["_faces"] = self._faces[hemi]["full"]
        if flat_faces is not None:
            self._faces.setdefault(hemi, {})["flat"] = np.ascontiguousarray(flat_faces, np.uint32)
            pend["_flat"] = self._faces[hemi]["flat"]
        self.update()

    def drop_hemispheres(self) -> None:
        self._pending.clear()
        self._cpu.clear()
        self._cpu_version += 1
        self._faces.clear()
        for gpu in self._gpu.values():
            for b in gpu.buffers.values():
                b.destroy()
        self._gpu.clear()
        self.update()

    def set_layout(
        self, visible: set[str], models: dict[str, np.ndarray], flat: dict[str, bool]
    ) -> None:
        self._visible = set(visible)
        self._model = {h: np.asarray(m, np.float64) for h, m in models.items()}
        self._flat = dict(flat)
        self.update()

    def model(self, hemi: str) -> np.ndarray:
        """Layout (split) composed with the hemisphere's own turn about its centre."""
        base = self._model.get(hemi, np.eye(4))
        r = self.hemi_rotation.get(hemi)
        now = self.current(hemi)
        if r is None or now is None:
            return base
        c = now[0].mean(axis=0).astype(np.float64)
        turn = np.eye(4)
        turn[:3, :3] = r
        turn[:3, 3] = c - r @ c
        return base @ turn

    def set_overlays(self, overlays: list[OverlaySlot]) -> None:
        """The overlay stack, bottom to top. Textures follow on the next frame."""
        self.overlays = list(overlays)
        self.update()

    def _drawn(self) -> list[OverlaySlot]:
        return self.overlays[-s3.MAX_LAYERS :]

    def animate_to(self, camera: tuple[float, np.ndarray] | None = None) -> None:
        """Run the morph from shape A (0) to shape B (1).

        ``camera`` is the (distance, target) to arrive at, moved in step with
        the morph so a shape that grows is not suddenly filling the window.
        """
        self._anim.stop()
        self._cam_path = (
            None if camera is None else (self.camera.distance, self.camera.target.copy(), *camera)
        )
        self.morph = 0.0
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.start()

    def _on_morph(self, value) -> None:
        self.morph = float(value)
        path = getattr(self, "_cam_path", None)
        if path is not None:
            d0, t0, d1, t1 = path
            # Geometric in distance, like the wheel, so the zoom reads evenly.
            self.camera.distance = float(d0 * (d1 / d0) ** self.morph)
            self.camera.target = (1 - self.morph) * t0 + self.morph * t1
        self.update()

    def current(self, hemi: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Positions and normals as drawn right now (mid-morph included), before layout."""
        cpu = self._cpu.get(hemi)
        if not cpu or not all(k in cpu for k in ("posA", "posB", "nrmA", "nrmB")):
            return None
        m = self.morph
        return (1 - m) * cpu["posA"] + m * cpu["posB"], (1 - m) * cpu["nrmA"] + m * cpu["nrmB"]

    def drawn_positions(self, hemi: str) -> np.ndarray | None:
        cpu = self._cpu.get(hemi)
        if not cpu or "posA" not in cpu or "posB" not in cpu:
            return None
        p = (1.0 - self.morph) * cpu["posA"] + self.morph * cpu["posB"]
        m = self.model(hemi)
        return p @ m[:3, :3].T.astype(np.float32) + m[:3, 3].astype(np.float32)

    def nearest_vertex(self, mm) -> tuple[str, int] | None:
        """The shown vertex whose mid-depth point is closest to scanner ``mm``.

        Remembered for the last point asked: every time step of a series
        refreshes the crosshair, which has not moved, and the search is a pass
        over every vertex.
        """
        p = np.asarray(mm, np.float32)
        key = (p.tobytes(), tuple(sorted(self._visible)), self._cpu_version)
        hit = self._nearest_hit
        if hit is not None and hit[0] == key:
            return hit[1]
        best: tuple[float, str, int] | None = None
        for hemi in self._visible:
            cpu = self._cpu.get(hemi)
            if not cpu or "white" not in cpu or "pial" not in cpu:
                continue
            d2 = np.einsum("ij,ij->i", *(2 * [0.5 * (cpu["white"] + cpu["pial"]) - p]))
            k = int(np.argmin(d2))
            if best is None or d2[k] < best[0]:
                best = (float(d2[k]), hemi, k)
        found = None if best is None else (best[1], best[2])
        self._nearest_hit = (key, found)
        return found

    # -- RHI -----------------------------------------------------------------
    def initialize(self, cb: QRhiCommandBuffer) -> None:  # noqa: ARG002 (Qt)
        rhi = self.rhi()
        self._rhi_ptr = shiboken6.getCppPointer(rhi)[0]
        for gpu in self._gpu.values():
            for b in gpu.buffers.values():
                b.destroy()
        self._gpu.clear()
        # Everything uploaded so far must go again: a new RHI has nothing.
        for hemi, cpu in self._cpu.items():
            pend = self._pending.setdefault(hemi, {})
            pend.update(cpu)
            if hemi in self._faces:
                if "full" in self._faces[hemi]:
                    pend["_faces"] = self._faces[hemi]["full"]
                if "flat" in self._faces[hemi]:
                    pend["_flat"] = self._faces[hemi]["flat"]
        clamp = QRhiSampler.AddressMode.ClampToEdge
        self._nearest = rhi.newSampler(
            QRhiSampler.Filter.Nearest, QRhiSampler.Filter.Nearest,
            QRhiSampler.Filter.None_, clamp, clamp, clamp,
        )  # fmt: skip
        self._nearest.create()
        self._linear_s = rhi.newSampler(
            QRhiSampler.Filter.Linear, QRhiSampler.Filter.Linear,
            QRhiSampler.Filter.None_, clamp, clamp, clamp,
        )  # fmt: skip
        self._linear_s.create()
        self._empty = self._new_3d(np.zeros((1, 1, 1), np.float32))
        self._empty_pending = True
        self._uploaded = [None] * s3.MAX_LAYERS
        self._slot_tex = [None] * s3.MAX_LAYERS
        self._lut_tex = rhi.newTexture(QRhiTexture.Format.RGBA8, QtCore.QSize(256, s3.MAX_LAYERS))
        self._lut_tex.create()
        self._lut_bytes = None
        self._palette_tex = rhi.newTexture(QRhiTexture.Format.RGBA8, QtCore.QSize(s3.PALETTE_W, 1))
        self._palette_tex.create()
        self._palette_bytes = None
        self._rebind = True
        self._pipeline = None
        self._marker = None
        self._rhi_ready = True

    def _new_3d(self, data: np.ndarray) -> QRhiTexture:
        nz, ny, nx = data.shape
        tex = self.rhi().newTexture(
            QRhiTexture.Format.R32F, nx, ny, nz, 1, QRhiTexture.Flag.ThreeDimensional
        )
        tex.create()
        return tex

    def _upload_3d(self, batch, tex: QRhiTexture, data: np.ndarray) -> None:
        entries = [
            QRhiTextureUploadEntry(
                z, 0, QRhiTextureSubresourceUploadDescription(QtCore.QByteArray(data[z].tobytes()))
            )
            for z in range(data.shape[0])
        ]
        desc = QRhiTextureUploadDescription()
        desc.setEntries(entries)
        batch.uploadTexture(tex, desc)

    def _ensure_pipeline(self, srb) -> None:
        if self._pipeline is not None:
            return
        ps = self.rhi().newGraphicsPipeline()
        ps.setShaderStages(
            [
                QRhiShaderStage(QRhiShaderStage.Type.Vertex, _shader("surface.vert")),
                QRhiShaderStage(QRhiShaderStage.Type.Fragment, _shader("surface.frag")),
            ]
        )
        layout = QRhiVertexInputLayout()
        layout.setBindings([QRhiVertexInputBinding(_STRIDE.get(a, 12)) for a in _ATTRS])
        fmt = QRhiVertexInputAttribute.Format
        layout.setAttributes(
            [
                QRhiVertexInputAttribute(
                    i,
                    i,
                    {
                        "curv": fmt.Float,
                        "vcolor": fmt.UNormByte4,
                        "mark": fmt.UNormByte4,
                        "areas": fmt.Float2,
                    }.get(a, fmt.Float3),
                    0,
                )
                for i, a in enumerate(_ATTRS)
            ]
        )
        ps.setVertexInputLayout(layout)
        ps.setDepthTest(True)
        ps.setDepthWrite(True)
        ps.setCullMode(QRhiGraphicsPipeline.CullMode.None_)
        ps.setSampleCount(self.sampleCount())
        ps.setShaderResourceBindings(srb)
        ps.setRenderPassDescriptor(self.renderTarget().renderPassDescriptor())
        ps.create()
        self._pipeline = ps

    #: Marker vertices the dynamic buffer holds; crosshair_geometry makes ~200.
    #: A multiple of three: the buffer is cut whole triangles at a time.
    MARKER_VERTICES = 8190

    def _marker_geometry(self, height: int) -> np.ndarray | None:
        """The crosshair's and the graph patch's triangles this frame, or None."""
        parts = []
        if self.outline is not None and self.outline[0] in self._visible:
            hemi, pairs = self.outline
            drawn = self.drawn_positions(hemi)
            if drawn is not None and len(pairs):
                # Magenta: apart from the crosshair's teal, the highlight's amber
                # and the grey of the cortex.
                r, g, b = theme.palette().series[3]
                mm = 1.0 / self.camera.px_per_mm(height)
                parts.append(
                    s3.edge_quads(
                        drawn[pairs[:, 0]],
                        drawn[pairs[:, 1]],
                        self.camera.rotation[2],
                        1.0 * mm,
                        (r, g, b, 1.0),
                        # On the surface itself: lifted a little, or it flickers.
                        lift_mm=0.4,
                    )
                )
        marker = None if self.cross_style == "off" else self.cross_marker()
        if marker is not None:
            centre, axes = marker
            # On the anatomy, where folds hide the crosshair. A laid-out shape has
            # no folds to see into, and lines from a point on its convex surface
            # would run in front of it; the point alone, lifted off the surface.
            assert self.cross_at is not None
            anatomical = self.cross_at[2] is not None and self.morph >= 1.0
            parts.append(
                s3.crosshair_geometry(
                    centre,
                    axes,
                    self.camera,
                    height,
                    tuple(theme.palette().crosshair[:3]),
                    lines=self.cross_style == "lines" and anatomical,
                    lift_mm=0.0 if anatomical else 2.0,
                )
            )
        if not parts:
            return None
        # The crosshair last, so a full buffer drops outline rather than it.
        tris = np.concatenate(parts)
        return tris[-self.MARKER_VERTICES :]

    def _ensure_marker(self) -> None:
        if self._marker is not None:
            return
        rhi = self.rhi()
        stride = 4 * s3.MARKER_FLOATS
        vbuf = rhi.newBuffer(
            QRhiBuffer.Type.Dynamic,
            QRhiBuffer.UsageFlag.VertexBuffer,
            self.MARKER_VERTICES * stride,
        )
        vbuf.create()
        ubuf = rhi.newBuffer(QRhiBuffer.Type.Dynamic, QRhiBuffer.UsageFlag.UniformBuffer, 64)
        ubuf.create()
        srb = rhi.newShaderResourceBindings()
        srb.setBindings([Binding.uniformBuffer(0, _STAGE.VertexStage | _STAGE.FragmentStage, ubuf)])
        srb.create()
        ps = rhi.newGraphicsPipeline()
        ps.setShaderStages(
            [
                QRhiShaderStage(QRhiShaderStage.Type.Vertex, _shader("marker.vert")),
                QRhiShaderStage(QRhiShaderStage.Type.Fragment, _shader("marker.frag")),
            ]
        )
        layout = QRhiVertexInputLayout()
        layout.setBindings([QRhiVertexInputBinding(stride)])
        fmt = QRhiVertexInputAttribute.Format
        layout.setAttributes(
            [
                QRhiVertexInputAttribute(0, 0, fmt.Float3, 0),
                QRhiVertexInputAttribute(0, 1, fmt.Float4, 12),
            ]
        )
        ps.setVertexInputLayout(layout)
        ps.setDepthTest(True)
        # Not written: the rim and the colour over it are ordered by drawing,
        # and only the surface decides what hides them.
        ps.setDepthWrite(False)
        ps.setCullMode(QRhiGraphicsPipeline.CullMode.None_)
        ps.setSampleCount(self.sampleCount())
        ps.setShaderResourceBindings(srb)
        ps.setRenderPassDescriptor(self.renderTarget().renderPassDescriptor())
        ps.create()
        self._marker = {"vbuf": vbuf, "ubuf": ubuf, "srb": srb, "pipeline": ps}

    def _bindings(self, gpu: _HemiGPU) -> None:
        rhi = self.rhi()
        if gpu.ubuf is None:
            gpu.ubuf = rhi.newBuffer(
                QRhiBuffer.Type.Dynamic, QRhiBuffer.UsageFlag.UniformBuffer, s3.UNIFORM_BYTES
            )
            gpu.ubuf.create()
        srb = gpu.srb or rhi.newShaderResourceBindings()
        stage = _STAGE.VertexStage | _STAGE.FragmentStage
        frag = _STAGE.FragmentStage
        bindings = [Binding.uniformBuffer(0, stage, gpu.ubuf)]
        drawn = self._drawn()
        for k in range(s3.MAX_LAYERS):
            tex = self._slot_tex[k] or (self._empty, self._empty)
            labels = k < len(drawn) and drawn[k].shade.labels
            # Labels are never interpolated: a blend of 12 and 40 is not 26.
            sampler = self._linear_s if self.sampling == "linear" and not labels else self._nearest
            bindings.append(Binding.sampledTexture(1 + k, frag, tex[0], sampler))
            bindings.append(Binding.sampledTexture(5 + k, frag, tex[1], sampler))
        bindings.append(Binding.sampledTexture(9, frag, self._lut_tex, self._nearest))
        bindings.append(Binding.sampledTexture(10, frag, self._palette_tex, self._nearest))
        srb.setBindings(bindings)
        srb.create()
        gpu.srb = srb

    def _apply_pending(self, batch) -> None:
        rhi = self.rhi()
        for hemi, pend in list(self._pending.items()):
            gpu = self._gpu.setdefault(hemi, _HemiGPU())
            for key, arr in pend.items():
                if key in ("_faces", "_flat"):
                    buf = rhi.newBuffer(
                        QRhiBuffer.Type.Immutable, QRhiBuffer.UsageFlag.IndexBuffer, arr.nbytes
                    )
                    buf.create()
                    batch.uploadStaticBuffer(buf, 0, arr.tobytes())
                    if key == "_faces":
                        gpu.index_full, gpu.n_full = buf, arr.size
                    else:
                        gpu.index_flat, gpu.n_flat = buf, arr.size
                    continue
                buf = gpu.buffers.get(key)
                if buf is None or buf.size() != arr.nbytes:
                    if buf is not None:
                        buf.destroy()
                    buf = rhi.newBuffer(
                        QRhiBuffer.Type.Dynamic, QRhiBuffer.UsageFlag.VertexBuffer, arr.nbytes
                    )
                    buf.create()
                    gpu.buffers[key] = buf
                batch.updateDynamicBuffer(buf, 0, arr.tobytes())
        self._pending.clear()
        if self._empty_pending:
            self._upload_3d(batch, self._empty, np.zeros((1, 1, 1), np.float32))
            self._empty_pending = False
        drawn = self._drawn()
        for k in range(s3.MAX_LAYERS):
            slot = drawn[k] if k < len(drawn) else None
            key = None if slot is None else slot.key
            if key == self._uploaded[k]:
                continue
            if slot is None:
                self._slot_tex[k] = None
            else:
                value = self._new_3d(slot.value)
                self._upload_3d(batch, value, slot.value)
                stat = value
                if slot.stat is not None:
                    stat = self._new_3d(slot.stat)
                    self._upload_3d(batch, stat, slot.stat)
                self._slot_tex[k] = (value, stat)
            self._uploaded[k] = key
            self._rebind = True
        # One LUT row per slot; label palettes stacked, each slot told its row.
        lut = np.zeros((s3.MAX_LAYERS, 256, 4), np.uint8)
        palettes: list[np.ndarray] = []
        rows = 0
        for k, slot in enumerate(drawn):
            if slot.lut is not None:
                lut[k] = slot.lut
            self._palette_rows[k] = rows
            if slot.palette is not None:
                palettes.append(slot.palette)
                rows += slot.palette.shape[0]
        raw = lut.tobytes()
        if raw != self._lut_bytes:
            img = QtGui.QImage(
                raw, 256, s3.MAX_LAYERS, 4 * 256, QtGui.QImage.Format.Format_RGBA8888
            )
            batch.uploadTexture(self._lut_tex, img.copy())
            self._lut_bytes = raw
        pal = np.concatenate(palettes) if palettes else np.zeros((1, s3.PALETTE_W, 4), np.uint8)
        raw = pal.tobytes()
        if raw != self._palette_bytes:
            size = QtCore.QSize(s3.PALETTE_W, pal.shape[0])
            if self._palette_tex.pixelSize() != size:
                self._palette_tex = rhi.newTexture(QRhiTexture.Format.RGBA8, size)
                self._palette_tex.create()
                self._rebind = True
            img = QtGui.QImage(raw, s3.PALETTE_W, pal.shape[0], 4 * s3.PALETTE_W,
                               QtGui.QImage.Format.Format_RGBA8888)  # fmt: skip
            batch.uploadTexture(self._palette_tex, img.copy())
            self._palette_bytes = raw
        # Which slots are labels decides their samplers.
        labels = tuple(slot.shade.labels for slot in drawn)
        if labels != getattr(self, "_bound_labels", None):
            self._bound_labels = labels
            self._rebind = True
        if self._rebind:
            for gpu in self._gpu.values():
                self._bindings(gpu)
            self._rebind = False

    def set_sampling(self, mode: str) -> None:
        from fastfuncstuff.surface.sampling import MODES

        if mode not in MODES:
            raise ValueError(f"sampling is one of {', '.join(MODES)}, not {mode!r}")
        self.sampling = mode
        self._rebind = True
        self.update()

    def render(self, cb: QRhiCommandBuffer) -> None:
        if _SLOW_FRAME_MS is None:
            self._render_frame(cb)
            return
        t0 = time.perf_counter()
        self._render_frame(cb)
        ms = (time.perf_counter() - t0) * 1000.0
        # The first frame carries the uploads (and an RHI initialize); after that
        # only the slow ones, or an animation would flood the log.
        first = not getattr(self, "_framed", False)
        self._framed = True
        if first or ms >= _SLOW_FRAME_MS:
            print(
                f"[gpu] SurfaceCanvas {'first ' if first else ''}frame: {ms:.1f} ms",
                file=sys.stderr,
            )

    def _render_frame(self, cb: QRhiCommandBuffer) -> None:
        rhi = self.rhi()
        if shiboken6.getCppPointer(rhi)[0] != getattr(self, "_rhi_ptr", None):
            self.initialize(cb)
        batch = rhi.nextResourceUpdateBatch()
        self._apply_pending(batch)
        size = self.renderTarget().pixelSize()
        aspect = size.width() / max(size.height(), 1)
        corr = _qmatrix(rhi.clipSpaceCorrMatrix())
        proj = corr @ self.camera.projection(aspect)
        view = self.camera.view()
        draws = []
        for hemi, gpu in self._gpu.items():
            if hemi not in self._visible or not all(a in gpu.buffers for a in _ATTRS):
                continue
            flat = self._flat.get(hemi, False)
            index, count = (gpu.index_flat, gpu.n_flat) if flat else (gpu.index_full, gpu.n_full)
            if index is None or count == 0:
                continue
            if gpu.srb is None:
                self._bindings(gpu)
            model = self.model(hemi)
            assert gpu.ubuf is not None
            batch.updateDynamicBuffer(
                gpu.ubuf,
                0,
                s3.pack_uniforms(
                    proj @ view @ model,
                    view @ model,
                    morph=self.morph,
                    depth=self.depth,
                    samples=self.samples,
                    fold_contrast=self.fold_contrast,
                    layers=[
                        s3.LayerUniforms(
                            slot.value_frame,
                            slot.stat_frame if slot.stat_frame is not None else slot.value_frame,
                            slot.shade,
                            lut_row=k,
                            palette_row=self._palette_rows[k],
                        )
                        for k, slot in enumerate(self._drawn())
                    ],
                    cross=self.cross,
                    cross_rgb=tuple(theme.palette().crosshair[:3]),
                    equivolume=self.equivolume,
                    map_opacity=self.map_opacity,
                    depth_stat=self.depth_stat,
                    cubic=self.sampling == "cubic",
                ),
            )
            draws.append((gpu, index, count))
        marks = self._marker_geometry(size.height())
        if marks is not None and draws:
            self._ensure_marker()
            vbuf, ubuf = self._marker["vbuf"], self._marker["ubuf"]
            batch.updateDynamicBuffer(ubuf, 0, s3._mat(proj @ view))
            batch.updateDynamicBuffer(vbuf, 0, marks.tobytes())
        bg = QtGui.QColor(theme.palette().bg)
        cb.beginPass(self.renderTarget(), bg, QRhiDepthStencilClearValue(1.0, 0), batch)
        if draws:
            self._ensure_pipeline(draws[0][0].srb)
            cb.setGraphicsPipeline(self._pipeline)
            cb.setViewport(QRhiViewport(0, 0, size.width(), size.height()))
            for gpu, index, count in draws:
                cb.setShaderResources(gpu.srb)
                cb.setVertexInput(
                    0,
                    [(gpu.buffers[a], 0) for a in _ATTRS],
                    index,
                    0,
                    QRhiCommandBuffer.IndexFormat.IndexUInt32,
                )
                cb.drawIndexed(count)
            if marks is not None:
                # After the surface, against its depth: hidden where the brain is in front.
                cb.setGraphicsPipeline(self._marker["pipeline"])
                cb.setShaderResources(self._marker["srb"])
                cb.setVertexInput(0, [(self._marker["vbuf"], 0)])
                cb.draw(len(marks))
        cb.endPass()
        # Every frame, so the marks follow a turn, a zoom or a morph.
        self._overlay.update()

    def releaseResources(self) -> None:  # noqa: N802 (Qt)
        self._rhi_ready = False
        self._pipeline = None
        self._marker = None
        self._gpu.clear()

    # -- input -----------------------------------------------------------------
    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 (Qt)
        self._press = self._last = event.position()
        self._moved = False
        self._grabbed = None
        self._outline = None
        if self.paint_mode and self._paints(event.button(), event.modifiers()):
            erase = event.button() == QtCore.Qt.MouseButton.RightButton
            if event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
                # Shift: trace a shape whose inside fills on release.
                self._outline = (None, [], erase)
                self._trace(event)
                return
            self._paint(event, erase)
            return
        if event.modifiers() & QtCore.Qt.KeyboardModifier.AltModifier:
            hit = self._hit(event.position())
            self._grabbed = None if hit is None else hit[0]

    def _paints(self, button, mods) -> bool:
        """Paint mode: left paints, right erases, ctrl+left drag zooms instead.

        Right is the erase button because ctrl+click is a right-button press on
        macOS and used to land in the zoom drag instead of erasing.
        """
        if button == QtCore.Qt.MouseButton.RightButton:
            return True
        ctrl = mods & (
            QtCore.Qt.KeyboardModifier.ControlModifier | QtCore.Qt.KeyboardModifier.MetaModifier
        )
        return button == QtCore.Qt.MouseButton.LeftButton and not ctrl

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 (Qt)
        if self.paint_mode:
            self._hover = event.position()
            self._overlay.update()
        if self._last is None:
            return
        d = event.position() - self._last
        self._last = event.position()
        if self.paint_mode:
            held = event.buttons()
            for b in (QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.MouseButton.RightButton):
                if held & b and self._paints(b, event.modifiers()):
                    self._moved = True
                    if self._outline is not None:
                        self._trace(event)
                    else:
                        self._paint(event, b == QtCore.Qt.MouseButton.RightButton)
                    return
        if self._press is not None and (event.position() - self._press).manhattanLength() > 3:
            self._moved = True
        h = max(self.height(), 1)
        buttons = event.buttons()
        mods = event.modifiers()
        shift = mods & QtCore.Qt.KeyboardModifier.ShiftModifier
        ctrl = mods & (
            QtCore.Qt.KeyboardModifier.ControlModifier | QtCore.Qt.KeyboardModifier.MetaModifier
        )
        if self.paint_mode and ctrl and buttons & QtCore.Qt.MouseButton.LeftButton:
            self.camera.zoom(float(np.exp(d.y() / 150.0)))
            self.update()
            return
        if ctrl and buttons & QtCore.Qt.MouseButton.LeftButton:
            if not self._moved:
                return  # a ctrl+click that jittered is still a seed, not a hinge
            if shift:
                # Split is the whole gap and each side takes half: each
                # hemisphere follows the cursor.
                mm_per_px = (
                    2 * self.camera.distance * np.tan(np.radians(self.camera.fov_deg) / 2) / h
                )
                self.spread.emit(2.0 * d.x() * mm_per_px)
            else:
                # Right swings them nose to nose; a window's width is 360.
                self.hinged.emit(360.0 * d.x() / max(self.width(), 1))
            return
        if buttons & QtCore.Qt.MouseButton.RightButton:
            # Up zooms in, as in the slice windows.
            self.camera.zoom(float(np.exp(d.y() / 150.0)))
        elif buttons & QtCore.Qt.MouseButton.MiddleButton or (
            buttons & QtCore.Qt.MouseButton.LeftButton and shift and self._grabbed is None
        ):
            self.camera.pan(d.x() / h, d.y() / h)
        elif buttons & QtCore.Qt.MouseButton.LeftButton:
            if self._grabbed is not None:
                # Turn the grabbed hemisphere about the screen's axes, in world
                # terms, so the drag means the same thing from any view.
                right, up = self.camera.rotation[0], self.camera.rotation[1]
                turn = s3._rotation(up, d.x() / h * np.pi) @ s3._rotation(right, d.y() / h * np.pi)
                r = self.hemi_rotation.get(self._grabbed, np.eye(3))
                self.hemi_rotation[self._grabbed] = turn @ r
            else:
                self.camera.orbit(d.x() / h * self.ORBIT, d.y() / h * self.ORBIT)
        self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:  # noqa: N802 (Qt)
        outline = self._outline
        if outline is not None:
            self._outline = None
            hemi, picks, erase = outline
            if hemi is not None and len(picks) > 2:
                self.outlined.emit(hemi, list(picks), erase)
            self._press = self._last = None
            return
        if (
            event.button() == QtCore.Qt.MouseButton.LeftButton
            and not self._moved
            and self._press is not None
        ):
            hit = self.pick_mm(event.position())
            if hit is not None:
                seed = (
                    QtCore.Qt.KeyboardModifier.ControlModifier
                    | QtCore.Qt.KeyboardModifier.MetaModifier
                )
                (self.seeded if event.modifiers() & seed else self.located).emit(*hit)
        self._press = self._last = None

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:  # noqa: N802 (Qt)
        delta = event.angleDelta()
        steps = (delta.y() or delta.x()) / 120.0
        if event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
            # Scroll through cortical depth -- the laminar view.
            self.depth_scrolled.emit(0.05 * steps)
            return
        self.camera.zoom(0.9**steps)
        self.update()

    def _paint(self, event: QtGui.QMouseEvent, erase: bool) -> None:
        hit = self.pick_vertex(event.position())
        if hit is not None:
            self.painted.emit(hit[0], hit[1], erase)

    def _trace(self, event: QtGui.QMouseEvent) -> None:
        """One more pick along an outline being drawn, on the hemisphere it began on."""
        hit = self.pick_vertex(event.position())
        if hit is None or self._outline is None:
            return
        hemi, picks, erase = self._outline
        if hemi is not None and hit[0] != hemi:
            return
        if not picks or picks[-1] != hit[1]:
            picks.append(hit[1])
            self._outline = (hit[0], picks, erase)
            self.traced.emit(hit[0], hit[1])

    def pick_vertex(self, pos: QtCore.QPointF) -> tuple[str, int] | None:
        """The hemisphere and nearest corner vertex of the face under a widget point."""
        found = self._hit_face(pos)
        if found is None:
            return None
        hemi, corners, bary = found
        return hemi, int(corners[int(np.argmax(bary))])

    def pick_mm(self, pos: QtCore.QPointF) -> tuple[float, float, float] | None:
        """Scanner mm under a widget point, at the sampled mid-depth."""
        hit = self._hit(pos)
        return None if hit is None else hit[1]

    def _hit_face(self, pos: QtCore.QPointF):
        """(hemi, the face's three vertex ids, barycentric) under a widget point."""
        w, h = max(self.width(), 1), max(self.height(), 1)
        x = 2.0 * pos.x() / w - 1.0
        y = 1.0 - 2.0 * pos.y() / h
        origin, direction = self.camera.ray(x, y, w / h)
        best: tuple[float, str, int, np.ndarray] | None = None
        for hemi in self._visible:
            drawn = self.drawn_positions(hemi)
            faces = self._faces.get(hemi, {}).get("flat" if self._flat.get(hemi) else "full")
            if drawn is None or faces is None:
                continue
            found = s3.pick(origin, direction, drawn, faces.reshape(-1, 3))
            if found is not None and (best is None or found[2] < best[0]):
                best = (found[2], hemi, found[0], found[1])
        if best is None:
            return None
        _, hemi, face, bary = best
        corners = self._faces[hemi]["flat" if self._flat.get(hemi) else "full"].reshape(-1, 3)[face]
        return hemi, corners, bary

    def _hit(self, pos: QtCore.QPointF) -> tuple[str, tuple[float, float, float]] | None:
        """Which hemisphere is under a widget point, and the scanner mm there."""
        found = self._hit_face(pos)
        if found is None:
            return None
        hemi, corners, bary = found
        cpu = self._cpu[hemi]
        d = np.full(3, 0.5 * (self.depth[0] + self.depth[1]))
        if self.equivolume and "areas" in cpu:
            # Where the shader samples: the same equivolume depth per corner.
            aw, ap = cpu["areas"][corners, 0], cpu["areas"][corners, 1]
            d = s3.equivolume_fraction(d, aw, ap)
        d = d[:, None]
        point = (1 - d) * cpu["white"][corners] + d * cpu["pial"][corners]
        mm = bary @ point
        return hemi, (float(mm[0]), float(mm[1]), float(mm[2]))


def move_highlight(session, dispatch, surface: str, direction: float, say=None) -> None:
    """Move every hemisphere's highlight on ``surface`` one step out (+1) or in (-1).

    The step is ``state.surface_step``; shared by the 2-D and 3-D windows.
    """
    shift = float(np.sign(direction)) * session.state.surface_step
    from fastfuncstuff.surface.edit import explain
    from fastfuncstuff.viewer.vocab import MoveSurfaceHighlight

    hemis = [h for h in session.surfaces.hemis if session.surfaces.highlighted(h).size]
    if not hemis:
        if say is not None:
            say("nothing is highlighted: paint some first (p in 3-D, v in a slice)")
        return
    r = session.state.surface_brush[0]
    for hemi in hemis:
        try:
            dispatch(MoveSurfaceHighlight(hemi, surface, float(shift), float(r)))
        except ValueError as exc:
            if say is not None:
                say(str(exc))
            return
    res = session.surfaces.last_result
    note = explain(res) if res is not None else ""
    if say is not None:
        say(note or f"highlighted {surface} moved {'out' if shift > 0 else 'in'} {abs(shift):g} mm")


class MapLegend(QtWidgets.QWidget):
    """The per-vertex map's colour scale, end values written on it."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._scale: tuple[float, float, str] | None = None
        self._unit = ""
        self._lut: np.ndarray | None = None
        self.setFixedSize(120, 22)
        self.hide()

    def set_scale(self, scale: tuple[float, float, str] | None, unit: str = "") -> None:
        if scale == self._scale and unit == self._unit:
            return
        self._scale, self._unit = scale, unit
        self._lut = None if scale is None else s3.map_lut(scale[2])
        self.setVisible(scale is not None)
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:  # noqa: N802 (Qt)
        if self._scale is None or self._lut is None:
            return
        lo, hi, _ = self._scale
        p = QtGui.QPainter(self)
        bar = self.rect().adjusted(0, 0, 0, -11)
        rgb = np.ascontiguousarray(self._lut[None, :, :3].repeat(1, axis=0))
        img = QtGui.QImage(rgb.data, 256, 1, 3 * 256, QtGui.QImage.Format.Format_RGB888)
        p.drawImage(bar, img)
        font = p.font()
        font.setPointSize(7)
        p.setFont(font)
        p.setPen(QtGui.QColor(theme.palette().dim))
        flags = QtCore.Qt.AlignmentFlag
        r = self.rect()
        p.drawText(r, flags.AlignLeft | flags.AlignBottom, f"{lo:.3g}{self._unit}")
        p.drawText(r, flags.AlignRight | flags.AlignBottom, f"{hi:.3g}{self._unit}")
        p.end()


class SurfaceWindow(QtWidgets.QWidget):
    """A surface viewport as a top-level window."""

    closed = QtCore.Signal(str)
    #: A click on the surface, scanner mm -- the manager turns it into SET_XYZ.
    located = QtCore.Signal(float, float, float)
    #: Ctrl+click, scanner mm -- SET_XYZ there, then SET_SEED on that voxel.
    seeded = QtCore.Signal(float, float, float)
    #: `c c`: centre every window on the crosshair, not just this one.
    centre_all_requested = QtCore.Signal()
    #: ANIMATE (a): play / pause time, paced by this window's frames.
    play_requested = QtCore.Signal()

    #: Radius of the crosshair's mark on the surface, mm.
    CROSS_MM = 2.0
    #: What ``x`` cycles through. Lines first: the dot alone sat on the vertex
    #: nearest the crosshair, which on a folded pial is usually down a sulcus
    #: behind a gyrus, so it was mostly not there to see.
    CROSS_STYLES = ("lines", "off", "dot")

    _SHAPE_KEYS = {
        "mid": "1",
        "white": "2",
        "pial": "3",
        "inflated": "4",
        "sphere": "5",
        "flat": "6",
    }

    def __init__(
        self,
        vid: str,
        session,
        dispatch: Callable[[Command], None],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.vid = vid
        self.session = session
        self._dispatch = dispatch
        self.setWindowFlag(QtCore.Qt.WindowType.Window, True)
        self.setStyleSheet(theme.stylesheet())
        #: What was last built, so refresh() rebuilds only what changed.
        self._built_shape: str | None = None
        self._built_versions: dict[str, int] = {}
        #: Texture-ready voxels per overlay key, so a redraw that changes only
        #: a threshold does not re-read or re-transpose a volume.
        self._slot_cache: dict[tuple, tuple[np.ndarray, np.ndarray | None]] = {}
        #: The RGB cube as a palette texture, for colour layers; built once.
        self._cube: np.ndarray | None = None

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(6, 4, 6, 4)
        bar.setSpacing(4)
        # Two short rows rather than one long one, keys in the tooltips, and a
        # readout that elides: the single row held the window at ~800 px wide.
        self._shape_buttons: dict[str, QtWidgets.QPushButton] = {}
        for shape in s3.SHAPES:
            b = QtWidgets.QPushButton(shape.upper()[:4])
            b.setToolTip(f"{shape} ({self._SHAPE_KEYS[shape]})")
            b.setCheckable(True)
            b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, s=shape: self._set_shape(s))
            bar.addWidget(b)
            self._shape_buttons[shape] = b
        bar.addSpacing(8)
        self._hemi_buttons: dict[str, QtWidgets.QPushButton] = {}
        for hemi, key in (("lh", "L"), ("rh", "R")):
            b = QtWidgets.QPushButton(hemi.upper())
            b.setToolTip(f"show / hide {hemi} (shift+{key.lower()})")
            b.setCheckable(True)
            b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
            b.clicked.connect(lambda _=False, h=hemi: self._toggle_hemi(h))
            bar.addWidget(b)
            self._hemi_buttons[hemi] = b
        bar.addSpacing(8)
        self._tool(
            bar,
            "VIEW",
            "v",
            "Next standard view: top, lateral, medial, front...",
            lambda: self._cycle_view(1),
        )
        self._tool(bar, "RESET", "0", "Reset the camera", self._reset_camera)
        self.animate_button = self._tool(
            bar,
            "ANIMATE",
            "a",
            "Play / pause time: the loaded series stepped one frame after the last "
            "has been drawn, so none is skipped",
            self.play_requested.emit,
            checkable=True,
        )
        self.open_button = self._tool(
            bar,
            "OPEN",
            "o",
            "Open the hemispheres: closed, nose to nose, occipital to occipital",
            self._cycle_hinge,
        )
        bar.addStretch(1)
        v.addLayout(bar)
        # What used to live only in the help list (h): a button per key, the
        # cycles labelled with where they are now.
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(6, 0, 6, 4)
        bar.setSpacing(4)
        self.cross_button = self._tool(
            bar,
            "CROSS",
            "x",
            "Crosshair: axis lines through it, off, or a dot (drawn over the surface, never hidden by it)",
            self._cycle_cross,
        )
        self.fold_button = self._tool(
            bar,
            "FOLD",
            "k",
            "Folding shade under the data: curv, sulc, binary, off",
            self._cycle_folding,
        )
        self.voxel_button = self._tool(
            bar, "VOXEL", "n", "How voxels are read: nearest, linear, cubic", self._cycle_sampling
        )
        self.equivolume_button = self._tool(
            bar,
            "EQUIVOL",
            "e",
            "Equivolume depth (on) or equidistant (off)",
            self._toggle_equivolume,
            checkable=True,
        )
        self.stat_button = self._tool(
            bar,
            "DEPTH",
            "d",
            "How a depth window reduces: mean, median, max, min, max_abs, nzmean.\n[ ] move the window, { } narrower / wider.",
            self._cycle_depth_stat,
        )
        bar.addSpacing(8)
        self.graph_button = self._tool(
            bar,
            "GRAPH",
            "g",
            "Time courses of the vertices around the crosshair, each drawn where it sits "
            "on the flattened patch; the patch is outlined on the surface",
            self._open_graph,
        )
        self.paint_button = self._tool(
            bar,
            "PAINT",
            "p",
            "Paint mode: drag highlights cortex, right-drag erases, ctrl+drag zooms, shift+drag fills a drawn shape",
            self._toggle_paint,
            checkable=True,
        )
        bar.addStretch(1)
        v.addLayout(bar)
        # Paint's own tools, only while painting.
        self.paint_row = QtWidgets.QWidget()
        bar = QtWidgets.QHBoxLayout(self.paint_row)
        bar.setContentsMargins(6, 0, 6, 4)
        bar.setSpacing(4)
        self._tool(bar, "BRUSH -", "(", "Smaller paint brush", lambda: self._brush_by(1 / 1.25))
        self._tool(bar, "BRUSH +", ")", "Larger paint brush", lambda: self._brush_by(1.25))
        self._tool(bar, "CLEAR", "P", "Clear the highlight", self._clear_highlight)
        self._tool(
            bar,
            "SAVE",
            "s",
            "Save the highlight as an ROI: ?h.label + the volume it spans",
            self._save_roi,
        )
        self._tool(bar, "LOAD", "l", "Load ROI labels into the highlight", self._load_roi)
        self._tool(
            bar,
            "ROI",
            "r",
            "The highlighted cortex as an ROI layer, white to pial",
            self._highlight_roi,
        )
        bar.addStretch(1)
        self.paint_row.setVisible(False)
        v.addWidget(self.paint_row)
        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(6, 0, 6, 4)
        bar.setSpacing(4)
        self.map_box = self._combo("Per-vertex map painted under the overlay (m cycles)")
        self.map_box.activated.connect(self._pick_map)
        bar.addWidget(self.map_box)
        self.legend = MapLegend()
        bar.addWidget(self.legend)
        self.annot_box = self._combo(
            "Surface parcellation: the map's colours and the region readout"
        )
        self.annot_box.activated.connect(self._pick_atlas)
        bar.addWidget(self.annot_box)
        self.atlas_box = self._combo("Label volume the readout names regions from")
        self.atlas_box.activated.connect(self._pick_atlas)
        bar.addWidget(self.atlas_box)
        bar.addStretch(1)
        self.depth_label = QtWidgets.QLabel("")
        self.depth_label.setObjectName("value")
        self.depth_label.setMinimumWidth(0)
        bar.addWidget(self.depth_label)
        v.addLayout(bar)
        self.region_label = QtWidgets.QLabel("")
        self.region_label.setObjectName("value")
        self.region_label.setContentsMargins(8, 0, 8, 2)
        # Ignored: a long region name must not set the window's minimum width.
        self.region_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Preferred
        )
        v.addWidget(self.region_label)

        #: The vertex graph window, while open (g).
        self.vertex_graph = None
        self.canvas = SurfaceCanvas(self)
        self.canvas.located.connect(self.located)
        self.canvas.seeded.connect(self.seeded)
        self.canvas.depth_scrolled.connect(self._scroll_depth)
        self.canvas.hinged.connect(self._hinge_by)
        self.canvas.painted.connect(self._paint_highlight)
        self.canvas.traced.connect(self._trace_vertex)
        self.canvas.outlined.connect(self._fill_outline)
        self.canvas.spread.connect(self._spread_by)
        self._built_map: tuple | None = None
        self._built_topology: int | None = None
        self._built_fold: tuple | None = None
        self._fold_hemis: set[str] = set()
        self._map_hemis: set[str] = set()
        v.addWidget(self.canvas, 1)
        self.resize(640, 520)

        def depth_step(delta: float) -> Callable[[], None]:
            return lambda: self._shift_depth(delta)

        self.help = ShortcutHelp(self, f"surface · {vid}")
        self.help.apply(
            [
                jump_back_key(self._dispatch),
                *[
                    Key(k, f"{s} shape", lambda s=s: self._set_shape(s), group="shape")
                    for s, k in self._SHAPE_KEYS.items()
                ],
                Key("shift+l", "show / hide the left hemisphere", lambda: self._toggle_hemi("lh"), group="hemispheres"),
                Key("shift+r", "show / hide the right hemisphere", lambda: self._toggle_hemi("rh"), group="hemispheres"),
                Key(">", "split hemispheres apart", lambda: self._split_by(10.0), group="hemispheres"),
                Key("<", "bring them back together", lambda: self._split_by(-10.0), group="hemispheres"),
                Key("[", "depth window shallower (toward white)", depth_step(-0.1), group="depth"),
                Key("]", "depth window deeper (toward pial)", depth_step(0.1), group="depth"),
                Key("{", "narrower depth window (down to a single depth)", lambda: self._width_by(-1), group="depth"),
                Key("}", "wider depth window: 1/5, 1/3, 1/2, whole ribbon, averaged", lambda: self._width_by(1), group="depth"),
                Key("shift+scroll", "move the depth window through the cortex", None, group="depth"),
                Key("e", "equivolume / equidistant depth", self._toggle_equivolume, group="depth"),
                Key("d", "depth statistic: mean, median, max, min, max_abs, nzmean", self._cycle_depth_stat, group="depth"),
                Key("m", "next per-vertex map (thickness, sulc, curv, parcellation)", self._cycle_map, group="view"),
                Key("c", "centre the view on the crosshair (c c: every window)", double_tap(self._centre_view, self.centre_all_requested.emit), group="view"),
                Key("x", "crosshair: axis lines / off / dot", self._cycle_cross, group="view"),
                Key("g", "vertex graph: time courses on the patch around the crosshair", self._open_graph, group="view"),
                Key("a", "animate: play / pause time, one frame after the last is drawn", self.play_requested.emit, group="view"),
                Key("k", "folding shade: curv / sulc / binary / off", self._cycle_folding, group="view"),
                Key("n", "voxels: nearest / linear / cubic", self._cycle_sampling, group="view"),
                Key("v", "next view (top, lateral, medial, front...)", lambda: self._cycle_view(1), group="view"),
                Key("shift+v", "previous view", lambda: self._cycle_view(-1), group="view"),
                Key("0", "reset the camera", self._reset_camera, group="view"),
                Key("drag", "rotate", None, group="view"),
                Key("alt+drag", "turn one hemisphere about its centre", None, group="hemispheres"),
                Key("ctrl+drag", "swing open: right nose to nose, left occipital to occipital", None, group="hemispheres"),
                Key("ctrl+shift+drag", "push the hemispheres apart / together", None, group="hemispheres"),
                Key("o", "open: closed, nose to nose, occipital to occipital", self._cycle_hinge, group="hemispheres"),
                Key("p", "paint mode: drag highlights cortex (right-drag erases, ctrl+drag zooms)", self._toggle_paint, group="highlight"),
                Key("shift+drag", "in paint mode: draw a shape, its inside fills (right button erases)", None, group="highlight"),
                Key("s", "save the highlight as an ROI: ?h.label + the volume it spans", self._save_roi, group="highlight"),
                Key("l", "load ROI labels into the highlight", self._load_roi, group="highlight"),
                Key("shift+p", "clear the highlight", self._clear_highlight, group="highlight"),
                Key("(", "smaller paint brush", lambda: self._brush_by(1 / 1.25), group="highlight"),
                Key(")", "larger paint brush", lambda: self._brush_by(1.25), group="highlight"),
                Key("ctrl+Up", "move the highlighted pial out one step", lambda: self._move_highlight("pial", 1.0), group="highlight"),
                Key("ctrl+Down", "move the highlighted pial in one step", lambda: self._move_highlight("pial", -1.0), group="highlight"),
                Key("ctrl+shift+Up", "move the highlighted white out one step", lambda: self._move_highlight("white", 1.0), group="highlight"),
                Key("ctrl+shift+Down", "move the highlighted white in one step", lambda: self._move_highlight("white", -1.0), group="highlight"),
                Key("r", "the highlighted cortex as an ROI layer, white to pial", self._highlight_roi, group="highlight"),
                Key("-", "smaller move step", lambda: self._step_by(1 / 1.5), group="highlight"),
                Key("=", "larger move step", lambda: self._step_by(1.5), group="highlight"),
                Key("right-drag", "zoom (up = in)", None, group="view"),
                Key("middle-drag", "pan (or shift+drag)", None, group="view"),
                Key("scroll", "zoom", None, group="view"),
                Key("click", "move the crosshair there", None, group="view"),
                Key("ctrl+click", "set the InstaCorr seed there", None, group="view"),
                Key("h", "this list", self.help.toggle, group="window"),
                Key("ctrl+w", "close this window", self.close, group="window"),
            ]
        )  # fmt: skip
        keep_keys_for_shortcuts(self)

    def _tool(
        self, bar, text: str, key: str, tip: str, slot, checkable: bool = False
    ) -> QtWidgets.QPushButton:
        """A header button doing what its key does; the window keeps the keyboard."""
        b = QtWidgets.QPushButton(theme.key_label(text, key))
        b.setToolTip(f"{tip}  ({key})")
        b.setCheckable(checkable)
        b.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        b.setStyleSheet(f"QPushButton {{ font-size: {theme.FONT_SMALL}px; padding: 2px 5px; }}")
        b.clicked.connect(lambda _=False: slot())
        bar.addWidget(b)
        return b

    def _sync_buttons(self) -> None:
        """Cycle buttons say where they are; toggles show whether they are on."""
        vp = self._viewport()
        c = self.canvas
        self.cross_button.setText(f"{theme.key_label('CROSS', 'x')} {c.cross_style}")
        self.voxel_button.setText(f"{theme.key_label('VOXEL', 'n')} {c.sampling}")
        self.paint_button.setChecked(c.paint_mode)
        self.paint_row.setVisible(c.paint_mode)
        if vp is None:
            return
        self.fold_button.setText(f"{theme.key_label('FOLD', 'k')} {vp.folding}")
        self.stat_button.setText(f"{theme.key_label('DEPTH', 'd')} {vp.depth_stat}")
        self.equivolume_button.setChecked(vp.equivolume)
        hinge = {0.0: "closed", 180.0: "nose", -180.0: "occipital"}.get(
            float(vp.hinge), f"{vp.hinge:g}°"
        )
        self.open_button.setText(f"{theme.key_label('OPEN', 'o')} {hinge}")

    def _combo(self, tip: str) -> QtWidgets.QComboBox:
        box = QtWidgets.QComboBox()
        box.setToolTip(tip)
        box.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        box.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        box.setMinimumContentsLength(6)
        return box

    # -- viewport plumbing --------------------------------------------------
    def _viewport(self) -> Viewport | None:
        return self.session.state.viewports.find(self.vid)

    def apply(self, viewport: Viewport) -> None:
        self.setWindowTitle(viewport.title)
        for shape, b in self._shape_buttons.items():
            b.setChecked(shape == viewport.shape)
        shown = {h for h in viewport.hemis.split(",") if h}
        for hemi, b in self._hemi_buttons.items():
            b.setChecked(hemi in shown)
        self.refresh(Aspect.ALL)

    def restyle(self) -> None:
        self.setStyleSheet(theme.stylesheet())
        self.canvas.update()

    def _set_shape(self, shape: str) -> None:
        self._dispatch(SetSurfaceShape(self.vid, shape))

    def _toggle_hemi(self, hemi: str) -> None:
        vp = self._viewport()
        if vp is None:
            return
        shown = [h for h in vp.hemis.split(",") if h]
        shown = [h for h in shown if h != hemi] if hemi in shown else sorted([*shown, hemi])
        self._dispatch(SetSurfaceHemis(self.vid, ",".join(shown), vp.split))

    def _split_by(self, delta: float) -> None:
        vp = self._viewport()
        if vp is not None:
            self._dispatch(SetSurfaceHemis(self.vid, vp.hemis, max(0.0, vp.split + delta)))

    def _toggle_paint(self) -> None:
        self.canvas.set_paint_mode(not self.canvas.paint_mode)
        r = self.session.state.surface_brush[0]
        self.canvas.brush_mm = r
        self._sync_buttons()
        self.depth_label.setText(
            f"paint r={r:g} mm (right-drag erases)" if self.canvas.paint_mode else "paint off"
        )

    def _brush_by(self, factor: float) -> None:
        from fastfuncstuff.viewer.vocab import SetSurfaceBrush

        r, snap, smooth, search, sign = self.session.state.surface_brush
        r = float(np.clip(r * factor, 0.5, 30.0))
        self._dispatch(SetSurfaceBrush(round(r, 2), snap, smooth, search, sign))
        self.canvas.brush_mm = self.session.state.surface_brush[0]
        self.canvas.update()
        self.depth_label.setText(f"paint r={r:g} mm")

    def _paint_highlight(self, hemi: str, vertex: int, erase: bool) -> None:
        from fastfuncstuff.viewer.vocab import HighlightSurface, encode_ids

        r = self.session.state.surface_brush[0]
        ids = self.session.surfaces.disc(hemi, vertex, r)
        self._dispatch(HighlightSurface(hemi, encode_ids(ids), "remove" if erase else "add"))

    def _trace_vertex(self, hemi: str, vertex: int) -> None:
        """Show the outline as it is drawn: each pick highlighted at once."""
        self.session.surfaces.set_highlight(hemi, np.array([vertex]), "add")
        self.refresh(Aspect.VIEWPORTS)

    def _fill_outline(self, hemi: str, picks: list, erase: bool) -> None:
        """The traced shape and its inside, as one recorded highlight command.

        Joined and filled on the shape that is drawn, so the boundary follows what
        was seen (on the inflated surface, the inflated distances).
        """
        from fastfuncstuff.surface.outline import fill_outline
        from fastfuncstuff.viewer.vocab import HighlightSurface, encode_ids

        drawn = self.canvas.drawn_positions(hemi)
        h = self.session.surfaces.hemis[hemi]
        positions = drawn if drawn is not None and len(drawn) == h.n_vertices else h.states["white"]
        inside = fill_outline(np.asarray(positions, np.float64), h.faces, picks)
        if erase:
            # The live trace added the boundary; the erase takes it and the inside.
            self._dispatch(HighlightSurface(hemi, encode_ids(np.flatnonzero(inside)), "remove"))
        else:
            self._dispatch(HighlightSurface(hemi, encode_ids(np.flatnonzero(inside)), "add"))
        n = int(inside.sum())
        area = float(self.session.surfaces.vertex_areas(hemi)[0][inside].sum())
        self.depth_label.setText(
            f"{'erased' if erase else 'drew'} {n:,} vertices, {area:,.0f} mm² of white"
        )

    def _save_roi(self) -> None:
        """The highlight as ROI files: ?h.label per hemisphere and the volume it spans."""
        from fastfuncstuff.viewer.vocab import SaveSurfaceRoi

        if not any(m.any() for m in self.session.surfaces.highlight.values()):
            self.depth_label.setText("nothing is highlighted")
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the highlight as an ROI (STEM.?h.label + STEM.?h.nii.gz)", "roi"
        )
        if path:
            self._dispatch(SaveSurfaceRoi(path))
            self.depth_label.setText(f"saved {Path(path).name}.?h.label + .?h.nii.gz")

    def _load_roi(self) -> None:
        from fastfuncstuff.viewer.vocab import LoadSurfaceRoi

        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "Load ROI labels into the highlight", "", "FreeSurfer labels (*.label)"
        )
        for path in paths:
            try:
                self._dispatch(LoadSurfaceRoi(path))
            except ValueError as exc:
                self.depth_label.setText(str(exc))

    def _clear_highlight(self) -> None:
        from fastfuncstuff.viewer.vocab import HighlightSurface

        self._dispatch(HighlightSurface(mode="clear"))

    def _move_highlight(self, surface: str, shift: float) -> None:
        move_highlight(self.session, self._dispatch, surface, shift, self.depth_label.setText)

    def _step_by(self, factor: float) -> None:
        from fastfuncstuff.viewer.vocab import SetSurfaceStep

        step = float(np.clip(self.session.state.surface_step * factor, 0.05, 5.0))
        self._dispatch(SetSurfaceStep(round(step, 3)))
        self.depth_label.setText(f"move step {step:g} mm")

    def _highlight_roi(self) -> None:
        from fastfuncstuff.viewer.vocab import HighlightToRoi

        try:
            self._dispatch(HighlightToRoi())
        except ValueError as exc:
            self.depth_label.setText(str(exc))

    def _hinge_by(self, degrees: float) -> None:
        vp = self._viewport()
        if vp is not None:
            self._dispatch(SetSurfaceHinge(self.vid, float(np.clip(vp.hinge + degrees, -180, 180))))

    def _spread_by(self, mm: float) -> None:
        vp = self._viewport()
        if vp is not None:
            self._dispatch(SetSurfaceHemis(self.vid, vp.hemis, max(0.0, vp.split + mm)))

    def _cycle_hinge(self) -> None:
        vp = self._viewport()
        if vp is None:
            return
        presets = [0.0, 180.0, -180.0]
        # From anywhere in between, the next preset past the nearest one.
        near = min(range(3), key=lambda k: abs(presets[k] - vp.hinge))
        self._dispatch(SetSurfaceHinge(self.vid, presets[(near + 1) % 3]))

    def _window(self, vp: Viewport) -> tuple[float, float]:
        """The current depth window as (centre, width); a single depth is width 0."""
        lo, hi = vp.depth
        width = hi - lo if vp.samples > 1 else 0.0
        return lo + width / 2.0, width

    def _shift_depth(self, delta: float) -> None:
        """[ ] and shift+wheel: move the window's centre, keeping its width."""
        vp = self._viewport()
        if vp is None:
            return
        centre, width = self._window(vp)
        (lo, hi), n = s3.depth_window(centre + delta, width)
        self._dispatch(SetSurfaceDepth(self.vid, lo, hi, n))

    def _width_by(self, step: int) -> None:
        """{ }: narrow / widen the window about its centre (single depth .. whole ribbon).

        The sample count follows the width -- one per ~0.05 of depth -- so what
        changes is how thick a slab is averaged, not how finely a fixed slab is.
        """
        vp = self._viewport()
        if vp is None:
            return
        centre, width = self._window(vp)
        (lo, hi), n = s3.depth_window(centre, s3.next_depth_width(width, step))
        self._dispatch(SetSurfaceDepth(self.vid, lo, hi, n))

    def _cycle_sampling(self) -> None:
        from fastfuncstuff.surface.sampling import MODES

        nxt = MODES[(MODES.index(self.canvas.sampling) + 1) % len(MODES)]
        self.canvas.set_sampling(nxt)
        self._sync_buttons()

    def _cycle_view(self, step: int) -> None:
        names = list(s3.VIEWS)
        self._view_index = (getattr(self, "_view_index", 0) + step) % len(names)
        name = names[self._view_index]
        cam = self.canvas.camera
        cam.rotation = s3.VIEWS[name].copy()
        # Medial views are of one hemisphere; hide the other or it is in the way.
        vp = self._viewport()
        if vp is not None and "medial" in name:
            keep = "lh" if name.startswith("left") else "rh"
            if vp.hemis != keep:
                self._dispatch(SetSurfaceHemis(self.vid, keep, vp.split))
        self._frame()
        self.canvas.update()
        self.depth_label.setText(name)

    def _centre_view(self) -> None:
        """Aim the camera at the crosshair as drawn, in whatever shape is shown.

        On an inflated or flat surface the crosshair's scanner mm is nowhere
        near where it is drawn, so the camera aims at its nearest vertex.
        """
        mm = self.session.state.crosshair_mm
        found = None if mm is None else self.canvas.nearest_vertex(mm)
        if found is None:
            return
        hemi, k = found
        drawn = self.canvas.drawn_positions(hemi)
        if drawn is not None:
            self.canvas.camera.target = drawn[k].astype(np.float64)
            self.canvas.update()

    def set_playing(self, on: bool) -> None:
        self.animate_button.setChecked(bool(on))

    def _open_graph(self) -> None:
        from fastfuncstuff.viewer.ui.vertexgraph import VertexGraphWindow

        if self.vertex_graph is None:
            self.vertex_graph = VertexGraphWindow(self)
            self.vertex_graph.closed.connect(self._graph_closed)
        self.vertex_graph.refresh()
        self.vertex_graph.show()
        self.vertex_graph.raise_()

    def _graph_closed(self) -> None:
        self.vertex_graph = None

    def _cycle_cross(self) -> None:
        styles = self.CROSS_STYLES
        self.canvas.cross_style = styles[(styles.index(self.canvas.cross_style) + 1) % len(styles)]
        self._refresh_cross()
        self._sync_buttons()
        self.canvas.update()

    def _reset_camera(self) -> None:
        self.canvas.camera = s3.Camera()
        self.canvas.hemi_rotation.clear()
        self._frame()
        self.canvas.update()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:  # noqa: N802 (Qt)
        if self.vertex_graph is not None:
            self.vertex_graph.close()
        self.closed.emit(self.vid)
        super().closeEvent(event)

    # -- building ---------------------------------------------------------------
    def _topology(self, hemi: str) -> MeshTopology:
        return self.session.surfaces.topology(hemi)

    def _shape_arrays(self, shape: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Laid-out positions and normals of ``shape`` per hemisphere."""
        hemis = self.session.surfaces.hemis
        raw: dict[str, np.ndarray] = {}
        faces: dict[str, np.ndarray] = {}
        for h, hemi in hemis.items():
            pos = s3.shape_positions(hemi, shape)
            if pos is None:
                pos = s3.shape_positions(hemi, "mid")
            assert pos is not None
            raw[h] = pos
            faces[h] = s3.shape_faces(hemi, shape)
        offsets = s3.layout_offsets(raw, shape, faces)
        out = {}
        for h, pos in raw.items():
            laid = pos + offsets[h]
            normals = vertex_normals(laid.astype(np.float64), self._topology(h)).astype(np.float32)
            if shape == "flat":
                normals = np.tile(np.float32([0, 0, 1]), (laid.shape[0], 1))
            out[h] = (laid.astype(np.float32), normals)
        return out

    def refresh(self, dirty: Aspect) -> None:
        vp = self._viewport()
        surfaces = self.session.surfaces
        if vp is None:
            return
        if not surfaces.hemis:
            self.canvas.drop_hemispheres()
            self._built_shape = None
            self._built_versions = {}
            self._map_hemis = set()
            self._fold_hemis = set()
            return
        c = self.canvas
        if surfaces.topology_version != self._built_topology:
            # The mesh itself changed: every buffer, map and fold is stale.
            if self._built_topology is not None:
                c.drop_hemispheres()
                self._built_shape = None
                self._built_versions = {}
                self._map_hemis = set()
                self._fold_hemis = set()
                self._built_map = None
                self._built_fold = None
            self._built_topology = surfaces.topology_version
        shape_changed = vp.shape != self._built_shape
        moved = {
            h for h in surfaces.hemis if surfaces.version.get(h) != self._built_versions.get(h)
        }
        if (
            moved
            and not shape_changed
            and self._built_shape is not None
            and (vp.shape not in s3.ANATOMICAL_SHAPES)
        ):
            # An edit moved white/pial under a laid-out shape (inflated, flat):
            # only where data is sampled changed, not where anything is drawn.
            for h in moved:
                hemi = surfaces.hemis[h]
                c.set_hemisphere(
                    h,
                    pos_a=None,
                    pos_b=None,
                    nrm_a=None,
                    nrm_b=None,
                    white=hemi.states["white"],
                    pial=hemi.states["pial"],
                    areas=self._areas(h),
                )
            self._built_versions = {h: surfaces.version.get(h, 0) for h in surfaces.hemis}
            moved = set()
        if shape_changed or moved:
            new = self._shape_arrays(vp.shape)
            camera = self._camera_for(new) if shape_changed else None
            first = self._built_shape is None or bool(moved - set(self._built_versions))
            for h, (pos, nrm) in new.items():
                hemi = surfaces.hemis[h]
                now = c.current(h)
                if first or not shape_changed or now is None:
                    # Nothing to morph from -- or an edit, which should not animate.
                    pos_a, nrm_a = pos, nrm
                else:
                    # From wherever it is drawn now, so a shape change mid-morph
                    # turns smoothly rather than jumping back to the old shape.
                    pos_a, nrm_a = now
                patch = s3.flat_patch(hemi)
                flat_faces = (patch.faces(hemi.faces) if patch is not None else hemi.faces).astype(
                    np.uint32
                )
                c.set_hemisphere(
                    h,
                    pos_a=pos_a,
                    pos_b=pos,
                    nrm_a=nrm_a,
                    nrm_b=nrm,
                    white=hemi.states["white"],
                    pial=hemi.states["pial"],
                    areas=self._areas(h),
                    faces=hemi.faces.astype(np.uint32) if h not in self._built_versions else None,
                    flat_faces=flat_faces if h not in self._built_versions else None,
                )
            if shape_changed and self._built_shape is not None:
                c.animate_to(camera)
            else:
                c.morph = 1.0
            if self._built_shape is None:
                self._built_shape = vp.shape
                self._frame()
            self._built_shape = vp.shape
            self._built_versions = {h: surfaces.version.get(h, 0) for h in surfaces.hemis}
        self._refresh_map(vp)
        self._refresh_folding(vp)
        self._apply_layout(vp)
        c.depth = vp.depth
        c.samples = vp.samples
        c.equivolume = vp.equivolume
        c.depth_stat = vp.depth_stat
        self._refresh_data()
        self._refresh_cross()
        # The 2-D windows' ( ) change the same brush.
        c.brush_mm = self.session.state.surface_brush[0]
        self._sync_header(vp)
        if self.vertex_graph is not None:
            self.vertex_graph.refresh()
        c.update()

    def _camera_for(
        self, new: dict[str, tuple[np.ndarray, np.ndarray]]
    ) -> tuple[float, np.ndarray] | None:
        """Camera (distance, target) that frames ``new`` as the old shape was framed.

        The view keeps its zoom *relative to the brain*: an inflated surface is
        larger than the pial, so the camera backs off by the ratio of their
        sizes, and a target off-centre stays as far off-centre in proportion.
        """
        old_pts = [p for h in new if (p := self.canvas.current(h)) is not None]
        if not old_pts or not new:
            return None
        old = np.concatenate([p[0] for p in old_pts]).astype(np.float64)
        now = np.concatenate([p for p, _ in new.values()]).astype(np.float64)

        def centre_size(p):
            lo, hi = p.min(axis=0), p.max(axis=0)
            return 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))

        c0, s0 = centre_size(old)
        c1, s1 = centre_size(now)
        if s0 <= 0 or s1 <= 0:
            return None
        ratio = s1 / s0
        cam = self.canvas.camera
        return cam.distance * ratio, c1 + (cam.target - c0) * ratio

    def _areas(self, hemi: str) -> np.ndarray:
        """``(V, 2)`` white and pial vertex areas, for equivolume depth (cached per edit)."""
        aw, ap = self.session.surfaces.vertex_areas(hemi)
        return np.stack([aw, ap], axis=1).astype(np.float32)

    def _refresh_folding(self, vp: Viewport) -> None:
        surfaces = self.session.surfaces
        key = (vp.folding, surfaces.subject)
        fresh = {h for h in surfaces.hemis if h not in self._fold_hemis}
        if key == self._built_fold and not fresh:
            return
        for h, hemi in surfaces.hemis.items():
            self.canvas.set_hemisphere(
                h,
                pos_a=None,
                pos_b=None,
                nrm_a=None,
                nrm_b=None,
                curv=s3.folding_values(hemi, vp.folding),
            )
        self._built_fold = key
        self._fold_hemis = set(surfaces.hemis)

    def _cycle_folding(self) -> None:
        vp = self._viewport()
        if vp is not None:
            modes = list(s3.FOLDING)
            nxt = modes[(modes.index(vp.folding) + 1) % len(modes)]
            self._dispatch(SetSurfaceFolding(self.vid, nxt))

    def _refresh_map(self, vp: Viewport) -> None:
        surfaces = self.session.surfaces
        annot = self.session.state.surface_annot
        key = (
            vp.vertex_map,
            annot if vp.vertex_map == "annot" else "",
            surfaces.flags_version if vp.vertex_map == "flags" else 0,
            tuple(self.session.surface_display_token(h) for h in sorted(surfaces.hemis)),
            surfaces.depth_roi_version,
            surfaces.highlight_version,
            surfaces.subject,
        )
        fresh = {h for h in surfaces.hemis if h not in self._map_hemis}
        if key == self._built_map and not fresh:
            return
        for h, hemi in surfaces.hemis.items():
            ann = surfaces.annotation(h, annot) if vp.vertex_map == "annot" else None
            colours = s3.vertex_colors(hemi, vp.vertex_map, ann, surfaces.flags.get(h))
            if colours is None:
                colours = np.zeros((hemi.n_vertices, 4), np.uint8)
            shown = self.session.surface_vertex_rgba(h)
            if shown is not None:
                # A surface result over the anatomical map, alpha-blended: an
                # overlay like any other, drawn on its own vertices.
                colours = s3.over(shown[0], colours)
            roi = surfaces.depth_roi_vertices.get(h)
            if roi is not None and roi.size:
                # The depth window's region, tinted over whatever map is on.
                accent = QtGui.QColor(theme.palette().accent)
                tint = np.array([accent.red(), accent.green(), accent.blue()], np.float64)
                base = colours[roi, :3].astype(np.float64)
                alpha = colours[roi, 3:4].astype(np.float64) / 255.0
                colours[roi, :3] = np.round(base * alpha * 0.4 + tint * (1 - alpha * 0.4)).astype(
                    np.uint8
                )
                colours[roi, 3] = np.maximum(colours[roi, 3], 170)
            # The highlight, solid in the warn colour, in its own attribute: the
            # shader draws it over the volume overlays, which drew over the map.
            mark = np.zeros((hemi.n_vertices, 4), np.uint8)
            lit = surfaces.highlight.get(h)
            if lit is not None and lit.any():
                warn = QtGui.QColor(theme.palette().warn)
                mark[lit] = (warn.red(), warn.green(), warn.blue(), 255)
            self.canvas.set_hemisphere(
                h, pos_a=None, pos_b=None, nrm_a=None, nrm_b=None, vcolor=colours, mark=mark
            )
        self._built_map = key
        self._map_hemis = set(surfaces.hemis)
        self._refresh_legend(vp)

    def _refresh_legend(self, vp: Viewport) -> None:
        scales = [
            sc
            for hemi in self.session.surfaces.hemis.values()
            if (sc := s3.vertex_map_scale(hemi, vp.vertex_map)) is not None
        ]
        if not scales:
            self.legend.set_scale(None)
            return
        # Hemispheres share the fixed thickness scale; sulc/curv take the wider.
        lo, hi, name = max(scales, key=lambda sc: abs(sc[0]))
        unit = " mm" if vp.vertex_map == "thickness" else ""
        self.legend.set_scale((lo, hi, name), unit)

    def _sync_header(self, vp: Viewport) -> None:
        self._sync_buttons()
        how = "equivol" if vp.equivolume else "linear"
        window = s3.depth_window_label(vp.depth, vp.samples)
        self.depth_label.setText(
            f"{how} {window}" if vp.samples <= 1 else f"{how} {window} {vp.depth_stat}"
        )
        st = self.session.state
        for box, items, current in (
            (self.map_box, list(s3.VERTEX_MAPS), vp.vertex_map),
            (self.annot_box, ["", *self._annots()], st.surface_annot),
            (self.atlas_box, ["", *self._atlases()], st.volume_atlas),
        ):
            box.blockSignals(True)
            if [box.itemText(i) for i in range(box.count())] != items:
                box.clear()
                box.addItems(items)
            box.setCurrentText(current)
            box.blockSignals(False)
        lines = self.session.surfaces.region_lines(
            st.crosshair_mm, st.surface_annot, st.volume_atlas
        )
        self.region_label.setText("   ".join(lines) if lines else "")

    def _annots(self) -> list[str]:
        subject = self.session.surfaces.subject
        return available_annotations(subject) if subject is not None else []

    def _atlases(self) -> list[str]:
        subject = self.session.surfaces.subject
        return available_volume_atlases(subject) if subject is not None else []

    def _pick_map(self, _index: int) -> None:
        self._dispatch(SetSurfaceMap(self.vid, self.map_box.currentText()))

    def _pick_atlas(self, _index: int) -> None:
        self._dispatch(SetAtlas(self.annot_box.currentText(), self.atlas_box.currentText()))

    def _cycle_map(self) -> None:
        vp = self._viewport()
        if vp is not None:
            maps = list(s3.VERTEX_MAPS)
            self._dispatch(
                SetSurfaceMap(self.vid, maps[(maps.index(vp.vertex_map) + 1) % len(maps)])
            )

    def _cycle_depth_stat(self) -> None:
        vp = self._viewport()
        if vp is None:
            return
        stats = list(s3.DEPTH_STATS)
        nxt = stats[(stats.index(vp.depth_stat) + 1) % len(stats)]
        self._dispatch(SetSurfaceDepthStat(self.vid, nxt))
        if vp.samples <= 1:
            # One sample has nothing to reduce; say so rather than do nothing.
            self.depth_label.setText(f"{nxt} -- needs a depth window: }} widens it")

    def _toggle_equivolume(self) -> None:
        vp = self._viewport()
        if vp is not None:
            self._dispatch(SetSurfaceEquivolume(self.vid, not vp.equivolume))

    def _scroll_depth(self, delta: float) -> None:
        """Shift+wheel: slide the sampled depth (or depth window) by ``delta``."""
        self._shift_depth(delta)

    def _apply_layout(self, vp: Viewport) -> None:
        shown = {h for h in vp.hemis.split(",") if h}
        # Pivots from the shape being morphed *to*, so the hinge does not
        # wander during the morph. A flat patch lies in the axial plane, where
        # a hinge about the vertical would only spin it.
        hinge = 0.0 if vp.shape == "flat" else vp.hinge
        positions = {
            h: self.canvas._cpu.get(h, {}).get("posB", np.zeros((0, 3)))
            for h in self.session.surfaces.hemis
        }
        models = s3.hemisphere_models(positions, vp.split, hinge)
        flat = {h: vp.shape == "flat" for h in self.session.surfaces.hemis}
        self.canvas.set_layout(shown, models, flat)

    def _frame(self) -> None:
        pts = [
            p
            for h in self.session.surfaces.hemis
            if (p := self.canvas.drawn_positions(h)) is not None
        ]
        if pts:
            self.canvas.camera.frame(np.concatenate(pts))

    def _overlay_layers(self) -> list:
        """Every visible layer above the base, bottom to top -- the slices' stack.

        The base (the anatomy) is not drawn: under the overlays is the folding,
        which is what says where the sulci and gyri are on an inflated surface.
        """
        st = self.session.state
        layers = list(st.layers)[1:]
        # A surface layer is drawn on its own vertices (see _refresh_map), never by
        # sampling the ribbon it is painted into: that would draw it twice.
        return [ly for ly in layers if ly.visible and not ly.source.startswith("surface:")]

    def _refresh_data(self) -> None:
        import torch

        from fastfuncstuff.viewer.compose import cached_lut
        from fastfuncstuff.viewer.layers import AlphaMode, SignMode

        st = self.session.state
        signs = {SignMode.BOTH: 0, SignMode.POS: 1, SignMode.NEG: 2}
        alphas = {AlphaMode.OFF: 0, AlphaMode.LINEAR: 1, AlphaMode.QUADRATIC: 2}
        slots: list[OverlaySlot] = []
        cache: dict[tuple, tuple[np.ndarray, np.ndarray | None]] = {}
        for layer in self._overlay_layers()[-s3.MAX_LAYERS :]:
            if layer.colour:
                slot = self._colour_slot(layer, cache)
                if slot is not None:
                    slots.append(slot)
                continue
            idx = int(st.time_index if layer.time_linked else layer.volume_index)
            thr = layer.threshold_index
            try:
                generation = self.session.store.get(layer.key).generation
            except KeyError:
                continue
            key = (
                layer.key,
                generation,
                idx,
                thr if thr != idx else None,
                np.asarray(layer.affine).tobytes(),
                layer.time_detrend,
                layer.time_psc,
            )
            data = self._slot_cache.get(key)
            if data is None:
                try:
                    value = s3.texture_data(self.session.shown_volume(layer.key, idx))
                    stat = (
                        None
                        if thr is None or thr == idx
                        else s3.texture_data(self.session.volume(layer.key, thr))
                    )
                except (KeyError, FileNotFoundError, ValueError):
                    continue
                data = (value, stat)
            cache[key] = data
            frame = s3.texture_from_mm(layer.shape, layer.affine)
            outline = (
                s3.OUTLINE_ONLY
                if layer.edges
                else (s3.OUTLINE_BOXED if layer.boxed else s3.OUTLINE_NONE)
            )
            opacity = float(layer.opacity)
            if layer.roi:
                palette = self.session.roi_palette(layer.key, torch.device("cpu"))
                if palette is None:
                    continue
                slots.append(
                    OverlaySlot(
                        key=key,
                        value=data[0],
                        value_frame=frame,
                        stat=None,
                        stat_frame=None,
                        shade=s3.ShadeParams(
                            opacity=opacity, has_data=True, labels=True, outline=outline
                        ),
                        palette=s3.palette_texture(palette.numpy()),
                    )
                )
                continue
            lut = cached_lut(layer.colormap, torch.device("cpu"), reverse=layer.colormap_reversed)
            rgb = np.clip(np.asarray(lut.cpu().numpy(), np.float64), 0, 1)
            rgba = np.concatenate([np.round(rgb * 255), np.full((rgb.shape[0], 1), 255.0)], 1)
            slots.append(
                OverlaySlot(
                    key=key,
                    value=data[0],
                    value_frame=frame,
                    stat=data[1],
                    stat_frame=None if data[1] is None else frame,
                    shade=s3.ShadeParams(
                        lo=float(layer.range_lo if layer.range_lo is not None else 0.0),
                        hi=float(layer.range_hi if layer.range_hi is not None else 1.0),
                        threshold=float(layer.threshold),
                        opacity=opacity,
                        sign_mode=signs[layer.sign_mode],
                        alpha_mode=alphas[layer.alpha_mode],
                        n_panes=int(layer.n_panes),
                        has_data=True,
                        outline=outline,
                    ),
                    lut=rgba.astype(np.uint8),
                )
            )
        # Keep only what is drawn: a dropped layer's 100 MB goes with it.
        self._slot_cache = cache
        self.canvas.set_overlays(slots)

    def _colour_slot(self, layer, cache: dict) -> OverlaySlot | None:
        """An RGB-mode layer as a palette-indexed label layer.

        Quantised to a 32-level RGB cube, each voxel is an index whose palette
        is the cube. The shader's colour kind reads the index nearest at every
        depth sample of the window's range and averages the decoded colours,
        so the depth slider moves it like any overlay -- the label path it
        first went through votes at fixed depths and ignored the slider. A
        new look is a new source, so the key follows it.
        """
        from fastfuncstuff.viewer.chromalayer import cube_palette

        source = self.session.colour_sources.get(layer.key)
        if source is None:
            return None
        t = self.session.layer_time(layer)
        key = ("colour", layer.key, source.serial, t, np.asarray(layer.affine).tobytes())
        data = self._slot_cache.get(key)
        if data is None:
            data = (s3.texture_data(source.indexed(t)), None)
        cache[key] = data
        if self._cube is None:
            self._cube = s3.palette_texture(cube_palette())
        outline = (
            s3.OUTLINE_ONLY
            if layer.edges
            else (s3.OUTLINE_BOXED if layer.boxed else s3.OUTLINE_NONE)
        )
        return OverlaySlot(
            key=key,
            value=data[0],
            value_frame=s3.texture_from_mm(layer.shape, layer.affine),
            stat=None,
            stat_frame=None,
            shade=s3.ShadeParams(
                opacity=float(layer.opacity), has_data=True, colour=True, outline=outline
            ),
            palette=self._cube,
        )

    def _refresh_cross(self) -> None:
        """Mark the crosshair on its nearest vertex.

        The shader marks fragments whose mid-depth point is near ``cross``; the
        crosshair itself is usually in white matter or CSF, a few mm from any
        mid-depth point, and drew nothing. Its nearest vertex is always on the
        surface, so the mark shows wherever the crosshair is.
        """
        mm = self.session.state.crosshair_mm
        shown = self.canvas.cross_style != "off"
        found = None if mm is None or not shown else self.canvas.nearest_vertex(mm)
        if found is None:
            self.canvas.cross = (0.0, 0.0, 0.0, 0.0)
            self.canvas.cross_at = None
            return
        hemi, k = found
        cpu = self.canvas._cpu[hemi]
        mid = 0.5 * (cpu["white"][k] + cpu["pial"][k])
        self.canvas.cross = (float(mid[0]), float(mid[1]), float(mid[2]), self.CROSS_MM)
        vp = self._viewport()
        anatomical = vp is not None and vp.shape in s3.ANATOMICAL_SHAPES
        self.canvas.cross_at = (hemi, k, np.asarray(mm, np.float64) if anatomical else None)


__all__ = ["SurfaceCanvas", "SurfaceWindow"]
