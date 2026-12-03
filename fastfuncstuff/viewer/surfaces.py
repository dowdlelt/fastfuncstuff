"""Cortical surfaces in the viewer: meshes held beside the layer stack.

Surfaces are not layers. A layer is voxels on a grid with an affine; a surface
is a mesh whose vertices are already in scanner millimetres, and drawing it on
a slice is a geometric intersection rather than a resample. So the meshes live
here, on the session, and the state carries only the scalars a script needs
to rebuild them (which subject, which surfaces are drawn) -- the same split as
layers, whose voxels live in the store while the state holds the record.

Nothing here imports Qt. Outlines come out in the drawn image's fractional
(row, col), through :meth:`PlaneView.points_to_image`, so the flip and crop
arithmetic stays in the one place every other overlay already uses.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fastfuncstuff.io.freesurfer import (
    Annotation,
    Hemisphere,
    read_annotation,
    read_color_lut,
)
from fastfuncstuff.surface.edit import EditResult, SnapParams, SurfaceEdit
from fastfuncstuff.surface.geometry import SliceIndex, apply_affine
from fastfuncstuff.surface.mesh import MeshTopology, geodesic_ball, vertex_normals
from fastfuncstuff.surface.sampling import VolumeSampler
from fastfuncstuff.unique import sorted_unique
from fastfuncstuff.viewer.meshlist import COMPARE_RGB, KINDS, MeshEntry
from fastfuncstuff.viewer.slicing import PlaneView

#: Outline colours (RGB, 0-1). Yellow white and red pial follow freeview, which
#: is what anyone checking a recon has been looking at for years.
OUTLINE_RGB: dict[str, tuple[float, float, float]] = {
    "white": (1.0, 0.92, 0.0),
    "pial": (1.0, 0.15, 0.15),
    "smoothwm": (0.2, 0.85, 1.0),
}

#: The surfaces that are anatomically placed, and so can be drawn on a slice.
#: Inflated and sphere positions have no meaning in the scanner.
ANATOMICAL = ("white", "pial", "smoothwm")


@dataclass(frozen=True)
class Outline:
    hemi: str
    surface: str
    rgb: tuple[float, float, float]
    #: ``(N, 2, 2)`` segment endpoints as fractional (row, col) image pixels,
    #: pixel ``r`` centred at ``r + 0.5``.
    segments: np.ndarray


#: The surfaces an edit can grab, and the one each keeps outside/inside.
PARTNER = {"white": "pial", "pial": "white"}


#: What shift+O steps through. Both first, because judging one boundary
#: needs the other in view to see the cortex between them.
OUTLINE_CYCLE = ("white,pial", "white", "pial", "")


def next_outlines(shown: tuple[str, ...]) -> str:
    """The outline set after ``shown`` in :data:`OUTLINE_CYCLE`."""
    now = ",".join(shown)
    cycle = OUTLINE_CYCLE
    return cycle[(cycle.index(now) + 1) % len(cycle)] if now in cycle else cycle[0]


@dataclass(frozen=True)
class Grab:
    """What a press near an outline took hold of."""

    hemi: str
    surface: str
    vertex: int
    #: Where the press landed, scanner mm; a drag is measured from here.
    at_mm: tuple[float, float, float]


@dataclass
class _Undo:
    hemi: str
    moves: list[tuple[str, np.ndarray, np.ndarray]]  # (surface, ids, old positions)


@dataclass
class _TopoUndo:
    """A topology edit's undo: the whole mesh bundle as it was."""

    hemi: str
    bundle: object  # surface.topology.MeshBundle
    had_bundle: bool


@dataclass
class EditLog:
    """Every committed edit, for the JSON written next to saved surfaces."""

    entries: list[dict] = field(default_factory=list)


def _shell(surface: np.ndarray, topo, affine: np.ndarray):
    """A one-voxel-thick (white, pial) pair around a single surface.

    With only one surface loaded (a midthickness, or a lone white) white and pial
    coincide, the ribbon has no thickness and paints no voxel -- the slices stay
    empty and every cluster reads as zero voxels.  Offsetting half a voxel either
    way along the vertex normals gives the ribbon map something to fill; areas
    are still measured on the surface itself.
    """
    from fastfuncstuff.surface.mesh import vertex_normals

    half = 0.5 * float(np.linalg.norm(np.asarray(affine)[:3, :3], axis=0).max())
    n = vertex_normals(np.asarray(surface, np.float64), topo)
    return surface - half * n, surface + half * n


class SurfaceStore:
    """The loaded hemispheres, slice indices cached per display grid, and edits."""

    #: Display grids whose slice indices are kept (see ``_grids``).
    MAX_GRIDS = 4

    def __init__(self, device=None) -> None:
        #: Where ribbon maps are built (winding numbers, the CUDA brick search).
        self.device = device
        self.subject: Path | None = None
        #: "native", or the template mesh the subject is shown on (view-only).
        self.space = "native"
        #: Template -> this subject's mesh, per (hemi, template): see place_data.
        self._template_lookups: dict = {}
        self.hemis: dict[str, Hemisphere] = {}
        #: Slice indices per display grid, most recently used last: the shared
        #: grid plus any oblique windows' tilted ones. One grid used to be
        #: kept, which an oblique window beside a straight one would rebuild
        #: on every redraw of either.
        self._grids: dict[bytes, tuple[np.ndarray, dict[tuple[str, str], SliceIndex]]] = {}
        self._topo: dict[str, MeshTopology] = {}
        self._active: tuple[Grab, SurfaceEdit, np.ndarray] | None = None
        #: The last previewed edit, by the parameters that produced it, so the
        #: committing command does not recompute what is already on screen.
        self._pending: tuple[tuple, EditResult] | None = None
        self._undo: list[_Undo] = []
        #: The last committed edit, so the window can say what held it back.
        self.last_result: EditResult | None = None
        self.edited: set[tuple[str, str]] = set()
        self.log = EditLog()
        #: Bumped whenever any vertex moves or surfaces are (re)loaded, per
        #: hemisphere, so a 3-D window knows when to re-upload its buffers.
        self.version: dict[str, int] = {}
        self._annots: dict[tuple[str, str], Annotation | None] = {}
        self._atlases: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._lut: dict[int, tuple[str, tuple[int, int, int]]] | None = None
        self._trees: dict[str, tuple[int, object, np.ndarray]] = {}
        #: The latest profile-column flags, ``{hemi: per-vertex score}`` (NaN
        #: off cortex), published by a profile window so a surface window can
        #: paint them. Bumped ``flags_version`` tells it they changed.
        self.flags: dict[str, np.ndarray] = {}
        self.flags_version = 0
        #: The depth window's current ROI, ``{hemi: vertex ids}``, so a surface
        #: window can show which cortex the profile is from.
        self.depth_roi_vertices: dict[str, np.ndarray] = {}
        self.depth_roi_version = 0
        #: Highlighted vertices per hemisphere (bool masks): a hand-picked
        #: stretch of cortex to move together or turn into an ROI. Vertex
        #: ids, so the same columns on white and pial.
        self.highlight: dict[str, np.ndarray] = {}
        self.highlight_version = 0
        self._areas: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}
        #: (hemi, surface) -> (file, vertex areas as that file has them, or
        #: None when the file is not this mesh any more).
        self._file_areas: dict[tuple[str, str], tuple[str, np.ndarray | None]] = {}
        #: Per hemisphere, once its topology has been edited: every surface and
        #: per-vertex file of its mesh (MeshBundle, BundleSources). Saving or
        #: installing such a hemisphere writes all of them.
        self._bundles: dict[str, tuple] = {}
        self.topology_changed: set[str] = set()
        #: Bumped on every topology edit, so windows rebuild from scratch.
        self.topology_version = 0
        #: Every white/pial mesh loaded, in order; per (hemi, kind) the
        #: top-most is the one in use. See :mod:`viewer.meshlist`.
        self.meshes: list[MeshEntry] = []
        self._mesh_count = 0
        self._loaded_count = 0
        #: Bumped when the list changes, so its window knows to rebuild.
        self.meshes_version = 0
        #: Hemispheres built from loose mesh files rather than a subject:
        #: no morph data, atlases or bundle to edit topology through.
        self.bare: set[str] = set()
        #: Per bare hemisphere missing white or pial, the kind it is missing.
        #: Its state is the *same array* as the one present, so everything
        #: that samples between white and pial samples on the surface itself,
        #: and an edit of the one moves the other. Never drawn or grabbed.
        self.stand_ins: dict[str, str] = {}
        #: Ribbon maps per (hemi, mesh version, grid): which vertex owns each ribbon
        #: voxel of a grid. Built once per mesh and grid (seconds), reused by every
        #: surface layer on them; a mesh edit bumps the version and so retires it.
        self._ribbons: dict[tuple, object] = {}

    def place_data(self, data, hint: str = ""):
        """``(hemi, data)``: a per-vertex result on a loaded hemisphere.

        On its own mesh it is matched as is (:meth:`match_hemi`). A result made on
        a template from *this* subject (the projection records ``subject`` and
        ``mesh``) is mapped onto the loaded mesh through the two ``sphere.reg``
        files instead -- the projection's own correspondence, run backwards -- so
        native surfaces (inflated, flat, edits, voxel sampling) and template-space
        results share one view. Values are interpolated barycentrically; a 0/1 or
        integer map takes the nearest corner.
        """
        try:
            return self.match_hemi(data, hint), data
        except ValueError as no_match:
            mapped = self._map_from_template(data, hint)
            if mapped is None:
                raise no_match from None
            return mapped

    def _map_from_template(self, data, hint: str):
        from dataclasses import replace

        from fastfuncstuff.io.freesurfer import read_surface
        from fastfuncstuff.io.gifti import mesh_fingerprint
        from fastfuncstuff.processing.surface_projection import resolve_mesh
        from fastfuncstuff.surface import diskcache
        from fastfuncstuff.surface.remesh import SphereLookup, sphere_lookup

        meta = getattr(data, "meta", {}) or {}
        mesh, subject = meta.get("mesh"), meta.get("subject")
        if self.subject is None or self.space != "native" or not mesh or not subject:
            return None
        if Path(subject).resolve() != Path(self.subject).resolve():
            return None
        if hint not in self.hemis:
            return None
        key = (hint, mesh)
        look = self._template_lookups.get(key)
        if look is None:
            folder = resolve_mesh(mesh, self.subject)
            if folder is None:
                return None
            tgt = read_surface(folder / "surf" / f"{hint}.sphere.reg")
            if len(tgt.vertices) != data.n_vertices:
                return None
            reg = read_surface(Path(self.subject) / "surf" / f"{hint}.sphere.reg")
            faces = np.asarray(tgt.faces, np.int64)
            disk = diskcache.content_key("lookup-1", tgt.vertices, faces, reg.vertices)
            got = diskcache.load("sphere_lookups", disk)
            if got is not None:
                look = SphereLookup(faces, got["face"], got["weights"])
            else:
                look = sphere_lookup(tgt.vertices, faces, reg.vertices)
                diskcache.save("sphere_lookups", disk, face=look.face, weights=look.weights)
            self._template_lookups[key] = look
        v = data.values
        integral = bool(np.all(np.isfinite(v)) and np.all(v == np.round(v)))
        values = look.nearest(v) if integral else look.interpolate(v)
        hs = self.hemis[hint]
        return hint, replace(
            data,
            values=np.asarray(values, np.float32),
            fingerprint=mesh_fingerprint(hs.faces, hs.n_vertices),
            meta={**meta, "mapped_from": mesh},
        )

    def match_hemi(self, data, hint: str = "") -> str:
        """The loaded hemisphere a per-vertex result belongs to, by its mesh.

        Vertex count and (when the file carries one) mesh fingerprint must match;
        ``hint`` (lh / rh from the file name) only chooses between equals.
        """
        from fastfuncstuff.io.gifti import mesh_fingerprint

        matches = [
            h
            for h, hs in self.hemis.items()
            if hs.n_vertices == data.n_vertices
            and (
                not data.fingerprint
                or data.fingerprint == mesh_fingerprint(hs.faces, hs.n_vertices)
            )
        ]
        if hint in matches:
            return hint
        if len(matches) == 1:
            return matches[0]
        name = Path(data.path).name
        if not matches:
            loaded = ", ".join(f"{h} ({hs.n_vertices:,})" for h, hs in self.hemis.items()) or "none"
            raise ValueError(
                f"{name} ({data.n_vertices:,} vertices) is not on any loaded mesh "
                f"[{loaded}]: load the surfaces it was made on first"
            )
        raise ValueError(f"{name} matches both hemispheres' meshes; name it .lh. or .rh.")

    def mesh_grid(self, hemis) -> tuple[tuple[int, int, int], np.ndarray]:
        """A 1 mm RAS grid around the meshes, for a surface layer with no volume loaded."""
        pts = np.concatenate(
            [
                np.asarray(self.hemis[h].states[k])
                for h in hemis
                for k in ("white", "pial")
                if k in self.hemis[h].states
            ]  # fmt: skip
        )
        lo = np.floor(pts.min(0)) - 4
        hi = np.ceil(pts.max(0)) + 4
        affine = np.eye(4)
        affine[:3, 3] = lo
        nx, ny, nz = (int(x) for x in (hi - lo + 1))
        return (nx, ny, nz), affine

    def ribbon_map(self, hemi: str, shape, affine):
        """Which vertex of ``hemi`` owns each ribbon voxel of the grid ``(shape, affine)``."""
        return self.ribbon_maps([hemi], shape, affine)[hemi]

    def ribbon_maps(self, hemis, shape, affine) -> dict:
        """:meth:`ribbon_map` of several hemispheres, the missing ones built side by side.

        Threads only build; the cache is written here, so no thread iterates it
        while another inserts.
        """
        from concurrent.futures import ThreadPoolExecutor

        from fastfuncstuff.surface import diskcache
        from fastfuncstuff.surface.ribbon import RibbonMap, build_ribbon_map

        aff = np.asarray(affine, np.float64)
        grid = (tuple(int(x) for x in shape), aff.round(6).tobytes())
        keys = {h: (h, self.version.get(h, 0), *grid) for h in hemis}
        missing = [h for h in hemis if keys[h] not in self._ribbons]
        # The shell for a one-surface hemisphere needs its topology; build those
        # here, on this thread, for the same reason the cache is written here.
        topos = {h: self.topology(h) for h in missing}

        def build(hemi):
            h = self.hemis[hemi]
            white = np.asarray(h.states["white"])
            pial = np.asarray(h.states.get("pial", white))
            if pial is white or np.array_equal(pial, white):
                white, pial = _shell(white, topos[hemi], aff)
            # ribbon-2: the fractional ribbon (edge voxels >= 10% GM), and its shares.
            disk = diskcache.content_key("ribbon-2", white, pial, np.asarray(h.faces), *grid)
            got = diskcache.load("ribbon_maps", disk)
            if got is not None:
                return RibbonMap(grid[0], aff, got["flat"], got["vertex"], got["depth"],
                                 len(white), got["gm_frac"])  # fmt: skip
            rm = build_ribbon_map(white, pial, h.faces, aff, shape, self.device)
            assert rm.gm_frac is not None
            diskcache.save("ribbon_maps", disk, flat=rm.flat, vertex=rm.vertex, depth=rm.depth,
                           gm_frac=rm.gm_frac)  # fmt: skip
            return rm

        if len(missing) > 1:
            with ThreadPoolExecutor(len(missing)) as pool:
                built = dict(zip(missing, pool.map(build, missing), strict=True))
        else:
            built = {h: build(h) for h in missing}
        for hemi, hit in built.items():
            for stale in [k for k in self._ribbons if k[0] == hemi]:
                del self._ribbons[stale]
            self._ribbons[keys[hemi]] = hit
        return {h: self._ribbons[keys[h]] for h in hemis}

    def load(
        self, subject_dir: str | Path, hemis: tuple[str, ...] = ("lh", "rh"), space: str = "native"
    ) -> None:
        """A subject's hemispheres, on its own mesh or on a template's (``space``):
        the template's vertices placed in this subject through sphere.reg, so a
        result made on that template lands on them. A subject may be a folder or a
        name in $SUBJECTS_DIR."""
        from fastfuncstuff.processing.surface_projection import resolve_subject, subject_on_mesh

        subject_dir = resolve_subject(subject_dir)
        loaded = subject_on_mesh(subject_dir, space, hemis)
        if not loaded:
            raise FileNotFoundError(f"no ?h.white surfaces under {subject_dir}/surf")
        self.space = space
        self._template_lookups = {}
        self.subject = Path(subject_dir)
        self.hemis = loaded
        self.bare.clear()
        self.stand_ins.clear()
        self._reset_edits()
        for h in loaded:
            self.version[h] = self.version.get(h, 0) + 1
        self._init_meshes()

    def clear(self) -> None:
        self.subject = None
        self.space = "native"
        self.hemis = {}
        self.bare.clear()
        self.stand_ins.clear()
        self._reset_edits()
        self._init_meshes()

    def publish_flags(self, flags: dict[str, np.ndarray]) -> None:
        self.flags = flags
        self.flags_version += 1

    def _reset_edits(self) -> None:
        self._bundles.clear()
        self.topology_changed.clear()
        self.flags = {}
        self.depth_roi_vertices = {}
        self.highlight = {}
        self.highlight_version += 1
        self._areas.clear()
        self._file_areas.clear()
        self._annots.clear()
        self._atlases.clear()
        self._trees.clear()
        self._grids.clear()
        self._topo.clear()
        self._active = None
        self._pending = None
        self._undo.clear()
        self.edited.clear()
        self.log = EditLog()

    def topology(self, hemi: str) -> MeshTopology:
        found = self._topo.get(hemi)
        if found is None:
            h = self.hemis[hemi]
            found = self._topo[hemi] = MeshTopology.from_faces(h.faces, h.n_vertices)
        return found

    def _slice_index(self, hemi: str, surface: str, grid_affine: np.ndarray) -> SliceIndex | None:
        key = np.asarray(grid_affine, np.float64).tobytes()
        entry = self._grids.pop(key, None)
        if entry is None:
            # Each grid re-expresses every vertex in its own voxels; an index
            # built in another would cut the wrong slice.
            entry = (np.linalg.inv(grid_affine), {})
            while len(self._grids) >= self.MAX_GRIDS:
                self._grids.pop(next(iter(self._grids)))
        self._grids[key] = entry
        inverse, index = entry
        found = index.get((hemi, surface))
        if found is None:
            h = self.hemis[hemi]
            if surface.startswith("mesh:"):
                row = self.mesh(surface[5:])
                positions, faces = self.mesh_positions(row), self.mesh_faces(row)
            elif surface in h.states:
                positions, faces = h.states[surface], h.faces
            else:
                return None
            found = index[(hemi, surface)] = SliceIndex(apply_affine(inverse, positions), faces)
        return found

    def _drop_index(self, hemi: str, surface: str) -> None:
        for _, index in self._grids.values():
            index.pop((hemi, surface), None)

    def _move(
        self, hemi: str, surface: str, ids: np.ndarray, positions: np.ndarray, faces: np.ndarray
    ) -> None:
        """Put vertices somewhere, keeping any built slice index in step."""
        if ids.size == 0:
            return
        self.hemis[hemi].states[surface][ids] = positions
        self.version[hemi] = self.version.get(hemi, 0) + 1
        for inverse, index in self._grids.values():
            found = index.get((hemi, surface))
            if found is not None:
                found.move(ids, apply_affine(inverse, positions), faces)

    def outlines(
        self,
        grid_affine: np.ndarray,
        view: PlaneView,
        position: int,
        shown: tuple[str, ...],
        only: set[tuple[str, str]] | None = None,
    ) -> list[Outline]:
        """Where each shown surface crosses the slice at ``position``.

        ``only`` limits it to some (hemi, surface) pairs -- what a drag moved.
        """
        out: list[Outline] = []
        axis = view.layout.fixed
        for hemi in self.hemis:
            for surface in shown:
                if surface not in ANATOMICAL:
                    continue
                if only is not None and (hemi, surface) not in only:
                    continue
                if self.stand_ins.get(hemi) == surface:
                    continue
                rgb = OUTLINE_RGB.get(surface, (1.0, 1.0, 1.0))
                row = self.active_mesh(hemi, surface) if surface in KINDS else None
                if row is not None:
                    if not row.shown:
                        continue
                    rgb = row.rgb
                index = self._slice_index(hemi, surface, grid_affine)
                if index is None:
                    continue
                seg = index.segments(axis, float(position))
                if not len(seg):
                    continue
                out.append(Outline(hemi, surface, rgb, view.points_to_image(seg)))
        # Comparison meshes never move during a drag, so a drag's partial
        # redraw (``only``) leaves them as they are. Hiding every outline
        # (an empty ``shown``) hides them too.
        if only is None and shown:
            for row in self.meshes:
                if not row.shown or self.is_active(row) or row.hemi not in self.hemis:
                    continue
                index = self._slice_index(row.hemi, f"mesh:{row.key}", grid_affine)
                if index is None:
                    continue
                seg = index.segments(axis, float(position))
                if len(seg):
                    out.append(Outline(row.hemi, row.key, row.rgb, view.points_to_image(seg)))
        return out

    # -- atlases ---------------------------------------------------------------
    def annotation(self, hemi: str, name: str) -> Annotation | None:
        """``label/<hemi>.<name>.annot``, cached; ``None`` if absent or unreadable."""
        key = (hemi, name)
        bundled = self._bundles.get(hemi)
        if bundled is not None and f"annot:{name}" in bundled[0].labels:
            # After a topology edit the file's vertex numbering is stale; the
            # bundle carries the labels along with the mesh.
            labels = bundled[0].labels[f"annot:{name}"]
            ctab, names = bundled[1].annot_tables[f"annot:{name}"]
            rgba = np.zeros((ctab.shape[0], 4), np.uint8)
            rgba[:, :3] = np.clip(ctab[:, :3], 0, 255)
            rgba[:, 3] = 255
            return Annotation(labels, list(names), rgba)
        if key not in self._annots:
            found = None
            if self.subject is not None and hemi in self.hemis:
                path = self.subject / "label" / f"{hemi}.{name}.annot"
                if path.exists():
                    try:
                        found = read_annotation(path, self.hemis[hemi].n_vertices)
                    except (OSError, ValueError):
                        found = None
            self._annots[key] = found
        return self._annots[key]

    def volume_atlas(self, name: str) -> tuple[np.ndarray, np.ndarray] | None:
        """``mri/<name>.mgz`` as (integer labels, affine), cached."""
        if name not in self._atlases:
            found = None
            if self.subject is not None:
                path = self.subject / "mri" / f"{name}.mgz"
                if path.exists():
                    import nibabel as nib

                    img = nib.load(str(path))
                    found = (np.asarray(img.dataobj).astype(np.int32), np.asarray(img.affine))
            self._atlases[name] = found
        return self._atlases[name]

    def color_lut(self) -> dict[int, tuple[str, tuple[int, int, int]]]:
        if self._lut is None:
            self._lut = read_color_lut()
        return self._lut

    def nearest_vertex(
        self, mm: tuple[float, float, float], max_mm: float = 3.0
    ) -> tuple[str, int, float] | None:
        """The cortex vertex whose mid-thickness point is nearest ``mm``, if within ``max_mm``.

        Mid-thickness, so a point anywhere in the ribbon finds the column it
        belongs to; cortex only, because the medial wall names nothing.
        """
        from scipy.spatial import KDTree

        best: tuple[str, int, float] | None = None
        for hemi, h in self.hemis.items():
            version = self.version.get(hemi, 0)
            cached = self._trees.get(hemi)
            q = np.asarray(mm, np.float64)
            if cached is None or cached[0] != version:
                # First query since an edit: a direct scan (~2 ms) rather than a
                # KD-tree (~40 ms), since editing invalidates it after one use.
                # The tree is built on the second query of the same version.
                ids = np.flatnonzero(h.cortex) if h.cortex is not None else np.arange(h.n_vertices)
                mid = 0.5 * (h.states["white"][ids] + h.states["pial"][ids])
                self._trees[hemi] = (version, mid, ids)
                dist = np.linalg.norm(mid - q, axis=1)
                k = int(np.argmin(dist))
                d = float(dist[k])
            else:
                _, tree, ids = cached
                if isinstance(tree, np.ndarray):
                    tree = KDTree(tree)
                    self._trees[hemi] = (version, tree, ids)
                d, k = tree.query(q)  # ty: ignore[missing-union-attribute]
            if d <= max_mm and (best is None or d < best[2]):
                best = (hemi, int(ids[k]), float(d))
        return best

    def set_highlight(self, hemi: str, ids: np.ndarray, mode: str = "add") -> None:
        """Add, remove or set highlighted vertices; ``mode="clear"`` empties every hemisphere."""
        if mode == "clear":
            self.highlight = {}
            self.highlight_version += 1
            return
        if mode not in ("add", "remove", "set"):
            raise ValueError("highlight mode is add, remove, set or clear")
        h = self.hemis.get(hemi)
        if h is None:
            raise ValueError(f"no {hemi} hemisphere loaded")
        ids = np.asarray(ids, np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= h.n_vertices):
            raise ValueError("highlighted vertex out of range")
        mask = self.highlight.get(hemi)
        if mask is None or mode == "set":
            mask = np.zeros(h.n_vertices, bool)
        mask[ids] = mode != "remove"
        self.highlight[hemi] = mask
        self.highlight_version += 1

    def save_roi(self, stem: str | Path, grid=None) -> list[Path]:
        """Write the highlight as an ROI: ``STEM.?h.label`` per hemisphere, plus
        ``STEM.?h.nii.gz`` -- the cortex it spans, white to pial -- when a ``(affine,
        shape)`` grid is given. Each volume carries its hemisphere like its label, so
        either file says where it was drawn; a bilateral highlight writes a pair per
        hemisphere.

        FreeSurfer labels -- zero-based vertex ids, coordinates on white in
        tkregister space, as ``mri_label2label`` writes them -- so FreeSurfer,
        SUMA and nibabel all read them.
        """
        from fastfuncstuff.io.freesurfer import write_label

        stem = str(stem)
        for ext in (".nii.gz", ".nii", ".label"):
            stem = stem.removesuffix(ext)
        stem = stem.removesuffix(".lh").removesuffix(".rh")
        written: list[Path] = []
        for hemi, mask in sorted(self.highlight.items()):
            h = self.hemis.get(hemi)
            if h is None or not mask.any():
                continue
            ids = np.flatnonzero(mask)
            to_tkr = np.linalg.inv(np.asarray(h.tkr_to_scanner, np.float64))
            white = np.asarray(h.states["white"], np.float64)[ids]
            coords = white @ to_tkr[:3, :3].T + to_tkr[:3, 3]
            path = Path(f"{stem}.{hemi}.label")
            subject = self.subject.name if self.subject is not None else ""
            write_label(path, ids, coords, np.ones(ids.size), subject)
            written.append(path)
        if not written:
            raise ValueError("nothing is highlighted")
        if grid is not None:
            from fastfuncstuff.io.afni import save_nifti

            affine, shape = grid
            for label in list(written):
                hemi = label.name.removesuffix(".label").rsplit(".", 1)[-1]
                vol = self.highlight_mask(affine, shape, hemis=(hemi,))
                path = Path(f"{stem}.{hemi}.nii.gz")
                save_nifti(vol.astype(np.int16), path, affine=np.asarray(affine, np.float64))
                written.append(path)
        return written

    def load_roi(self, path: str | Path, mode: str = "add") -> str:
        """Highlight the vertices of a FreeSurfer ``.label``; returns its hemisphere.

        The hemisphere comes from the name (``lh.``, ``.lh.``); the label must fit
        that hemisphere's mesh.
        """
        import nibabel.freesurfer as nfs

        from fastfuncstuff.io.freesurfer import infer_label

        hemi = infer_label(str(path))[0]
        if hemi is None or hemi not in self.hemis:
            raise ValueError(
                f"{Path(path).name}: no loaded hemisphere for it (lh / rh in the name)"
            )
        ids = np.asarray(nfs.read_label(str(path)), np.int64)
        self.set_highlight(hemi, ids, mode)
        return hemi

    def highlighted(self, hemi: str) -> np.ndarray:
        """Highlighted vertex ids of ``hemi`` (empty when none)."""
        mask = self.highlight.get(hemi)
        return np.zeros(0, np.int64) if mask is None else np.flatnonzero(mask)

    def disc(self, hemi: str, vertex: int, radius: float, surface: str = "white") -> np.ndarray:
        """Vertices within ``radius`` mm of ``vertex`` along ``surface``."""
        verts = self.hemis[hemi].states[surface].astype(np.float64)
        ids, _ = geodesic_ball(verts, self.topology(hemi), int(vertex), float(radius))
        return ids

    def move_highlight(
        self,
        hemi: str,
        surface: str,
        shift: float,
        sampler: VolumeSampler,
        params: SnapParams,
        within: np.ndarray | None = None,
        flatten: float = 0.0,
        even: int = 0,
    ) -> EditResult:
        """Move ``hemi``'s highlighted vertices on ``surface`` by ``shift`` mm along their normals.

        ``within`` limits it to those highlighted vertices that are also in
        that set -- what a CHEDI window can see.
        """
        from fastfuncstuff.surface.edit import HighlightEdit

        self.cancel()
        seeds = self.highlighted(hemi)
        if within is not None:
            seeds = np.intersect1d(seeds, np.asarray(within, np.int64))
        h = self.hemis[hemi]
        topo = self.topology(hemi)
        edit = HighlightEdit(
            h.states[surface],
            topo,
            seeds,
            shift,
            sampler,
            params,
            role=surface,
            partner=h.states.get(PARTNER[surface]),
            flatten=flatten,
            even=even,
        )
        res = edit.result()
        self._show(hemi, surface, edit, topo.faces_of(edit.ids), res)
        self._commit(
            hemi,
            surface,
            edit,
            res,
            {
                "tool": "highlight",
                "seeds": int(seeds.size),
                "shift": shift,
                "flatten": flatten,
                "even": even,
            },
        )
        return res

    def highlight_mask(
        self, affine: np.ndarray, shape: tuple[int, int, int], hemis: tuple[str, ...] | None = None
    ) -> np.ndarray:
        """Voxels of a grid that the highlighted cortex fills, white to pial (``hemis``:
        only those hemispheres' highlight; default all).

        On a closed mesh (any FreeSurfer surface) these are the ribbon voxels the
        highlighted vertices *own* (surface.ribbon) -- the projection's own
        vertex-to-voxel rule, so an ROI drawn on the surface covers exactly the
        voxels a surface result would be read from, at every depth. An open mesh
        (a test sheet, a cut patch) has no inside, so it falls back to sampling
        points over the highlighted faces up the column.
        """
        from fastfuncstuff.surface.outline import is_closed

        out = np.zeros(shape, bool)
        open_hemis = {}
        for hemi, mask in self.highlight.items():
            h = self.hemis.get(hemi)
            if h is None or not mask.any() or (hemis is not None and hemi not in hemis):
                continue
            if "pial" in h.states and is_closed(h.faces):
                rm = self.ribbon_map(hemi, shape, affine)
                out.reshape(-1)[rm.voxels_of(mask)] = True
            else:
                open_hemis[hemi] = mask
        if open_hemis:
            out |= self._sampled_highlight_mask(affine, shape, open_hemis)
        return out

    def _sampled_highlight_mask(self, affine, shape, highlight) -> np.ndarray:
        """Points over every fully highlighted face, up the column, half a voxel apart."""
        out = np.zeros(shape, bool)
        inv = np.linalg.inv(np.asarray(affine, np.float64))
        vox = float(abs(np.linalg.det(np.asarray(affine)[:3, :3])) ** (1 / 3))
        # Barycentric weights on a 4-step triangular grid: 15 points per face.
        steps = 4
        bary = (
            np.array(
                [(i, j, steps - i - j) for i in range(steps + 1) for j in range(steps + 1 - i)],
                np.float64,
            )
            / steps
        )
        for hemi, mask in highlight.items():
            h = self.hemis.get(hemi)
            if h is None or not mask.any():
                continue
            faces = h.faces[mask[h.faces].all(axis=1)]
            if not faces.size:
                continue
            white = h.states["white"].astype(np.float64)
            pial = h.states["pial"].astype(np.float64)
            w = np.einsum("pk,fkd->fpd", bary, white[faces]).reshape(-1, 3)
            p = np.einsum("pk,fkd->fpd", bary, pial[faces]).reshape(-1, 3)
            thick = float(np.max(np.linalg.norm(p - w, axis=1)))
            for t in np.linspace(0.0, 1.0, max(2, int(np.ceil(2 * thick / vox)) + 1)):
                ijk = np.rint(((1 - t) * w + t * p) @ inv[:3, :3].T + inv[:3, 3]).astype(int)
                ok = np.all((ijk >= 0) & (ijk < np.asarray(shape)), axis=1)
                out[tuple(ijk[ok].T)] = True
        return out

    def surface_normal(
        self, hemi: str, surface: str, vertex: int, radius: float = 1.5
    ) -> np.ndarray:
        """One surface's outward normal at ``vertex``, averaged over a small disc."""
        verts = self.hemis[hemi].states[surface].astype(np.float64)
        topo = self.topology(hemi)
        ids, _ = geodesic_ball(verts, topo, int(vertex), radius)
        n = vertex_normals(verts, topo, ids).sum(axis=0)
        return n / max(float(np.linalg.norm(n)), 1e-12)

    def cortex_normal(
        self, mm: tuple[float, float, float], radius: float = 3.0, max_mm: float = 6.0
    ) -> np.ndarray | None:
        """The cortical sheet's outward normal near ``mm``, averaged over ``radius`` mm.

        From the mid-thickness surface, over a geodesic disc rather than one
        vertex: a single vertex normal tilts with every wrinkle, and the plane
        built from it would wobble from one press to the next.
        """
        found = self.nearest_vertex(mm, max_mm)
        if found is None:
            return None
        hemi, v, _ = found
        h = self.hemis[hemi]
        topo = self.topology(hemi)
        mid = 0.5 * (h.states["white"] + h.states["pial"]).astype(np.float64)
        ids, _ = geodesic_ball(mid, topo, v, radius)
        n = vertex_normals(mid, topo, ids).sum(axis=0)
        norm = float(np.linalg.norm(n))
        return None if norm < 1e-9 else n / norm

    def region_lines(
        self, mm: tuple[float, float, float] | None, annot: str, atlas: str
    ) -> list[str]:
        """What the selected parcellation and volume atlas call the point ``mm``.

        The surface name comes from the nearest cortex vertex (within 3 mm),
        so it answers in the ribbon and on the surface; the volume atlas from
        the voxel itself, so it also names white matter and subcortex.
        """
        if mm is None or not self.hemis:
            return []
        lines: list[str] = []
        if annot:
            near = self.nearest_vertex(mm)
            if near is not None:
                ann = self.annotation(near[0], annot)
                name = ann.name_at(near[1]) if ann is not None else None
                if name:
                    lines.append(f"{near[0]} {name}  ({annot})")
        if atlas:
            vol = self.volume_atlas(atlas)
            if vol is not None:
                data, aff = vol
                ijk = np.linalg.inv(aff) @ np.array([*mm, 1.0])
                i, j, k = np.floor(ijk[:3] + 0.5).astype(int)
                if all(0 <= a < n for a, n in zip((i, j, k), data.shape, strict=True)):
                    label = int(data[i, j, k])
                    if label:
                        name = self.color_lut().get(label, (str(label), (0, 0, 0)))[0]
                        lines.append(f"{name}  ({atlas})")
        return lines

    # -- regions of cortex -----------------------------------------------------
    def depth_roi(
        self,
        mm: tuple[float, float, float],
        source: str,
        *,
        radius: float = 5.0,
        annot: str = "aparc",
        labels: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Cortex vertices of a region anchored at the vertex nearest ``mm``.

        ``source``:

        * ``disc`` -- within ``radius`` mm of it *along the mid-thickness
          surface* (geodesic, so a disc on one bank of a sulcus stays there);
        * ``annot`` -- every vertex of its parcel in the ``annot`` parcellation;
        * ``layer`` -- every vertex whose mid-thickness point falls in the same
          label of ``labels`` (a label volume and its affine: an ROI layer).

        Empty when ``mm`` is not within 3 mm of cortex.
        """
        from fastfuncstuff.surface.mesh import geodesic_ball

        near = self.nearest_vertex(mm)
        if near is None:
            return {}
        hemi, vertex, _ = near
        h = self.hemis[hemi]
        cortex = h.cortex if h.cortex is not None else np.ones(h.n_vertices, bool)
        mid = 0.5 * (h.states["white"] + h.states["pial"])
        if source == "disc":
            ids, _ = geodesic_ball(mid, self.topology(hemi), vertex, float(radius))
            return {hemi: ids[cortex[ids]]}
        if source == "annot":
            ann = self.annotation(hemi, annot)
            if ann is None or ann.name_at(vertex) is None:
                return {}
            same = (ann.labels == ann.labels[vertex]) & cortex
            return {hemi: np.flatnonzero(same)}
        if source == "layer":
            if labels is None:
                return {}
            data, aff = labels
            out: dict[str, np.ndarray] = {}
            inv = np.linalg.inv(aff)

            def label_at(points: np.ndarray) -> np.ndarray:
                ijk = np.floor(points @ inv[:3, :3].T + inv[:3, 3] + 0.5).astype(np.int64)
                ok = np.all((ijk >= 0) & (ijk < np.array(data.shape[:3])), axis=1)
                vals = np.zeros(points.shape[0], np.int64)
                vals[ok] = data[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
                return vals

            target = int(label_at(mid[vertex][None])[0])
            if target == 0:
                return {}
            for name, other in self.hemis.items():
                c = other.cortex if other.cortex is not None else np.ones(other.n_vertices, bool)
                m = 0.5 * (other.states["white"] + other.states["pial"])
                hit = np.flatnonzero((label_at(m) == target) & c)
                if hit.size:
                    out[name] = hit
            return out
        raise ValueError(f"depth ROI source must be disc, annot or layer, not {source!r}")

    def vertex_areas_at(self, hemi: str, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """White and pial vertex areas of ``ids`` only.

        Not cached: from the faces around ``ids`` it is cheaper than the whole
        hemisphere :meth:`vertex_areas` recomputes after every edit (137 ms on a
        150k-vertex mesh, per DEPTH redraw while moving a highlight).
        """
        from fastfuncstuff.surface.mesh import vertex_areas_at

        cached = self._areas.get(hemi)
        if cached is not None and cached[0] == self.version.get(hemi, 0):
            return cached[1][ids], cached[2][ids]
        h, topo = self.hemis[hemi], self.topology(hemi)
        return (
            vertex_areas_at(h.states["white"], topo, ids),
            vertex_areas_at(h.states["pial"], topo, ids),
        )

    def vertex_areas(self, hemi: str) -> tuple[np.ndarray, np.ndarray]:
        """White and pial vertex areas (mm^2), for equivolume depth; cached per edit."""
        from fastfuncstuff.surface.mesh import vertex_areas

        version = self.version.get(hemi, 0)
        cached = self._areas.get(hemi)
        if cached is None or cached[0] != version:
            h = self.hemis[hemi]
            faces = h.faces.astype(np.int64)
            cached = (
                version,
                vertex_areas(h.states["white"], faces, h.n_vertices),
                vertex_areas(h.states["pial"], faces, h.n_vertices),
            )
            self._areas[hemi] = cached
        return cached[1], cached[2]

    def area_change(self, hemi: str, surface: str = "pial") -> np.ndarray | None:
        """log2 of each vertex's area on ``surface`` now over its area in the file: 0 unedited.

        What editing did to the spacing, and nothing else. Against white
        instead, natural folding dominates: on a real subject pial/white
        spans -2.5..+1.8 (log2, 5-95%), and 9% of vertices -- sulcal fundi --
        sit below -2, as dark as a crushed protrusion. None when there is no
        file, or the mesh's topology has changed since it was read.
        """
        from fastfuncstuff.surface.mesh import vertex_areas

        h = self.hemis[hemi]
        path = h.paths.get(surface)
        if path is None or surface not in h.states:
            return None
        faces = h.faces.astype(np.int64)
        cached = self._file_areas.get((hemi, surface))
        if cached is None or cached[0] != str(path):
            try:
                before = h.original(surface)
            except (OSError, ValueError):
                before = None
            base = (
                vertex_areas(before, faces, h.n_vertices)
                if before is not None and before.shape == (h.n_vertices, 3)
                else None
            )
            cached = (str(path), base)
            self._file_areas[(hemi, surface)] = cached
        base = cached[1]
        if base is None:
            return None
        white, pial = self.vertex_areas(hemi)
        now = {"white": white, "pial": pial}.get(surface)
        if now is None:
            now = vertex_areas(h.states[surface], faces, h.n_vertices)
        return np.log2(np.maximum(now, 1e-6) / np.maximum(base, 1e-6))

    def publish_depth_roi(self, vertices: dict[str, np.ndarray]) -> None:
        self.depth_roi_vertices = vertices
        self.depth_roi_version += 1

    # -- topology ------------------------------------------------------------
    def _bundle(self, hemi: str):
        """This hemisphere's whole mesh bundle, loaded on first need and kept in step."""
        from fastfuncstuff.io.freesurfer import bundle_from_subject

        if hemi not in self._bundles:
            if self.subject is None:
                raise ValueError("no subject loaded")
            self._bundles[hemi] = bundle_from_subject(self.subject, self.hemis[hemi])
        self._sync_bundle(hemi)
        return self._bundles[hemi]

    def _sync_bundle(self, hemi: str) -> None:
        """Copy the live (possibly edited) positions into the bundle.

        White's displacement since the last sync goes to smoothwm as well, the
        rule saving applies to a geometric edit.
        """
        bundle, _ = self._bundles[hemi]
        h = self.hemis[hemi]
        if "surf:white" in bundle.positions and "smoothwm" in h.states:
            delta = h.states["white"] - bundle.positions["surf:white"]
            h.states["smoothwm"] = (h.states["smoothwm"] + delta).astype(np.float32)
        for name, pos in h.states.items():
            if f"surf:{name}" in bundle.positions:
                bundle.positions[f"surf:{name}"] = pos.astype(np.float64)

    def _adopt(self, hemi: str, bundle) -> None:
        """Make ``bundle`` this hemisphere's mesh in the viewer, and drop stale caches."""
        from fastfuncstuff.io.freesurfer import FlatPatch

        h = self.hemis[hemi]
        h.faces = bundle.faces.astype(np.int32)
        for name in list(h.states):
            if f"surf:{name}" in bundle.positions:
                h.states[name] = bundle.positions[f"surf:{name}"].astype(np.float32)
        for name in list(h.morph):
            if f"morph:{name}" in bundle.scalars:
                h.morph[name] = bundle.scalars[f"morph:{name}"]
        for name in list(h.patches):
            if f"patch:{name}" in bundle.positions:
                h.patches[name] = FlatPatch(
                    name,
                    bundle.positions[f"patch:{name}"].astype(np.float32),
                    bundle.masks[f"patch:{name}"],
                    bundle.masks[f"patchborder:{name}"],
                )
        if "label:cortex" in bundle.masks:
            h.cortex = bundle.masks["label:cortex"]
        for _, index in self._grids.values():
            for key in [k for k in index if k[0] == hemi]:
                del index[key]
        self._topo.pop(hemi, None)
        self._trees.pop(hemi, None)
        self._areas.pop(hemi, None)
        self._file_areas = {k: v for k, v in self._file_areas.items() if k[0] != hemi}
        self._annots = {k: v for k, v in self._annots.items() if k[0] != hemi}
        self.flags.pop(hemi, None)
        self.depth_roi_vertices.pop(hemi, None)
        # Vertex ids change with the topology: a highlight would name others.
        if self.highlight.pop(hemi, None) is not None:
            self.highlight_version += 1
        self._active = None
        self._pending = None
        self.version[hemi] = self.version.get(hemi, 0) + 1
        self.topology_version += 1

    def _topology_edit(self, hemi: str, change, entry: dict):
        from fastfuncstuff.surface.topology import MeshBundle

        if hemi in self.bare:
            raise ValueError(
                f"{hemi} was loaded from loose mesh files: topology edits need its subject "
                "(every surface and per-vertex file of the mesh changes together)"
            )
        had = hemi in self._bundles
        bundle, src = self._bundle(hemi)
        assert isinstance(bundle, MeshBundle)
        new, *rest = change(bundle)
        self._undo.append(_TopoUndo(hemi, bundle, had))  # type: ignore[arg-type]
        self._bundles[hemi] = (new, src)
        self._adopt(hemi, new)
        self.topology_changed.add(hemi)
        self.log.entries.append({"hemi": hemi, **entry, "vertices": new.n_vertices})
        return rest

    def delete_vertex(self, hemi: str, vertex: int) -> int:
        """Delete a vertex (on every surface and file); returns the one it merged into."""
        from fastfuncstuff.surface.topology import collapse_vertex

        _, kept = self._topology_edit(
            hemi,
            lambda b: collapse_vertex(b, int(vertex)),
            {"tool": "delete", "vertex": int(vertex)},
        )
        return kept

    def split_edge(self, hemi: str, a: int, b: int) -> int:
        """Insert a vertex mid-edge (on every surface and file); returns its index."""
        from fastfuncstuff.surface.topology import split_edge

        (m,) = self._topology_edit(
            hemi,
            lambda bd: split_edge(bd, int(a), int(b)),
            {"tool": "split", "edge": [int(a), int(b)]},
        )
        return m

    def neighbours(self, hemi: str, vertex: int) -> np.ndarray:
        from fastfuncstuff.surface.topology import neighbours

        return neighbours(self.hemis[hemi].faces, int(vertex))

    def longest_edge(self, hemi: str, vertex: int) -> tuple[int, int]:
        """The longest edge at ``vertex`` on white -- where a split helps most."""
        white = self.hemis[hemi].states["white"]
        nbrs = self.neighbours(hemi, vertex)
        u = int(nbrs[np.argmax(np.linalg.norm(white[nbrs] - white[int(vertex)], axis=1))])
        return int(vertex), u

    # -- editing -----------------------------------------------------------
    def grab(
        self,
        grid_affine: np.ndarray,
        view: PlaneView,
        position: int,
        shown: tuple[str, ...],
        row: float,
        col: float,
        tolerance: float,
    ) -> Grab | None:
        """The outline nearest a press, if one is within ``tolerance`` image pixels.

        The vertex taken is the nearest corner of the cut face -- in 3-D, so
        it is one the slice actually passes beside, not one a sulcus away.
        """
        click = view.image_to_points(row, col, position)
        axis = view.layout.fixed
        best: tuple[float, str, str, int] | None = None
        for hemi in self.hemis:
            for surface in shown:
                if surface not in PARTNER or self.stand_ins.get(hemi) == surface:
                    continue
                index = self._slice_index(hemi, surface, grid_affine)
                if index is None:
                    continue
                seg, faces = index.segments_with_faces(axis, float(position))
                if not len(seg):
                    continue
                img = view.points_to_image(seg)  # distances in image pixels
                d = _point_segment_distance(np.array([row, col]), img[:, 0], img[:, 1])
                k = int(np.argmin(d))
                if d[k] <= tolerance and (best is None or d[k] < best[0]):
                    corners = index.faces[faces[k]]
                    near = corners[
                        np.argmin(np.linalg.norm(index.vertices[corners] - click, axis=1))
                    ]
                    best = (float(d[k]), hemi, surface, int(near))
        if best is None:
            return None
        mm = apply_affine(grid_affine, click[None])[0]
        return Grab(best[1], best[2], best[3], (float(mm[0]), float(mm[1]), float(mm[2])))

    def begin(self, grab: Grab, sampler: VolumeSampler, params: SnapParams) -> None:
        """Start a drag: the brush is fixed here, every preview starts from here."""
        h = self.hemis[grab.hemi]
        topo = self.topology(grab.hemi)
        # A lone surface has no partner to keep its side of: its stand-in is
        # itself, and would pin every vertex in place.
        lone = self.stand_ins.get(grab.hemi) == PARTNER[grab.surface]
        partner = None if lone else h.states.get(PARTNER[grab.surface])
        edit = SurfaceEdit(
            h.states[grab.surface],
            topo,
            grab.vertex,
            sampler,
            params,
            role=grab.surface,
            partner=partner,
        )
        self._active = (grab, edit, topo.faces_of(edit.ids))
        self._pending = None

    @property
    def editing(self) -> Grab | None:
        return None if self._active is None else self._active[0]

    @property
    def editing_keys(self) -> set[tuple[str, str]] | None:
        """The (hemi, surface) pairs the active drag can move, or ``None``."""
        if self._active is None:
            return None
        hemi = self._active[0].hemi
        return {(hemi, "white"), (hemi, "pial")}

    def preview(self, drag_mm: np.ndarray) -> EditResult | None:
        """Show the active drag at ``drag_mm`` from the press, without committing."""
        if self._active is None:
            return None
        grab, edit, faces = self._active
        res = edit.update(np.asarray(drag_mm, np.float64))
        self._show(grab.hemi, grab.surface, edit, faces, res)
        self._pending = (self._key(grab, drag_mm, edit.params), res)
        return res

    def _show(
        self, hemi: str, surface: str, edit: SurfaceEdit, faces: np.ndarray, res: EditResult
    ) -> None:
        self._move(hemi, surface, res.ids, res.positions, faces)
        if edit.partner_start is not None:
            partner = PARTNER[surface]
            # Back to where the press found it, then pushed wherever this
            # update pushes it -- the pushed set changes as the drag does.
            self._move(hemi, partner, edit.ids, edit.partner_start, faces)
            self._move(hemi, partner, res.partner_ids, res.partner_positions, faces)

    def cancel(self) -> None:
        """Abandon the active drag and put everything back."""
        if self._active is None:
            return
        grab, edit, faces = self._active
        self._move(grab.hemi, grab.surface, edit.ids, edit.start, faces)
        if edit.partner_start is not None:
            self._move(grab.hemi, PARTNER[grab.surface], edit.ids, edit.partner_start, faces)
        self._active = None
        self._pending = None

    @staticmethod
    def _key(grab: Grab, drag_mm, params: SnapParams) -> tuple:
        drag = tuple(round(float(x), 6) for x in drag_mm)
        return (grab.hemi, grab.surface, grab.vertex, drag, params)

    def apply(
        self,
        grab: Grab,
        drag_mm: tuple[float, float, float],
        sampler: VolumeSampler | None,
        params: SnapParams,
    ) -> EditResult:
        """Commit an edit -- the preview already on screen, or computed afresh.

        Afresh is the replay path: the same press, drag and brush on the same
        image reproduce the same displacement, so a recorded EDIT_SURFACE
        rebuilds the surface rather than storing it.
        """
        key = self._key(grab, drag_mm, params)
        active = self._active
        if active is not None and self._pending is not None and self._pending[0] == key:
            _, edit, faces = active
            res = self._pending[1]
        else:
            self.cancel()
            if sampler is None:
                raise ValueError("an edit needs an image to snap to")
            self.begin(grab, sampler, params)
            assert self._active is not None
            _, edit, faces = self._active
            res = edit.update(np.asarray(drag_mm, np.float64))
            self._show(grab.hemi, grab.surface, edit, faces, res)
        self._commit(
            grab.hemi,
            grab.surface,
            edit,
            res,
            {"tool": "grab", "vertex": grab.vertex, "drag_mm": [float(x) for x in drag_mm]},
        )
        return res

    def _commit(self, hemi: str, surface: str, edit, res: EditResult, entry: dict) -> None:
        """Make a shown edit permanent: undo record, edited set, log."""
        moves = [(surface, edit.ids.copy(), edit.start.astype(np.float32))]
        if edit.partner_start is not None:
            moves.append((PARTNER[surface], edit.ids.copy(), edit.partner_start.astype(np.float32)))
        self._undo.append(_Undo(hemi, moves))
        for moved, ids, old in moves:
            if moved == surface or res.partner_ids.size:
                self._snapshot_before_first_edit(hemi, moved, ids, old)
        self.edited.add((hemi, surface))
        if res.partner_ids.size:
            self.edited.add((hemi, PARTNER[surface]))
        self.log.entries.append(
            {
                "hemi": hemi,
                "surface": surface,
                **entry,
                "params": edit.params.__dict__,
                "moved": int(np.count_nonzero(res.displacement)),
                "max_displacement_mm": float(np.abs(res.displacement).max(initial=0.0)),
                "pushed_partner": int(res.partner_ids.size),
            }
        )
        self.last_result = res
        self._active = None
        self._pending = None

    def stroke_seeds(
        self,
        hemi: str,
        surface: str,
        grid_affine: np.ndarray,
        axis: int,
        position: float,
        stroke_mm: np.ndarray,
    ) -> np.ndarray:
        """Vertices of the outline stretch between a stroke's two ends, on this slice.

        The stroke must start and end on the same piece of this surface's
        outline; the stretch is walked along the contour (see
        :func:`surface.geometry.contour_path`), never guessed by proximity.
        """
        from fastfuncstuff.surface.geometry import contour_path

        index = self._slice_index(hemi, surface, grid_affine)
        if index is None:
            raise ValueError(f"no {hemi} {surface} surface")
        seg, faces, edges = index.segments_with_edges(axis, float(position))
        if not len(seg):
            raise ValueError("the surface does not cross this slice")
        inv = np.linalg.inv(grid_affine)
        ends = apply_affine(inv, np.asarray(stroke_mm)[[0, -1]])
        mids = seg.mean(axis=1)
        a, b = (int(np.argmin(np.linalg.norm(mids - e, axis=1))) for e in ends)
        path = contour_path(edges, a, b)
        if path is None:
            raise ValueError("the stroke must start and end on the same outline")
        return sorted_unique(index.faces[faces[path]])

    def apply_stroke(
        self,
        hemi: str,
        surface: str,
        grid_affine: np.ndarray,
        axis: int,
        position: float,
        stroke_mm: np.ndarray,
        sampler: VolumeSampler,
        params: SnapParams,
    ) -> EditResult:
        """Redraw a stretch of outline along ``stroke_mm``; the surface around follows."""
        from fastfuncstuff.surface.edit import StrokeEdit

        self.cancel()
        stroke_mm = np.asarray(stroke_mm, np.float64)
        seeds = self.stroke_seeds(hemi, surface, grid_affine, axis, position, stroke_mm)
        h = self.hemis[hemi]
        topo = self.topology(hemi)
        edit = StrokeEdit(
            h.states[surface],
            topo,
            seeds,
            stroke_mm,
            sampler,
            params,
            role=surface,
            partner=h.states.get(PARTNER[surface]),
            # The slice: grid voxels with this axis fixed, as a normal in mm.
            plane_normal=np.linalg.inv(grid_affine)[axis, :3],
        )
        res = edit.result()
        self._show(hemi, surface, edit, topo.faces_of(edit.ids), res)
        self._commit(
            hemi,
            surface,
            edit,
            res,
            {"tool": "draw", "seeds": int(seeds.size), "stroke_points": int(stroke_mm.shape[0])},
        )
        return res

    def undo(self) -> bool:
        """Put the last committed edit back. False if there is none."""
        if not self._undo:
            return False
        entry = self._undo.pop()
        if isinstance(entry, _TopoUndo):
            if entry.had_bundle or entry.hemi in self._bundles:
                self._bundles[entry.hemi] = (entry.bundle, self._bundles[entry.hemi][1])
            self._adopt(entry.hemi, entry.bundle)
            if not any(isinstance(u, _TopoUndo) and u.hemi == entry.hemi for u in self._undo):
                self.topology_changed.discard(entry.hemi)
            self.log.entries.append({"undo": True})
            return True
        topo = self.topology(entry.hemi)
        for surface, ids, old in entry.moves:
            self._move(entry.hemi, surface, ids, old, topo.faces_of(ids))
        self.log.entries.append({"undo": True})
        return True

    def _installed_states(self) -> list[tuple[str, str]]:
        """(hemi, surface) pairs an install writes: the edited, plus smoothwm with white."""
        out = sorted(e for e in self.edited if e[0] not in self.topology_changed)
        for hemi, surface in list(out):
            if surface == "white" and "smoothwm" in self.hemis[hemi].paths:
                out.append((hemi, "smoothwm"))
        return out

    def install_plan(self, stamp: str | None = None) -> InstallPlan:
        """The originals an install would replace, and where each is backed up."""
        import time

        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")

        def backup_for(original: Path) -> Path:
            backup = original.with_name(f"{original.name}.pre-ffsedit-{stamp}")
            n = 1
            while backup.exists():
                n += 1
                backup = original.with_name(f"{original.name}.pre-ffsedit-{stamp}-{n}")
            return backup

        files = [
            (self.hemis[h].paths[s], backup_for(self.hemis[h].paths[s]))
            for h, s in self._installed_states()
        ]
        for hemi in sorted(self.topology_changed):
            for original in sorted(self._bundles[hemi][1].files.values()):
                files.append((original, backup_for(original)))
        return InstallPlan(files, stamp)

    def install(self, plan: InstallPlan | None = None) -> InstallPlan:
        """Replace the original surface files with the edits, keeping backups.

        Deliberately **not** a recorded command: a replayed script must never
        overwrite a subject's surfaces. Each original is copied to its backup
        first; the edited surface is written beside it and renamed over the
        original, so an interruption leaves either the old file or the new
        one, never half of one. Afterwards the installed surfaces are the new
        baseline -- nothing is "edited" any more and undo starts afresh.
        """
        import shutil

        if not self.edited and not self.topology_changed:
            raise ValueError("no edited surfaces to install")
        plan = plan or self.install_plan()
        geometric = self._installed_states()
        # Work out every position before touching any file: smoothwm's
        # displacement is white's current position against white's *file*.
        positions: dict[tuple[str, str], np.ndarray] = {}
        for hemi, surface in self._installed_states():
            h = self.hemis[hemi]
            if surface == "smoothwm":
                positions[(hemi, surface)] = h.original("smoothwm") + (
                    h.states["white"] - h.original("white")
                )
            else:
                positions[(hemi, surface)] = h.states[surface].copy()
        for (hemi, surface), (original, backup) in zip(
            geometric, plan.files[: len(geometric)], strict=True
        ):
            shutil.copy2(original, backup)
            tmp = original.with_name(f".{original.name}.ffsedit-tmp")
            self.hemis[hemi].save_positions(surface, tmp, positions[(hemi, surface)])
            tmp.replace(original)
            if surface in self.hemis[hemi].states:
                self.hemis[hemi].states[surface] = positions[(hemi, surface)].astype(np.float32)
                missing = self.stand_ins.get(hemi)
                if missing == PARTNER.get(surface):
                    self.hemis[hemi].states[missing] = self.hemis[hemi].states[surface]
        # A hemisphere whose topology changed: every file of its mesh, the same way.
        by_original = dict(plan.files[len(geometric) :])
        for hemi in sorted(self.topology_changed):
            from fastfuncstuff.io.freesurfer import write_bundle

            bundle, src = self._bundle(hemi)
            for key, original in sorted(src.files.items()):
                shutil.copy2(original, by_original[original])
                tmp = original.with_name(f".{original.name}.ffsedit-tmp")
                write_bundle(bundle, src, {key: tmp})
                tmp.replace(original)
        if plan.files:
            log = plan.files[0][0].with_name(f"surface_edits.installed-{plan.stamp}.json")
            installed = [[str(o), str(b)] for o, b in plan.files]
            log.write_text(
                json.dumps({"installed": installed, "edits": self.log.entries}, indent=1)
            )
        self.edited.clear()
        self.topology_changed.clear()
        self._undo.clear()
        self.log = EditLog()
        for row in self.meshes:
            if self.is_active(row):
                row.edited = False
        self.meshes_version += 1
        return plan

    def save(self, suffix: str = "ffsedit") -> list[Path]:
        """Write every edited surface as ``?h.<surface>.<suffix>`` beside its original.

        An edited white also writes ``?h.smoothwm.<suffix>`` with white's
        displacement. Copies only -- :meth:`Hemisphere.save_state` refuses the original's own
        path -- plus a JSON log of the edits that produced them.
        """
        if self.space != "native":
            raise ValueError(
                f"these surfaces are the subject placed on {self.space}, for viewing: edits "
                "are saved from the subject's own mesh (load it without a space)"
            )
        if not suffix or "/" in suffix:
            raise ValueError(f"bad suffix {suffix!r}")
        written: list[Path] = []
        for hemi in sorted(self.topology_changed):
            # Its topology changed: every surface and per-vertex file of the
            # mesh, as copies, or the subject would hold two meshes.
            from fastfuncstuff.io.freesurfer import write_bundle

            bundle, src = self._bundle(hemi)
            targets = {k: p.with_name(f"{p.name}.{suffix}") for k, p in src.files.items()}
            written += write_bundle(bundle, src, targets)
        for hemi, surface in sorted(e for e in self.edited if e[0] not in self.topology_changed):
            h = self.hemis[hemi]
            out = h.paths[surface].with_name(f"{hemi}.{surface}.{suffix}")
            h.save_state(surface, out)
            written.append(out)
            if surface == "white" and "smoothwm" in h.paths:
                # smoothwm is a smoothed white; give it white's displacement so
                # a rerun from these surfaces starts from a consistent pair.
                # Untouched vertices have zero displacement and stay
                # bit-identical, as in every other saved copy.
                moved = h.states["white"] - h.original("white")
                smooth = h.original("smoothwm") + moved
                out = h.paths["smoothwm"].with_name(f"{hemi}.smoothwm.{suffix}")
                h.save_positions("smoothwm", out, smooth)
                written.append(out)
        if written:
            log = written[0].with_name(f"surface_edits.{suffix}.json")
            log.write_text(json.dumps(self.log.entries, indent=1))
            written.append(log)
        return written

    # -- the mesh list ---------------------------------------------------------
    def _init_meshes(self) -> None:
        self.meshes = []
        self._mesh_count = 0
        self._loaded_count = 0
        for hemi, h in self.hemis.items():
            for kind in KINDS:
                if self.stand_ins.get(hemi) == kind:
                    continue
                path = h.paths.get(kind)
                self.meshes.append(
                    MeshEntry(
                        key=self._mint_mesh(),
                        hemi=hemi,
                        kind=kind,
                        name=path.name if path else f"{hemi}.{kind}",
                        path=path,
                        positions=None,
                        faces=h.faces,
                        rgb=OUTLINE_RGB[kind],
                    )
                )
        self.meshes_version += 1

    def _mint_mesh(self) -> str:
        self._mesh_count += 1
        return f"m{self._mesh_count}"

    def mesh(self, key: str) -> MeshEntry:
        for row in self.meshes:
            if row.key == key:
                return row
        raise KeyError(f"no mesh {key!r}")

    def active_mesh(self, hemi: str, kind: str) -> MeshEntry | None:
        """The row in use for ``hemi``'s ``kind``: the top-most of them.

        None while that kind is a stand-in: any row of it is then a mesh
        that could not fill the gap, and only a comparison.
        """
        if self.stand_ins.get(hemi) == kind:
            return None
        for row in self.meshes:
            if row.hemi == hemi and row.kind == kind:
                return row
        return None

    def is_active(self, row: MeshEntry) -> bool:
        return self.active_mesh(row.hemi, row.kind) is row

    def mesh_positions(self, row: MeshEntry) -> np.ndarray:
        if self.is_active(row):
            return self.hemis[row.hemi].states[row.kind]
        assert row.positions is not None
        return row.positions

    def mesh_faces(self, row: MeshEntry) -> np.ndarray:
        return self.hemis[row.hemi].faces if self.is_active(row) else row.faces

    def _snapshot_before_first_edit(
        self, hemi: str, surface: str, ids: np.ndarray, old: np.ndarray
    ) -> None:
        """On the first edit of a surface in use, keep it as it was, as a row below.

        The edit has already moved the vertices (the preview did), so the
        snapshot is the current array with the moved ones put back.
        """
        if surface not in KINDS or (hemi, surface) in self.edited:
            return
        current = self.active_mesh(hemi, surface)
        if current is None:
            return
        before = self.hemis[hemi].states[surface].copy()
        before[ids] = old
        current.edited = True
        row = MeshEntry(
            key=self._mint_mesh(),
            hemi=hemi,
            kind=surface,
            name=f"{current.name} (before edits)",
            path=current.path,
            positions=before,
            faces=self.hemis[hemi].faces,
            rgb=tuple(0.55 * c for c in current.rgb),  # type: ignore[arg-type]
            shown=False,
        )
        self.meshes.insert(self.meshes.index(current) + 1, row)
        self.meshes_version += 1

    def load_mesh(self, path: str | Path, hemi: str, kind: str) -> MeshEntry:
        """Read a surface file into the list.

        Normally last: shown, not in use. A hemisphere not loaded yet is made
        from the file, which is then in use; and a file that is the kind a
        loose hemisphere is missing (the same mesh) fills the gap, in use.
        """
        from fastfuncstuff.io.freesurfer import read_scanner_surface

        if kind not in KINDS:
            raise ValueError(f"a mesh is one of {', '.join(KINDS)}, not {kind!r}")
        if hemi not in ("lh", "rh"):
            raise ValueError(f"a hemisphere is lh or rh, not {hemi!r}")
        path = Path(path)
        if hemi not in self.hemis:
            return self._bare_hemisphere(path, hemi, kind)
        positions, faces = read_scanner_surface(path)
        row = MeshEntry(
            key=self._mint_mesh(),
            hemi=hemi,
            kind=kind,
            name=path.name,
            path=path,
            positions=positions,
            faces=faces,
            rgb=COMPARE_RGB[self._loaded_count % len(COMPARE_RGB)],
        )
        self._loaded_count += 1
        self.meshes.append(row)
        self.meshes_version += 1
        if self.stand_ins.get(hemi) == kind:
            self._fill(row, strict=False)
        return row

    def _bare_hemisphere(self, path: Path, hemi: str, kind: str) -> MeshEntry:
        from fastfuncstuff.io.freesurfer import hemisphere_from_file

        h = hemisphere_from_file(path, hemi, kind)
        missing = PARTNER[kind]
        h.states[missing] = h.states[kind]
        self.hemis[hemi] = h
        self.bare.add(hemi)
        self.stand_ins[hemi] = missing
        self.version[hemi] = self.version.get(hemi, 0) + 1
        row = MeshEntry(
            key=self._mint_mesh(),
            hemi=hemi,
            kind=kind,
            name=path.name,
            path=path,
            positions=None,
            faces=h.faces,
            rgb=OUTLINE_RGB[kind],
        )
        self.meshes.append(row)
        self.meshes_version += 1
        return row

    def _fill(self, row: MeshEntry, strict: bool) -> bool:
        """Put ``row`` in use as the kind its loose hemisphere stands in for.

        Moved above any other row of its hemi and kind, or the top-most rule
        would hand the slot to an earlier mesh that could not fill it.
        ``strict`` raises when it is another mesh; otherwise it stays a
        comparison.
        """
        h = self.hemis[row.hemi]
        assert row.positions is not None
        if row.positions.shape != (h.n_vertices, 3) or not np.array_equal(row.faces, h.faces):
            if strict:
                raise ValueError(
                    f"{row.name} is not the same mesh as the {row.hemi} surface in use "
                    f"({row.positions.shape[0]:,} vs {h.n_vertices:,} vertices): "
                    "it can be shown, not used"
                )
            return False
        self.cancel()
        h.states[row.kind] = np.ascontiguousarray(row.positions, np.float32)
        if row.path is not None:
            h.paths[row.kind] = row.path
        del self.stand_ins[row.hemi]
        row.positions = None
        row.faces = h.faces
        self.meshes.remove(row)
        first = next(
            (i for i, r in enumerate(self.meshes) if r.hemi == row.hemi and r.kind == row.kind),
            len(self.meshes),
        )
        self.meshes.insert(first, row)
        self._drop_index(row.hemi, row.kind)
        self._drop_index(row.hemi, f"mesh:{row.key}")
        self.version[row.hemi] = self.version.get(row.hemi, 0) + 1
        self.meshes_version += 1
        return True

    def use_mesh(self, key: str) -> MeshEntry:
        """Put a row in use for its hemi and kind: it moves above the one that was.

        The arrays swap rather than copy -- the row that was in use keeps its
        own vertices as a comparison. Undo for that hemisphere is cleared: its
        records name vertices of the array that just stopped being in use.
        """
        row = self.mesh(key)
        current = self.active_mesh(row.hemi, row.kind)
        if current is None and self.stand_ins.get(row.hemi) == row.kind:
            self._fill(row, strict=True)
            return row
        if current is row or current is None:
            return row
        h = self.hemis[row.hemi]
        assert row.positions is not None
        if row.positions.shape != (h.n_vertices, 3) or not np.array_equal(row.faces, h.faces):
            raise ValueError(
                f"{row.name} is not the same mesh as {current.name} "
                f"({row.positions.shape[0]:,} vs {h.n_vertices:,} vertices): "
                "it can be shown, not used"
            )
        self.cancel()
        current.positions, current.faces = h.states[row.kind], h.faces
        h.states[row.kind] = np.ascontiguousarray(row.positions, np.float32)
        missing = self.stand_ins.get(row.hemi)
        if missing is not None:
            h.states[missing] = h.states[row.kind]
        row.positions = None
        self.meshes.remove(row)
        self.meshes.insert(self.meshes.index(current), row)
        for surface in (row.kind, f"mesh:{row.key}", f"mesh:{current.key}"):
            self._drop_index(row.hemi, surface)
        self.version[row.hemi] = self.version.get(row.hemi, 0) + 1
        self._undo = [u for u in self._undo if u.hemi != row.hemi]
        # "Edited" means "differs from the file a save or install replaces".
        path = h.paths.get(row.kind)
        same = path is not None and np.array_equal(h.states[row.kind], h.original(row.kind))
        if same:
            self.edited.discard((row.hemi, row.kind))
        else:
            self.edited.add((row.hemi, row.kind))
        self.meshes_version += 1
        return row

    def remove_mesh(self, key: str) -> None:
        row = self.mesh(key)
        if self.is_active(row):
            raise ValueError(f"{row.name} is in use: use another {row.hemi} {row.kind} first")
        self.meshes.remove(row)
        self._drop_index(row.hemi, f"mesh:{row.key}")
        self.meshes_version += 1

    def set_mesh(
        self,
        key: str,
        *,
        shown: bool | None = None,
        rgb: tuple[float, float, float] | None = None,
        hemi: str | None = None,
        kind: str | None = None,
    ) -> MeshEntry:
        """Show/hide, recolour or relabel a row.

        Relabelling is refused for a row in use (it would leave its hemi or
        kind with none), and a relabelled row goes to the bottom: anywhere
        else it could land above its new group's row and silently take over.
        """
        row = self.mesh(key)
        if shown is not None:
            row.shown = bool(shown)
        if rgb is not None:
            row.rgb = tuple(float(np.clip(c, 0.0, 1.0)) for c in rgb)  # type: ignore[assignment]
        if (hemi is not None and hemi != row.hemi) or (kind is not None and kind != row.kind):
            if self.is_active(row):
                raise ValueError(f"{row.name} is in use: relabel a comparison mesh instead")
            if hemi is not None and hemi not in self.hemis:
                raise ValueError(f"no {hemi} hemisphere loaded")
            if kind is not None and kind not in KINDS:
                raise ValueError(f"a mesh is one of {', '.join(KINDS)}, not {kind!r}")
            self._drop_index(row.hemi, f"mesh:{row.key}")
            row.hemi = hemi or row.hemi
            row.kind = kind or row.kind
            self.meshes.remove(row)
            self.meshes.append(row)
        self.meshes_version += 1
        return row

    def _protected(self) -> set[Path]:
        """The subject's own surface files: replaced only by install, never by a save."""
        return {p.resolve() for h in self.hemis.values() for p in h.paths.values()}

    def save_mesh(self, key: str, path: str | Path, overwrite: bool = False) -> Path:
        """Write one row as a surface file, a copy of the file it came from."""
        from fastfuncstuff.io.freesurfer import write_positions_like

        row = self.mesh(key)
        path = Path(path)
        if path.resolve() in self._protected():
            raise ValueError(
                f"{path.name} is one of the subject's surfaces: install replaces those"
            )
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists")
        positions = self.mesh_positions(row)
        h = self.hemis[row.hemi]
        template = row.path if row.path is not None else h.paths[row.kind]
        write_positions_like(path, template, positions)
        return path

    def backup(self, stamp: str | None = None) -> list[Path]:
        """Every mesh in use, as ``?h.<kind>.bak-<stamp>`` beside its file, plus the edit log.

        Deliberately not a command: it is a safety net, and a replayed script
        writing backups of its own would only be clutter.
        """
        import time

        from fastfuncstuff.io.freesurfer import write_positions_like

        stamp = stamp or time.strftime("%Y%m%d-%H%M%S")
        written: list[Path] = []
        for row in self.meshes:
            if not self.is_active(row) or row.hemi in self.topology_changed:
                continue
            h = self.hemis[row.hemi]
            template = h.paths[row.kind]
            out = template.with_name(f"{row.hemi}.{row.kind}.bak-{stamp}")
            write_positions_like(out, template, h.states[row.kind], h.tkr_to_scanner)
            written.append(out)
        if written:
            log = written[0].with_name(f"surface_edits.bak-{stamp}.json")
            log.write_text(json.dumps(self.log.entries, indent=1))
            written.append(log)
        return written


@dataclass(frozen=True)
class InstallPlan:
    """What :meth:`SurfaceStore.install` would do: (original, backup) per file."""

    files: list[tuple[Path, Path]]
    stamp: str


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from ``p`` (2,) to each segment ``a[i]-b[i]`` (N, 2)."""
    ab = b - a
    t = np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
    closest = a + np.clip(t, 0.0, 1.0)[:, None] * ab
    return np.linalg.norm(closest - p, axis=1)


__all__ = ["ANATOMICAL", "OUTLINE_RGB", "PARTNER", "Grab", "InstallPlan", "Outline", "SurfaceStore"]
