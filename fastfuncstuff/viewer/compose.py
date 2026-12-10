"""Turning session state into pixels.

Kept out of the UI so a pane image can be produced, tested and saved with no
window open -- which is also what makes screenshots and montages fall out of the
same code path the screen uses, rather than a parallel one that drifts.

The whole composition measures well under a millisecond for three planes, so
nothing here caches rendered output. Only the two things that would be wasteful
to rebuild per frame are cached: colour LUTs and the on-device copy of the
currently displayed sub-brick.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from fastfuncstuff.viewer.colormap import (
    apply_colormap,
    apply_label_colors,
    build_lut,
    composite,
    label_edges,
    suprathreshold_edges,
    threshold_alpha,
    to_rgba8,
)
from fastfuncstuff.viewer.layers import Layer, SignMode
from fastfuncstuff.viewer.slicing import (
    PlaneView,
    extract_plane,
    plane_coverage,
    plane_layout,
    plane_shape,
)
from fastfuncstuff.viewer.state import DisplayGrid, Plane, ViewerState

#: Colour drawn around suprathreshold voxels in boxed mode. Near-white reads
#: against every scale in the palette, warm or cool.
BOX_RGB = (0.96, 0.96, 0.92)

_LUT_CACHE: dict[tuple[str, str, int, bool], Tensor] = {}


def cached_lut(
    name: str, device: torch.device, size: int = 256, *, reverse: bool = False
) -> Tensor:
    key = (name, str(device), size, reverse)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        lut = build_lut(name, size, device=device, reverse=reverse)
        _LUT_CACHE[key] = lut
    return lut


@dataclass(frozen=True)
class PaneImage:
    """One rendered plane, ready to blit."""

    rgba: Tensor  # (H, W, 4) uint8
    plane: Plane
    position: int

    @property
    def size(self) -> tuple[int, int]:
        return (int(self.rgba.shape[0]), int(self.rgba.shape[1]))


def plane_position(state: ViewerState, plane: Plane) -> int:
    """Where the crosshair puts this plane."""
    if state.grid is None:
        return 0
    return int(state.crosshair[plane_layout(state.grid.affine, plane).fixed])


def _layer_alpha(layer: Layer, values: Tensor, stat: Tensor) -> tuple[Tensor, Tensor | None]:
    """Opacity for one layer, plus its boxed edge mask when enabled."""
    alpha = threshold_alpha(stat, layer.threshold, mode=layer.alpha_mode, sign_mode=layer.sign_mode)
    alpha = alpha * float(layer.opacity)
    edges = None
    if layer.boxed and layer.threshold > 0.0:
        edges = suprathreshold_edges(stat, layer.threshold, sign_mode=layer.sign_mode)
    return alpha, edges


def _voxel_mm(affine: np.ndarray) -> float:
    return float(abs(np.linalg.det(np.asarray(affine, dtype=float)[:3, :3])) ** (1.0 / 3.0))


def edge_colors(values: Tensor, inside: Tensor, sigma: float) -> tuple[Tensor, Tensor]:
    """A plane drawn as its thin edges: ``(H, W, 3)`` colour and ``(H, W)`` alpha.

    The same detector and colour ramp as the warp movies' edge overlay, so an
    edge on screen and an edge in a QC movie mean the same thing. Found in 2-D on
    the displayed plane: a 3-D edge map cut by a slice shows filled patches
    wherever a surface runs parallel to the cut.

    ``sigma`` is in display pixels. ``inside`` marks where the layer has data;
    the step from data to the zero outside its field of view is an edge of the
    sampling, not of the anatomy, and is dropped.
    """
    from fastfuncstuff.processing.edges import edge_map
    from fastfuncstuff.viz.compose import _EDGE_RAMP

    rgb = torch.zeros((*values.shape, 3), dtype=values.dtype, device=values.device)
    alpha = torch.zeros_like(values)
    if min(values.shape) < 3:
        return rgb, alpha
    strength = edge_map(values, sigma=sigma, threshold=0.1)
    if not bool(inside.all()):
        reach = int(np.ceil(2.0 * sigma)) + 1
        outside = (~inside).to(values.dtype)[None, None]
        near = F.max_pool2d(outside, 2 * reach + 1, stride=1, padding=reach)[0, 0] > 0
        strength = torch.where(near, torch.zeros_like(strength), strength)
    kept = strength[strength > 0]
    if kept.numel() == 0:
        return rgb, alpha
    # Saturate at the 33rd percentile of the kept edges, as AFNI's edge QC does:
    # most edges draw at full colour and only the weakest third fade to red.
    vmax = torch.quantile(kept, 0.33).clamp_min(torch.finfo(values.dtype).tiny)
    ramp = torch.as_tensor(_EDGE_RAMP, dtype=values.dtype, device=values.device)
    t = (strength / vmax).clamp(0.0, 1.0) * (len(ramp) - 1)
    lo = t.floor().long()
    hi = (lo + 1).clamp(max=len(ramp) - 1)
    frac = (t - lo.to(t.dtype)).unsqueeze(-1)
    rgb = ramp[lo] * (1.0 - frac) + ramp[hi] * frac
    return rgb, (strength > 0).to(values.dtype)


#: The viewer's words for resampling, and what ``grid_sample`` calls them.
#: "linear" rather than "bilinear" in the interface, because the sampling is
#: three-dimensional and the ``bi`` is an artefact of torch's 2-D naming.
_GRID_SAMPLE = {"nearest": "nearest", "linear": "bilinear", "cubic": "cubic"}


#: How a slab projection reduces its slices; see :func:`slab_reduce`.
SLAB_MODES = ("mip", "minip", "mean")


def slab_positions(grid: DisplayGrid, plane: Plane, pos: int, slab_mm: float) -> list[int]:
    """The display slices a slab ``slab_mm`` thick centred on ``pos`` covers."""
    axis = plane_layout(grid.frame, plane).fixed
    step = float(np.linalg.norm(np.asarray(grid.affine, float)[:3, axis])) or 1.0
    # Floor, so the slab never reaches past the thickness asked for (round()
    # rounds 2.5 to 2 and 3.5 to 4).
    half = int(np.floor(0.5 * float(slab_mm) / step + 1e-9))
    lo, hi = max(0, pos - half), min(grid.shape[axis] - 1, pos + half)
    return list(range(lo, hi + 1))


def slab_reduce(
    values: Tensor, stat: Tensor, mode: str, sign_mode: SignMode
) -> tuple[Tensor, Tensor]:
    """``(S, H, W)`` slices of a layer and its threshold statistic, reduced to one.

    ``mip`` and ``minip`` choose one slice per pixel by the statistic -- read
    through the layer's sign, so a positive-only map projects its peaks -- and
    take the value *and* the statistic from that slice, so the colour drawn is
    the voxel that passed the cut. ``mean`` averages both, ignoring NaN.
    """
    if mode == "mean":
        return values.nanmean(dim=0), stat.nanmean(dim=0)
    if sign_mode == SignMode.POS:
        score = stat.clone()
    elif sign_mode == SignMode.NEG:
        score = -stat
    else:
        score = stat.abs()
    if mode == "minip":
        # Zero and NaN are "no data", not the smallest value.
        score = torch.where((stat == 0) | stat.isnan(), torch.full_like(score, float("inf")), score)
        pick = score.argmin(dim=0, keepdim=True)
    else:
        score = torch.nan_to_num(score, nan=float("-inf"))
        pick = score.argmax(dim=0, keepdim=True)
    return values.gather(0, pick)[0], stat.gather(0, pick)[0]


def render_plane(
    session,
    plane: Plane,
    *,
    position: int | None = None,
    solo_key: str | None = None,
    view: PlaneView | None = None,
    grid: DisplayGrid | None = None,
    slab: tuple[float, str] | None = None,
) -> PaneImage | None:
    """Composite every visible layer for one display plane.

    With ``solo_key`` only that layer is drawn, and its visibility flag is
    ignored -- soloing a hidden layer that then stays hidden would make the
    flip-between-two gesture fail silently on every other press.

    Returns ``None`` when there is nothing to draw, so callers can distinguish
    an empty session from a black image.
    """
    state: ViewerState = session.state
    grid = grid or state.grid
    if grid is None:
        return None
    if solo_key is not None:
        only = state.layers.find(solo_key)
        visible = [only] if only is not None else []
    else:
        visible = state.layers.visible_layers()
    if not visible:
        return None

    layout = plane_layout(grid.frame, plane)
    pos = plane_position(state, plane) if position is None else position
    pos = max(0, min(pos, grid.shape[layout.fixed] - 1))

    stacked: list[tuple[Tensor, Tensor]] = []
    box_overlays: list[Tensor] = []
    slab_mm, slab_mode = slab if slab is not None else (0.0, "mip")
    slab_at = slab_positions(grid, plane, pos, slab_mm) if slab_mm > 0 else [pos]
    base_key = state.layers.layers[0].key if len(state.layers) else None

    for layer in visible:
        if layer.colour:
            # Colour is made from the channels by the RGB mode's fit, not
            # looked up from a scale.
            source = session.colour_sources.get(layer.key)
            if source is None:
                continue
            rgb, alpha = source.render(
                layer,
                grid,
                plane,
                pos,
                session.layer_time(layer),
                view=view,
                mode=_GRID_SAMPLE[session.resample_mode(layer)],
            )
            stacked.append((rgb, alpha))
            continue
        volume = session.display_volume(layer.key)
        if volume is None:
            continue
        # Display only: how the voxels are painted into the grid, never what
        # they are. session.resample_mode is the single place that is decided.
        how = _GRID_SAMPLE[session.resample_mode(layer)]
        outline = layer.edges and layer.roi
        if layer.edges and not outline:
            # Edges of a nearest-sampled coarse layer would trace the voxel
            # staircase rather than the anatomy.
            how = "bilinear"
        # A NaN is "no value here", and interpolating one spreads it over every
        # neighbour it touches; see slicing.sample_volume.
        repair = session.display_has_nan(layer.key)
        values = extract_plane(
            volume, grid, layer.affine, plane, pos, view=view, mode=how, repair_nan=repair
        )

        if outline:
            # An ROI's edges keep each region's colour: borders compared with a map
            # underneath must still say which region they belong to.
            palette = session.roi_palette(layer.key, values.device)
            if palette is not None:
                rgb, _ = apply_label_colors(values, palette)
                border = label_edges(values)
                inside = plane_coverage(
                    layer.shape, grid, layer.affine, plane, pos, view=view, device=values.device
                )
                if not bool(inside.all()):
                    # The step to the zero outside the layer's field of view is no border.
                    out = (~inside).to(values.dtype)[None, None]
                    border &= F.max_pool2d(out, 3, stride=1, padding=1)[0, 0] == 0
                stacked.append((rgb, border.to(rgb.dtype) * float(layer.opacity)))
                continue
        if layer.edges:
            inside = plane_coverage(
                layer.shape, grid, layer.affine, plane, pos, view=view, device=values.device
            )
            # One native voxel of smoothing, however far the grid magnifies it.
            sigma = max(1.0, _voxel_mm(layer.affine) / max(_voxel_mm(grid.affine), 1e-6))
            rgb, alpha = edge_colors(values, inside, sigma)
            stacked.append((rgb, alpha * float(layer.opacity)))
            continue

        # The threshold statistic may live in a different sub-brick than the one
        # being displayed -- that is the normal case for a stats dataset, where
        # you colour by effect size and threshold on a t.
        if layer.threshold_index is None:
            stat = values
        else:
            stat_vol = session.display_volume(layer.key, index=layer.threshold_index)
            stat = (
                values
                if stat_vol is None
                else extract_plane(
                    stat_vol,
                    grid,
                    layer.affine,
                    plane,
                    pos,
                    view=view,
                    mode=how,
                    repair_nan=session.display_has_nan(layer.key, index=layer.threshold_index),
                )
            )

        keep = session.display_mask(layer.key)
        projected = len(slab_at) > 1 and layer.key != base_key and not layer.roi and not layer.edges
        if projected:
            values, stat = _project_slab(
                session, layer, volume, grid, plane, slab_at, view, how, keep, slab_mode
            )
            keep = None  # applied slice by slice, before the reduction

        # A label layer is coloured by identity rather than by magnitude, and
        # nothing about a range, a threshold or an alpha ramp applies to it --
        # "half of region 12" is not a thing. Boxed, though, means something
        # better here than it does on a stat map: the borders between regions.
        palette = session.roi_palette(layer.key, values.device) if layer.roi else None
        if palette is not None:
            rgb, alpha = apply_label_colors(values, palette)
            stacked.append((rgb, alpha * float(layer.opacity)))
            if layer.boxed:
                box_overlays.append(label_edges(values))
            continue

        lo = layer.range_lo if layer.range_lo is not None else 0.0
        hi = layer.range_hi if layer.range_hi is not None else 1.0
        rgb = apply_colormap(
            values,
            lut=cached_lut(layer.colormap, values.device, reverse=layer.colormap_reversed),
            lo=float(lo),
            hi=float(hi),
            sign_mode=layer.sign_mode,
            n_panes=layer.n_panes,
        )
        # Zero the stat as well as the alpha: boxed edges are traced on the
        # stat, and a cluster cut by the mask should be outlined where it is cut.
        if keep is not None:
            inside = extract_plane(keep, grid, layer.affine, plane, pos, view=view, mode="nearest")
            inside = inside > 0.5
            stat = torch.where(inside, stat, torch.zeros_like(stat))
        alpha, edges = _layer_alpha(layer, values, stat)
        if keep is not None:
            alpha = alpha * inside
        stacked.append((rgb, alpha))
        if edges is not None:
            box_overlays.append(edges)

    if not stacked:
        return None

    rgb = composite(stacked)

    # Boxes go on last so an outline is never hidden by a layer above it.
    for edges in box_overlays:
        box = torch.tensor(BOX_RGB, dtype=rgb.dtype, device=rgb.device)
        rgb = torch.where(edges.unsqueeze(-1), box, rgb)

    return PaneImage(rgba=to_rgba8(rgb), plane=plane, position=pos)


def _project_slab(
    session, layer, volume, grid, plane, positions, view, how, keep, mode
) -> tuple[Tensor, Tensor]:
    """A layer's value and threshold planes across a slab, reduced by ``mode``."""
    repair = session.display_has_nan(layer.key)
    stat_vol = (
        None
        if layer.threshold_index is None
        else session.display_volume(layer.key, index=layer.threshold_index)
    )
    vals, stats = [], []
    for p in positions:
        v = extract_plane(
            volume, grid, layer.affine, plane, p, view=view, mode=how, repair_nan=repair
        )
        s = (
            v
            if stat_vol is None
            else extract_plane(stat_vol, grid, layer.affine, plane, p, view=view, mode=how)
        )
        if keep is not None:
            inside = extract_plane(keep, grid, layer.affine, plane, p, view=view, mode="nearest")
            s = torch.where(inside > 0.5, s, torch.zeros_like(s))
        vals.append(v)
        stats.append(s)
    return slab_reduce(torch.stack(vals), torch.stack(stats), mode, layer.sign_mode)


def tilt_matrix(viewport) -> np.ndarray:
    return np.asarray(getattr(viewport, "tilt", None) or np.eye(3).ravel(), float).reshape(3, 3)


def section_tilt(
    tilt: np.ndarray, plane_normal: np.ndarray, sheet_normal: np.ndarray
) -> np.ndarray:
    """The tilt, composed onto ``tilt``, that makes a slice cut the cortex square-on.

    ``plane_normal`` is the slice's normal before any tilt, ``sheet_normal``
    the cortex's. A square cut is a plane that *contains* the sheet normal --
    then the ribbon shows its true thickness instead of a smear, and an edit
    moves the outline the way the surface moves. Of all such planes, the one
    nearest the slice already shown: its normal is the current one with the
    sheet-normal part taken out, so the picture turns as little as possible.
    Returns ``tilt`` unchanged when the slice already lies in the sheet (no
    single nearest plane) or already cuts it square-on.
    """
    r = np.asarray(tilt, float).reshape(3, 3)
    a = r @ (np.asarray(plane_normal, float) / np.linalg.norm(plane_normal))
    n = np.asarray(sheet_normal, float) / np.linalg.norm(sheet_normal)
    target = a - (a @ n) * n
    if np.linalg.norm(target) < 0.05:
        return r
    target /= np.linalg.norm(target)
    axis = np.cross(a, target)
    s, c = float(np.linalg.norm(axis)), float(a @ target)
    if s < 1e-9:
        return r
    k = axis / s
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    turn = np.eye(3) + s * kx + (1 - c) * kx @ kx
    return turn @ r


def view_grid(state: ViewerState, viewport) -> DisplayGrid | None:
    """The grid a window samples through: the display grid, tilted for an oblique window.

    The tilt turns the grid about the crosshair, which therefore keeps its
    voxel index in both -- so slice position, the crosshair's place in the
    pane, and every caller of ``plane_view`` agree without knowing about the
    tilt. Layout (which axis, which way) stays the untilted grid's.
    """
    grid = state.grid
    if grid is None or viewport is None:
        return grid
    r = tilt_matrix(viewport)
    if np.allclose(r, np.eye(3)):
        return grid
    c = np.asarray(grid.ijk_to_mm(tuple(float(v) for v in state.crosshair)))
    turn = np.eye(4)
    turn[:3, :3] = r
    turn[:3, 3] = c - r @ c
    return DisplayGrid(grid.shape, turn @ grid.affine, layout_affine=grid.affine)


def plane_view(state: ViewerState, viewport) -> PlaneView | None:
    """The crop-and-magnify a viewport asks for, or ``None`` for the whole plane.

    One function so the renderer, the crosshair and the hit test all read the
    viewport the same way. Four separate readings is the shape of the bug the
    flip arithmetic already taught us about.
    """
    if state.grid is None:
        return None
    return PlaneView(
        layout=plane_layout(state.grid.affine, viewport.plane),
        shape=state.grid.shape,
        zoom=float(viewport.zoom),
        pan=(float(viewport.pan[0]), float(viewport.pan[1])),
    )


def tile_layers(state) -> list:
    """The images a tiled window shows, one per tile: every visible layer, in
    stack order. Hiding a layer takes its tile away."""
    return [ly for ly in state.layers.layers if ly.visible]


def render_viewport(session, viewport, solo_key: str | None = None) -> PaneImage | None:
    """Render what one image window shows.

    The window's own settings -- which plane, and whether it is soloed -- are
    read here rather than by the widget, so a screenshot and the screen come
    from the same call. ``solo_key`` draws that layer alone whatever the window's
    solo says: one tile of a tiled window.
    """
    solo = solo_key
    if solo is None and viewport.solo:
        layer = session.state.selected_layer()
        solo = layer.key if layer is not None else None
        if solo is None:
            return None
    # An unlocked window stays on the slice it was parked on; a locked one has
    # no slice of its own and takes the crosshair's.
    position = None if viewport.locked else viewport.position
    return render_plane(
        session,
        viewport.plane,
        position=position,
        solo_key=solo,
        view=plane_view(session.state, viewport),
        grid=view_grid(session.state, viewport),
        slab=(float(viewport.slab_mm), str(viewport.slab_mode)) if viewport.slab_mm > 0 else None,
    )


def render_all(session) -> dict[Plane, PaneImage]:
    """Every plane at the current crosshair."""
    out: dict[Plane, PaneImage] = {}
    for plane in Plane:
        img = render_plane(session, plane)
        if img is not None:
            out[plane] = img
    return out


def empty_pane(
    state: ViewerState, plane: Plane, *, device: torch.device | None = None
) -> PaneImage:
    """A black pane of the right size, for when a layer is not resident yet."""
    if state.grid is None:
        shape = (1, 1)
    else:
        shape = plane_shape(state.grid, plane)
    rgba = torch.zeros((*shape, 4), dtype=torch.uint8, device=device)
    rgba[..., 3] = 255
    return PaneImage(rgba=rgba, plane=plane, position=0)


__all__ = [
    "BOX_RGB",
    "PaneImage",
    "cached_lut",
    "edge_colors",
    "empty_pane",
    "plane_position",
    "plane_view",
    "section_tilt",
    "tilt_matrix",
    "view_grid",
    "render_all",
    "tile_layers",
    "render_plane",
    "render_viewport",
]
