"""What ``ffs_util_surfplot`` draws: per-vertex data found, thresholded and coloured.

The steps between files on disk and :func:`surface.render.render_figure`, kept out
of the CLI so autoproc's QC and scripts make the same figure:

* :func:`load_inputs` -- a ``.func.gii``/``.shape.gii`` (its ``.lh``/``.rh`` partner
  found beside it) is bound to its mesh by vertex index and used as is; a volume is
  sampled onto the subject's own surfaces at the requested depths.
* :func:`load_hemispheres` -- the subject's surfaces on the data's mesh: native, or a
  template (onavg-ico64) the subject is carried onto through ``?h.sphere.reg``.
* :func:`keep_mask` -- threshold (value, p, sidedness) and cluster-size survival,
  AFNI's split between the brick that colours and the brick that thresholds.
* :func:`colour_scale` -- signed data on a symmetric hue-step scale, non-negative
  data on a sequential one, unless told otherwise.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "HemiData",
    "auto_brick",
    "build_scenes",
    "colour_scale",
    "find_flat_patch",
    "keep_mask",
    "load_borders",
    "load_hemispheres",
    "load_inputs",
    "pick_brick",
]


@dataclass
class HemiData:
    """One hemisphere's per-vertex data: sub-bricks, their labels and stat codes."""

    hemi: str
    values: np.ndarray  # (V, K)
    labels: list[str]
    source: str
    stat: dict[int, tuple[int, tuple[float, ...]]] = field(default_factory=dict)
    tables: dict[str, dict] = field(default_factory=dict)  # SurfClustSim, by sidedness
    meta: dict[str, str] = field(default_factory=dict)


def _is_volume(path: str) -> bool:
    return path.lower().endswith((".nii", ".nii.gz", ".nii.zst"))


def load_surface_inputs(paths: list[str], hemis: list[str]) -> dict[str, HemiData]:
    """Surface files by hemisphere; one listed hemisphere's partner is found beside it."""
    from fastfuncstuff.processing.ribbon_sample import hemisphere_of, hemisphere_partner
    from fastfuncstuff.surface.statmap import load_surface_data

    found: dict[str, str] = {}
    for path in paths:
        got = hemisphere_of(path)
        if got is None:
            raise ValueError(f"{path}: the file name says neither lh nor rh")
        if got[0] in found:
            raise ValueError(f"two {got[0]} inputs: {found[got[0]]} and {path}")
        found[got[0]] = path
    if len(found) == 1:
        (only,) = found.values()
        for h in hemis:
            partner = hemisphere_partner(only, h)
            if h not in found and Path(partner).is_file():
                found[h] = partner
    out = {}
    for h in hemis:
        if h not in found:
            continue
        d = load_surface_data(found[h])
        out[h] = HemiData(h, d.values, d.labels, found[h], d.stat, d.tables, d.meta)
    if not out:
        raise ValueError(f"no {' or '.join(hemis)} data among {', '.join(paths)}")
    return out


def sample_volume_input(path: str, hemispheres: dict, depths, device=None) -> dict[str, HemiData]:
    """A volume (every sub-brick) read at ``depths`` (0 white .. 1 pial, equivolume)
    between each hemisphere's white and pial, averaged over depths.

    The volume must already be in register with the subject's anatomy: the reads are
    at the surfaces' own scanner coordinates, no transform applied.
    """
    from fastfuncstuff.io.afni import load_nifti
    from fastfuncstuff.io.headers import read_brick_labels, read_brick_stataux
    from fastfuncstuff.surface.mesh import vertex_areas
    from fastfuncstuff.surface.profiles import sample_depths

    image = load_nifti(path)
    data = np.asarray(image.dataobj, np.float32)
    data = data.reshape((*data.shape[:3], -1))
    labels = read_brick_labels(image)
    if len(labels) != data.shape[-1] or not all(labels):
        labels = [f"#{k}" for k in range(data.shape[-1])]
    stat = read_brick_stataux(image)
    frac = np.atleast_1d(np.asarray(depths, np.float64))
    out = {}
    for h, hemi in hemispheres.items():
        w, p = hemi.states["white"], hemi.states["pial"]
        reads = sample_depths(
            w,
            p,
            data,
            image.affine,
            frac,
            white_area=vertex_areas(w, hemi.faces),
            pial_area=vertex_areas(p, hemi.faces),
            device=device,
        )  # (V, depths, K)
        out[h] = HemiData(h, reads.mean(axis=1), list(labels), path, dict(stat))
    return out


def load_inputs(paths: list[str], hemis: list[str]) -> dict[str, HemiData] | str:
    """Surface data by hemisphere, or the volume path itself (sampled once the
    surfaces are known: see :func:`sample_volume_input`)."""
    vols = [p for p in paths if _is_volume(p)]
    if vols:
        if len(paths) != 1:
            raise ValueError("a volume -input is one file (both hemispheres are sampled)")
        return vols[0]
    return load_surface_inputs(paths, hemis)


def load_hemispheres(subject: str, mesh: str, hemis: list[str]) -> dict:
    """The subject's hemispheres on ``mesh`` (``native`` or a template folder/name)."""
    from fastfuncstuff.processing.surface_projection import resolve_subject, subject_on_mesh

    subject_dir = resolve_subject(subject)
    got = subject_on_mesh(subject_dir, mesh, tuple(hemis))
    if not got:
        raise FileNotFoundError(f"{subject_dir}: no surf/{'/'.join(hemis)}.white")
    return got


def find_flat_patch(subject_dir: str | os.PathLike, hemi: str, given: str | None = None) -> Path:
    """A flattened patch for ``hemi``: ``given``, else the subject's own.

    FreeSurfer names them ``?h.<name>.flat.patch.3d`` (mris_flatten's habit) or,
    as fsaverage ships, ``?h.<name>.patch.flat``. A ``?h.cortex.patch.3d`` is the cut
    but *not* flattened -- it is the folded cortex -- so it never counts.
    """
    if given:
        return Path(given)
    surf = Path(subject_dir) / "surf"
    for pattern in (f"{hemi}.*flat*.patch.3d", f"{hemi}.*.patch.flat"):
        hits = sorted(surf.glob(pattern))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"no flattened patch for {hemi} in {surf} ({hemi}.*flat*.patch.3d or "
        f"{hemi}.*.patch.flat); flatten the cortex (mris_flatten) or give -flat_patch"
    )


def auto_brick(data: HemiData) -> int:
    """The first t, else z, else F statistic -- what a viewer opens a bucket on -- else 0."""
    for code in (3, 5, 4):
        for k in sorted(data.stat):
            if data.stat[k][0] == code:
                return k
    return 0


def pick_brick(data: HemiData, selector: str | int) -> int:
    """A sub-brick by index or by label (exact, then unique prefix)."""
    s = str(selector)
    if re.fullmatch(r"-?\d+", s):
        k = int(s)
        if not -data.values.shape[1] <= k < data.values.shape[1]:
            raise ValueError(f"{data.source} has {data.values.shape[1]} sub-bricks, not #{k}")
        return k % data.values.shape[1]
    if s in data.labels:
        return data.labels.index(s)
    hits = [i for i, lab in enumerate(data.labels) if lab.startswith(s)]
    if len(hits) == 1:
        return hits[0]
    raise ValueError(f"{data.source}: no sub-brick {s!r}; labels are {', '.join(data.labels)}")


@dataclass
class Threshold:
    """What decides which vertices are drawn."""

    value: float | None = None  # |stat| >= value (sidedness below)
    p: float | None = None  # turned into a value through the brick's stat code
    sided: str = "bi"  # bi | pos | neg | 2
    cluster_alpha: float | None = None  # min area from the SurfClustSim table
    cluster_area: float | None = None  # min area, mm^2, given directly


def resolve_threshold(data: HemiData, brick: int, thr: Threshold) -> float | None:
    """The value cut on ``brick``: ``thr.value``, or ``thr.p`` through its stat code."""
    from fastfuncstuff.surface.statmap import stat_threshold

    if thr.p is None:
        return thr.value
    code, params = data.stat.get(brick, (None, ()))
    got = stat_threshold(code, params, thr.p)
    if got is None:
        raise ValueError(
            f"{data.source} [{data.labels[brick]}] is not a t, z or F statistic; "
            "-pthr needs one (or give -thr)"
        )
    return got


def keep_mask(
    data: HemiData,
    thr_brick: int,
    thr: Threshold,
    hemi,
    cortex_only: bool = True,
) -> tuple[np.ndarray, float | None]:
    """``(keep, cut)``: vertices to draw, and the value cut that was applied."""
    from fastfuncstuff.surface.mesh import vertex_areas
    from fastfuncstuff.surface.statmap import cluster_area_threshold, surviving_clusters

    v = data.values[:, thr_brick].astype(np.float64)
    keep = np.isfinite(v)
    if cortex_only and hemi.cortex is not None:
        keep &= hemi.cortex
    cut = resolve_threshold(data, thr_brick, thr)
    is_f = data.stat.get(thr_brick, (None,))[0] == 4
    sided = "pos" if is_f else thr.sided
    if cut is None:
        if thr.cluster_alpha is not None or thr.cluster_area is not None:
            raise ValueError("a cluster threshold needs a value threshold (-thr or -pthr)")
        return keep, None
    vz = np.nan_to_num(v)
    if thr.cluster_alpha is None and thr.cluster_area is None:
        passed = {
            "pos": vz >= cut,
            "neg": vz <= -cut,
        }.get(sided, np.abs(vz) >= cut)
        return keep & passed, cut
    min_area = thr.cluster_area
    if min_area is None:
        if thr.p is None:
            raise ValueError("-clust_alpha reads the SurfClustSim table at -pthr; give -pthr")
        table_side = (
            "2-sided" if sided == "2" else "1-sided" if sided in ("pos", "neg") else "bi-sided"
        )
        min_area = cluster_area_threshold(_as_statmap(data), thr.p, thr.cluster_alpha, table_side)
        if min_area is None:
            raise ValueError(
                f"{data.source}: no {table_side} SurfClustSim table covering p={thr.p}, "
                f"alpha={thr.cluster_alpha} (fit with ffs_reml -clustsim, or give -clust_area)"
            )
    mid = 0.5 * (hemi.states["white"] + hemi.states["pial"])
    area = vertex_areas(mid, hemi.faces, len(mid))
    signed = np.where(keep, vz, 0.0)
    if sided == "neg":
        signed = -signed
    survive, _ = surviving_clusters(
        signed,
        cut,
        hemi.faces,
        area,
        min_area,
        sided="2-sided" if sided == "2" else "bi-sided",
        one_sided_positive=sided in ("pos", "neg"),
    )
    return keep & survive, cut


def _as_statmap(data: HemiData):
    from fastfuncstuff.surface.statmap import SurfaceData

    return SurfaceData(data.source, data.values, data.labels, data.stat, data.tables)


@dataclass
class ColourScale:
    table: np.ndarray  # (256, 3) uint8
    lo: float
    hi: float
    name: str


def colour_scale(
    shown: np.ndarray,
    cmap: str | None = None,
    value_range: list[float] | None = None,
    cut: float | None = None,
    same_brick: bool = True,
) -> ColourScale:
    """The table and window for the drawn values.

    One value everywhere drawn (a mask): a single colour, ``name`` "single".
    Signed values: a symmetric window and the overlay table with a step in hue at
    zero (red-yellow up, blue-cyan down), so sign reads from hue. Non-negative:
    thresholded on the same brick, the positive half from the cut up (the weakest
    surviving vertex is still saturated, never lost into the grey); otherwise a
    perceptual sequential map over the 1st-99th percentile -- a QC map shown whole.
    """
    from fastfuncstuff.qc.render import POS_LUT, diverging_overlay_lut, lut

    v = np.asarray(shown, np.float64)
    v = v[np.isfinite(v)]
    if v.size and v.min() == v.max() and not cmap and not value_range:
        # A mask (every drawn vertex the same value): one colour, nothing to scale.
        from fastfuncstuff.qc import style

        flat = np.tile(np.asarray(style.hex_rgb(style.BLUE), np.uint8), (256, 1))
        return ColourScale(flat, float(v[0]) - 0.5, float(v[0]) + 0.5, "single")
    signed = v.size > 0 and v.min() < 0
    if value_range:
        lo, hi = (
            (-abs(value_range[0]), abs(value_range[0])) if len(value_range) == 1 else value_range
        )
        signed = lo < 0 < hi
    elif signed:
        hi = float(np.percentile(np.abs(v), 99)) if v.size else 1.0
        lo = -hi
    elif cut is not None and same_brick:
        lo = float(cut)
        hi = max(float(np.percentile(v, 99)) if v.size else lo + 1.0, lo * 1.5 or 1.0)
    else:
        lo, hi = (float(np.percentile(v, 1)), float(np.percentile(v, 99))) if v.size else (0.0, 1.0)
    if hi == lo:
        hi = lo + 1.0
    if cmap:
        return ColourScale(lut(cmap), float(lo), float(hi), cmap)
    if signed:
        return ColourScale(diverging_overlay_lut(), float(lo), float(hi), "overlay")
    if cut is not None and same_brick:
        return ColourScale(POS_LUT, float(lo), float(hi), "overlay+")
    return ColourScale(lut("viridis"), float(lo), float(hi), "viridis")


def load_borders(
    rois: list[str],
    hemispheres: dict,
    subject: str,
    mesh: str,
    keep: list[str] | None = None,
) -> dict[str, tuple[np.ndarray, dict[int, str], dict[int, tuple[int, int, int]]]]:
    """``{hemi: (labels, names, colours)}`` on the drawn mesh, for every hemisphere
    that has ROIs (an lh-only label leaves rh without)."""
    from fastfuncstuff.io.freesurfer import read_surface
    from fastfuncstuff.processing.surface_projection import resolve_mesh, resolve_subject
    from fastfuncstuff.surface.labels import load_rois, roi_files

    sdir = resolve_subject(subject)
    folder = resolve_mesh(mesh, sdir)
    out = {}
    for h, hemi in hemispheres.items():
        files = roi_files(rois, h, sdir)
        if not files:
            continue
        target = None
        if folder is not None:
            target = read_surface(folder / "surf" / f"{h}.sphere.reg").vertices
        out[h] = load_rois(files, h, hemi.n_vertices, sdir, target, keep)
    if not out:
        raise ValueError(f"-rois {' '.join(rois)}: nothing found for {', '.join(hemispheres)}")
    return out


def shape_for(hemi, surf: str) -> np.ndarray:
    """Positions of ``surf`` (inflated, pial, white, mid, smoothwm, sphere ...)."""
    from fastfuncstuff.viewer.surface3d import shape_positions

    pos = shape_positions(hemi, surf)
    if pos is None:
        raise FileNotFoundError(f"{hemi.name}: no {surf} surface (has {', '.join(hemi.states)})")
    return pos


def build_scenes(
    hemispheres: dict,
    views: list[str],
    surf: str,
    underlay: str,
    contrast: float,
    overlays: dict,
    flat_patches: dict[str, Path] | None = None,
    borders: dict | None = None,
) -> dict:
    """:class:`surface.render.HemiScene` per hemisphere, one shape per view."""
    from fastfuncstuff.io.freesurfer import FlatPatch, read_patch
    from fastfuncstuff.surface.render import HemiScene, underlay_field
    from fastfuncstuff.viewer.surface3d import flat_layout

    scenes = {}
    for h, hemi in hemispheres.items():
        n = hemi.n_vertices
        base = shape_for(hemi, surf)
        positions = {v: base for v in views if v != "flat"}
        faces = {v: hemi.faces for v in views if v != "flat"}
        closed = {v: True for v in views if v != "flat"}
        if "flat" in views:
            path = (flat_patches or {}).get(h)
            if path is None:
                raise ValueError(f"{h}: flat view without a patch")
            coords, in_patch, border = read_patch(path, n)
            patch = FlatPatch(path.name, coords, in_patch, border)
            xy = flat_layout(hemi, patch)
            flat = np.zeros((n, 3), np.float32)
            flat[:, :2] = xy
            positions["flat"] = flat
            faces["flat"] = patch.faces(hemi.faces)
            closed["flat"] = False
        key = "sulc" if underlay == "sulc" else "curv"
        scenes[h] = HemiScene(
            h,
            positions,
            faces,
            underlay_field(hemi.morph.get(key), underlay, n),
            underlay_mode=underlay,
            contrast=contrast,
            overlay=overlays.get(h),
            borders=(borders or {}).get(h),
            closed=closed,
        )
    return scenes
