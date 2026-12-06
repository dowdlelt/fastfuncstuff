"""Figures of surface maps through ffs_util_surfplot, so every tool draws the same way.

A tool writes a labelled bucket (one GIfTI per hemisphere) and asks for panels by
label; each panel is one ffs_util_surfplot call with its own colormap and window,
optionally thresholded by another sub-brick of the same bucket (e.g. held-out R^2).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Panel:
    brick: str  # sub-brick label in the bucket
    cmap: str | None = None
    window: tuple[float, ...] | None = None  # one value: symmetric; two: lo hi
    title: str | None = None


def render_panels(
    bucket_lh: str,
    subject: str,
    out_prefix: str,
    panels: list[Panel],
    *,
    thr_brick: str | None = None,
    thr: float | None = None,
    rois: list[str] | None = None,
    mesh: str | None = None,
    views: list[str] | None = None,
) -> list[str]:
    """One PNG per panel, ``{out_prefix}_{brick}.png``; returns the paths written."""
    from fastfuncstuff.cli.util_surfplot import main as surfplot

    written = []
    for p in panels:
        out = f"{out_prefix}_{p.brick}.png"
        argv = ["-input", bucket_lh, "-fs_subj", subject, "-brick", p.brick, "-prefix", out]
        if mesh:
            argv += ["-mesh", mesh]
        if p.cmap:
            argv += ["-cmap", p.cmap]
        if p.window is not None:
            argv += ["-range", *[str(v) for v in p.window]]
        if thr_brick is not None and thr is not None and p.brick != thr_brick:
            argv += ["-thr_brick", thr_brick, "-thr", str(thr), "-thr_sided", "pos"]
        if rois:
            argv += ["-rois", *rois]
        if views:
            argv += ["-views", *views]
        argv += ["-title", p.title or p.brick]
        surfplot(argv)
        written.append(out)
    return written


def render_sphere_maps(
    bucket_lh: str,
    subject: str,
    out_png: str,
    maps: list[str],
    *,
    rois: list[str] | None = None,
    roi_subset: list[str] | None = None,
    center: str = "visual",
    radius: float | None = None,
    r2_min: float | None = None,
    title: str | None = None,
) -> str:
    """Maps on ffs_util_prfplot's equal-area view of the sphere: one row per map.

    For a region-sized result -- retinotopy, a V1 connectopic map -- this beats an
    inflated whole-hemisphere view, which spends the frame on cortex that is blank.
    ``center="rois"`` aims at the ``rois`` (narrowed to ``roi_subset``).
    """
    from fastfuncstuff.cli.util_prfplot import main as prfplot

    argv = ["-input", bucket_lh, "-fs_subj", subject, "-prefix", out_png, "-maps", *maps,
            "-center", center]  # fmt: skip
    if rois:
        argv += ["-rois", *rois]
    if roi_subset:
        argv += ["-roi_subset", *roi_subset]
    if radius is not None:
        argv += ["-radius", str(radius)]
    if r2_min is not None:
        argv += ["-r2_min", str(r2_min)]
    if title:
        argv += ["-title", title]
    prfplot(argv)
    return out_png
