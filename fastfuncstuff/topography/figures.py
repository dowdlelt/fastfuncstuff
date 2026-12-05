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
