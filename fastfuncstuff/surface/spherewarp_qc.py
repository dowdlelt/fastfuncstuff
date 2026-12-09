"""What a spherical registration did, drawn: the eyeball test plus the distortion numbers.

One PNG per hemisphere, in three rows:

1. **Matching**, on the template sphere: the template's map, the subject's map where
   the registration started (``sphere.reg`` = FreeSurfer's answer), and where it ended.
   Sharper agreement between columns 1 and 3 than 1 and 2 is the point of the fit.
2. **Cost to the cortex**, on the subject's inflated surface: areal distortion
   ``log2 J`` and shape distortion ``log2 R`` of the warp relative to the start sphere
   (MSM's two measures), and how far each vertex moved on the sphere.
3. **How the sphere moved**: the template's latitude/longitude lines drawn on the
   subject's sphere at the start (grey) and after the warp (colour), and histograms of
   both distortions with their 95th/max, the numbers the MSM and GeoMorph papers report.
"""

from __future__ import annotations

import numpy as np

from .icosphere import icosphere
from .spherewarp import NativeHemi, SphereWarpResult, TemplateData, apply_to_points, warped_channels

__all__ = ["native_distortion", "qc_figure"]


def native_distortion(start: np.ndarray, final: np.ndarray, faces: np.ndarray):
    """Per-vertex ``(log2 J, log2 R, moved_mm)`` of native triangles, start -> final sphere."""
    import torch

    from .spherewarp import triangle_distortion

    s = torch.as_tensor(start, dtype=torch.float64)
    f = torch.as_tensor(final, dtype=torch.float64)
    faces = np.asarray(faces, np.int64)
    tri = torch.as_tensor(faces)
    j, r = triangle_distortion(s[tri], f[tri])
    lj, lr = torch.log2(j).numpy(), torch.log2(r).numpy()
    n = len(start)
    acc = np.zeros((n, 2))
    cnt = np.zeros(n)
    for k in range(3):
        np.add.at(acc, faces[:, k], np.stack([lj, lr], 1))
        np.add.at(cnt, faces[:, k], 1)
    acc /= np.maximum(cnt, 1)[:, None]
    rad = np.linalg.norm(start, axis=1).mean()
    su = start / np.linalg.norm(start, axis=1, keepdims=True)
    fu = final / np.linalg.norm(final, axis=1, keepdims=True)
    moved = np.arccos(np.clip((su * fu).sum(1), -1, 1)) * rad
    return acc[:, 0], acc[:, 1], moved, lj, lr


def _table(cmap: str) -> np.ndarray:
    import matplotlib

    return (matplotlib.colormaps[cmap](np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)


def _panel(hemi, pos, faces, values, lo, hi, cmap, view, under=None):
    from .render import HemiScene, Overlay, panel_extent, render_panel, underlay_field

    n = len(pos)
    scene = HemiScene(
        hemi=hemi,
        positions={view: pos},
        faces={view: faces},
        underlay=underlay_field(under, "binary" if under is not None else "off", n),
        overlay=Overlay(
            values=np.nan_to_num(values).astype(np.float32),
            keep=np.isfinite(values),
            table=_table(cmap),
            lo=lo,
            hi=hi,
            alpha=0.85 if under is not None else 1.0,
        ),  # fmt: skip
        closed={view: True},
    )
    ext = panel_extent(scene, view)
    px = 420.0 / max(ext[1] - ext[0], ext[3] - ext[2])
    return render_panel(scene, view, px, background=(255, 255, 255)), ext


def _graticule(step_deg: float = 15.0, n: int = 721) -> list[np.ndarray]:
    t = np.linspace(0, 2 * np.pi, n)
    lines = []
    for lat in np.arange(-90 + step_deg, 90, step_deg) * np.pi / 180:
        lines.append(np.stack([np.cos(lat) * np.cos(t), np.cos(lat) * np.sin(t),
                               np.full_like(t, np.sin(lat))], 1))  # fmt: skip
    p = np.linspace(-np.pi / 2, np.pi / 2, n // 2)
    for lon in np.arange(0, 360, step_deg) * np.pi / 180:
        lines.append(np.stack([np.cos(p) * np.cos(lon), np.cos(p) * np.sin(lon), np.sin(p)], 1))
    return lines


def qc_figure(
    path: str,
    hemi: str,
    result: SphereWarpResult,
    template: TemplateData,
    moving,
    native: NativeHemi,
    final_sphere: np.ndarray,
    inflated: np.ndarray | None = None,
    channel: str | None = None,
    title: str = "",
    reference_sphere: np.ndarray | None = None,
    reference_name: str = "sphere.reg",
) -> dict:
    """Draw the QC figure to ``path``; returns the summary numbers it shows.

    ``reference_sphere``: another registration of the same vertices (FreeSurfer's
    ``sphere.reg`` when starting from ``sphere``) whose distortion is shown alongside.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .render import view_basis

    names = template.names
    ch = channel if channel in names else ("sulc" if "sulc" in names else names[0])
    ci = names.index(ch)
    gl = template.grid_level
    ico = icosphere(gl)
    gpos = ico.vertices[: ico.n_vertices(gl)] * 100.0
    gfaces = ico.faces[gl]
    tm = template.mean[:, ci]
    before, bmask = warped_channels(result.start, moving)
    after, amask = warped_channels(result.forward, moving)

    def z(a, m):
        k = (m > 0.5) if m is not None else np.ones(len(a), bool)
        out = (a - a[k].mean()) / (a[k].std() or 1.0)
        out[~k] = np.nan
        return out

    tz = z(tm, template.mask.astype(float) if template.mask is not None else None)
    bz, az = z(before[:, ci], bmask), z(after[:, ci], amask)
    keep = np.isfinite(tz) & np.isfinite(bz) & np.isfinite(az)
    r_before = float(np.corrcoef(tz[keep], bz[keep])[0, 1])
    r_after = float(np.corrcoef(tz[keep], az[keep])[0, 1])

    lj, lr, moved, flj, flr = native_distortion(native.sphere, final_sphere, native.faces)
    shape = inflated if inflated is not None else native.sphere
    ref = None
    if reference_sphere is not None:
        ref = native_distortion(native.sphere, reference_sphere, native.faces)

    fig = plt.figure(figsize=(18, 10.5), dpi=110)
    gs = fig.add_gridspec(3, 6, hspace=0.18, wspace=0.05, height_ratios=[1.0, 0.62, 1.0])
    views = ("lateral", "medial")
    row1 = [(tz, f"template {ch}"), (bz, f"start (r={r_before:.3f})"),
            (az, f"spherewarp (r={r_after:.3f})")]  # fmt: skip
    for k, (vals, lab) in enumerate(row1):
        for vi, view in enumerate(views):
            ax = fig.add_subplot(gs[0, 2 * k + vi])
            img, _ = _panel(hemi, gpos, gfaces, vals, -2.0, 2.0, "RdBu_r", view)
            ax.imshow(img)
            ax.set_axis_off()
            if vi == 0:
                ax.set_title(lab, fontsize=11, loc="left")
    q = lambda a, p: float(np.percentile(np.abs(a), p))  # noqa: E731
    row2 = [(lj, "areal distortion log2 J", -1.0, 1.0, "RdBu_r"),
            (lr, "shape distortion log2 R", 0.0, 1.0, "magma_r"),
            (moved, "moved on sphere (mm)", 0.0, max(q(moved, 99), 1.0), "viridis")]  # fmt: skip
    for k, (vals, lab, lo, hi, cmap) in enumerate(row2):
        for vi, view in enumerate(views):
            ax = fig.add_subplot(gs[1, 2 * k + vi])
            img, _ = _panel(hemi, shape, native.faces, vals, lo, hi, cmap, view,
                            under=_curv_from(moving, native))  # fmt: skip
            ax.imshow(img)
            ax.set_axis_off()
            if vi == 0:
                ax.set_title(f"{lab} [{lo:g}, {hi:.3g}]", fontsize=11, loc="left")

    # Graticule: the template's lat/lon lines on the subject's start sphere.
    for vi, view in enumerate(views):
        ax = fig.add_subplot(gs[2, vi])
        img, ext = _panel(hemi, native.sphere, native.faces, np.full(len(native.sphere), np.nan),
                          0, 1, "Greys", view, under=_curv_from(moving, native))  # fmt: skip
        ax.imshow(img, extent=(ext[0], ext[1], ext[2], ext[3]))
        basis = view_basis(view, hemi)
        rad = native.radius
        for line in _graticule():
            for fld, col, lw in ((result.start, "0.55", 0.6), (result.forward, "tab:orange", 0.9)):
                p = _through(result, fld, line) * rad + native.centre
                uvw = (p - native.centre) @ basis.T
                vis = uvw[:, 2] > 0
                u = np.where(vis, uvw[:, 0] + native.centre @ basis[0], np.nan)
                v = np.where(vis, uvw[:, 1] + native.centre @ basis[1], np.nan)
                ax.plot(u, v, color=col, lw=lw)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_axis_off()
        if vi == 0:
            ax.set_title("template lat/lon: start (grey), warped (orange)", fontsize=11,
                         loc="left")  # fmt: skip

    stats = {}
    for k, (vals, lab, rng) in enumerate(((flj, "areal log2 J", (-2.5, 2.5)),
                                          (flr, "shape log2 R", (0, 3)))):  # fmt: skip
        ax = fig.add_subplot(gs[2, 2 + 2 * k : 4 + 2 * k])
        bins = np.linspace(*rng, 120)
        ax.hist(vals, bins=bins, histtype="step", lw=1.5, color="tab:orange", density=True,
                label=f"spherewarp  95%={q(vals, 95):.2f} max={q(vals, 100):.2f}")  # fmt: skip
        stats[lab] = dict(p95=q(vals, 95), max=q(vals, 100), mean=float(np.abs(vals).mean()))
        if ref is not None:
            rv = ref[3] if k == 0 else ref[4]
            ax.hist(rv, bins=bins, histtype="step", lw=1.2, color="0.4", density=True,
                    label=f"{reference_name}  95%={q(rv, 95):.2f} max={q(rv, 100):.2f}")  # fmt: skip
            stats[f"{lab} ({reference_name})"] = dict(p95=q(rv, 95), max=q(rv, 100),
                                                     mean=float(np.abs(rv).mean()))  # fmt: skip
        ax.set_yscale("log")
        ax.set_title(f"{lab} per native triangle (vs start sphere)", fontsize=11, loc="left")
        ax.legend(fontsize=9, frameon=False)
    flips = int(_flipped(final_sphere, native.faces))
    ref_flips = (
        ""
        if reference_sphere is None
        else (f" ({reference_name}: {_flipped(reference_sphere, native.faces)})")
    )
    fig.suptitle(f"{title}  {hemi}  |  {ch}: r {r_before:.3f} -> {r_after:.3f}  |  "
                 f"flipped native triangles {flips}{ref_flips}", fontsize=14, x=0.02,
                 ha="left", y=0.995)  # fmt: skip
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    stats.update(channel=ch, r_start=r_before, r_final=r_after, flipped=flips,
                 moved_mm_p95=q(moved, 95), moved_mm_max=q(moved, 100))  # fmt: skip
    return stats


def _through(result: SphereWarpResult, fld: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """``pts`` mapped through a forward field (template -> moving start frame)."""
    tmp = SphereWarpResult(result.grid_level, fld, fld, fld)
    return apply_to_points(tmp, pts, "forward")


def _curv_from(moving, native: NativeHemi):
    return native.curv


def _flipped(sphere: np.ndarray, faces: np.ndarray) -> int:
    a, b, c = sphere[faces[:, 0]], sphere[faces[:, 1]], sphere[faces[:, 2]]
    n = np.cross(b - a, c - a)
    return int(((n * (a + b + c)).sum(1) < 0).sum())
