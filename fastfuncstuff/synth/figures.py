"""Panels for eyeballing a case: where the tool put the source, against where it belongs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .geometry import Grid


def pull_matrix(src: torch.Tensor, sg: Grid, bg: Grid, m: np.ndarray) -> torch.Tensor:
    """The source on the base grid through a base-voxel -> source-voxel matrix (trilinear)."""
    ijk = bg.ijk(0, bg.shape[0], torch.device("cpu"), torch.float64)
    s = ijk @ torch.as_tensor(m[:3, :3]).T + torch.as_tensor(m[:3, 3])
    g = (s / torch.as_tensor(sg.nxyz - 1).clamp_min(1) * 2 - 1).float()[None]
    return torch.nn.functional.grid_sample(src.cpu().float()[None, None], g, align_corners=True)[
        0, 0
    ]


def pull_field(src: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
    """The source pulled by a (dx, dy, dz) voxel field on its own grid."""
    nz, ny, nx = src.shape
    k, j, i = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) for n in (nz, ny, nx)), indexing="ij"
    )
    pos = torch.stack((i + field[0], j + field[1], k + field[2]), -1)
    span = torch.tensor([nx - 1, ny - 1, nz - 1], dtype=torch.float32).clamp_min(1)
    g = (pos / span * 2 - 1)[None]
    return torch.nn.functional.grid_sample(src.cpu().float()[None, None], g, align_corners=True)[
        0, 0
    ]


def _slices(vol: np.ndarray, centre: tuple[int, int, int]) -> list[np.ndarray]:
    """Axial, coronal, sagittal through ``centre`` (z, y, x), displayed upright."""
    z, y, x = centre
    return [vol[z][::-1], vol[:, y][::-1], vol[:, :, x][::-1]]


def _edges(vol: np.ndarray) -> np.ndarray:
    g = np.gradient(vol)
    return np.sqrt(sum(c * c for c in g))


def render_linear(path: Path, title: str, base, src_est, src_true, src_start, mask) -> None:
    """Rows: the start the tool was handed, its answer, the truth; each over the base's edges."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mask.numpy()
    kji = np.argwhere(m)
    centre = tuple(int(v) for v in kji.mean(0)) if len(kji) else tuple(s // 2 for s in m.shape)
    b = base.cpu().numpy()
    lim = float(np.percentile(b[m], 99.9)) if m.any() else float(b.max())
    edge = _edges(b)
    edge_thr = np.percentile(edge[m], 90) if m.any() else edge.max()
    rows = [("start (header)", src_start), ("ffs fit", src_est), ("truth", src_true)]
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 3.2 * len(rows)), facecolor="black")
    for r, (label, img) in enumerate(rows):
        for c, (sl, el) in enumerate(
            zip(_slices(img.numpy(), centre), _slices(edge, centre), strict=True)
        ):
            ax = axes[r, c]
            ax.imshow(sl, cmap="gray", vmin=0, vmax=lim, interpolation="nearest")
            ax.contour(el, levels=[edge_thr], colors="#ff5a36", linewidths=0.5)
            ax.set_axis_off()
            if c == 0:
                ax.text(2, 4, label, color="white", fontsize=10, va="top")
    fig.suptitle(
        title + "\nsource through each pose; orange = base edges", color="white", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110, facecolor="black")
    plt.close(fig)


def render_warp(path: Path, title: str, base, source, est, truth, mask, grid: Grid) -> None:
    """Top: base, source, source through the fit, source through the truth. Bottom: true and
    fitted in-plane displacement grids, endpoint error (mm), and the fit's residual."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = mask.numpy()
    kji = np.argwhere(m)
    z = int(kji[:, 0].mean()) if len(kji) else m.shape[0] // 2
    b = base.cpu().numpy()
    lim = float(np.percentile(b[m], 99.9)) if m.any() else float(b.max())
    fixed = pull_field(source, est).numpy()
    exact = pull_field(source, truth).numpy()
    lin = np.asarray(grid.affine)[:3, :3]
    err = np.linalg.norm(np.einsum("ij,j...->i...", lin, (est - truth).numpy()), axis=0) * m
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5), facecolor="black")
    top = [("base", b), ("source", source.cpu().numpy()), ("ffs fit", fixed), ("truth", exact)]
    for ax, (label, img) in zip(axes[0], top, strict=True):
        ax.imshow(img[z][::-1], cmap="gray", vmin=0, vmax=lim, interpolation="nearest")
        ax.text(2, 4, label, color="white", fontsize=10, va="top")
        ax.set_axis_off()
    ny, nx = m.shape[1:]
    step = max(2, min(ny, nx) // 24)
    for ax, (label, f) in zip(
        axes[1][:2], [("true field", truth), ("ffs field", est)], strict=True
    ):
        ax.imshow(b[z], cmap="gray", vmin=0, vmax=lim, alpha=0.5, origin="lower")
        yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
        gx, gy = xx + f[0, z].numpy(), yy + f[1, z].numpy()
        for r in range(0, ny, step):
            ax.plot(gx[r], gy[r], color="#3fd0c9", lw=0.6)
        for c in range(0, nx, step):
            ax.plot(gx[:, c], gy[:, c], color="#3fd0c9", lw=0.6)
        ax.set_xlim(0, nx - 1)
        ax.set_ylim(0, ny - 1)
        ax.text(2, ny - 5, label, color="white", fontsize=10, va="top")
        ax.set_axis_off()
    vmax = max(float(np.percentile(err[m], 99)) if m.any() else 1.0, 1e-3)
    im = axes[1][2].imshow(err[z][::-1], cmap="magma", vmin=0, vmax=vmax)
    axes[1][2].text(2, 4, "endpoint error, mm", color="white", fontsize=10, va="top")
    fig.colorbar(im, ax=axes[1][2], fraction=0.046).ax.tick_params(colors="white")
    res = np.abs(fixed - b) * m
    im2 = axes[1][3].imshow(res[z][::-1], cmap="magma", vmin=0, vmax=0.3 * lim)
    axes[1][3].text(2, 4, "|fit - base|", color="white", fontsize=10, va="top")
    fig.colorbar(im2, ax=axes[1][3], fraction=0.046).ax.tick_params(colors="white")
    for ax in axes[1][2:]:
        ax.set_axis_off()
    fig.suptitle(title, color="white", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100, facecolor="black")
    plt.close(fig)
