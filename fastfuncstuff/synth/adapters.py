"""Run ffs tools in-process on synthetic pairs, configured by their own command lines.

Each adapter goes through the tool's own parser and config builder, so a recipe's
``args`` mean exactly what they mean to the CLI and the in-memory run is the CLI's
fit without the load/save. Files are only for tools outside ffs (none yet): the door is
left open by keeping the pair and its truth independent of how a tool is invoked.
"""

from __future__ import annotations

import shlex

import numpy as np
import torch
from torch import Tensor

_IO = ["-base", "synth_base.nii", "-source", "synth_source.nii", "-prefix", "synth_out.nii"]


def _argv(args: str | list[str]) -> list[str]:
    return shlex.split(args) if isinstance(args, str) else list(args)


BRAIN = "@brain"
"""An arm's ``-base_mask @brain``: the pair's true brain on the base grid, the mask a
perfect brain extraction would hand the tool."""


@torch.no_grad()
def fit_allineate(
    base: Tensor,
    base_header: dict,
    source: Tensor,
    source_header: dict,
    args,
    device: torch.device,
    brain: Tensor | None = None,
) -> np.ndarray:
    """ffs_allineate's base-voxel -> source-voxel matrix (float64), as the CLI would fit it."""
    from dataclasses import replace

    from ..cli.allineate import build_align_config, parse_args
    from ..processing.allineate import allineate

    argv = _argv(args)
    want_brain = "-base_mask" in argv and argv[argv.index("-base_mask") + 1] == BRAIN
    if want_brain:
        i = argv.index("-base_mask")
        argv = argv[:i] + argv[i + 2 :]
        if brain is None:
            raise ValueError("-base_mask @brain needs the pair's brain mask")
    ns = parse_args([*_IO, "-verb", "0", *argv])
    base, source = base.to(device), source.to(device)
    config, _, _ = build_align_config(ns, base, base_header, device)
    if want_brain:
        config = replace(config, base_mask=brain.to(device).float())
    with torch.enable_grad():  # the refiners differentiate the cost
        matrix, _ = allineate(
            base, source, config, base_header=base_header, source_header=source_header
        )
    return matrix.detach().cpu().double().numpy()


WARP_TOOLS = ("optiwarp", "formwarp", "qwarp")


@torch.no_grad()
def fit_warp(
    tool: str, base: Tensor, source: Tensor, args, device: torch.device, voxdims=(1.0, 1.0, 1.0)
) -> Tensor:
    """The tool's moving->fixed field, (dx, dy, dz) in voxels on the (nz, ny, nx) grid,
    exactly as its CLI would fit a pair already on one grid."""
    import importlib

    from ..cli_utils import sanitize_volume, warp_support

    if tool not in WARP_TOOLS:
        raise ValueError(f"unknown warp tool {tool!r}; one of {', '.join(WARP_TOOLS)}")
    cli = importlib.import_module(f"fastfuncstuff.cli.{tool}")
    ns = cli.parse_args([*_IO, "-verb", "0", *_argv(args)])
    if getattr(ns, "allineate", False) or getattr(ns, "matrix", None) is not None:
        raise ValueError("synthetic warp pairs share one grid: -allineate/-matrix do not apply")
    if tool == "qwarp":
        return _fit_qwarp(cli, ns, base, source, device, voxdims)
    base = sanitize_volume(base.cpu(), "-base", 0)
    source = sanitize_volume(source.cpu(), "-source", 0)
    weight, mask, base_cover, src_cover = warp_support(ns, base, source, None, device, voxdims)
    engine = getattr(importlib.import_module(f"fastfuncstuff.processing.{tool}"), tool)
    with torch.enable_grad():
        res = engine(
            base,
            source,
            weight=weight,
            mask=mask,
            fixed_cover=base_cover,
            moving_cover=src_cover,
            config=cli._build_config(ns, voxdims),
            device=device,
        )
    return torch.stack([c.detach().cpu().float() for c in res.fwd])


# ffs_qwarp flags whose work happens in its CLI body, outside _build_config
_QWARP_UNSUPPORTED = ("autoweight", "useweight", "iniwarp", "affine", "motparams")


def _fit_qwarp(cli, ns, base: Tensor, source: Tensor, device: torch.device, voxdims) -> Tensor:
    from ..processing.warp import _compute_support_padding, _padding_faces, qwarp

    used = [f"-{k}" for k in _QWARP_UNSUPPORTED if getattr(ns, k, None)]
    if used:
        raise ValueError(f"synthbench does not run qwarp with {', '.join(used)}")
    margin = (ns.work_margin,) * 3 if ns.work_margin is not None else None
    config = cli._build_config(ns, voxdims)
    pad = (0, 0, 0) if ns.nopad else _compute_support_padding(
        base.cpu(), margin_xyz=margin, afni_box=config.weight_afni)  # fmt: skip
    x0, x1, y0, y1, z0, z1 = _padding_faces(pad)
    if min(x0, x1, y0, y1, z0, z1) < 0:
        raise ValueError("synthbench does not run qwarp on a cropped work grid (-work_margin)")
    with torch.enable_grad():
        _, xd, yd, zd = qwarp(base.to(device), source.to(device), config=config,
                              device=device, padding=pad, pad=not ns.nopad)  # fmt: skip
    nz, ny, nx = base.shape
    box = (slice(z0, z0 + nz), slice(y0, y0 + ny), slice(x0, x0 + nx))
    return torch.stack([c.detach().cpu().float()[box] for c in (xd, yd, zd)])


@torch.no_grad()
def fit_moco(series: Tensor, header: dict, args, device: torch.device) -> np.ndarray:
    """(nt, 4, 4) base-voxel -> source-voxel matrices, as ffs_moco would estimate them."""
    from ..cli.moco import _build_config, parse_args
    from ..processing.ffs_moco import moco

    ns = parse_args(["-input", "synth.nii", "-prefix", "synth_out.nii", "-verb", "0", *_argv(args)])
    if ns.engine != "ffs" or ns.tpattern is not None:
        raise ValueError("synthbench runs ffs_moco without -engine and -tpattern")
    res = moco(series, _build_config(ns, device, 0, True, 0), header_info=header)
    return res.matrices_vox.detach().cpu().double().numpy()


@torch.no_grad()
def apply_moco(
    series: Tensor, matrices: np.ndarray, header: dict, args, device: torch.device
) -> Tensor:
    """The series corrected by given matrices with the arm's own output kernel. Volume 0
    goes through the same resampling as the rest, as a scored reference must."""
    from ..cli.moco import _build_config, parse_args
    from ..processing.ffs_moco import _resolve_fourier, resample_timeseries

    ns = parse_args(["-input", "synth.nii", "-prefix", "synth_out.nii", "-verb", "0", *_argv(args)])
    config = _resolve_fourier(_build_config(ns, device, 0, False, 0), device)
    out, _ = resample_timeseries(series, torch.as_tensor(matrices, dtype=torch.float32), config, device,
                                 base_copy_idx=-1, base_est=series[0].to(device), disable_pbar=True)  # fmt: skip
    return out.cpu()
