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


WARP_TOOLS = ("optiwarp", "formwarp")


@torch.no_grad()
def fit_warp(tool: str, base: Tensor, source: Tensor, args, device: torch.device) -> Tensor:
    """The tool's moving->fixed field, (dx, dy, dz) in voxels on the (nz, ny, nx) grid,
    exactly as its CLI would fit a pair already on one grid."""
    import importlib

    from ..cli_utils import sanitize_volume, warp_support

    if tool not in WARP_TOOLS:
        raise ValueError(f"unknown warp tool {tool!r}; one of {', '.join(WARP_TOOLS)}")
    cli = importlib.import_module(f"fastfuncstuff.cli.{tool}")
    engine = getattr(importlib.import_module(f"fastfuncstuff.processing.{tool}"), tool)
    ns = cli.parse_args([*_IO, "-verb", "0", *_argv(args)])
    if getattr(ns, "allineate", False) or getattr(ns, "matrix", None) is not None:
        raise ValueError("synthetic warp pairs share one grid: -allineate/-matrix do not apply")
    base = sanitize_volume(base.cpu(), "-base", 0)
    source = sanitize_volume(source.cpu(), "-source", 0)
    weight, mask, base_cover, src_cover = warp_support(ns, base, source, None, device)
    with torch.enable_grad():
        res = engine(
            base,
            source,
            weight=weight,
            mask=mask,
            fixed_cover=base_cover,
            moving_cover=src_cover,
            config=cli._build_config(ns),
            device=device,
        )
    return torch.stack([c.detach().cpu().float() for c in res.fwd])
