"""Where one scan of a head lies in the scanner coordinates of another."""

from __future__ import annotations

import numpy as np
import torch
from nibabel.affines import apply_affine


def fit(
    base: torch.Tensor,
    base_header: dict,
    moving: torch.Tensor,
    moving_header: dict,
    cost: str = "lpa",
    dof: str = "rigid",
) -> np.ndarray:
    """``(4, 4)`` from ``base``'s scanner coordinates to ``moving``'s, right-anterior-superior mm.

    Images and headers as ``load_image`` gives them. Not by way of an AFNI matrix: those leave out
    how a scan is tilted in the scanner, which our images keep, and with a tilt of 6 degrees the
    result was 22 mm off.
    """
    from fastfuncstuff.processing.allineate import AffineAlignConfig, allineate

    config = AffineAlignConfig(cost=cost, dof=dof, verb=0)
    voxels, _ = allineate(base.float(), moving.float(), config, base_header, moving_header)
    voxels = np.asarray(voxels.detach().cpu(), np.float64)
    return moving_header["affine"] @ voxels @ np.linalg.inv(base_header["affine"])


def moved_by(fitted: np.ndarray, points: np.ndarray) -> float:
    """How far ``fitted`` moves ``points`` (scanner mm), on average."""
    return float(np.linalg.norm(apply_affine(fitted, points) - points, axis=1).mean())
