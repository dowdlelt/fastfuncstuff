"""Time series of a brain's "rows" -- grayordinates, vertices or voxels -- however they were stored.

The connectivity tools only need ``(n_rows, T)`` and a way to write maps back in
the input's own form. Three forms are read: CIFTI dense time series, per-hemisphere
GIfTI runs (merged into one dataset, as the other surface tools do) and NIfTI
volumes under a mask. Each run is detrended on its own and scaled to unit variance
before the runs are joined, so a correlation over the joined series is the
length-weighted mean of the per-run correlations -- also what makes passing many
subjects' runs at once a group analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


@dataclass
class RowSeries:
    data: np.ndarray  # (n_rows, T) float32, detrended and unit variance per run
    run_starts: list[int]
    kind: str  # "cifti" | "surface" | "volume"
    rows: np.ndarray  # which element of the full space each row is
    n_full: int  # grayordinates / merged vertices / voxels
    template: object = None  # CiftiData, RibbonSample or the reference NIfTI path
    extra: dict = field(default_factory=dict)


def _detrend_runs(runs: list[np.ndarray], tr: float | None, polort: int | None) -> np.ndarray:
    from fastfuncstuff.design.builder import legendre_polynomials
    from fastfuncstuff.design.polort import auto_polort

    out = []
    for run in runs:
        n = run.shape[1]
        order = polort if polort is not None else (auto_polort(n * tr) if tr else 2)
        q, _ = np.linalg.qr(legendre_polynomials(n, order))
        r = run.astype(np.float64)
        r -= (r @ q) @ q.T
        sd = r.std(1, keepdims=True)
        out.append((r / np.where(sd > 0, sd, 1.0)).astype(np.float32))
    return np.concatenate(out, axis=1)


def _starts(lengths: list[int]) -> list[int]:
    return [int(s) for s in np.cumsum([0, *lengths[:-1]])]


def load_row_series(
    inputs: list[str],
    *,
    mask: str | None = None,
    polort: int | None = None,
    tr: float | None = None,
    hemi_args=None,
    parser=None,
    stem: str = "out",
) -> RowSeries:
    """Read every run, keep rows that vary in all of them, detrend and join."""
    from fastfuncstuff.io.cifti import is_cifti, load_cifti
    from fastfuncstuff.io.gifti import is_gifti

    first = inputs[0].split("[")[0]
    if is_cifti(first):
        runs = [load_cifti(p) for p in inputs]
        n = runs[0].n_grayordinates
        if any(r.n_grayordinates != n for r in runs):
            raise ValueError("CIFTI runs have different grayordinates")
        keep = np.ones(n, bool)
        if mask:
            keep &= load_cifti(mask).data[:, 0] > 0
        for r in runs:
            keep &= r.data.std(1) > 0
        rows = np.flatnonzero(keep)
        data = _detrend_runs([r.data[rows] for r in runs], tr or runs[0].tr, polort)
        return RowSeries(data, _starts([r.data.shape[1] for r in runs]), "cifti", rows, n, runs[0])

    if is_gifti(first):
        from fastfuncstuff.cli_utils import pair_hemisphere_inputs
        from fastfuncstuff.io.gifti import gifti_header, load_gifti_data
        from fastfuncstuff.processing.ribbon_sample import load_merged_vertex_map

        sample = pair_hemisphere_inputs(hemi_args, parser, inputs, stem, mask=mask)
        if sample is None:
            raise ValueError("GIfTI -input must name a hemisphere (lh/rh) so both can be paired")
        series = [np.asarray(load_gifti_data(p)[0], np.float32) for p in sample.runs]
        n = series[0].shape[0]
        keep = np.ones(n, bool)
        if sample.mask:
            keep &= load_merged_vertex_map(sample.mask, sample) > 0
        for s in series:
            keep &= s.std(1) > 0
        rows = np.flatnonzero(keep)
        meta_tr = float(gifti_header(sample.runs[0]).meta.get("TR_seconds", 0) or 0) or None
        data = _detrend_runs([s[rows] for s in series], tr or meta_tr, polort)
        return RowSeries(data, _starts([s.shape[1] for s in series]), "surface", rows, n, sample)

    from fastfuncstuff.io.afni import load_nifti

    if not mask:
        raise ValueError("volume -input needs -mask: every voxel of the box is not brain")
    imgs = [load_nifti(p) for p in inputs]
    m = np.asarray(load_nifti(mask).dataobj).reshape(-1, order="F") > 0
    shape = imgs[0].shape[:3]
    vols = [np.asarray(i.dataobj, np.float32).reshape(-1, i.shape[3], order="F") for i in imgs]
    keep = m.copy()
    for v in vols:
        keep &= v.std(1) > 0
    rows = np.flatnonzero(keep)
    zooms = imgs[0].header.get_zooms()
    vol_tr = tr or (float(zooms[3]) if len(zooms) > 3 and zooms[3] > 0 else None)
    data = _detrend_runs([v[rows] for v in vols], vol_tr, polort)
    return RowSeries(
        data, _starts([v.shape[1] for v in vols]), "volume", rows, int(np.prod(shape)), inputs[0],
        extra={"shape": shape},
    )  # fmt: skip


def load_row_region(spec: str, labels: list[str] | None, series: RowSeries) -> np.ndarray:
    """Boolean over ``series`` rows: a region given as a file in the input's own form.

    CIFTI: a .dscalar/.dlabel on the same grayordinates, or a structure name
    (``hippocampus_left``, ``CIFTI_STRUCTURE_THALAMUS_RIGHT``). Surface: label /
    annot / mgz / gii per hemisphere. Volume: a NIfTI on the input grid.
    """
    if series.kind == "cifti":
        from fastfuncstuff.io.cifti import is_cifti, load_cifti

        if is_cifti(spec):
            full = load_cifti(spec).data[:, 0]
        else:
            want = spec.upper()
            want = want if want.startswith("CIFTI_STRUCTURE_") else f"CIFTI_STRUCTURE_{want}"
            full = np.zeros(series.n_full)
            found = False
            for name, rows, _ in series.template.brain_models.iter_structures():  # ty: ignore[missing-attribute]
                if name == want:
                    full[rows] = 1
                    found = True
            if not found:
                raise ValueError(f"no CIFTI structure {want} in the input")
    elif series.kind == "surface":
        from fastfuncstuff.processing.ribbon_sample import load_merged_vertex_map

        full = load_merged_vertex_map(spec, series.template, labels=True)
    else:
        from fastfuncstuff.io.afni import load_nifti

        full = np.asarray(load_nifti(spec).dataobj).reshape(-1, order="F")
    full = np.asarray(full)
    keep = np.isin(full.astype(np.int64), [int(v) for v in labels]) if labels else full > 0
    return keep[series.rows]


def save_row_maps(
    series: RowSeries,
    values: np.ndarray,
    stem: str,
    names: list[str],
    *,
    rows: np.ndarray | None = None,
    fill: float = 0.0,
) -> list[str]:
    """Write ``(n_rows or len(rows), k)`` maps in the input's form; ``fill`` elsewhere.

    Figures want NaN outside the region (a colour window taken over zeros collapses);
    the deliverable keeps 0, which every reader handles.
    """
    values = np.asarray(values, np.float32)
    values = values[:, None] if values.ndim == 1 else values
    which = series.rows if rows is None else series.rows[rows]
    full = np.full((series.n_full, values.shape[1]), fill, np.float32)
    full[which] = values
    if series.kind == "cifti":
        from fastfuncstuff.io.cifti import save_cifti_scalars

        path = f"{stem}.dscalar.nii"
        save_cifti_scalars(path, full, series.template, names)
        return [path]
    if series.kind == "surface":
        from fastfuncstuff.cli_utils import split_ribbon_outputs
        from fastfuncstuff.io.gifti import gifti_header, save_gifti_data

        sample = series.template
        meta = dict(gifti_header(sample.runs[0]).meta)  # ty: ignore[missing-attribute]
        meta = {k: v for k, v in meta.items() if k in ("merged_hemis", "mesh_fingerprint")}
        run_dir = Path(sample.runs[0]).resolve().parent  # ty: ignore[missing-attribute]
        out_dir = Path(stem).resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)
        if "merged_hemis" in meta:
            import json
            import os

            bounds = json.loads(meta["merged_hemis"])
            for b in bounds:
                if b.get("geometry"):
                    b["geometry"] = os.path.relpath(run_dir / b["geometry"], out_dir)
            meta["merged_hemis"] = json.dumps(bounds)
        save_gifti_data(f"{stem}.func.gii", full, meta=meta, time_series=False, names=names)
        return split_ribbon_outputs(stem, verbose=False)
    from fastfuncstuff.io.afni import save_nifti

    shape = series.extra["shape"]
    vol = full.reshape(*shape, values.shape[1], order="F")
    path = f"{stem}.nii.gz"
    save_nifti(vol, path, reference_img=series.template, brick_labels=names)
    return [path]


def row_groups(series: RowSeries) -> np.ndarray:
    """Which hemisphere (surface) or structure (CIFTI) each row belongs to; volumes are one group."""
    if series.kind == "surface":
        out = np.zeros(series.n_full, np.int64)
        for k, part in enumerate(series.template.hemis):  # ty: ignore[missing-attribute]
            out[int(part["start"]) : int(part["stop"])] = k
        return out[series.rows]
    if series.kind == "cifti":
        out = np.zeros(series.n_full, np.int64)
        for k, (_, rows, _) in enumerate(series.template.brain_models.iter_structures()):  # ty: ignore[missing-attribute]
            out[rows] = k
        return out[series.rows]
    return np.zeros(len(series.rows), np.int64)


def as_tensor(series: RowSeries, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(series.data).to(device)
