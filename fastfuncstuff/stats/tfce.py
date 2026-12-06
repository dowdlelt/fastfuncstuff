"""Threshold-free cluster enhancement (Smith & Nichols 2009, NeuroImage 44:83-98).

    TFCE(v) = integral_0^{z_v} e(h)^E h^H dh  ~  sum_{k: k dh <= z_v} e(k dh)^E (k dh)^H dh

with e(h) the extent of the cluster containing v when the map is thresholded at h
(voxel count, or mm^2 of cortex on a surface). Defaults E = 0.5, H = 2 for volumes
and E = 1, H = 2 for surfaces (2-D) are the paper's and the common surface choice.
Written from the paper only (the FSL clean-room rule); fslmaths -tfce is used as an
output reference, never as a source.

Every map of a batch is labelled at once at each threshold, on the compacted
suprathreshold set the cluster null already uses (``stats/cluster_gpu.py``): a
permutation null of TFCE is then ``n_steps`` batched labellings per batch rather
than ``n_steps x n_perm`` single ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from tqdm.auto import tqdm

#: Steps per unit of the largest observed statistic when ``dh`` is not given.
DEFAULT_STEPS = 100


def default_params(kind: str) -> tuple[float, float]:
    """``(E, H)``: 0.5, 2 for a volume; 1, 2 for a surface."""
    return (1.0, 2.0) if kind == "surface" else (0.5, 2.0)


def tfce_batched(
    fields: Tensor,
    nbr: Tensor,
    *,
    dh: float,
    E: float = 0.5,
    H: float = 2.0,
    two_sided: bool = True,
    weight: Tensor | None = None,
) -> Tensor:
    """``[B, V]`` TFCE of a batch of maps ``fields`` ``[B, V]`` (float32, on the device).

    ``nbr`` is the ``[V, K]`` neighbour table of the space (``-1`` for none);
    ``weight`` the per-element measure (vertex area) or None for counts. With
    ``two_sided`` the negative tail is enhanced on its own and returned negative.
    The step ``dh`` is fixed by the caller so the observed map and every null map
    are integrated on the same grid. CPU tensors go through the one-pass union-find
    of :mod:`tfce_cpu` (both paths agree to ~3e-7 relative).
    """
    if fields.device.type == "cpu":
        from fastfuncstuff.stats.tfce_cpu import tfce_rows_cpu

        w = None if weight is None else weight.double().numpy()
        out = tfce_rows_cpu(fields.numpy(), nbr.numpy(), dh=dh, E=E, H=H, two_sided=two_sided,
                            weight=w)  # fmt: skip
        return torch.from_numpy(out)
    return _tfce_labelled(fields, nbr, dh=dh, E=E, H=H, two_sided=two_sided, weight=weight)


def _tfce_labelled(fields, nbr, *, dh, E, H, two_sided, weight):
    """Device path: every map of the batch relabelled at each step (see the module note)."""
    from fastfuncstuff.stats.cluster_gpu import _adjacency, _compact, _label_components, _uncompact

    n_batch, n_vox = fields.shape
    out = torch.zeros_like(fields)
    flat_out = out.view(-1)
    scratch = torch.full((n_batch * n_vox,), -1, device=fields.device, dtype=torch.int32)
    # Flat slot of each voxel's component root at the step above; components only
    # merge as the threshold falls, so walking down, every step starts from the
    # last one's labels and the labelling only has the merges left to find.
    root = torch.empty(n_batch * n_vox, device=fields.device, dtype=torch.int64)
    tails = [(fields, 1.0), (-fields, -1.0)] if two_sided else [(fields, 1.0)]
    for tail, sign in tails:
        top = float(tail.max())
        n_steps = int(math.floor(top / dh + 1e-9)) if top > 0 else 0
        prev = None
        for k in range(n_steps, 0, -1):
            h = k * dh
            # A voxel counts at its own height (value >= h): the helper compares strictly.
            tc = torch.nextafter(torch.tensor(h, dtype=torch.float32), torch.tensor(-math.inf))
            got = _compact(tail, tc.to(fields.device), scratch, n_vox)
            if got is None:
                continue
            active_flat, batch_id, vox, n_act = got
            adj = _adjacency(nbr, vox, batch_id, scratch, n_vox)
            init = None
            if prev is not None:
                # Compact ids follow flat order, so an old root is still the smallest
                # member of its (old) component.
                init = torch.arange(n_act, device=fields.device, dtype=torch.int32)
                init[scratch[prev].long()] = scratch[root[prev]]
            lab = _label_components(adj, n_act, init=init).long()
            w = None if weight is None else weight[vox]
            extent = torch.bincount(lab, weights=w, minlength=n_act).to(torch.float32)
            # active_flat is unique, so a plain indexed add is exact and reproducible.
            flat_out[active_flat] += sign * extent[lab].pow(E) * (h**H * dh)
            root[active_flat] = active_flat[lab]
            _uncompact(active_flat, scratch)
            prev = active_flat
    return out


def step_for(observed: Tensor | np.ndarray, n_steps: int = DEFAULT_STEPS) -> float:
    """A step that puts ``n_steps`` levels below the largest observed |statistic|."""
    arr = observed.detach().cpu().numpy() if isinstance(observed, Tensor) else observed
    top = float(np.nanmax(np.abs(arr)))
    return top / n_steps if top > 0 else 1.0


def tfce_null(
    source,
    n_iter: int,
    nbr: Tensor,
    *,
    dh: float,
    E: float,
    H: float,
    two_sided: bool,
    weight: Tensor | None,
    batch: int,
    verbose: bool = True,
) -> np.ndarray:
    """``[n_iter]`` largest TFCE of each null map (|TFCE| when two-sided).

    ``source(start, nb)`` returns ``[nb, V]`` null maps on the device, the same
    contract as the cluster null's sources.
    """
    out = np.zeros(n_iter, np.float64)
    bar = tqdm(total=n_iter, desc="TFCE null", leave=True, disable=not verbose or n_iter < 2)
    try:
        for start in range(0, n_iter, batch):
            nb = min(batch, n_iter - start)
            t = tfce_batched(source(start, nb), nbr, dh=dh, E=E, H=H, two_sided=two_sided,
                             weight=weight)  # fmt: skip
            peak = t.abs().amax(1) if two_sided else t.amax(1)
            out[start : start + nb] = peak.double().cpu().numpy()
            bar.update(nb)
    finally:
        bar.close()
    return out


def fwe_p(observed_tfce: np.ndarray, null_max: np.ndarray, two_sided: bool = True) -> np.ndarray:
    """Family-wise p per element: share of null maxima at least as large, counting the observed."""
    obs = np.abs(observed_tfce) if two_sided else np.asarray(observed_tfce)
    srt = np.sort(null_max)
    exceed = len(srt) - np.searchsorted(srt, obs, side="left")
    return (1.0 + exceed) / (1.0 + len(srt))


@dataclass
class TfceResult:
    """The observed enhancement, its family-wise p, and how it was integrated."""

    tfce: np.ndarray  # [V] observed TFCE (negative tail negative when two-sided)
    p_fwe: np.ndarray  # [V] family-wise p from the max-TFCE null
    null_max: np.ndarray  # [n_iter]
    dh: float
    E: float
    H: float


def tfce_inference(
    observed,
    source,
    n_iter: int,
    where,
    *,
    nn: int = 3,
    E: float | None = None,
    H: float | None = None,
    two_sided: bool = True,
    dh: float | None = None,
    device: torch.device,
    batch: int | None = None,
    source_bytes: int = 0,
    verbose: bool = True,
) -> TfceResult:
    """TFCE of ``observed`` ``[V]`` with a max-statistic FWE p from ``n_iter`` null maps.

    ``where`` is a 3-D mask or a geometry from :mod:`cluster_inference` (a surface
    measures extent in mm^2 and defaults to E = 1). ``source(start, nb)`` gives the
    null maps, which must not include the observed one: it is counted once in the p.
    The step comes from the observed map and is shared by every null map, so all are
    integrated on one grid.
    """
    from fastfuncstuff.memory import tfce_batch
    from fastfuncstuff.stats.cluster_inference import as_geometry

    geom = as_geometry(where)
    e0, h0 = default_params(geom.kind)
    E = e0 if E is None else float(E)
    H = h0 if H is None else float(H)
    obs = torch.as_tensor(np.asarray(observed, np.float32), device=device).reshape(1, -1)
    if obs.shape[1] != geom.n:
        raise ValueError(f"observed map has {obs.shape[1]} elements, the mask {geom.n}")
    dh = step_for(obs if two_sided else obs.clamp(min=0)) if dh is None else float(dh)
    nbr = geom.neighbors(nn, device)
    weight = geom.weights(device)
    tfce = tfce_batched(obs, nbr, dh=dh, E=E, H=H, two_sided=two_sided, weight=weight)[0]
    if batch is None:
        batch = tfce_batch(geom.n, int(nbr.shape[1]), device, source_bytes=source_bytes)
    batch = int(max(1, min(batch, n_iter)))
    null_max = tfce_null(source, n_iter, nbr, dh=dh, E=E, H=H, two_sided=two_sided,
                         weight=weight, batch=batch, verbose=verbose)  # fmt: skip
    t = tfce.cpu().numpy()
    return TfceResult(t, fwe_p(t, null_max, two_sided), null_max, dh, E, H)
