"""One registry of image-similarity metrics, for optimising *and* for judging.

Before this, a metric's identity was split across the codebase: the 14 AFNI cost
functionals lived in :mod:`allcost` and could only be evaluated, the engines each
kept their own short list of things they could optimise (``cc``, ``mse``, ``lpa``,
``lpc``, ``pearson``), and NGF existed only inside ``ffs_bbr`` as a point-cloud
cost. The same idea therefore had two or three spellings, and which of them a
given tool could reach depended on which module it happened to import.

The consequence was not cosmetic. ``cc`` — local normalised cross-correlation,
the ANTs SyN default — was what ``formwarp`` *optimised with*, and it was not in
the panel that judged the result. The tuner could drive a backend with a metric
it was then unable to score.

So a metric is declared once here, with the properties that decide where it may
be used:

* **contrast** — the modality regimes it is *meaningful* in. This is the tag that
  earns its keep. Signed measures like ``lpc`` mean "more anti-correlated is
  better", which is right across a contrast inversion and actively wrong between
  two T1s, where they rank the worst warp first (measured at rho = -0.99 against
  every unsigned functional).
* **family** — what it is computed from. Excluding a metric from a jury has to
  exclude its whole family, because "different name" is not "different evidence".
* **differentiable** — whether an optimiser can descend on it, not merely score it.
* **needs_grid** — whether it needs a 3-D volume or works on flat in-mask vectors.
  The AFNI functionals are scattered-point measures; neighbourhood descriptors are
  not, and cannot be evaluated on a bag of voxels.

Why the new ones are worth having: on a real T1->MNI search, all eleven unsigned
AFNI functionals agreed at rank correlation >= 0.96. Fourteen judges were one
judge counted eleven times. LNCC, NGF and MIND are built from *structurally*
different evidence — windowed covariance, gradient orientation, and neighbourhood
self-similarity — so they are the first additions that can actually disagree.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from .cost import _separable_smooth_3d

_EPS = 1e-6

SAME = "same"
CROSS = "cross"
CONTRAST_REGIMES = (SAME, CROSS)


# ---------------------------------------------------------------------------
# Declaration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Metric:
    """One similarity measure and the facts that decide where it may be used.

    ``lower_is_better`` is not configurable: every metric in this project reports
    in AFNI's convention so that any two can be compared without a sign table.
    Implementations convert once, at the point of definition.
    """

    name: str
    long_name: str
    describe: str
    family: str  # correlation | histogram | localpearson | windowed | gradient | descriptor
    contrast: tuple[str, ...] = (SAME, CROSS)
    signed: bool = False  # rewards anti-correlation; only meaningful cross-modal
    needs_grid: bool = False  # needs a volume, not flat in-mask values
    # Scores transported LABELS rather than intensities, so it is only
    # available when the caller carries a segmentation for both sides. Kept
    # out of every panel unless asked for: a run without labels cannot
    # evaluate one, and a silent zero would look like a terrible warp.
    needs_labels: bool = False
    # Scored once for a whole COHORT rather than once per fit: it is a property of
    # the set of subjects in a common space, so there is no per-trial value of it
    # and `evaluate_metrics` cannot produce one.
    group: bool = False
    differentiable: bool = False  # an optimiser can descend on it
    afni: bool = False  # part of the 3dAllineate set, evaluated via allcost

    def usable_for(self, contrast: str) -> bool:
        return contrast in self.contrast


# The 3dAllineate set. Kept exactly as AFNI defines it — these are the numbers
# `ffs_util_cost` prints and they have to stay comparable to `3dAllineate
# -allcostX`. Tags added here; the arithmetic still lives in allcost.py.
_AFNI: list[Metric] = [
    Metric("ls", "leastsq", "1 - |Pearson r|", "correlation", afni=True),
    Metric("sp", "spearman", "1 - |Spearman rho|", "correlation", afni=True),
    Metric("mi", "mutualinfo", "-Mutual information", "histogram", afni=True),
    Metric("crM", "corratio_mul", "1 - |CR(b,s)*CR(s,b)|", "histogram", afni=True),
    Metric("nmi", "norm_mutualinfo", "H(b,s)/[H(b)+H(s)]", "histogram", afni=True),
    Metric("je", "jointentropy", "Joint entropy H(b,s)", "histogram", afni=True),
    Metric("hel", "hellinger", "-Hellinger distance", "histogram", afni=True),
    Metric("crA", "corratio_add", "1 - |CR(b,s)+CR(s,b)|", "histogram", afni=True),
    Metric("crU", "corratio_uns", "1 - |CR(s,b)|", "histogram", afni=True),
    Metric(
        "lss",
        "signedPcor",
        "Signed Pearson r (rewards anti-correlation)",
        "correlation",
        contrast=(CROSS,),
        signed=True,
        afni=True,
    ),
    Metric(
        "lpc",
        "localPcorSigned",
        "Local Pearson, signed",
        "localpearson",
        contrast=(CROSS,),
        signed=True,
        afni=True,
    ),
    Metric("lpa", "localPcorAbs", "1 - |local Pearson|", "localpearson", afni=True),
    Metric(
        "lpc+",
        "localPcor+Others",
        "lpc + weighted hel/mi/nmi/crA",
        "localpearson",
        contrast=(CROSS,),
        signed=True,
        afni=True,
    ),
    Metric(
        "lpa+", "localPcorAbs+Others", "lpa + weighted hel/mi/nmi/crA", "localpearson", afni=True
    ),
]

# Everything AFNI does not have. All grid-based and all differentiable, so they
# serve as optimiser objectives as well as judges — which is the point of one
# registry rather than two lists.
_EXTRA: list[Metric] = [
    Metric(
        "lncc",
        "localNCC",
        "1 - local normalised cross-correlation over a (2r+1)^3 box",
        "windowed",
        needs_grid=True,
        differentiable=True,
    ),
    Metric(
        "mse",
        "meansquare",
        "Weighted mean squared intensity difference",
        "intensity",
        contrast=(SAME,),
        needs_grid=True,
        differentiable=True,
    ),
    Metric(
        "ngf",
        "normgradfield",
        "1 - mean squared normalised-gradient alignment (edge orientation only)",
        "gradient",
        needs_grid=True,
        differentiable=True,
    ),
    Metric(
        "mind",
        "MIND",
        "SSD between modality-independent neighbourhood descriptors",
        "descriptor",
        needs_grid=True,
        differentiable=True,
    ),
    Metric(
        "mindssc",
        "MIND-SSC",
        "SSD between self-similarity-context descriptors (12-element MIND variant)",
        "descriptor",
        needs_grid=True,
        differentiable=True,
    ),
]


# Label-overlap measures. These are not image similarity at all: they score a
# manual segmentation carried through the warp against the target's own manual
# segmentation, so the referee is a human tracing rather than the intensities the
# fit was driven by. That independence is the whole point -- every intensity
# functional improves monotonically with overfit, and Dice on an independent
# label set does not have to.
#
# Reported as 1 - Dice so that lower is better, like everything else here.
_LABEL: list[Metric] = [
    Metric(
        "dice",
        "labelDice",
        "1 - mean per-label Dice of the transported segmentation",
        "label",
        needs_grid=True,
        needs_labels=True,
    ),
    Metric(
        "dice_q25",
        "labelDiceQ25",
        "1 - 25th-percentile per-label Dice (the worst quarter of parcels)",
        "label",
        needs_grid=True,
        needs_labels=True,
    ),
    Metric(
        "hd95",
        "labelHD95",
        "mean per-label 95th-percentile distance between boundaries, mm",
        "label",
        needs_grid=True,
        needs_labels=True,
    ),
    Metric(
        "assd",
        "labelSurfaceDistance",
        "mean per-label average distance between boundaries, mm",
        "label",
        needs_grid=True,
        needs_labels=True,
    ),
    Metric(
        "avd",
        "labelVolumeDifference",
        "mean per-label |volume difference| / target volume; blind to position",
        "label",
        needs_grid=True,
        needs_labels=True,
    ),
    Metric(
        "xdice",
        "crossSubjectDice",
        "1 - mean pairwise Dice between transported segs in a COMMON space",
        "label",
        needs_grid=True,
        needs_labels=True,
        group=True,
    ),
    Metric(
        "xdice_q25",
        "crossSubjectDiceQ25",
        "1 - 25th-percentile cross-subject Dice (the worst quarter of parcels)",
        "label",
        needs_grid=True,
        needs_labels=True,
        group=True,
    ),
]

METRICS: dict[str, Metric] = {m.name: m for m in (*_AFNI, *_EXTRA, *_LABEL)}

ALL_METRICS = list(METRICS)
AFNI_METRICS = [m.name for m in _AFNI]
GRID_METRICS = [m.name for m in _EXTRA]
LABEL_METRICS = [m.name for m in _LABEL]


def metric(name: str) -> Metric:
    if name not in METRICS:
        raise ValueError(f"unknown metric {name!r}; have {', '.join(ALL_METRICS)}")
    return METRICS[name]


def differentiable_metrics(contrast: str | None = None) -> list[str]:
    """Metrics an engine can optimise, optionally restricted to a contrast regime."""
    return [
        n
        for n, m in METRICS.items()
        if m.differentiable and (contrast is None or m.usable_for(contrast))
    ]


def panel_for(
    optimized: str | None = None,
    contrast: str = SAME,
    exclude: Sequence[str] = (),
    grid: bool = True,
    labels: bool = False,
) -> list[str]:
    """The metrics allowed to judge a fit produced under these conditions.

    Three filters, each of which changed an answer on real data:

    * **Contrast.** A metric is dropped unless it is meaningful in this regime.
      That is what keeps the signed measures out of a same-modality jury, where
      they rank the worst warp first.
    * **Family.** The optimised metric is excluded along with everything computed
      from the same quantity, so a cost cannot vote on its own fit through a
      sibling — ``lpa`` and ``lpa+`` are one number at rank correlation 1.00.
    * **Grid availability.** Neighbourhood metrics need a volume; a caller with
      only scattered in-mask values passes ``grid=False`` and gets the rest.
    * **Labels.** The overlap measures need a segmentation on both sides, which
      most runs do not have, so they are opt-in rather than filtered out.
    """
    if contrast not in CONTRAST_REGIMES:
        raise ValueError(f"contrast must be one of {CONTRAST_REGIMES}, got {contrast!r}")

    drop = set(exclude)
    if optimized:
        family = metric(optimized).family
        drop |= {n for n, m in METRICS.items() if m.family == family}

    panel = [
        n
        for n, m in METRICS.items()
        if n not in drop
        and m.usable_for(contrast)
        and (grid or not m.needs_grid)
        and (labels or not m.needs_labels)
    ]
    if not panel:
        raise ValueError(
            f"empty judging panel: optimizing {optimized!r} under contrast "
            f"{contrast!r} excludes every metric"
        )
    return panel


def describe_metrics(contrast: str | None = None) -> str:
    """A table of what exists and where each one applies."""
    lines = [
        f"  {'name':9s} {'family':13s} {'contrast':11s} {'opt':4s} {'grid':5s} description",
        "  " + "-" * 96,
    ]
    for name, m in METRICS.items():
        if contrast and not m.usable_for(contrast):
            continue
        lines.append(
            f"  {name:9s} {m.family:13s} {'/'.join(m.contrast):11s} "
            f"{'yes' if m.differentiable else '-':4s} "
            f"{'yes' if m.needs_grid else '-':5s} {m.describe}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Implementations of the non-AFNI metrics
# ---------------------------------------------------------------------------


def _grad3(vol: Tensor) -> Tensor:
    """(3, nz, ny, nx) central-difference gradient, replicating at the faces."""
    out = []
    for dim in range(3):
        g = torch.zeros_like(vol)
        sl = [slice(None)] * 3
        lo, hi = list(sl), list(sl)
        lo[dim], hi[dim] = slice(0, -2), slice(2, None)
        mid = list(sl)
        mid[dim] = slice(1, -1)
        g[tuple(mid)] = 0.5 * (vol[tuple(hi)] - vol[tuple(lo)])
        out.append(g)
    return torch.stack(out, dim=0)


def ngf_volume_cost(
    base: Tensor, moving: Tensor, weight: Tensor | None = None, eta: float | None = None
) -> Tensor:
    """Dense normalised-gradient-field cost (Haber & Modersitzki), lower = better.

    Compares only the *orientation* of intensity change, through
    ``(grad_a . grad_b)^2 / (|grad_a|^2_eta |grad_b|^2_eta)``, which is why it
    survives a contrast inversion: flipping a modality negates both gradients and
    the square is unchanged. The ``eta`` floor is what stops flat noisy regions
    from contributing a full-strength random orientation.

    Differs from :func:`bbr.ngf_cost`, which scores a *point cloud* of extracted
    anatomical edges against one gradient field. This is the volume-to-volume form
    the registry needs, where neither side has been reduced to edges first.
    """
    ga, gb = _grad3(base), _grad3(moving)
    if eta is None:
        # Scale from the data rather than a constant: the images may be in any
        # units, and a fixed floor would silently become "ignore everything" or
        # "trust everything" depending on the scaling.
        mag = torch.sqrt((ga * ga).sum(0))
        pos = mag[mag > 0]
        eta = float(pos.median()) if pos.numel() else 1.0
    e2 = float(eta) ** 2

    dot = (ga * gb).sum(0)
    na = (ga * ga).sum(0) + e2
    nb = (gb * gb).sum(0) + e2
    aligned = (dot * dot) / (na * nb)

    if weight is None:
        return 1.0 - aligned.mean()
    w = weight.clamp(min=0)
    return 1.0 - (w * aligned).sum() / w.sum().clamp(min=_EPS)


# The six-neighbourhood MIND uses, as (dz, dy, dx) voxel offsets.
_MIND_SIX = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

# The twelve SSC pairs: every pair of six-neighbours at Euclidean distance sqrt(2),
# i.e. the ones sharing a face-diagonal. SSC measures neighbour-to-neighbour rather
# than centre-to-neighbour, which is what removes the centre patch's noise from
# every element of the descriptor.
_SSC_PAIRS = tuple(
    (i, j)
    for i in range(6)
    for j in range(i + 1, 6)
    if sum((_MIND_SIX[i][k] - _MIND_SIX[j][k]) ** 2 for k in range(3)) == 2
)


def _shift(vol: Tensor, off: tuple[int, int, int]) -> Tensor:
    """Translate by whole voxels, replicating the edge rather than wrapping."""
    out = vol
    for dim, delta in enumerate(off):
        if delta:
            out = torch.roll(out, shifts=delta, dims=dim)
            idx = [slice(None)] * 3
            idx[dim] = slice(0, delta) if delta > 0 else slice(delta, None)
            edge = [slice(None)] * 3
            edge[dim] = slice(delta, delta + 1) if delta > 0 else slice(delta - 1, delta)
            out = out.clone()
            out[tuple(idx)] = out[tuple(edge)]
    return out


def _patch_ssd(vol: Tensor, off: tuple[int, int, int], radius: float) -> Tensor:
    """Mean squared difference between a patch at x and the patch at x+off."""
    d = vol - _shift(vol, off)
    return _separable_smooth_3d(d * d, radius, kernel_type="box")


def mind_descriptor(vol: Tensor, radius: float = 1.0, ssc: bool = False) -> Tensor:
    """(C, nz, ny, nx) MIND or MIND-SSC descriptor field.

    Each channel is ``exp(-Dp / V)`` for one neighbour offset, where ``Dp`` is the
    patch distance in that direction and ``V`` the local variance estimate. The
    descriptor is normalised by its own per-voxel maximum, which is what makes it
    modality independent: it encodes the *shape* of the local self-similarity, and
    any monotonic intensity remapping leaves that shape intact.

    ``ssc=True`` measures between pairs of neighbours instead of from the centre
    outward. That drops the centre patch — and hence the centre voxel's noise —
    out of every channel, which is the improvement SSC exists for.
    """
    dists = [_patch_ssd(vol, off, radius) for off in _MIND_SIX]
    if ssc:
        # Distance between two neighbour patches, via the patch centred between
        # them; the difference of the two shifted volumes is exactly that.
        chans = []
        for i, j in _SSC_PAIRS:
            d = _shift(vol, _MIND_SIX[i]) - _shift(vol, _MIND_SIX[j])
            chans.append(_separable_smooth_3d(d * d, radius, kernel_type="box"))
    else:
        chans = dists

    stack = torch.stack(chans, dim=0)
    # Variance estimate from the six-neighbourhood, floored so that a perfectly
    # flat region yields a finite (and uninformative) descriptor rather than NaN.
    var = torch.stack(dists, dim=0).mean(dim=0).clamp(min=_EPS)
    desc = torch.exp(-stack / var)
    return desc / desc.max(dim=0, keepdim=True).values.clamp(min=_EPS)


def mind_cost(
    base: Tensor,
    moving: Tensor,
    weight: Tensor | None = None,
    radius: float = 1.0,
    ssc: bool = False,
) -> Tensor:
    """Mean absolute difference between MIND descriptors, lower = better.

    The standard modality-independent measure for *deformable* multimodal
    registration. Intensity-statistic measures (MI, correlation ratio) compare
    global histograms and carry no local structural information, which is why they
    suit affine alignment better than deformation; MIND turns each image into a
    field of local self-similarity and compares those pointwise.
    """
    da = mind_descriptor(base, radius, ssc)
    db = mind_descriptor(moving, radius, ssc)
    diff = (da - db).abs().mean(dim=0)
    if weight is None:
        return diff.mean()
    w = weight.clamp(min=0)
    return (w * diff).sum() / w.sum().clamp(min=_EPS)


def label_dice(base_labels: Tensor, moving_labels: Tensor) -> Tensor:
    """Per-label Dice for two integer label volumes already on a common grid.

    Background (0) is dropped, and so is any label absent from *both* volumes --
    an unscorable label is not a Dice of zero, and averaging one in would punish
    a config for a parcel nobody drew. A label present in one volume and not the
    other legitimately scores 0.

    Three ``bincount`` passes rather than a per-label loop or a one-hot stack:
    on a 256x300x256 cohort volume the one-hot form is 33 x 19.7 M elements, and
    the loop is 33 full passes over the volume for arithmetic that is three.
    """
    if base_labels.shape != moving_labels.shape:
        raise ValueError(
            f"label volumes must share a grid: {tuple(base_labels.shape)} vs "
            f"{tuple(moving_labels.shape)}"
        )
    a = base_labels.reshape(-1).round().long()
    b = moving_labels.reshape(-1).round().long()
    if a.numel() and (int(a.min()) < 0 or int(b.min()) < 0):
        raise ValueError("label volumes must be non-negative integers")
    n = int(max(int(a.max()), int(b.max()))) + 1 if a.numel() else 1

    inter = torch.bincount(a[a == b], minlength=n)[:n].double()
    na = torch.bincount(a, minlength=n)[:n].double()
    nb = torch.bincount(b, minlength=n)[:n].double()

    denom = (na + nb)[1:]
    dice = 2.0 * inter[1:] / denom.clamp(min=1.0)
    return dice[denom > 0]


def _label_boundary(labels: Tensor) -> Tensor:
    """Voxels with a face neighbour of another label (or on the volume's edge)."""
    padded = labels.new_full([n + 2 for n in labels.shape], -1)
    padded[1:-1, 1:-1, 1:-1] = labels
    edge = torch.zeros_like(labels, dtype=torch.bool)
    for axis in range(3):
        for shift in (0, 2):
            sl = [slice(1, -1)] * 3
            sl[axis] = slice(shift, shift + labels.shape[axis])
            edge |= padded[tuple(sl)] != labels
    return edge & (labels > 0)


def _nearest(a: Tensor, b: Tensor, max_queries: int, tile: int = 2**27) -> Tensor:
    """Distance from points of ``a`` (evenly thinned to ``max_queries``) to the nearest ``b``."""
    from ..utils import full_fp32_matmul

    if len(a) > max_queries:
        a = a[torch.linspace(0, len(a) - 1, max_queries, device=a.device).long()]
    # Which point is nearest comes from one matrix product, fast but only good to ~1e-3 mm^2;
    # how far it is comes from the coordinates. Boundary voxels are much further apart than
    # that error, so the choice is right and the distance exact.
    mid = b.mean(0)
    qa, qb = a - mid, b - mid
    half = 0.5 * (qb * qb).sum(1)
    step = max(1, tile // len(b))
    with full_fp32_matmul():  # the registration tools allow TF32, whose error spans several voxels
        near = torch.cat([(q @ qb.T).sub_(half).argmax(1) for q in qa.split(step)])
    return (a - b[near]).norm(dim=1)


def label_surface_summary(
    base_labels: Tensor,
    moving_labels: Tensor,
    voxdims: tuple[float, float, float] = (1.0, 1.0, 1.0),
    max_queries: int = 20000,
) -> dict[str, float]:
    """Mean over labels of HD95 and average surface distance (mm), and of volume difference.

    ``voxdims`` is (dx, dy, dz). Both directions are pooled, as in the benchmark. A label
    missing on one side has no distance and is left out of the two distances (Dice already
    scores it 0) but counts as a full miss in the volume difference."""
    a, b = base_labels.round().int(), moving_labels.round().int()
    mm = torch.tensor([voxdims[2], voxdims[1], voxdims[0]], device=a.device, dtype=torch.float32)

    def points(lab: Tensor) -> tuple[Tensor, Tensor]:
        at = _label_boundary(lab).nonzero()
        ids = lab[at[:, 0], at[:, 1], at[:, 2]].long()
        order = torch.argsort(ids, stable=True)
        return at[order].float() * mm, torch.bincount(ids, minlength=n)

    n = int(max(a.max(), b.max())) + 1
    (pa, ca), (pb, cb) = points(a), points(b)
    qa, qb = pa.split(ca.tolist()), pb.split(cb.tolist())
    hd, sd = [], []
    for k in ((ca > 0) & (cb > 0)).nonzero()[:, 0].tolist():
        d = torch.cat([_nearest(qa[k], qb[k], max_queries), _nearest(qb[k], qa[k], max_queries)])
        hd.append(torch.quantile(d, 0.95))
        sd.append(d.mean())
    va = torch.bincount(a.reshape(-1), minlength=n)[1:].float()
    vb = torch.bincount(b.reshape(-1), minlength=n)[1:].float()
    drawn = va > 0
    if not hd:
        return {"hd95": float("nan"), "assd": float("nan"), "avd": float("nan")}
    return {
        "hd95": float(torch.stack(hd).mean()),
        "assd": float(torch.stack(sd).mean()),
        "avd": float(((vb - va).abs() / va.clamp(min=1))[drawn].mean()),
    }


def label_dice_summary(base_labels: Tensor, moving_labels: Tensor) -> dict[str, float]:
    """Mean and 25th-percentile Dice, the two numbers a label panel is read on.

    The mean is deliberately over *labels* and not over voxels: on this kind of
    parcellation the largest three parcels hold several times the voxels of the
    smallest, so a voxel-weighted mean lets them decide the ranking on their own.
    The quartile is the robustness axis -- it catches the config that wins on
    average by wrecking a few regions -- and it costs nothing once the per-label
    vector exists.
    """
    d = label_dice(base_labels, moving_labels)
    if d.numel() == 0:
        return {"mean": 0.0, "q25": 0.0, "n_labels": 0}
    return {
        "mean": float(d.mean()),
        "q25": float(torch.quantile(d.float(), 0.25)),
        "n_labels": int(d.numel()),
    }


def cross_subject_detail(segs: Sequence[Tensor], names: Sequence[str] | None = None) -> dict:
    """Every number behind :func:`cross_subject_dice`, for a diagnostic table.

    The summary answers "how well does this cohort agree"; this answers "where
    does it not". Returns the label ids actually drawn, the per-label Dice
    averaged over pairs, the full pair-by-label matrix, and how many subjects
    carry each label -- the last is what makes a missing parcel legible as
    missing rather than as a region everybody got wrong.
    """
    n = len(segs)
    if n < 2:
        raise ValueError(f"cross-subject agreement needs at least 2 subjects, got {n}")
    tags = list(names) if names is not None else [str(i) for i in range(n)]

    n_lab = max(int(s.max()) for s in segs) + 1
    counts = [torch.bincount(s.reshape(-1).long(), minlength=n_lab)[:n_lab].double() for s in segs]
    present = torch.stack([c > 0 for c in counts]).sum(0)  # subjects carrying each label

    pairs, rows = [], []
    for i in range(n):
        a = segs[i].reshape(-1).long()
        for j in range(i + 1, n):
            b = segs[j].reshape(-1).long()
            joint = torch.bincount(a * n_lab + b, minlength=n_lab * n_lab)
            inter = joint[: n_lab * n_lab].reshape(n_lab, n_lab).diagonal().double()
            denom = counts[i] + counts[j]
            rows.append(torch.where(denom > 0, 2.0 * inter / denom.clamp(min=1.0), torch.nan))
            pairs.append((tags[i], tags[j]))
            del b, joint, inter
        del a

    matrix = torch.stack(rows)  # (n_pairs, n_lab)
    labels = [k for k in range(1, n_lab) if int(present[k]) > 0]
    idx = torch.tensor(labels, device=matrix.device)
    return {
        "labels": labels,
        "pairs": pairs,
        "per_pair_label": matrix[:, idx],  # (n_pairs, n_labels)
        "per_label": torch.nanmean(matrix[:, idx], dim=0),
        "present": present[idx],
        "volumes": torch.stack([c[idx] for c in counts]),  # (n_subjects, n_labels)
    }


def label_overlap_stack(segs: Sequence[Tensor], labels: Sequence[int]) -> Tensor:
    """(n_labels, nz, ny, nx) fraction of the cohort placing each label at each voxel.

    The AFNI overlap-probability picture, one frame per parcel. 1.0 means every
    subject that *has* this label put it here.

    The denominator is the number of subjects carrying the label at all, not the
    cohort size, so a parcel nobody traced in four subjects is not reported as a
    region the other twelve got wrong. That distinction is the whole reason a
    per-label stack beats a single agreement map.
    """
    counts = torch.zeros((len(labels),) + tuple(segs[0].shape), dtype=torch.float32)
    for k, lab in enumerate(labels):
        present = 0
        for seg in segs:
            hit = seg == lab
            if bool(hit.any()):
                present += 1
                counts[k] += hit.float().cpu()
        counts[k] /= max(present, 1)
    return counts


def cross_subject_dice(segs: Sequence[Tensor]) -> dict[str, float]:
    """Label agreement among a whole cohort warped into one common space.

    Every unordered pair of transported segmentations is compared label by label,
    and the per-label Dice is averaged over pairs before anything is averaged over
    labels. This is the quantity a group analysis actually cares about: whether a
    voxel in template space means the same anatomy in every subject.

    **It is not an independent referee, and must not be read as one.** Both sides
    move when the settings change -- unlike the direct pairwise protocol, where
    the target's tracing is fixed -- so a config that drives every brain harder
    onto the template can raise this number by making the errors agree rather than
    by making them small. Correlated error looks like agreement. Read it against
    the direct pairwise result, the regularity gate, or both.

    One ``bincount`` over the joint index per pair, which yields the whole
    confusion matrix at once: ``a * n + b`` has the intersections on its diagonal.
    At sixteen subjects that is 120 passes rather than 360.
    """
    n = len(segs)
    if n < 2:
        raise ValueError(f"cross-subject agreement needs at least 2 subjects, got {n}")
    shape = tuple(segs[0].shape)
    if any(tuple(s.shape) != shape for s in segs):
        raise ValueError("all transported segmentations must share the common-space grid")

    n_lab = max(int(s.max()) for s in segs) + 1
    device = segs[0].device
    counts = [torch.bincount(s.reshape(-1).long(), minlength=n_lab)[:n_lab].double() for s in segs]

    total = torch.zeros(n_lab, dtype=torch.float64, device=device)
    seen = torch.zeros(n_lab, dtype=torch.float64, device=device)
    n_pairs = 0
    for i in range(n):
        a = segs[i].reshape(-1).long()
        for j in range(i + 1, n):
            b = segs[j].reshape(-1).long()
            joint = torch.bincount(a * n_lab + b, minlength=n_lab * n_lab)
            inter = joint[: n_lab * n_lab].reshape(n_lab, n_lab).diagonal().double()
            denom = counts[i] + counts[j]
            total += torch.where(denom > 0, 2.0 * inter / denom.clamp(min=1.0), 0.0)
            seen += (denom > 0).double()
            n_pairs += 1
            del b, joint, inter
        del a

    per_label = (total[1:] / seen[1:].clamp(min=1.0))[seen[1:] > 0]
    if per_label.numel() == 0:
        return {"mean": 0.0, "q25": 0.0, "n_labels": 0, "n_pairs": n_pairs}
    return {
        "mean": float(per_label.mean()),
        "q25": float(torch.quantile(per_label.float(), 0.25)),
        "n_labels": int(per_label.numel()),
        "n_pairs": n_pairs,
    }


def overlap_probability(segs: Sequence[Tensor]) -> Tensor:
    """Per-voxel fraction of the cohort whose transported label wins that voxel.

    The picture behind AFNI's own comparison figure: at each voxel, how much of
    the cohort agrees on whatever label is most common there, with voxels nobody
    labelled left at zero. 1.0 means every subject put the same parcel there.

    A map rather than a number on purpose -- a summary says one method agrees
    more, a map says *where*, and the where is what a reader believes.
    """
    n = len(segs)
    if n < 2:
        raise ValueError(f"an overlap map needs at least 2 subjects, got {n}")
    n_lab = max(int(s.max()) for s in segs) + 1
    votes = torch.zeros((n_lab,) + tuple(segs[0].shape), dtype=torch.int16, device=segs[0].device)
    for s in segs:
        votes.scatter_add_(0, s.long().unsqueeze(0), torch.ones_like(votes[:1], dtype=torch.int16))
    votes[0] = 0  # background is not a label anyone agrees about
    best = votes.max(dim=0).values.float() / float(n)
    del votes
    return best


# ---------------------------------------------------------------------------
# One evaluation surface
# ---------------------------------------------------------------------------


@dataclass
class MetricInputs:
    """Everything any metric here might need, on a common grid.

    Carrying the volumes rather than only the flat in-mask values is what lets one
    call serve both families. The AFNI functionals are computed from scattered
    points and the neighbourhood metrics from the grid; asking the caller to
    prepare each separately is how the two lists drifted apart in the first place.
    """

    base: Tensor  # (nz, ny, nx)
    moving: Tensor  # (nz, ny, nx), already resampled onto the base grid
    weight: Tensor | None = None  # (nz, ny, nx)
    # Integer segmentations on the same grid, for the label-overlap measures.
    # ``moving_labels`` must have been carried through the SAME transform that
    # produced ``moving`` -- see tunewarp.Referee.transport_labels.
    base_labels: Tensor | None = None
    moving_labels: Tensor | None = None
    voxdims: tuple[float, float, float] = (1.0, 1.0, 1.0)
    overlap: float | None = None
    cc_radius: int = 4
    mind_radius: float = 1.0
    ngf_eta: float | None = None
    bloktype: str = "tohd"
    extra: dict[str, Any] = field(default_factory=dict)


def evaluate_metrics(inp: MetricInputs, names: Sequence[str] | None = None) -> dict[str, float]:
    """Evaluate any mix of AFNI and grid metrics in one call, AFNI sign convention.

    The AFNI names are delegated to :mod:`allcost` rather than reimplemented, so
    the numbers stay bit-comparable with ``3dAllineate -allcostX`` and with every
    result already recorded.
    """
    want = list(names) if names is not None else list(ALL_METRICS)
    unknown = [n for n in want if n not in METRICS]
    if unknown:
        raise ValueError(f"unknown metric(s): {', '.join(unknown)}")

    out: dict[str, float] = {}

    afni_want = [n for n in want if METRICS[n].afni]
    if afni_want:
        from .allcost import build_cost_inputs, evaluate_all_costs

        cost_inp = build_cost_inputs(
            inp.base,
            inp.moving,
            inp.weight,
            inp.voxdims,
            inp.overlap if inp.overlap is not None else 1.0,
            inp.bloktype,
        )
        out.update(evaluate_all_costs(cost_inp, costs=afni_want))
        del cost_inp

    for name in want:
        if METRICS[name].afni:
            continue
        out[name] = float(_grid_metric(name, inp))
    return {n: out[n] for n in want}


def _grid_metric(name: str, inp: MetricInputs) -> Tensor:
    w = inp.weight if inp.weight is not None else torch.ones_like(inp.base)
    if name == "lncc":
        from .formwarp import _local_cc_cost

        return _local_cc_cost(inp.base, inp.moving, inp.cc_radius, w)
    if name == "mse":
        return (w * (inp.base - inp.moving) ** 2).sum() / w.sum().clamp(min=_EPS)
    if name == "ngf":
        return ngf_volume_cost(inp.base, inp.moving, inp.weight, inp.ngf_eta)
    if name in ("mind", "mindssc"):
        return mind_cost(inp.base, inp.moving, inp.weight, inp.mind_radius, ssc=(name == "mindssc"))
    if name in ("xdice", "xdice_q25"):
        raise ValueError(
            f"{name} is a whole-cohort measure and has no per-trial value; it is "
            "computed by the group scorer once every subject has been warped"
        )
    if name in ("dice", "dice_q25", "hd95", "assd", "avd"):
        if inp.base_labels is None or inp.moving_labels is None:
            raise ValueError(
                f"{name} needs base_labels and moving_labels; this run carries no "
                "segmentation, so the label panel cannot be scored"
            )
        if name in ("hd95", "assd", "avd"):
            surface = inp.extra.get("_surface_summary")
            if surface is None:
                surface = label_surface_summary(inp.base_labels, inp.moving_labels, inp.voxdims)
                inp.extra["_surface_summary"] = surface
            return torch.tensor(surface[name])
        # dice and dice_q25 are two readings of one per-label vector, and both are
        # normally asked for together, so the vector is computed once per call.
        summary = inp.extra.get("_dice_summary")
        if summary is None:
            summary = label_dice_summary(inp.base_labels, inp.moving_labels)
            inp.extra["_dice_summary"] = summary
        return torch.tensor(1.0 - summary["mean" if name == "dice" else "q25"])
    raise ValueError(f"no grid implementation for {name!r}")


def differentiable_cost(
    name: str,
    base: Tensor,
    moving: Tensor,
    weight: Tensor | None = None,
    **kwargs: Any,
) -> Tensor:
    """A metric as a differentiable scalar, for use as an optimiser objective.

    The other half of "one surface": the same declaration that says a metric may
    judge a result also says whether an engine may descend on it, and this is
    where that promise is honoured.
    """
    spec = metric(name)
    if not spec.differentiable:
        raise ValueError(
            f"{name} is not differentiable; optimisable metrics are "
            f"{', '.join(differentiable_metrics())}"
        )
    inp = MetricInputs(base=base, moving=moving, weight=weight, **kwargs)
    return _grid_metric(name, inp)


def check_contrast(name: str, contrast: str) -> None:
    """Raise if a metric is being used in a regime where it is meaningless.

    Worth failing loudly over: a signed metric on same-modality data does not
    degrade gracefully, it optimises for the wrong answer.
    """
    spec = metric(name)
    if not spec.usable_for(contrast):
        raise ValueError(
            f"metric {name!r} is not meaningful for {contrast}-modality data "
            f"(it applies to: {', '.join(spec.contrast)}). "
            + (
                "Signed measures reward anti-correlation, which is right across a "
                "contrast inversion and wrong between two images of the same type."
                if spec.signed
                else ""
            )
        )


__all__ = [
    "AFNI_METRICS",
    "PATCH_METRICS",
    "batched_patch_cost",
    "ALL_METRICS",
    "CONTRAST_REGIMES",
    "CROSS",
    "GRID_METRICS",
    "LABEL_METRICS",
    "METRICS",
    "SAME",
    "Metric",
    "MetricInputs",
    "check_contrast",
    "describe_metrics",
    "differentiable_cost",
    "differentiable_metrics",
    "evaluate_metrics",
    "cross_subject_detail",
    "cross_subject_dice",
    "label_overlap_stack",
    "label_dice",
    "label_dice_summary",
    "metric",
    "mind_cost",
    "mind_descriptor",
    "ngf_volume_cost",
    "overlap_probability",
    "panel_for",
]


# ---------------------------------------------------------------------------
# Patch-wise forms, so the qwarp engine can optimise these too
# ---------------------------------------------------------------------------
#
# qwarp optimises shrinking overlapping patches rather than a whole field, and its
# cost is evaluated on flat ``(B, V)`` patch vectors. The neighbourhood metrics
# need the 3-D structure back, which is available: a patch is an ``(nzh, nyh, nxh)``
# block that was flattened, so it can simply be reshaped. Everything below returns
# **higher = better**, matching what the engine's other patch costs return before it
# negates them.

PATCH_METRICS = ("lncc", "mse", "ngf", "mind", "mindssc")


def _shift_batched(v: Tensor, off: tuple[int, int, int]) -> Tensor:
    """Whole-voxel translate of a (B, 1, D, H, W) block, replicating the edge."""
    out = v
    for axis, delta in enumerate(off):
        if not delta:
            continue
        dim = axis + 2
        out = torch.roll(out, shifts=delta, dims=dim)
        idx: list = [slice(None)] * 5
        edge: list = [slice(None)] * 5
        if delta > 0:
            idx[dim], edge[dim] = slice(0, delta), slice(delta, delta + 1)
        else:
            idx[dim], edge[dim] = slice(delta, None), slice(delta - 1, delta)
        out = out.clone()
        out[tuple(idx)] = out[tuple(edge)]
    return out


def _grad_batched(v: Tensor) -> Tensor:
    """(B, 3, D, H, W) central-difference gradient of a (B, 1, D, H, W) block."""
    comps = []
    for axis in range(3):
        hi = _shift_batched(v, tuple(-1 if a == axis else 0 for a in range(3)))
        lo = _shift_batched(v, tuple(1 if a == axis else 0 for a in range(3)))
        comps.append(0.5 * (hi - lo))
    return torch.cat(comps, dim=1)


def batched_patch_cost(
    name: str,
    base_patches: Tensor,
    warped_patches: Tensor,
    weight_patches: Tensor,
    nzh: int,
    nyh: int,
    nxh: int,
    cc_radius: int = 4,
    mind_radius: float = 1.0,
    ngf_eta: float | None = None,
) -> Tensor:
    """One grid metric evaluated per patch: ``(B, V)`` in, ``(B,)`` out.

    Higher is better, so the caller negates it exactly as it does for the local
    Pearson costs.
    """
    from .cost import _batched_separable_smooth_3d, _make_kernel_1d

    b = base_patches.shape[0]
    x = base_patches.reshape(b, 1, nzh, nyh, nxh)
    y = warped_patches.reshape(b, 1, nzh, nyh, nxh)
    w = weight_patches.reshape(b, 1, nzh, nyh, nxh).clamp(min=0)
    wsum = w.sum(dim=(1, 2, 3, 4)).clamp(min=_EPS)

    if name == "mse":
        return -(w * (x - y) ** 2).sum(dim=(1, 2, 3, 4)) / wsum

    if name == "lncc":
        # The window has to fit inside the patch, or every voxel sees the same
        # (whole-patch) statistics and the local metric silently becomes a global
        # one -- which is precisely the information qwarp's small patches carry.
        radius = max(1.0, min(float(cc_radius), (min(nzh, nyh, nxh) - 1) / 2.0))
        kernel = _make_kernel_1d("box", radius, base_patches.device)

        def sm(v: Tensor) -> Tensor:
            return _batched_separable_smooth_3d(v, kernel)

        sw = sm(w).clamp(min=_EPS)
        mx, my = sm(w * x) / sw, sm(w * y) / sw
        vxx = (sm(w * x * x) / sw - mx * mx).clamp(min=_EPS)
        vyy = (sm(w * y * y) / sw - my * my).clamp(min=_EPS)
        vxy = sm(w * x * y) / sw - mx * my
        local = (vxy * vxy) / (vxx * vyy)
        return (w * local).sum(dim=(1, 2, 3, 4)) / wsum

    if name == "ngf":
        ga, gb = _grad_batched(x), _grad_batched(y)
        if ngf_eta is None:
            mag = ga.pow(2).sum(dim=1, keepdim=True).sqrt()
            eta = mag.flatten(1).median(dim=1).values.clamp(min=_EPS).view(b, 1, 1, 1, 1)
        else:
            eta = torch.full((b, 1, 1, 1, 1), float(ngf_eta), device=x.device)
        e2 = eta * eta
        dot = (ga * gb).sum(dim=1, keepdim=True)
        na = ga.pow(2).sum(dim=1, keepdim=True) + e2
        nb = gb.pow(2).sum(dim=1, keepdim=True) + e2
        return (w * (dot * dot) / (na * nb)).sum(dim=(1, 2, 3, 4)) / wsum

    if name in ("mind", "mindssc"):
        kernel = _make_kernel_1d("box", float(mind_radius), base_patches.device)

        def desc(v: Tensor) -> Tensor:
            dists = [
                _batched_separable_smooth_3d((v - _shift_batched(v, o)) ** 2, kernel)
                for o in _MIND_SIX
            ]
            if name == "mindssc":
                chans = [
                    _batched_separable_smooth_3d(
                        (_shift_batched(v, _MIND_SIX[i]) - _shift_batched(v, _MIND_SIX[j])) ** 2,
                        kernel,
                    )
                    for i, j in _SSC_PAIRS
                ]
            else:
                chans = dists
            stack = torch.cat(chans, dim=1)
            var = torch.cat(dists, dim=1).mean(dim=1, keepdim=True).clamp(min=_EPS)
            d = torch.exp(-stack / var)
            return d / d.max(dim=1, keepdim=True).values.clamp(min=_EPS)

        # The base descriptor is constant -- the base does not move -- so it is
        # built once under no_grad. Keeping it in the graph doubled peak memory and
        # bought nothing; MIND-SSC's twelve channels put a 193^3 run out of memory.
        with torch.no_grad():
            dx = desc(x)
        diff = (dx - desc(y)).abs().mean(dim=1, keepdim=True)
        del dx
        return -(w * diff).sum(dim=(1, 2, 3, 4)) / wsum

    raise ValueError(f"{name!r} has no patch-wise form; have {', '.join(PATCH_METRICS)}")
