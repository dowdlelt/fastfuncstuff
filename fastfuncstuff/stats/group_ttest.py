"""
Group-level t-tests on one map per subject (the 3dttest++ model).

The fits follow 3dttest++'s output conventions exactly (sub-brick order,
labels, degrees of freedom), because that is what an AFNI user will compare
against:

* one-sample: ``A_mean, A_Tstat`` then a (slope, t) pair per covariate;
  dof = n - 1 - q.
* two-sample: the A-B block (pooled model, a separate intercept *and separate
  slopes* per set, dof = nA + nB - 2 - 2q), then each set's own one-sample
  block.  ``-unpooled`` gives Welch with Satterthwaite dof, and every brick is
  reported as z (3dttest++ forces ``-toz`` there).
* paired: a one-sample test of A-B, then each set alone; set B borrows set A's
  covariates (3dttest++ does the same).

The null used for cluster inference (:class:`OlsNull`) never refits voxel by
voxel: the flipped/permuted data enter only through ``Q^T y*`` and
``||y*||^2``, and the latter is invariant under sign flips and permutations,
so a batch of null t-maps is a couple of GEMMs against the residual matrix.
With covariates, a permutation moves each subject's covariates with its data
and re-centres them within the new sets (3dttest++ since March 2020), so the
design changes per iteration; only its small per-iteration factor is
recomputed, never the voxel side.  See [[Group-level inference]] in the wiki.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor

CENTER_MODES = ("DIFF", "SAME", "NONE")


# ---------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------


@dataclass
class TtestDesign:
    """What 3dttest++ calls the test: the sets, the pairing and the covariates."""

    n_a: int
    n_b: int = 0
    label_a: str = "SetA"
    label_b: str = "SetB"
    paired: bool = False
    unpooled: bool = False
    cov_a: np.ndarray | None = None  # [nA, q]
    cov_b: np.ndarray | None = None  # [nB, q]
    cov_names: tuple[str, ...] = ()
    center: str = "DIFF"

    def __post_init__(self) -> None:
        self.center = self.center.upper()
        if self.center not in CENTER_MODES:
            raise ValueError(f"center must be one of {CENTER_MODES}, got {self.center!r}")
        if self.paired and self.n_a != self.n_b:
            raise ValueError(f"-paired needs equal set sizes (A has {self.n_a}, B {self.n_b})")
        if self.paired and self.unpooled:
            raise ValueError("-paired and -unpooled are alternatives")
        if self.unpooled and self.n_b == 0:
            raise ValueError("-unpooled needs two sets")
        if self.q and self.unpooled:
            # 3dttest++ silently switches to pooled here; say so instead.
            raise ValueError("covariates need the pooled model: drop -unpooled")
        if self.q:
            if self.cov_a is None or self.cov_a.shape != (self.n_a, self.q):
                raise ValueError("cov_a must be [nA, q]")
            if self.two_sets and self.cov_b is None:
                raise ValueError("cov_b missing for set B")

    @property
    def q(self) -> int:
        return len(self.cov_names)

    @property
    def two_sets(self) -> bool:
        return self.n_b > 0

    def centered_covariates(
        self, perm: np.ndarray | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Covariates as they enter the model, after ``-center``.

        ``perm`` (length nA+nB) relabels the sets for a permutation null: row
        ``i`` of the stacked A-then-B covariates becomes subject ``perm[i]``'s,
        and centring is redone within the new sets, as 3dttest++'s
        ``TT_matrix_setup`` permutes the raw columns before ``TT_centerize``.
        """
        if not self.q:
            return None, None
        ca = np.asarray(self.cov_a, dtype=np.float64)
        cb = None
        if self.two_sets:
            cb = ca.copy() if self.paired else np.asarray(self.cov_b, dtype=np.float64)
        if perm is not None:
            if cb is None or self.paired:
                raise ValueError("covariate permutation needs two independent sets")
            both = np.vstack([ca, cb])[np.asarray(perm)]
            ca, cb = both[: self.n_a], both[self.n_a :]
        if self.center == "NONE":
            return ca, cb
        if self.center == "SAME" and cb is not None and not self.paired:
            mu = np.concatenate([ca, cb]).mean(axis=0)
            return ca - mu, cb - mu
        return ca - ca.mean(axis=0), (None if cb is None else cb - cb.mean(axis=0))


def one_sample_matrix(cov: np.ndarray | None, n: int) -> np.ndarray:
    """``[n, 1+q]``: intercept then covariates."""
    one = np.ones((n, 1))
    return one if cov is None else np.hstack([one, cov])


def two_sample_matrix(ca: np.ndarray | None, cb: np.ndarray | None, na: int, nb: int):
    """``[nA+nB, 2+2q]`` with a separate intercept and slopes per set.

    Columns are ``[1_A, cov_A..., 1_B, cov_B...]`` so the A-B contrasts are
    ``e_k - e_{k+1+q}`` for k = intercept, each covariate.
    """
    xa = one_sample_matrix(ca, na)
    xb = one_sample_matrix(cb, nb)
    p = xa.shape[1]
    x = np.zeros((na + nb, 2 * p))
    x[:na, :p] = xa
    x[na:, p:] = xb
    return x


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


@dataclass
class OlsFit:
    """Contrast estimates and t for one OLS model on [N, V] data."""

    est: Tensor  # [k, V]
    t: Tensor  # [k, V]
    dof: int


def ols_contrasts(y: Tensor, x: np.ndarray, contrasts: np.ndarray) -> OlsFit:
    """OLS of ``y`` [N, V] on ``x`` [N, p]; t for each row of ``contrasts`` [k, p].

    The design is tiny, so it is factored once in float64 on the host; only the
    [N, V] products touch the device.  A voxel whose residual is exactly zero
    (all subjects identical, e.g. outside the data) gets t = 0, as 3dttest++.
    """
    n, p = x.shape
    dof = n - p
    if dof < 1:
        raise ValueError(f"no residual degrees of freedom: {n} samples, {p} parameters")
    xtx_inv = np.linalg.inv(x.T @ x)
    pinv = xtx_inv @ x.T  # [p, N]
    dt = y.dtype
    dev = y.device
    beta = torch.as_tensor(pinv, dtype=dt, device=dev) @ y  # [p, V]
    resid = y - torch.as_tensor(x, dtype=dt, device=dev) @ beta
    s2 = (resid * resid).sum(0) / dof
    c = torch.as_tensor(contrasts, dtype=dt, device=dev)
    est = c @ beta
    var_c = torch.as_tensor(
        np.einsum("kp,pq,kq->k", contrasts, xtx_inv, contrasts), dtype=dt, device=dev
    )
    se = torch.sqrt(s2.unsqueeze(0) * var_c.unsqueeze(1))
    t = torch.where(
        se > 0, est / torch.where(se > 0, se, torch.ones_like(se)), torch.zeros_like(se)
    )
    return OlsFit(est=est, t=t, dof=dof)


def welch(ya: Tensor, yb: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """``(meanA - meanB, t, Satterthwaite dof)`` per voxel."""
    na, nb = ya.shape[0], yb.shape[0]
    va = ya.var(0, unbiased=True) / na
    vb = yb.var(0, unbiased=True) / nb
    diff = ya.mean(0) - yb.mean(0)
    se2 = va + vb
    ok = se2 > 0
    safe = torch.where(ok, se2, torch.ones_like(se2))
    t = torch.where(ok, diff / torch.sqrt(safe), torch.zeros_like(diff))
    den = va * va / (na - 1) + vb * vb / (nb - 1)
    dof = torch.where(den > 0, se2 * se2 / torch.where(den > 0, den, torch.ones_like(den)), 1.0)
    return diff, t, dof


# ---------------------------------------------------------------------------
# t -> z
# ---------------------------------------------------------------------------


def t_to_z_np(t: np.ndarray, dof) -> np.ndarray:
    """Exact z with the same tail probability as ``t`` (sign kept), via log-sf."""
    from scipy.special import ndtri_exp
    from scipy.stats import t as student_t

    t = np.asarray(t, dtype=np.float64)
    logsf = student_t.logsf(np.abs(t), dof)
    z = -ndtri_exp(logsf)
    return np.sign(t) * np.maximum(z, 0.0)


class TToZ:
    """t → z for a fixed dof, on the device, by interpolating an exact table.

    torch has no Student-t CDF.  z(|t|) is smooth and monotone, so a table
    uniform in ``asinh(|t|)`` and linear interpolation reproduce the scipy
    value to ~1e-6 over the range clustering ever looks at; beyond the table it
    extends with the last slope (|t| > 60 does not occur in a null).
    """

    def __init__(self, dof: float, device: torch.device, n: int = 16384, t_max: float = 60.0):
        u = np.linspace(0.0, np.arcsinh(t_max), n)
        self._z = torch.as_tensor(t_to_z_np(np.sinh(u), dof), dtype=torch.float32, device=device)
        self._du = float(u[1] - u[0])
        self._n = n

    def __call__(self, t: Tensor) -> Tensor:
        u = torch.asinh(t.abs()) / self._du
        i = u.floor().clamp(max=self._n - 2)
        w = u - i
        il = i.long()
        z = self._z[il] * (1 - w) + self._z[il + 1] * w
        return torch.copysign(z, t)


# ---------------------------------------------------------------------------
# Bricks in 3dttest++ order
# ---------------------------------------------------------------------------


@dataclass
class Brick:
    label: str
    data: Tensor  # [V]
    stat: tuple[int, tuple[float, ...]] | None = None  # (AFNI code, params)


FITT = 3
FIZT = 5


def _block(prefix: str, fit: OlsFit, cov_names, toz: bool) -> list[Brick]:
    names = ["mean", *cov_names]
    out = []
    for k, nm in enumerate(names):
        out.append(Brick(f"{prefix}_{nm}", fit.est[k]))
        tlab = "Tstat" if nm == "mean" else f"{nm}_Tstat"
        if toz:
            z = torch.as_tensor(t_to_z_np(fit.t[k].cpu().numpy(), fit.dof), dtype=fit.t.dtype)
            out.append(Brick(f"{prefix}_{tlab.replace('Tstat', 'Zscr')}", z, (FIZT, ())))
        else:
            out.append(Brick(f"{prefix}_{tlab}", fit.t[k], (FITT, (float(fit.dof),))))
    return out


def to_z_bricks(bricks: list[Brick]) -> list[Brick]:
    """``-toz``: every t brick rewritten as the z with the same tail probability."""
    out = []
    for b in bricks:
        if b.stat is not None and b.stat[0] == FITT:
            z = t_to_z_np(b.data.detach().cpu().numpy(), b.stat[1][0])
            data = torch.as_tensor(z, dtype=b.data.dtype, device=b.data.device)
            out.append(Brick(b.label.replace("Tstat", "Zscr"), data, (FIZT, ())))
        else:
            out.append(b)
    return out


def one_sample_fit(y: Tensor, cov: np.ndarray | None) -> OlsFit:
    x = one_sample_matrix(cov, y.shape[0])
    return ols_contrasts(y, x, np.eye(x.shape[1]))


def main_test(design: TtestDesign, ya: Tensor, yb: Tensor | None):
    """``(y, X, c)`` of the test that cluster inference thresholds.

    The A-B intercept difference for two sets, the A-B mean for paired, the set
    A mean otherwise — the first t brick 3dttest++ writes.
    """
    ca, cb = design.centered_covariates()
    if not design.two_sets:
        x = one_sample_matrix(ca, design.n_a)
        c = np.zeros(x.shape[1])
        c[0] = 1.0
        return ya, x, c
    assert yb is not None
    if design.paired:
        x = one_sample_matrix(ca, design.n_a)
        c = np.zeros(x.shape[1])
        c[0] = 1.0
        return ya - yb, x, c
    x = two_sample_matrix(ca, cb, design.n_a, design.n_b)
    p = x.shape[1] // 2
    c = np.zeros(x.shape[1])
    c[0], c[p] = 1.0, -1.0
    return torch.cat([ya, yb]), x, c


def run_ttest(
    design: TtestDesign, ya: Tensor, yb: Tensor | None = None, *, toz: bool = False
) -> list[Brick]:
    """All output bricks, in 3dttest++'s order and with its labels."""
    ca, cb = design.centered_covariates()
    la, lb = design.label_a, design.label_b
    names = design.cov_names
    if not design.two_sets:
        return _block(la, one_sample_fit(ya, ca), names, toz)
    assert yb is not None
    if design.unpooled:
        diff, t, dof = welch(ya, yb)
        z = torch.as_tensor(
            t_to_z_np(t.cpu().numpy(), dof.cpu().numpy()), dtype=ya.dtype, device=ya.device
        )
        out = [Brick(f"{la}-{lb}_mean", diff), Brick(f"{la}-{lb}_Zscr", z, (FIZT, ()))]
        out += _block(la, one_sample_fit(ya, None), (), True)
        out += _block(lb, one_sample_fit(yb, None), (), True)
        return out
    if design.paired:
        diff_fit = one_sample_fit(ya - yb, ca)
    else:
        x = two_sample_matrix(ca, cb, design.n_a, design.n_b)
        p = x.shape[1] // 2
        cons = np.zeros((p, 2 * p))
        for k in range(p):
            cons[k, k], cons[k, p + k] = 1.0, -1.0
        diff_fit = ols_contrasts(torch.cat([ya, yb]), x, cons)
    out = _block(f"{la}-{lb}", diff_fit, names, toz)
    out += _block(la, one_sample_fit(ya, ca), names, toz)
    out += _block(lb, one_sample_fit(yb, cb), names, toz)
    return out


@dataclass
class TestSpec:
    """One t brick of :func:`run_ttest` as a model, for building its own null."""

    label: str  # the estimate brick's label, e.g. "G1-G2_age"
    brick: int  # index of the estimate brick (the t brick is the next one)
    y: Tensor
    x: np.ndarray
    c: np.ndarray
    permute: bool  # label permutation is meaningful (independent sets, A-B block)
    # With covariates, the design a relabeling ``perm`` produces (covariates
    # follow their subjects and are re-centred); None when X does not change.
    x_of_perm: Callable[[np.ndarray], np.ndarray] | None = None


def t_tests(design: TtestDesign, ya: Tensor, yb: Tensor | None = None) -> list[TestSpec]:
    """Every t brick :func:`run_ttest` writes, in its order, as (y, X, c).

    Index 0 is the main test (:func:`main_test`).  Not defined for -unpooled,
    whose Welch statistic is not a contrast of one linear model.
    """
    if design.unpooled:
        raise ValueError("per-brick models are not defined for -unpooled")
    ca, cb = design.centered_covariates()
    names = ["mean", *design.cov_names]
    p1 = len(names)
    blocks: list[tuple[str, Tensor, np.ndarray, list[np.ndarray], bool]] = []

    def one(label, y, cov):
        x = one_sample_matrix(cov, y.shape[0])
        return (label, y, x, list(np.eye(p1)), False)

    if not design.two_sets:
        blocks.append(one(design.label_a, ya, ca))
    else:
        assert yb is not None
        diff = f"{design.label_a}-{design.label_b}"
        if design.paired:
            blocks.append(one(diff, ya - yb, ca))
        else:
            x = two_sample_matrix(ca, cb, design.n_a, design.n_b)
            e = np.eye(2 * p1)
            blocks.append(
                (diff, torch.cat([ya, yb]), x, [e[k] - e[p1 + k] for k in range(p1)], True)
            )
        blocks.append(one(design.label_a, ya, ca))
        blocks.append(one(design.label_b, yb, cb))
    x_of_perm = None
    if design.two_sets and not design.paired and design.q:
        na, nb = design.n_a, design.n_b

        def x_of_perm(pi: np.ndarray) -> np.ndarray:
            return two_sample_matrix(*design.centered_covariates(pi), na, nb)

    out = []
    for j, (prefix, y, x, cons, perm) in enumerate(blocks):
        xp = x_of_perm if perm else None
        for k, c in enumerate(cons):
            out.append(TestSpec(f"{prefix}_{names[k]}", 2 * (j * p1 + k), y, x, c, perm, xp))
    return out


# ---------------------------------------------------------------------------
# Null maps for cluster inference
# ---------------------------------------------------------------------------


@dataclass
class OlsNull:
    """Batches of null z-maps for one OLS contrast, from its residuals.

    Each iteration flips the sign of every residual at random and, with
    ``permute``, also shuffles which row of the design each residual sits in
    (3dttest++'s ``-randomsign`` / ``-permute``).  ``x_of_perm`` gives the
    design for a relabeling when it changes with it (covariates travel with
    their subjects and are re-centred, as 3dttest++ does since March 2020);
    without it the design is fixed.  All flips are drawn up front from
    ``seed``, so iteration ``i`` is the same map whatever batch size the
    memory plan chooses.

    For y* = Pi (s . r):  Q^T y* = (Q[Pi^-1] . s)^T r, the contrast numerator is
    the same with Q w in place of Q, and ||y*||^2 = ||r||^2.  A per-iteration
    design brings its own Q, w and scale; the voxel side is unchanged.
    """

    y: Tensor  # [N, V] on device (already blurred, if blurring)
    x: np.ndarray  # [N, p]
    c: np.ndarray  # [p]
    n_iter: int
    seed: int = 0
    permute: bool = False
    x_of_perm: Callable[[np.ndarray], np.ndarray] | None = None
    residuals: str = "full"
    dof: int = field(init=False)

    def __post_init__(self) -> None:
        n, p = self.x.shape
        if self.residuals not in ("full", "reduced"):
            raise ValueError(f"residuals must be 'full' or 'reduced', not {self.residuals!r}")
        self.dof = n - p
        self.device = self.y.device
        dev, dt = self.y.device, torch.float32
        q, r = np.linalg.qr(self.x)
        w = np.linalg.solve(r.T, self.c)  # R^-T c
        self._q = torch.as_tensor(q, dtype=dt, device=dev)  # [N, p]
        self._qw = torch.as_tensor(q @ w, dtype=dt, device=dev)  # [N]
        self._scale = float(np.sqrt(self.c @ np.linalg.solve(self.x.T @ self.x, self.c)))
        # full: residuals of the whole model (3dttest++, ter Braak). reduced: of the
        # model without the tested effect (Freedman-Lane, randomise), so the null
        # keeps the effect's own variance; for a one-sample test that is y itself.
        # The t below needs only ||y*|| = ||r||, which flips and permutations keep.
        xr = self.x
        if self.residuals == "reduced":
            _, sv, vt = np.linalg.svd(self.c[None, :])
            xr = self.x @ vt[int((sv > 0).sum()) :].T  # columns orthogonal to c
        if xr.shape[1]:
            beta = torch.as_tensor(np.linalg.pinv(xr), dtype=dt, device=dev) @ self.y.to(dt)
            self._r = self.y.to(dt) - torch.as_tensor(xr, dtype=dt, device=dev) @ beta
        else:
            self._r = self.y.to(dt).clone()
        self._ss = (self._r * self._r).sum(0)
        rng = np.random.default_rng(self.seed)
        self._signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(self.n_iter, n))
        self._perm = (
            np.stack([rng.permutation(n) for _ in range(self.n_iter)]) if self.permute else None
        )
        self._qi = self._qwi = self._scalei = None
        if self._perm is not None and self.x_of_perm is not None:
            self._qi, self._qwi, self._scalei = _per_design_factors(
                np.stack([self.x_of_perm(pi) for pi in self._perm]), self.c
            )
        self._toz = TToZ(self.dof, dev)

    @property
    def n_distinct(self) -> float:
        """How many distinct relabelings exist (2^N signs, times N! with -permute)."""
        from math import lgamma, log

        n = self.x.shape[0]
        logn = n * log(2.0) + (lgamma(n + 1) if self.permute else 0.0)
        return float(np.exp(min(logn, 700.0)))

    def bytes_per_map(self) -> int:
        """Device bytes one null map costs while it is built: t (numerator, ``p``
        projections, rss, se) and then t->z (asinh, floor, weight, an int64 index,
        two table gathers). Measured 40 bytes per voxel at p=1 on CUDA; the old
        ``p + 3`` words (16 bytes) sized Metal batches 2.5x too big."""
        return 4 * int(self._r.shape[1]) * (self.x.shape[1] + 9)

    def t_maps(self, start: int, nb: int) -> Tensor:
        dev = self._r.device
        s = torch.as_tensor(self._signs[start : start + nb], device=dev)  # [nb, N]
        scale: float | Tensor = self._scale
        if self._perm is None:
            a = self._qw.unsqueeze(0) * s  # [nb, N]
            b = self._q.T.unsqueeze(0) * s.unsqueeze(1)  # [nb, p, N]
        else:
            inv = torch.as_tensor(np.argsort(self._perm[start : start + nb], axis=1), device=dev)
            if self._qi is None:
                a = self._qw[inv] * s
                b = self._q[inv].transpose(1, 2) * s.unsqueeze(1)
            else:
                sl = slice(start, start + nb)
                qi = torch.as_tensor(self._qi[sl], device=dev)  # [nb, N, p]
                qwi = torch.as_tensor(self._qwi[sl], device=dev)  # [nb, N]
                scale = torch.as_tensor(self._scalei[sl], device=dev).unsqueeze(1)
                a = torch.gather(qwi, 1, inv) * s
                rows = torch.gather(qi, 1, inv.unsqueeze(2).expand(-1, -1, qi.shape[2]))
                b = rows.transpose(1, 2) * s.unsqueeze(1)
        num = a @ self._r  # [nb, V]
        proj = torch.einsum("bpn,nv->bpv", b, self._r)
        rss = (self._ss.unsqueeze(0) - (proj * proj).sum(1)).clamp_min(0)
        se = torch.sqrt(rss / self.dof) * scale
        return torch.where(se > 0, num / torch.where(se > 0, se, torch.ones_like(se)), 0.0)

    def __call__(self, start: int, nb: int) -> Tensor:
        """A :data:`cluster_inference.NullSource`: ``[nb, V]`` null z-maps."""
        return self._toz(self.t_maps(start, nb))


def _per_design_factors(xs: np.ndarray, c: np.ndarray):
    """``Q``, ``Q w`` and contrast scale for a stack of designs ``[k, N, p]``.

    By SVD rather than QR: a permutation can hand one set a covariate that is
    constant within it (all one sex), which centring zeroes.  The A-B contrast
    stays estimable, so that direction is dropped (its Q column zeroed) rather
    than blowing the fit up; dof stays nominal.
    """
    u, sv, vt = np.linalg.svd(xs, full_matrices=False)  # [k,N,p], [k,p], [k,p,p]
    keep = sv > sv[:, :1] * max(xs.shape[1:]) * np.finfo(np.float64).eps
    inv_s = np.where(keep, 1.0 / np.where(keep, sv, 1.0), 0.0)
    g = inv_s * np.einsum("kpq,q->kp", vt, c)  # S^+ V^T c
    q = u * keep[:, None, :]
    qw = np.einsum("knp,kp->kn", q, g)
    f32 = np.float32
    return q.astype(f32), qw.astype(f32), np.sqrt((g * g).sum(1)).astype(f32)


class TToZ2D:
    """t → z when the dof varies per voxel (Welch), by bilinear table lookup.

    Uniform in ``asinh|t|`` and in ``1/dof`` between the smallest and largest
    dof the design allows; z is smooth in both, and 1/dof keeps the large-dof
    end (nearly normal) from wasting rows.
    """

    def __init__(self, dof_lo: float, dof_hi: float, device, n_t: int = 4096, n_d: int = 96,
                 t_max: float = 60.0):  # fmt: skip
        self._u = np.linspace(0.0, np.arcsinh(t_max), n_t)
        self._w = np.linspace(1.0 / dof_hi, 1.0 / max(dof_lo, 1e-3), n_d)
        tab = np.stack([t_to_z_np(np.sinh(self._u), 1.0 / w) for w in self._w])  # [n_d, n_t]
        self._z = torch.as_tensor(tab, dtype=torch.float32, device=device)
        self._du = float(self._u[1] - self._u[0])
        self._w0 = float(self._w[0])
        self._dw = float(self._w[1] - self._w[0]) if n_d > 1 else 1.0
        self._nt, self._nd = n_t, n_d

    def __call__(self, t: Tensor, dof: Tensor) -> Tensor:
        u = (torch.asinh(t.abs()) / self._du).clamp(max=self._nt - 1.001)
        w = ((1.0 / dof - self._w0) / self._dw).clamp(0, self._nd - 1.001)
        i, j = u.floor(), w.floor()
        fu, fw = u - i, w - j
        i, j = i.long(), j.long()
        z = self._z
        z00, z01 = z[j, i], z[j, i + 1]
        z10, z11 = z[j + 1, i], z[j + 1, i + 1]
        zz = (z00 * (1 - fu) + z01 * fu) * (1 - fw) + (z10 * (1 - fu) + z11 * fu) * fw
        return torch.copysign(zz, t)


@dataclass
class WelchNull:
    """Null z-maps for the Welch (``-unpooled``) A-B test, by sign flips.

    Each set's residuals are centred on its own mean and their signs flipped
    at random; flips never move a subject between sets, so each set keeps its
    own variance and the null stays exact under unequal variances (a label
    permutation would not).  Within a set, sum r^2 is flip-invariant, so the
    flipped means and variances come from two GEMMs.
    """

    ya: Tensor
    yb: Tensor
    n_iter: int
    seed: int = 0

    def __post_init__(self) -> None:
        dt = torch.float32
        self.device = self.ya.device
        self._ra = (self.ya - self.ya.mean(0)).to(dt)
        self._rb = (self.yb - self.yb.mean(0)).to(dt)
        self._ssa = (self._ra * self._ra).sum(0)
        self._ssb = (self._rb * self._rb).sum(0)
        na, nb = self._ra.shape[0], self._rb.shape[0]
        rng = np.random.default_rng(self.seed)
        self._signs = rng.choice(
            np.array([-1.0, 1.0], dtype=np.float32), size=(self.n_iter, na + nb)
        )
        self._toz = TToZ2D(min(na, nb) - 1, na + nb - 2, self.device)

    @property
    def n_distinct(self) -> float:
        return float(2.0 ** min(self._signs.shape[1], 1000))

    def bytes_per_map(self) -> int:
        return 4 * int(self._ra.shape[1]) * 10

    def t_maps(self, start: int, nb_: int) -> tuple[Tensor, Tensor]:
        s = torch.as_tensor(self._signs[start : start + nb_], device=self.device)
        na, nb = self._ra.shape[0], self._rb.shape[0]
        ma = (s[:, :na] @ self._ra) / na
        mb = (s[:, na:] @ self._rb) / nb
        va = ((self._ssa - na * ma * ma) / (na - 1)).clamp_min(0) / na
        vb = ((self._ssb - nb * mb * mb) / (nb - 1)).clamp_min(0) / nb
        se2 = va + vb
        ok = se2 > 0
        t = torch.where(ok, (ma - mb) / torch.sqrt(torch.where(ok, se2, 1.0)), 0.0)
        den = va * va / (na - 1) + vb * vb / (nb - 1)
        dof = torch.where(den > 0, se2 * se2 / torch.where(den > 0, den, 1.0), float(na + nb - 2))
        return t, dof

    def __call__(self, start: int, nb_: int) -> Tensor:
        return self._toz(*self.t_maps(start, nb_))


class PermutationFields:
    """An :class:`OlsNull` dressed as a ClustSim field simulator.

    ``clustsim.attach_clustsim_tables`` takes any object with ``mask``,
    ``device``, ``generate(n)`` and ``bytes_per_field()``; handing it the
    permutation null gives the 3dttest++ ``-Clustsim`` table (thresholds in z)
    through exactly the code ``ffs_clustsim`` uses, so the viewer reads it the
    same way.
    """

    def __init__(self, null: OlsNull, mask: np.ndarray):
        self.null = null
        self.mask = np.ascontiguousarray(np.asarray(mask, bool))
        self.device = null.device
        self._next = 0

    def bytes_per_field(self) -> int:
        return self.null.bytes_per_map()

    def generate(self, n: int) -> Tensor:
        if self._next + n > self.null.n_iter:
            raise ValueError("asked for more null fields than were planned")
        out = self.null(self._next, n)
        self._next += n
        return out
