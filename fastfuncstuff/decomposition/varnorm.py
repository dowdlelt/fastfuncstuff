"""Voxel-wise variance normalisation — dividing by *noise*, not by total variance.

Paper-derived. No implementation is a reference for this module; see
``../fmri_wiki/notes/FSL clean-room policy.md``.

References
----------
- Beckmann, C.F. & Smith, S.M. (2004). *Probabilistic independent component analysis for
  functional magnetic resonance imaging*. IEEE TMI 23(2):137-152, §II-B. The PICA
  generative model is ``x = As + mu + noise`` with **voxel-wise** noise variance; the
  whitening that the model requires is only valid once that variance has been equalised.

Why not just divide by each voxel's standard deviation
------------------------------------------------------
The quantity the model wants equalised is the *noise* standard deviation. A voxel's total
temporal standard deviation is signal plus noise, so dividing by it penalises exactly the
voxels with the most signal -- strong, clean responses get scaled down toward the noise
floor and the components that should be easiest to find are made harder to find.

So estimate the noise instead: project the data onto a low-rank signal subspace, and take
the standard deviation of what is left. Two consequences worth stating, because they are
what makes this defensible rather than arbitrary:

- **The residual has fewer degrees of freedom than the data.** Removing ``r`` components
  from ``T`` timepoints leaves ``T - r - 1`` (the extra one for the mean). Taking a plain
  standard deviation of the residual therefore *underestimates* the noise by
  ``sqrt((T - r - 1) / (T - 1))``, which at a typical ``T=200, r=30`` is a 7% bias --
  small, systematic, and free to correct. :func:`noise_std_map` corrects it.
- **The rank is explicit.** A data-dependent rule (shrink whitened coefficients below some
  threshold, keep what survives) makes the effective rank differ per voxel and per
  dataset, which is untraceable and cannot carry a degrees-of-freedom correction at all.
  A fixed rank with an honest correction is both simpler and better founded.

Assumption: many more voxels than timepoints
--------------------------------------------
The signal subspace is estimated from the data, and the *top* ``r`` principal directions
of a finite sample capture more variance than an arbitrary ``r`` directions would --
Marchenko-Pastur spread. So the residual is slightly smaller than the degrees-of-freedom
count alone predicts, and the noise estimate is correspondingly low. The excess shrinks as
``T/V`` does, because the sample covariance of noise approaches a multiple of the identity
and the "top" directions stop being special:

===========================  ==========================
``T/V``                      estimated / true noise sd
===========================  ==========================
0.5   (V=400,   T=200)       0.88
0.1   (V=2000,  T=200)       0.95
0.02  (V=10000, T=200)       0.98
0.004 (V=50000, T=200)       0.99
===========================  ==========================

fMRI lives at the bottom of that table -- hundreds of timepoints, tens or hundreds of
thousands of voxels -- so the residual bias is under a percent and no further correction is
warranted. The bias is uniform across voxels in any case, so it scales the whole dataset
rather than distorting one voxel relative to another, which is what would actually matter
here. Do not reuse this function in a regime with few voxels without revisiting that.
"""

from __future__ import annotations

import torch
from torch import Tensor

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.utils import widest_float_dtype

__all__ = [
    "DEFAULT_SIGNAL_RANK",
    "THRESHOLD_KEEP_Z",
    "THRESHOLD_SIGNAL_RANK",
    "apply_noise_std_map",
    "noise_std_map",
    "variance_normalize",
]

DEFAULT_SIGNAL_RANK = 30
"""Rank of the signal subspace removed before measuring the noise.

``ffs_ica`` uses it by default for -temp_concat and tensorial ICA. Single-run ICA divides
by total temporal SD instead, because its automatic model order is read off the
normalized spectrum and this rank pushes that count up. ``-varnorm_rank`` overrides
either mode, and 0 selects total SD.

**This is a real quality/count trade-off, not a nuisance parameter.** An earlier version of
this docstring claimed it "does not need to be right, only generous, since the
degrees-of-freedom correction handles whatever it removes". Both halves of that are wrong,
and in opposite directions:

**Everything below was measured on UNSMOOTHED 3 mm data, and the effect is much smaller
once the data is smoothed** -- see the blur contrast at the end. Do not carry these numbers
over to a conventionally smoothed pipeline.

*It sets the model order.* At fixed effective sample size on ds005165, sweeping the rank
2/5/10/20/30/50/80/120 moves the selected order 62/64/69/73/76/78/81/92 (rest run 1) and
62/63/68/72/76/77/86/93 (localizer run 1). A generous rank absorbs real signal in high-SNR
voxels, so their estimated noise comes out too small, dividing by it over-amplifies exactly
the voxels carrying signal, and more eigenvalues clear the floor. The DoF correction
compensates for the dimensions removed, not for the signal absorbed. The relation is
monotone increasing, so iterating ``rank := selected order`` does not converge.

*But a generous rank is also better.* Judged by cross-run component reproducibility --
5 rest runs, 10 pairs, k held fixed at 62 so the comparison is quality not count --
components reproducing at ``|r| >= 0.25`` go 11.1 / 14.6 / 18.0 / 21.2 / 21.6 at rank
2 / 10 / 30 / 80 / 120, and the mean of the top-20 matches goes .268 / .295 / .322 / .352 /
.357. This is not correlation inflation: the unmatched-pair null barely moves (.0175 ->
.0209) while the matched-minus-null excess grows .251 -> .336. The ratio peaks near rank 80.

So the default of 30 is *conservative* by the reproducibility criterion, not too generous.

Do not replace this with a plain total-stdev divide to make the count match a reference.
That was measured too, and it is much worse: at the same k it reproduces roughly half as
many components (10.1 vs 18.0 at ``|r| >= 0.25``, top-20 .260 vs .322), which is exactly
the failure this module's header predicts -- dividing by total SD penalises the voxels with
the most signal. A rank-free high-frequency spectral estimator sits in between (15.1,
.308) and is more knob-stable than this one but still not knob-free.

*Smoothing washes most of this out.* With ``-do_blur 5`` on the same runs the reproducibility
sweep gives 23.9 / 25.0 / 26.5 / 26.9 at rank 2 / 30 / 80 / 120 -- a 13% span where the
unsmoothed data gave 95% -- and the selected order moves 30->51 instead of 62->92. Blurring
raises per-voxel SNR, so the noise estimate stops being what limits the decomposition. The
same happens to the choice of estimator: total-stdev is 44% worse than the low-rank one
unsmoothed (10.1 vs 18.0) but only 11% worse at 5 mm (22.2 vs 25.0), with HF-spectral tied
or better. **These are low-smoothness phenomena.** On smoothed data leave the default alone.

See ``../fmri_wiki/concepts/ICA noise normalisation.md``.
"""


THRESHOLD_SIGNAL_RANK = 30
"""Rank of the signal subspace for the thresholded (``keep_z``) estimator."""

THRESHOLD_KEEP_Z = 2.3
"""``|z|`` a voxel's coefficient on a signal component must exceed to count as signal.

Together with :data:`THRESHOLD_SIGNAL_RANK` this reproduces the divisor FSL MELODIC 3.15
applies, measured from its outputs alone (``--debug`` writes the normalised data, so the
divisor is exact per voxel): on 9 runs (T 118-818, 21k-52k voxels) rank 30 / |z| 2.3 was the
best grid point on every run, mean |log error| 0.8-2.1% against 9-14% for total SD, and
ffs_ica on that normalisation matched MELODIC's maps as closely as MELODIC matches itself.
See ``../fmri_wiki/concepts/MELODIC recipe from outputs.md``.
"""


def _signal_rank(n_time: int, requested: int | None) -> int:
    r = DEFAULT_SIGNAL_RANK if requested is None else int(requested)
    # Leave at least a few degrees of freedom in the residual.
    return max(1, min(r, max(1, n_time - 3)))


@torch.inference_mode()
def noise_std_map(
    data_vox_t: Tensor,
    signal_rank: int | None = None,
    *,
    const_threshold: float = 1e-6,
    keep_z: float | None = None,
) -> tuple[Tensor, Tensor, int]:
    """Per-voxel noise standard deviation, from the residual of a low-rank fit.

    ``keep_z`` switches to the thresholded estimator: each voxel loses only the signal
    components it loads on strongly. A voxel's coefficients on the ``r`` components form
    ``r`` spatial maps; each map is scaled by its spread over voxels, and only coefficients
    beyond ``|keep_z|`` are removed before the residual is measured. Most voxels then keep
    their total SD exactly, and only voxels dominated by structured signal (vessels, edges,
    CSF) are divided by a smaller, noise-only spread. No DoF correction is applied: the
    number of components removed differs per voxel, and the reference this reproduces
    applies none (:data:`THRESHOLD_KEEP_Z`).

    Returns ``(noise_std, const_mask, n_constant)``. ``noise_std`` is bias-corrected for
    the degrees of freedom spent on the signal subspace. ``const_mask`` marks voxels with
    no usable variance -- these are excluded rather than normalised, because dividing a
    flat time series by its own near-zero spread manufactures a unit-variance "signal"
    out of nothing and the mixture model downstream will happily fit it. That was a real
    bug; see ``../fmri_wiki/concepts/Constant voxels break the mixture model.md``.

    ``data_vox_t`` is ``(n_vox, n_time)``. Computed in float64 where the device supports
    it, since the covariance eigendecomposition is the precision-sensitive step.
    """
    x_t = data_vox_t.T  # (T, V)
    n_time, n_vox = int(x_t.shape[0]), int(x_t.shape[1])

    total_std = torch.std(x_t, dim=0, unbiased=True)
    if n_time < 4 or n_vox < 2:
        const_mask = total_std < const_threshold
        return total_std, const_mask, int(const_mask.sum().item())

    r = _signal_rank(n_time, signal_rank)

    # Temporal demeaning: the covariance whose eigenvectors we want is of the time series
    # about their own means, and the mean is separately accounted for in the DoF below.
    # The float64 working copy carries the voxel axis, so it is built a voxel chunk at a
    # time (sized for float64) rather than for the whole (T, V) series at once: that was
    # ~2-3 float64 copies of the dataset, 4-6x its float32 size, live together.
    from fastfuncstuff.memory import estimate_chunk_size

    work_dtype = widest_float_dtype(x_t.device)
    chunk = estimate_chunk_size(
        n_voxels=n_vox,
        n_timepoints=n_time,
        n_regressors=0,
        device=x_t.device,
        operation="ica_varnorm",
        use_double=work_dtype == torch.float64,
    )

    def _centred(v0: int, v1: int) -> Tensor:
        xc = x_t[:, v0:v1].to(work_dtype)
        return xc - xc.mean(dim=0, keepdim=True)

    cov_t = torch.zeros((n_time, n_time), dtype=work_dtype, device=x_t.device)
    vol_sum = torch.zeros(n_time, dtype=work_dtype, device=x_t.device)
    for v0 in range(0, n_vox, chunk):
        xc = _centred(v0, min(v0 + chunk, n_vox))
        cov_t += plinalg.stable_mm(xc, xc.T)
        vol_sum += xc.sum(dim=1)
        del xc
    if keep_z is not None:
        # The thresholded estimator takes its components from the series with each
        # volume's spatial mean removed too (a rank-1 correction of the covariance), while
        # coefficients and residuals stay on the temporally demeaned series. That is what
        # reproduces MELODIC's divisor to numerical precision on 9 bench runs; components
        # of the plain covariance missed it on runs with one dominant global component
        # (ds003469: an end-of-run ramp with 90% of the variance, 21% of voxels >10% off,
        # maps matched r .52 -> .97 on MELODIC's normalised data, 2026-12-02).
        cov_t -= torch.outer(vol_sum, vol_sum) / float(n_vox)
    cov_t /= float(n_vox)  # (T, T)
    evals, evecs = plinalg.eigh(cov_t)
    del cov_t
    order = torch.argsort(evals, descending=True)
    basis = evecs[:, order][:, :r]  # (T, r), orthonormal
    del evals, evecs

    if keep_z is not None:
        # Pass 1: spread of each component's coefficient map over voxels (population SD
        # about the mean, as the maps are scaled before thresholding). Since `basis` has
        # orthonormal columns, ||x - B c_kept||^2 == ||x||^2 - ||c_kept||^2 exactly even
        # when only a per-voxel subset of columns is kept. Cache `coef` and `x_norm2`
        # when small enough to skip the second pass over (T, V) entirely.
        s1 = torch.zeros(r, dtype=work_dtype, device=x_t.device)
        s2 = torch.zeros(r, dtype=work_dtype, device=x_t.device)
        cache_coef = (
            r * n_vox * torch.empty((), dtype=work_dtype).element_size() <= 256 * 1024 * 1024
        )
        coef_all = (
            torch.empty((r, n_vox), dtype=work_dtype, device=x_t.device) if cache_coef else None
        )
        x_norm2 = torch.empty(n_vox, dtype=work_dtype, device=x_t.device) if cache_coef else None
        for v0 in range(0, n_vox, chunk):
            v1 = min(v0 + chunk, n_vox)
            xc = _centred(v0, v1)
            coef = plinalg.stable_mm(basis.T, xc)  # (r, chunk)
            s1 += plinalg.stable_sum(coef, dim=1)
            s2 += plinalg.stable_sum(coef.pow(2), dim=1)
            if coef_all is not None and x_norm2 is not None:
                coef_all[:, v0:v1] = coef
                x_norm2[v0:v1] = (xc * xc).sum(dim=0)
            del coef, xc
        mean_c = s1 / n_vox
        spread = torch.sqrt(torch.clamp(s2 / n_vox - mean_c**2, min=0.0)).clamp_min(1e-30)
        thr = keep_z * spread[:, None]
        inv_dof = 1.0 / float(max(1, n_time - 1))
        if coef_all is not None and x_norm2 is not None:
            kept_energy = torch.where(coef_all.abs() > thr, coef_all * coef_all, 0.0).sum(dim=0)
            noise_var = torch.clamp(x_norm2 - kept_energy, min=0.0) * inv_dof
            del coef_all, x_norm2, kept_energy
        else:
            noise_var = torch.empty(n_vox, dtype=work_dtype, device=x_t.device)
            for v0 in range(0, n_vox, chunk):
                v1 = min(v0 + chunk, n_vox)
                xc = _centred(v0, v1)
                coef = plinalg.stable_mm(basis.T, xc)
                kept_energy = torch.where(coef.abs() > thr, coef * coef, 0.0).sum(dim=0)
                noise_var[v0:v1] = (
                    torch.clamp((xc * xc).sum(dim=0) - kept_energy, min=0.0) * inv_dof
                )
                del xc, coef, kept_energy
        del basis
        noise_std = torch.sqrt(torch.clamp(noise_var, min=0.0)).to(total_std.dtype)
        const_mask = (total_std < const_threshold) | (noise_std < const_threshold)
        return noise_std, const_mask, int(const_mask.sum().item())

    # Residual after projecting each voxel's time series onto the signal subspace:
    # ||(I - B B^T) x||^2 == ||x||^2 - ||B^T x||^2 (orthonormal B, no B @ coef matmul).
    # Plain std would divide by (T - 1); the residual actually carries (T - r - 1)
    # degrees of freedom, so rescale to remove the downward bias.
    dof = max(1, n_time - r - 1)
    noise_var = torch.empty(n_vox, dtype=work_dtype, device=x_t.device)
    for v0 in range(0, n_vox, chunk):
        v1 = min(v0 + chunk, n_vox)
        xc = _centred(v0, v1)
        coef = plinalg.stable_mm(basis.T, xc)
        resid_energy = torch.clamp((xc * xc).sum(dim=0) - (coef * coef).sum(dim=0), min=0.0)
        noise_var[v0:v1] = resid_energy / float(dof)
        del xc, coef, resid_energy
    del basis
    noise_std = torch.sqrt(torch.clamp(noise_var, min=0.0)).to(total_std.dtype)

    const_mask = (total_std < const_threshold) | (noise_std < const_threshold)
    return noise_std, const_mask, int(const_mask.sum().item())


@torch.inference_mode()
def apply_noise_std_map(
    data_vox_t: Tensor,
    noise_std: Tensor,
    const_mask: Tensor,
) -> Tensor:
    """Divide each voxel by its noise std; zero the voxels marked constant.

    Split from :func:`noise_std_map` so a map estimated once -- on an across-run mean, say
    -- can be applied to each run on the same voxel grid, which keeps runs on a common
    scale instead of normalising each to its own noise level.
    """
    out = data_vox_t.clone()
    safe = torch.where(const_mask, torch.ones_like(noise_std), noise_std)
    out /= safe.unsqueeze(1)
    out[const_mask, :] = 0.0
    return out


@torch.inference_mode()
def variance_normalize(
    data_vox_t: Tensor,
    signal_rank: int | None = None,
    *,
    keep_z: float | None = None,
) -> tuple[Tensor, int]:
    """Estimate the noise std map and apply it. Returns ``(normalized, n_constant)``.

    ``data_vox_t`` is ``(n_vox, n_time)``; the result has the same shape.
    """
    noise_std, const_mask, n_const = noise_std_map(data_vox_t, signal_rank, keep_z=keep_z)
    return apply_noise_std_map(data_vox_t, noise_std, const_mask), n_const
