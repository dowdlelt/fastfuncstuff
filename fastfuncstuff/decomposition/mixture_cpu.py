"""Fused CPU Gaussian–Gamma mixture EM and responsibilities."""

import math

import numba
import numpy as np
import torch
from torch import Tensor

from fastfuncstuff.processing.numba_kernels import numba_threads


@numba.njit(parallel=True, cache=True)
def _expectation(x, log_abs, noise, tails, eps, ll, resp):
    for i in numba.prange(x.shape[0]):  # ty: ignore[not-iterable]
        mu, var, log_var, prior = noise[i]
        for j in range(x.shape[1]):
            z = x[i, j]
            ln = -0.5 * (log_var + (z - mu) ** 2 / var) + prior
            # The positive and negative Gammas have disjoint support.
            # At the median both have exactly zero density.
            if z == 0.0:
                ll[i, j] = ln
                resp[0, i, j] = 1.0
                resp[1, i, j] = 0.0
                resp[2, i, j] = 0.0
                continue
            side = 0 if z > 0.0 else 1
            shape, rate, offset, lgamma, log_pi = tails[i, side]
            az = z if side == 0 else -z
            lt = offset + (shape - 1.0) * log_abs[i, j] - rate * max(az, eps) - lgamma + log_pi
            if ln >= lt:
                e = math.exp(lt - ln)
                norm = ln + math.log1p(e)
                rn = 1.0 / (1.0 + e)
                rt = e * rn
            else:
                e = math.exp(ln - lt)
                norm = lt + math.log1p(e)
                rt = 1.0 / (1.0 + e)
                rn = e * rt
            ll[i, j] = norm
            resp[0, i, j] = rn
            resp[1 + side, i, j] = rt
            resp[2 - side, i, j] = 0.0


def responsibilities(x: Tensor, log_abs: Tensor, noise: Tensor, tails: Tensor, eps: float):
    ll = x.new_empty(x.shape)
    resp = x.new_empty((3, *x.shape))
    with numba_threads():
        _expectation(
            x.numpy(), log_abs.numpy(), noise.numpy(), tails.numpy(), eps, ll.numpy(), resp.numpy()
        )
    return ll, resp


@numba.njit(parallel=True, cache=True)
def _fit_mixture_em_kernel(
    x,
    n_iter,
    tol,
    eps,
    var_floor,
    min_sep_sd,
    min_gamma_shape,
    out_mu_n,
    out_var_n,
    out_mu_p,
    out_var_p,
    out_mu_m,
    out_var_m,
    out_pi,
    out_conv,
    out_ll,
    out_resp,
):
    k, v = x.shape
    inv_v = 1.0 / float(v)
    two_pi = 2.0 * math.pi
    for i in numba.prange(k):  # ty: ignore[not-iterable]
        row = x[i]
        # Thread-local log|x| stays cache-resident with row[i] across all EM iterations.
        log_abs = np.empty(v, np.float64)
        for j in range(v):
            az = abs(row[j])
            log_abs[j] = math.log(az if az > eps else eps)

        mu_n = 0.0
        var_n = 1.0
        mu_p = 3.0
        var_p = 1.0
        mu_m = 3.0
        var_m = 1.0
        pi_n = 1.0 / 3.0
        pi_p = 1.0 / 3.0
        pi_m = 1.0 / 3.0
        prev_ll = -math.inf
        conv = False

        for _ in range(n_iter):
            log_pi_n = math.log(pi_n if pi_n > eps else eps)
            log_pi_p = math.log(pi_p if pi_p > eps else eps)
            log_pi_m = math.log(pi_m if pi_m > eps else eps)

            vn = var_n if var_n > eps else eps
            inv_2vn = -0.5 / vn
            c_n = -0.5 * math.log(two_pi * vn) + log_pi_n

            mp = mu_p if mu_p > eps else eps
            vp = var_p if var_p > eps else eps
            sh_p = mp * mp / vp
            if sh_p < eps:
                sh_p = eps
            rt_p = mp / vp
            if rt_p < eps:
                rt_p = eps
            sh_p_m1 = sh_p - 1.0
            c_p = sh_p * math.log(rt_p) - math.lgamma(sh_p) + log_pi_p

            mm = mu_m if mu_m > eps else eps
            vm = var_m if var_m > eps else eps
            sh_m = mm * mm / vm
            if sh_m < eps:
                sh_m = eps
            rt_m = mm / vm
            if rt_m < eps:
                rt_m = eps
            sh_m_m1 = sh_m - 1.0
            c_m = sh_m * math.log(rt_m) - math.lgamma(sh_m) + log_pi_m

            sum_ll = 0.0
            nk_n = 0.0
            s1_n = 0.0
            s2_n = 0.0
            nk_p = 0.0
            s1_p = 0.0
            s2_p = 0.0
            nk_m = 0.0
            s1_m = 0.0
            s2_m = 0.0

            for j in range(v):
                z = row[j]
                dn = z - mu_n
                ln = c_n + inv_2vn * dn * dn
                if z > 0.0:
                    az = z if z > eps else eps
                    lt = c_p + sh_p_m1 * log_abs[j] - rt_p * az
                    if ln >= lt:
                        e = math.exp(lt - ln)
                        norm = ln + math.log1p(e)
                        rn = 1.0 / (1.0 + e)
                        rt = e * rn
                    else:
                        e = math.exp(ln - lt)
                        norm = lt + math.log1p(e)
                        rt = 1.0 / (1.0 + e)
                        rn = e * rt
                    sum_ll += norm
                    nk_n += rn
                    rd = rn * dn
                    s1_n += rd
                    s2_n += rd * dn
                    dp = z - mu_p
                    nk_p += rt
                    rdp = rt * dp
                    s1_p += rdp
                    s2_p += rdp * dp
                elif z < 0.0:
                    az = -z
                    az_c = az if az > eps else eps
                    lt = c_m + sh_m_m1 * log_abs[j] - rt_m * az_c
                    if ln >= lt:
                        e = math.exp(lt - ln)
                        norm = ln + math.log1p(e)
                        rn = 1.0 / (1.0 + e)
                        rt = e * rn
                    else:
                        e = math.exp(ln - lt)
                        norm = lt + math.log1p(e)
                        rt = 1.0 / (1.0 + e)
                        rn = e * rt
                    sum_ll += norm
                    nk_n += rn
                    rd = rn * dn
                    s1_n += rd
                    s2_n += rd * dn
                    dm = az - mu_m
                    nk_m += rt
                    rdm = rt * dm
                    s1_m += rdm
                    s2_m += rdm * dm
                else:
                    sum_ll += ln
                    nk_n += 1.0
                    s1_n += dn
                    s2_n += dn * dn

            ll = sum_ll * inv_v
            if abs(ll - prev_ll) < tol:
                prev_ll = ll
                conv = True
                break
            prev_ll = ll

            # M-step with shifted parallel-axis variance update (exact, zero cancellation).
            nk0 = nk_n if nk_n > eps else eps
            nk1 = nk_p if nk_p > eps else eps
            nk2 = nk_m if nk_m > eps else eps
            p0 = nk0 * inv_v
            if p0 < eps:
                p0 = eps
            p1 = nk1 * inv_v
            if p1 < eps:
                p1 = eps
            p2 = nk2 * inv_v
            if p2 < eps:
                p2 = eps
            ps = p0 + p1 + p2
            pi_n = p0 / ps
            pi_p = p1 / ps
            pi_m = p2 / ps

            new_mu_n = (s1_n + nk_n * mu_n) / nk0
            dmu_n = new_mu_n - mu_n
            new_var_n = (s2_n - 2.0 * dmu_n * s1_n + nk_n * dmu_n * dmu_n) / nk0
            if new_var_n < var_floor:
                new_var_n = var_floor
            mu_n = new_mu_n
            var_n = new_var_n
            sd_n = math.sqrt(var_n)

            new_mu_p = (s1_p + nk_p * mu_p) / nk1
            dmu_p = new_mu_p - mu_p
            new_var_p = (s2_p - 2.0 * dmu_p * s1_p + nk_p * dmu_p * dmu_p) / nk1
            floor_p = abs(mu_n) + min_sep_sd * sd_n
            if floor_p < eps:
                floor_p = eps
            if new_mu_p < floor_p:
                new_mu_p = floor_p
            if new_var_p < var_floor:
                new_var_p = var_floor
            cap_p = new_mu_p * new_mu_p / min_gamma_shape
            if new_var_p > cap_p:
                new_var_p = cap_p
            mu_p = new_mu_p
            var_p = new_var_p

            new_mu_m = (s1_m + nk_m * mu_m) / nk2
            dmu_m = new_mu_m - mu_m
            new_var_m = (s2_m - 2.0 * dmu_m * s1_m + nk_m * dmu_m * dmu_m) / nk2
            floor_m = -mu_n + min_sep_sd * sd_n
            if floor_m < eps:
                floor_m = eps
            if new_mu_m < floor_m:
                new_mu_m = floor_m
            if new_var_m < var_floor:
                new_var_m = var_floor
            cap_m = new_mu_m * new_mu_m / min_gamma_shape
            if new_var_m > cap_m:
                new_var_m = cap_m
            mu_m = new_mu_m
            var_m = new_var_m

        # Write final posteriors once while row[i] and log_abs are still hot in L2 cache.
        log_pi_n = math.log(pi_n if pi_n > eps else eps)
        log_pi_p = math.log(pi_p if pi_p > eps else eps)
        log_pi_m = math.log(pi_m if pi_m > eps else eps)
        vn = var_n if var_n > eps else eps
        inv_2vn = -0.5 / vn
        c_n = -0.5 * math.log(two_pi * vn) + log_pi_n
        mp = mu_p if mu_p > eps else eps
        vp = var_p if var_p > eps else eps
        sh_p = max(mp * mp / vp, eps)
        rt_p = max(mp / vp, eps)
        sh_p_m1 = sh_p - 1.0
        c_p = sh_p * math.log(rt_p) - math.lgamma(sh_p) + log_pi_p
        mm = mu_m if mu_m > eps else eps
        vm = var_m if var_m > eps else eps
        sh_m = max(mm * mm / vm, eps)
        rt_m = max(mm / vm, eps)
        sh_m_m1 = sh_m - 1.0
        c_m = sh_m * math.log(rt_m) - math.lgamma(sh_m) + log_pi_m

        for j in range(v):
            z = row[j]
            dn = z - mu_n
            ln = c_n + inv_2vn * dn * dn
            if z > 0.0:
                az = z if z > eps else eps
                lt = c_p + sh_p_m1 * log_abs[j] - rt_p * az
                if ln >= lt:
                    e = math.exp(lt - ln)
                    rn = 1.0 / (1.0 + e)
                    rt = e * rn
                else:
                    e = math.exp(ln - lt)
                    rt = 1.0 / (1.0 + e)
                    rn = e * rt
                out_resp[0, i, j] = rn
                out_resp[1, i, j] = rt
                out_resp[2, i, j] = 0.0
            elif z < 0.0:
                az = -z
                az_c = az if az > eps else eps
                lt = c_m + sh_m_m1 * log_abs[j] - rt_m * az_c
                if ln >= lt:
                    e = math.exp(lt - ln)
                    rn = 1.0 / (1.0 + e)
                    rt = e * rn
                else:
                    e = math.exp(ln - lt)
                    rt = 1.0 / (1.0 + e)
                    rn = e * rt
                out_resp[0, i, j] = rn
                out_resp[1, i, j] = 0.0
                out_resp[2, i, j] = rt
            else:
                out_resp[0, i, j] = 1.0
                out_resp[1, i, j] = 0.0
                out_resp[2, i, j] = 0.0

        out_mu_n[i] = mu_n
        out_var_n[i] = var_n
        out_mu_p[i] = mu_p
        out_var_p[i] = var_p
        out_mu_m[i] = mu_m
        out_var_m[i] = var_m
        out_pi[i, 0] = pi_n
        out_pi[i, 1] = pi_p
        out_pi[i, 2] = pi_m
        out_conv[i] = conv
        out_ll[i] = prev_ll


def fit_mixture_em_cpu(
    x: Tensor,
    n_iter: int,
    tol: float,
    eps: float,
    var_floor: float,
    min_sep_sd: float,
    min_gamma_shape: float,
):
    """Per-component cache-resident fused E+M loop with per-component early exit."""
    k, v = x.shape
    x_c = x.contiguous()
    out_mu_n = torch.empty(k, dtype=torch.float64)
    out_var_n = torch.empty(k, dtype=torch.float64)
    out_mu_p = torch.empty(k, dtype=torch.float64)
    out_var_p = torch.empty(k, dtype=torch.float64)
    out_mu_m = torch.empty(k, dtype=torch.float64)
    out_var_m = torch.empty(k, dtype=torch.float64)
    out_pi = torch.empty((k, 3), dtype=torch.float64)
    out_conv = torch.empty(k, dtype=torch.bool)
    out_ll = torch.empty(k, dtype=torch.float64)
    out_resp = torch.empty((3, k, v), dtype=torch.float64)
    with numba_threads():
        _fit_mixture_em_kernel(
            x_c.numpy(),
            int(n_iter),
            float(tol),
            float(eps),
            float(var_floor),
            float(min_sep_sd),
            float(min_gamma_shape),
            out_mu_n.numpy(),
            out_var_n.numpy(),
            out_mu_p.numpy(),
            out_var_p.numpy(),
            out_mu_m.numpy(),
            out_var_m.numpy(),
            out_pi.numpy(),
            out_conv.numpy(),
            out_ll.numpy(),
            out_resp.numpy(),
        )
    return (
        out_mu_n,
        out_var_n,
        out_mu_p,
        out_var_p,
        out_mu_m,
        out_var_m,
        out_pi,
        out_conv,
        out_ll,
        out_resp,
    )
