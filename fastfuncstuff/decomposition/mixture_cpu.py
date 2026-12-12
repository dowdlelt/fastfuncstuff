"""Dense Gaussian–Gamma responsibilities for large, CPU-resident maps."""

import math

import numba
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
            side = 0 if z > 0 else 1
            shape, rate, offset, lgamma, log_pi = tails[i, side]
            lt = offset + (shape - 1.0) * log_abs[i, j] - rate * max(abs(z), eps) - lgamma + log_pi
            if z == 0:
                lt = -math.inf
            norm = max(ln, lt) + math.log(1.0 + math.exp(-abs(ln - lt)))
            ll[i, j] = norm
            resp[0, i, j] = math.exp(ln - norm)
            resp[1 + side, i, j] = math.exp(lt - norm)
            resp[2 - side, i, j] = 0.0


def responsibilities(x: Tensor, log_abs: Tensor, noise: Tensor, tails: Tensor, eps: float):
    ll = x.new_empty(x.shape)
    resp = x.new_empty((3, *x.shape))
    with numba_threads():
        _expectation(
            x.numpy(), log_abs.numpy(), noise.numpy(), tails.numpy(), eps, ll.numpy(), resp.numpy()
        )
    return ll, resp
