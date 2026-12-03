"""Re-derive the weights of MELODIC's Laplace order evidence from its dumps.

    python scripts/melodic_reverse/fit_laplace.py DUMP_ROOT [-max_r 300] [-holdout 0.5]

The Laplace column (tmpPPCA column 0/2, what MELODIC maximises) is not textbook Minka. On
the cut spectrum s (d = R) with MELODIC's N (from the BIC column, see dumps.recover_n) it
is fitted as

    N*L(k) + w1*G1(k) + w2*G2(k) + w3*pu(k) + poly(k)

G1 = sum_{i<=k, j>i} log(s_i - s_j), G2 = the matching log(1/s^_j - 1/s^_i) sum (s^_j = v_k
past k), pu = Minka's Stiefel term, poly in k*lnN, k^2*lnN, k, k^2, k*d. One weight vector
is shared by every run; each run keeps its own scale and offset. On 66 runs w1, w2, w3
converge to 1.0 and the polynomial to ~1.363*m (m = dk - k(k+1)/2), which is what
``model_order.melodic_evidence_curve`` uses. Reports how often the fitted curve's argmax
equals MELODIC's order, in-sample and on a held-out split.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).parent))
from dumps import find_dumps, load, loglik_curve, recover_n, spectrum  # noqa: E402

NAMES = ["G1", "G2", "pu", "k lnN", "k^2 lnN", "k", "k^2", "k d"]


def features(s: np.ndarray, n: float) -> tuple[np.ndarray, np.ndarray]:
    d = s.size
    ks, ll = loglik_curve(s)
    k = ks.astype(float)
    suffix = np.concatenate([np.cumsum(s[::-1])[::-1], [0.0]])
    idx = np.arange(1, d + 1)
    pu = (
        -k * np.log(2)
        + np.cumsum(gammaln((d - idx + 1) / 2) - np.log(np.pi) * (d - idx + 1) / 2)[ks - 1]
    )
    g1 = np.zeros(ks.size)
    g2 = np.zeros(ks.size)
    for i, kk in enumerate(ks):
        v = suffix[kk] / (d - kk)
        lhat = s.copy()
        lhat[kk:] = v
        inv = 1 / lhat
        up = np.arange(d)[None, :] > np.arange(kk)[:, None]
        g1[i] = np.log((s[:kk, None] - s[None, :])[up]).sum()
        g2[i] = np.log((inv[None, :] - inv[:kk, None])[up]).sum()
    ln = np.log(n)
    return n * ll, np.column_stack([g1, g2, pu, k * ln, k * k * ln, k, k * k, k * d])


def fit(data):
    def resid(w):
        out = []
        for base, f, y, _ in data:
            c = base + f @ w
            x = np.c_[c, np.ones_like(c)]
            ab, *_ = np.linalg.lstsq(x, y, rcond=None)
            out.append((y - x @ ab) / np.sqrt(y.size))
        return np.concatenate(out)

    return least_squares(resid, np.array([1, 0.5, 2, 0, 0, 0, 0, 0.0]), x_scale="jac").x


def hits(data, w):
    ks = [int(np.argmax(b + f @ w)) + 1 for b, f, _, _ in data]
    km = [d[3] for d in data]
    exact = np.mean([a == b for a, b in zip(ks, km, strict=True)])
    near = np.mean([abs(a - b) <= max(1, 0.1 * b) for a, b in zip(ks, km, strict=True)])
    return exact, near


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("root")
    ap.add_argument(
        "-max_r", type=int, default=300, help="skip dumps with a longer search range (O(R^3))"
    )
    ap.add_argument("-holdout", type=float, default=0.5)
    a = ap.parse_args()
    data = []
    for d in find_dumps(a.root):
        dump = load(d)
        if dump is None or dump.R > a.max_r:
            continue
        n, err = recover_n(dump)
        if not err < 1e-6:
            continue
        base, f = features(spectrum(dump, n), n)
        data.append((base, f, dump.ppca[:-1, 2], dump.k_melodic))
    print(f"{len(data)} dumps with an exact BIC fit")
    w = fit(data)
    print("weights:", dict(zip(NAMES, np.round(w, 4), strict=True)))
    e, n = hits(data, w)
    print(f"in-sample exact {e:.2f}, within 10% {n:.2f}")
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(data))
    cut = int(len(data) * (1 - a.holdout))
    wa = fit([data[i] for i in idx[:cut]])
    e, n = hits([data[i] for i in idx[cut:]], wa)
    print(f"held-out exact {e:.2f}, within 10% {n:.2f}")


if __name__ == "__main__":
    main()
