#!/usr/bin/env python3
"""Measure which ops belong in ``utils._MPS_CPU_OPS``, and why.

Apple Silicon support is a moving target: torch 2.14 landed native Jacobi SVD,
eigh, QR and Cholesky kernels for Metal, which turned a pile of "MPS cannot do
this" workarounds into stale comments -- and introduced a couple of kernels
that are *correct but pathologically slow*. This script is how we tell those
apart without guessing, so ``_MPS_CPU_OPS`` stays a measured table rather than
folklore.

Run it on the Mac in front of you after a torch upgrade::

    python scripts/bench_mps_policy.py

For each op it reports one of three verdicts:

    MPS         keep it on Metal -- it works and beats the CPU
    CPU-BROKEN  it raises on MPS, so it must be routed off
    CPU-SLOWER  it runs correctly but the CPU wins by more than --margin

then prints the ``_MPS_CPU_OPS`` rows implied by the run, ready to paste.

Timings use the *minimum* of several repeats, not the mean: we want the cost of
the kernel, not of whatever else macOS decided to do on the GPU. Nothing else
should be using the GPU while this runs -- a competing process inflates MPS and
leaves the CPU columns alone, which is exactly the bias that would wrongly
banish an op to the CPU.
"""

from __future__ import annotations

import argparse
import time
import warnings

import torch

# A pathological kernel (torch 2.14's tall-skinny QR runs ~7 s where the CPU
# needs 0.6 ms) must not cost minutes to characterise. One timed call past this
# threshold is already a verdict.
SLOW_ENOUGH_MS = 2000.0


def _build(shape, device, dtype, *, spd=False, seed=0):
    """A deterministic test matrix, optionally symmetric positive definite."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(*shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dtype)
    if spd:
        eye = torch.eye(shape[-1], device=device, dtype=dtype)
        x = x @ x.transpose(-1, -2) + shape[-1] * eye
    return x


# op name -> (label, builder). The op name is the key that goes into
# _MPS_CPU_OPS and is passed to utils.cpu_if_mps at the call site.
CASES: dict[str, tuple[str, object]] = {
    "matmul": (
        "matmul (20000,200)@(200,200)",
        lambda d, t: lambda A=_build((20000, 200), d, t), B=_build((200, 200), d, t, seed=1): A @ B,
    ),
    "ols_solve": (
        "OLS normal equations X(1000,60) Y(1000,50k)",
        lambda d, t: (
            lambda X=_build((1000, 60), d, t), Y=_build((1000, 50000), d, t, seed=1), I=torch.eye(60, device=d, dtype=t): (
                torch.linalg.solve(X.T @ X + I, X.T @ Y)
            )
        ),
    ),
    "qr": (
        "QR (1000,60) -- nuisance projector shape",
        lambda d, t: lambda A=_build((1000, 60), d, t): torch.linalg.qr(A),
    ),
    "qr_wide": (
        "QR (2000,300)",
        lambda d, t: lambda A=_build((2000, 300), d, t): torch.linalg.qr(A),
    ),
    "svd": (
        "SVD (1000,200) -- design/ridge shape",
        lambda d, t: lambda A=_build((1000, 200), d, t): torch.linalg.svd(A, full_matrices=False),
    ),
    "svd_tall": (
        "SVD (5000,100) -- NORDIC patch shape",
        lambda d, t: lambda A=_build((5000, 100), d, t): torch.linalg.svd(A, full_matrices=False),
    ),
    "svd_batched": (
        "SVD batched (64,64,32)",
        lambda d, t: lambda A=_build((64, 64, 32), d, t): torch.linalg.svd(A, full_matrices=False),
    ),
    "eigh": (
        "eigh (500,500)",
        lambda d, t: lambda A=_build((1, 500, 500), d, t, spd=True)[0]: torch.linalg.eigh(A),
    ),
    "eigh_batched": (
        "eigh batched (5000,8,8)",
        lambda d, t: lambda A=_build((5000, 8, 8), d, t, spd=True): torch.linalg.eigh(A),
    ),
    "eigh_batched_large": (
        "eigh batched (200,64,64)",
        lambda d, t: lambda A=_build((200, 64, 64), d, t, spd=True): torch.linalg.eigh(A),
    ),
    "cholesky": (
        "cholesky (500,500)",
        lambda d, t: lambda A=_build((1, 500, 500), d, t, spd=True)[0]: torch.linalg.cholesky(A),
    ),
    "cholesky_batched": (
        "cholesky batched (2000,32,32)",
        lambda d, t: lambda A=_build((2000, 32, 32), d, t, spd=True): torch.linalg.cholesky(A),
    ),
    "cholesky_solve_batched": (
        "cholesky_solve batched (2000,32,8)",
        lambda d, t: (
            lambda L=torch.linalg.cholesky(_build((2000, 32, 32), d, t, spd=True)), B=_build((2000, 32, 8), d, t, seed=1): (
                torch.cholesky_solve(B, L)
            )
        ),
    ),
    "cholesky_inverse_batched": (
        "cholesky_inverse batched (2000,32,32)",
        lambda d, t: (
            lambda L=torch.linalg.cholesky(_build((2000, 32, 32), d, t, spd=True)): (
                torch.cholesky_inverse(L)
            )
        ),
    ),
    "lstsq": (
        "lstsq (1000,60)",
        lambda d, t: (
            lambda A=_build((1000, 60), d, t), B=_build((1000, 8), d, t, seed=1): (
                torch.linalg.lstsq(A, B)
            )
        ),
    ),
    "pinv": (
        "pinv (1000,150)",
        lambda d, t: lambda A=_build((1000, 150), d, t): torch.linalg.pinv(A),
    ),
    "pinv_batched": (
        "pinv batched (50,150,150)",
        lambda d, t: lambda A=_build((50, 150, 150), d, t): torch.linalg.pinv(A),
    ),
    # The shapes these actually arrive in: a small design or per-group system, one at
    # a time or as a large batch. Metal's cost is mostly per-call latency, so a verdict
    # at (500,500) says nothing about (12,12), and the batch can flip it.
    "qr_small": (
        "QR (300,12) -- one run's design",
        lambda d, t: lambda A=_build((300, 12), d, t): torch.linalg.qr(A),
    ),
    "qr_batched": (
        "QR batched (64,300,12)",
        lambda d, t: lambda A=_build((64, 300, 12), d, t): torch.linalg.qr(A),
    ),
    "cholesky_small": (
        "cholesky (60,60) -- ARMA whitening shape",
        lambda d, t: lambda A=_build((1, 60, 60), d, t, spd=True)[0]: torch.linalg.cholesky(A),
    ),
    "inv": (
        "inv (100,100)",
        lambda d, t: lambda A=_build((1, 100, 100), d, t, spd=True)[0]: torch.linalg.inv(A),
    ),
    "inv_small": (
        "inv (4,4) -- one affine",
        lambda d, t: lambda A=_build((1, 4, 4), d, t, spd=True)[0]: torch.linalg.inv(A),
    ),
    "inv_batched": (
        "inv batched (1000,12,12)",
        lambda d, t: lambda A=_build((1000, 12, 12), d, t, spd=True): torch.linalg.inv(A),
    ),
    "solve_small": (
        "solve (12,12) x (12,5000)",
        lambda d, t: (
            lambda A=_build((1, 12, 12), d, t, spd=True)[0], B=_build((12, 5000), d, t, seed=1): (
                torch.linalg.solve(A, B)
            )
        ),
    ),
    "solve_batched": (
        "solve batched (5000,6,6) -- GN patch shape",
        lambda d, t: (
            lambda A=_build((5000, 6, 6), d, t, spd=True), B=_build((5000, 6, 1), d, t, seed=1): (
                torch.linalg.solve(A, B)
            )
        ),
    ),
    "solve_triangular": (
        "solve_triangular (300,300) x (300,5000)",
        lambda d, t: (
            lambda L=torch.linalg.cholesky(_build((1, 300, 300), d, t, spd=True)[0]), B=_build((300, 5000), d, t, seed=1): (
                torch.linalg.solve_triangular(L, B, upper=False)
            )
        ),
    ),
    "solve_triangular_batched": (
        "solve_triangular batched (2000,32,8)",
        lambda d, t: (
            lambda L=torch.linalg.cholesky(_build((2000, 32, 32), d, t, spd=True)), B=_build((2000, 32, 8), d, t, seed=1): (
                torch.linalg.solve_triangular(L, B, upper=False)
            )
        ),
    ),
    "slogdet": (
        "slogdet (300,300)",
        lambda d, t: lambda A=_build((1, 300, 300), d, t, spd=True)[0]: torch.linalg.slogdet(A),
    ),
    "det_batched": (
        "det batched (300,3,3)",
        lambda d, t: lambda A=_build((300, 3, 3), d, t, spd=True): torch.linalg.det(A),
    ),
    "eigvalsh": (
        "eigvalsh (300,300) -- component Gram",
        lambda d, t: lambda A=_build((1, 300, 300), d, t, spd=True)[0]: torch.linalg.eigvalsh(A),
    ),
    "svdvals": (
        "svdvals (1000,200)",
        lambda d, t: lambda A=_build((1000, 200), d, t): torch.linalg.svdvals(A),
    ),
    "median": (
        "median (50k,300)",
        lambda d, t: lambda A=_build((50000, 300), d, t): A.median(dim=-1).values,
    ),
    "quantile": (
        "quantile (50k,300)",
        lambda d, t: lambda A=_build((50000, 300), d, t): torch.quantile(A, 0.9, dim=-1),
    ),
    "sort": (
        "sort (1M,)",
        lambda d, t: lambda A=_build((1000000,), d, t): torch.sort(A),
    ),
    "unique": (
        "unique (1M ints)",
        lambda d, t: lambda A=(_build((1000000,), d, t) * 100).long(): torch.unique(A),
    ),
    "unique_dim0": (
        "unique dim=0 (300,10000)",
        lambda d, t: lambda A=(_build((300, 10000), d, t) > 0).float(): torch.unique(A, dim=0),
    ),
    "index_add": (
        "index_add (1M -> 1000 bins)",
        lambda d, t: (
            lambda A=_build((1000000,), d, t), I=(_build((1000000,), d, t, seed=1).abs() * 300).long().clamp(max=999): (
                torch.zeros(1000, device=d, dtype=t).index_add(0, I, A)
            )
        ),
    ),
    "fft": (
        "rfft (100k,256)",
        lambda d, t: lambda A=_build((100000, 256), d, t): torch.fft.rfft(A, dim=-1),
    ),
    "complex_fft": (
        "complex64 fft+ifft (300,100k) -- analytic signal",
        lambda d, t: (
            lambda A=_build((300, 100000), d, t): torch.fft.ifft(torch.fft.fft(A, dim=0), dim=0)
        ),
    ),
    "complex_matmul": (
        "complex64 Z@Z^H (300,20k) -- complex PCA Gram",
        lambda d, t: lambda Z=torch.fft.fft(_build((300, 20000), d, t), dim=0): Z @ Z.conj().T,
    ),
    "conv3d": (
        "conv3d 64^3 x 7^3",
        lambda d, t: (
            lambda A=_build((1, 1, 64, 64, 64), d, t), K=_build((1, 1, 7, 7, 7), d, t, seed=1): (
                torch.nn.functional.conv3d(A, K, padding=3)
            )
        ),
    ),
    "grid_sample": (
        "grid_sample 3d 128^3 -> 64^3",
        lambda d, t: (
            lambda A=_build((1, 1, 128, 128, 128), d, t), G=_build((1, 64, 64, 64, 3), d, t, seed=1): (
                torch.nn.functional.grid_sample(A, G, align_corners=False)
            )
        ),
    ),
    # Not a torch primitive: fastfuncstuff's own separable gather, which is what
    # -final wsinc5/cubic runs through. grid_sample (above) is the linear path and
    # a different verdict entirely, so the two must be measured apart.
    # Not a torch primitive: fastfuncstuff's own separable gather, which is what
    # -final wsinc5/cubic runs through. grid_sample (above) is the linear path and
    # a different verdict entirely, so the two are measured apart. Measured through
    # apply_affine_wsinc5 rather than the bare gather, because the slab chunking is
    # part of the op as every caller meets it -- one unchunked shot is 10x worse on
    # Metal (1.1 s), which would overstate the case for routing it off.
    "separable_resample": (
        "wsinc5 affine resample (60,80,80) -> (60,80,80)",
        lambda d, t: (
            lambda A=_build((60, 80, 80), d, t), M=_shift_matrix(d, t): _unpoliced_wsinc5_affine()(
                A, M, (60, 80, 80)
            )
        ),
    ),
    "label_resample": ("label vote, 30 labels, (128,128,128)", lambda d, t: _label_vote(d, t)),
    "reduce_ss": (
        "sum-of-squares (50k,1000)",
        lambda d, t: lambda A=_build((50000, 1000), d, t): (A * A).sum(dim=-1),
    ),
}


def _shift_matrix(device, dtype):
    """A small shift + rotation, so no sample lands on a grid node (AFNI's fast path)."""
    from fastfuncstuff.processing.affine import params_to_matrix

    p = torch.zeros(12, dtype=torch.float32)
    p[0], p[3], p[6:9] = 2.3, 4.0, 1.0
    return params_to_matrix(p).to(device=device, dtype=dtype)


def _unpoliced_wsinc5_affine():
    """``apply_affine_wsinc5`` with the MPS routing switched off.

    This script measures the policy, so it has to reach the op the policy hides:
    the resampler routes itself to the CPU on MPS, and left alone the MPS column
    here would be the CPU column measured twice.
    """
    from fastfuncstuff.processing import affine, interp

    interp.cpu_if_mps = lambda device, op: device
    interp._one_pass_on_metal = lambda *a: False  # the row is about the torch gather
    return affine.apply_affine_wsinc5


def _label_vote(device: torch.device, dtype: torch.dtype):
    """The CPU's compiled kernel against the torch vote its routing hides."""
    from fastfuncstuff.processing.interp import _label_votes, label_resample_3d

    v = (_build((128, 128, 128), device, dtype) * 5).round()
    ijk = torch.meshgrid(*[torch.arange(128, dtype=dtype, device=device)] * 3, indexing="ij")
    at = [c.reshape(-1) * 0.97 + 1.3 for c in reversed(ijk)]
    if device.type == "cpu":
        return lambda: label_resample_3d(v, *at)
    return lambda: _label_votes(v[None], *at)


def _warm_metal() -> None:
    """Pay Metal's one-time context + shader-cache cost before anything is timed.

    Without this the first MPS case measured absorbs ~100 ms of init and looks
    catastrophically slow, which is how you end up "proving" that matmul is
    20x slower on the GPU.
    """
    w = torch.randn(512, 512, device="mps")
    for _ in range(5):
        w = w @ w.T
        w = w / w.abs().max()
    torch.mps.synchronize()
    del w
    torch.mps.empty_cache()


def _time(
    make_fn, device: str, dtype: torch.dtype, repeats: int
) -> tuple[float | None, str | None]:
    """Best-of-*repeats* milliseconds for a callable, or (None, error)."""
    try:
        fn = make_fn(device, dtype)
    except Exception as exc:  # building the inputs can fail the same way
        return None, f"{type(exc).__name__}: {str(exc).splitlines()[0][:80]}"

    start = time.perf_counter()
    try:
        fn()
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc).splitlines()[0][:80]}"
    if device == "mps":
        torch.mps.synchronize()
    warm_ms = (time.perf_counter() - start) * 1e3
    if warm_ms > SLOW_ENOUGH_MS:
        return warm_ms, None

    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        if device == "mps":
            torch.mps.synchronize()
        best = min(best, time.perf_counter() - start)
    return best * 1e3, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-repeats", type=int, default=5, help="timed calls per op")
    parser.add_argument(
        "-margin",
        type=float,
        default=1.0,
        help="MPS must be at least this many times the CPU's speed to be kept "
        "(1.0 = simply faster)",
    )
    parser.add_argument("-only", nargs="*", help="limit to these op names")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    if not torch.backends.mps.is_available():
        print("MPS is not available on this machine; nothing to measure.")
        return 1

    print(f"torch {torch.__version__}   repeats={args.repeats}   margin={args.margin}x")
    _warm_metal()

    cases = CASES if not args.only else {k: v for k, v in CASES.items() if k in args.only}
    header = (
        f"{'op':24s} {'shape':38s} {'MPS f32':>10s} {'CPU f32':>10s} "
        f"{'CPU f64':>10s} {'speedup':>9s}  verdict"
    )
    print(header)
    print("-" * len(header))

    verdicts: dict[str, tuple[str, str]] = {}
    for op, (label, make_fn) in cases.items():
        mps_ms, mps_err = _time(make_fn, "mps", torch.float32, args.repeats)
        cpu32_ms, _ = _time(make_fn, "cpu", torch.float32, args.repeats)
        cpu64_ms, _ = _time(make_fn, "cpu", torch.float64, args.repeats)

        def fmt(ms):
            return f"{ms:8.2f}ms" if ms is not None else "     ERR"

        if mps_err is not None:
            verdict = "CPU-BROKEN"
            speed = "    -"
            verdicts[op] = (verdict, f"torch {torch.__version__}: {mps_err}")
        else:
            ratio = (cpu32_ms / mps_ms) if (cpu32_ms and mps_ms) else 0.0
            speed = f"{ratio:8.2f}x"
            if ratio >= args.margin:
                verdict = "MPS"
            else:
                verdict = "CPU-SLOWER"
                verdicts[op] = (
                    verdict,
                    f"torch {torch.__version__}: {mps_ms:.1f} ms on MPS vs "
                    f"{cpu32_ms:.2f} ms on CPU ({1 / ratio:.0f}x slower)"
                    if ratio
                    else f"torch {torch.__version__}: slower on MPS",
                )
        print(
            f"{op:24s} {label:38s} {fmt(mps_ms):>10s} {fmt(cpu32_ms):>10s} "
            f"{fmt(cpu64_ms):>10s} {speed:>9s}  {verdict}"
        )

    print("\nspeedup > 1 means MPS wins. Rows implied for utils._MPS_CPU_OPS:\n")
    if not verdicts:
        print("    # (empty -- every measured op belongs on Metal)")
    for op, (_verdict, reason) in sorted(verdicts.items()):
        print(f'    "{op}": "{reason}",')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
