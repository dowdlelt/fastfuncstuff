"""LAPACK's ``?heevr`` / ``?syevr`` with a value range, called straight into Accelerate.

torch exposes only the full divide-and-conquer ``eigh``. A caller that keeps the
eigenpairs above a threshold -- NORDIC keeps ~500 of 1769 -- pays for every
eigenvector anyway, and on Apple Silicon that full solve does not scale: Accelerate
runs it on the shared matrix units, so ten concurrent 1769^2 complex ``eigh``s
(threads or processes) deliver only 2.1x one. ``heevr`` restricted to (vl, inf)
tridiagonalises once and then computes only the wanted vectors by MRRR, on the
ordinary cores: M4 Max, complex64 1769^2 with 512 kept, 0.52 s alone against 1.06 s,
and 0.13 s per matrix over ten threads against 0.51 s.

Called through ctypes, which drops the GIL for the call (scipy's wrapper keeps it,
so its ``subset_by_value`` ran no faster on ten threads than on one). Accelerate's
legacy symbols take 32-bit integers. Elsewhere :func:`available` is False and
callers keep torch's ``eigh``: MKL's full solve already threads (see
``policy_linalg``'s lane notes).
"""

from __future__ import annotations

import ctypes as C
import sys

import numpy as np

_ACCELERATE = "/System/Library/Frameworks/Accelerate.framework/Accelerate"
_lib: C.CDLL | None = None
_loaded = False

# numpy dtype -> (symbol, real dtype of eigenvalues / rwork, complex?)
_ROUTINES = {
    np.dtype(np.complex64): ("cheevr_", np.float32, True),
    np.dtype(np.complex128): ("zheevr_", np.float64, True),
    np.dtype(np.float32): ("ssyevr_", np.float32, False),
    np.dtype(np.float64): ("dsyevr_", np.float64, False),
}


def _library() -> C.CDLL | None:
    global _lib, _loaded
    if not _loaded:
        _loaded = True
        if sys.platform == "darwin":
            try:
                _lib = C.CDLL(_ACCELERATE)
            except OSError:
                _lib = None
    return _lib


def available(dtype) -> bool:
    """Whether :func:`eigh_above` runs natively for matrices of numpy/torch ``dtype``."""
    lib = _library()
    if lib is None:
        return False
    name = str(dtype).replace("torch.", "")
    try:
        np_dtype = np.dtype(name)
    except TypeError:
        return False
    return np_dtype in _ROUTINES and hasattr(lib, _ROUTINES[np_dtype][0])


def _ptr(a: np.ndarray) -> C.c_void_p:
    return a.ctypes.data_as(C.c_void_p)


def eigh_above(a: np.ndarray, vl: float) -> tuple[np.ndarray, np.ndarray]:
    """Eigenpairs of the Hermitian ``a`` (n, n) whose eigenvalue exceeds ``vl``.

    Returns ``(w, v)``: ``w`` (k,) ascending, ``v`` (n, k) with ``a @ v = v * w``.
    ``a`` is not modified. Only the lower triangle (in row-major terms the upper)
    is read, as LAPACK does.
    """
    lib = _library()
    if lib is None:
        raise RuntimeError("lapack_evr: no Accelerate on this platform")
    dt = np.dtype(a.dtype)
    sym, real, cplx = _ROUTINES[dt]
    fn = getattr(lib, sym)
    n = int(a.shape[-1])
    # Row-major in, so LAPACK sees a^T = conj(a): same eigenvalues, conjugated vectors.
    work_a = np.array(a, dtype=dt, order="C", copy=True)
    w = np.empty(n, dtype=real)
    z = np.empty((max(n, 1), max(n, 1)), dtype=dt)
    isuppz = np.empty(2 * max(n, 1), dtype=np.int32)
    m = C.c_int(0)
    info = C.c_int(0)
    rscalar = C.c_float if real == np.float32 else C.c_double
    head = [
        C.c_char_p(b"V"), C.c_char_p(b"V"), C.c_char_p(b"L"),
        C.byref(C.c_int(n)), _ptr(work_a), C.byref(C.c_int(max(n, 1))),
        C.byref(rscalar(vl)), C.byref(rscalar(np.inf)),
        C.byref(C.c_int(0)), C.byref(C.c_int(0)), C.byref(rscalar(0.0)),
        C.byref(m), _ptr(w), _ptr(z), C.byref(C.c_int(max(n, 1))), _ptr(isuppz),
    ]  # fmt: skip

    def call(work, lwork, rwork, lrwork, iwork, liwork):
        tail = [_ptr(work), C.byref(C.c_int(lwork))]
        if cplx:
            tail += [_ptr(rwork), C.byref(C.c_int(lrwork))]
        tail += [_ptr(iwork), C.byref(C.c_int(liwork)), C.byref(info)]
        fn(*head, *tail)

    q_work = np.empty(2, dtype=dt)
    q_rwork = np.empty(2, dtype=real)
    q_iwork = np.empty(2, dtype=np.int32)
    call(q_work, -1, q_rwork, -1, q_iwork, -1)
    if info.value != 0:
        raise RuntimeError(f"{sym} workspace query failed: info={info.value}")
    lwork = max(1, int(np.real(q_work[0])))
    # Only complex EVR accepts RWORK and writes its workspace query.
    lrwork = max(1, int(q_rwork[0])) if cplx else 0
    liwork = max(1, int(q_iwork[0]))
    call(
        np.empty(lwork, dtype=dt), lwork,
        np.empty(lrwork, dtype=real), lrwork,
        np.empty(liwork, dtype=np.int32), liwork,
    )  # fmt: skip
    if info.value != 0:
        raise RuntimeError(f"{sym} failed to converge: info={info.value}")
    k = m.value
    v = z[:k].T  # column-major (n, k) read back row-major is its transpose
    return w[:k].copy(), (np.conj(v) if cplx else v).copy()
