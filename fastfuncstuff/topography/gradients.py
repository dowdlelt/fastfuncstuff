"""Connectivity gradients and connectopic maps, without forming a dense affinity matrix.

**Gradients** (Margulies et al. 2016; the BrainSpace recipe, Vos de Wael et al. 2020):
keep each row's strongest ``keep`` fraction of correlations, take the cosine
similarity between those sparsified rows as the affinity, and embed it with
diffusion maps (alpha = 0.5). Cosine between rows of a row-normalised sparse matrix
``B`` is ``A = B B^T``, so every product with ``A`` is two sparse products and the
n x n affinity -- 33 GB in float32 for the 91k grayordinates of fsLR 32k, the
reason people downsample -- never exists.

**Connectopic mapping** (after Haak, Marquand & Beckmann 2018): for each voxel of a
region, its fingerprint is its correlation with every voxel outside it; region
voxels are compared by the eta^2 similarity of their fingerprints and embedded with
Laplacian eigenmaps. The fingerprint matrix is accumulated a block of outside
voxels at a time into the region-sized Gram it reduces to, so it never exists
either. Method details here are written from memory of the papers; the
eta^2 formula and diffusion-map normalisation are standard.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from tqdm.auto import tqdm

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.memory import get_available_memory

Operator = Callable[[torch.Tensor], torch.Tensor]


def _standardise(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(1, keepdim=True)
    n = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    return x / torch.where(n > 0, n, torch.ones_like(n))


@dataclass
class _Block:
    """Rows ``r0:r1`` of a CSR matrix: local row pointers, global column indices."""

    r0: int
    r1: int
    crow: torch.Tensor
    cols: torch.Tensor
    vals: torch.Tensor


class SparseRows:
    """``B``: each row's strongest correlations, negatives zeroed, rows unit-norm.

    Held twice -- ``B`` and ``B^T`` -- because ``A x = B (B^T x)`` needs both and a
    transposed sparse product would scatter with atomics (not reproducible). Each is
    a list of row blocks with their own int32 row pointers, so no index overflows
    however many entries there are. The blocks live on the device when both copies
    fit there, else in pinned host memory, streamed through the device on every
    product with the next block's copy overlapping the current block's product: the
    whole cortex at fsnative (361k rows, keep 0.01) is 21 GB.
    """

    def __init__(self, b: list[_Block], bt: list[_Block], n: int, device: torch.device):
        self.b_blocks, self.bt_blocks, self.n, self.device = b, bt, n, device
        # One copy stream for the matrix's life. The caching allocator pools blocks per
        # stream, so a fresh stream per product stranded every streamed block in a pool
        # nothing reused: reserved memory climbed to the card's size and flushed.
        self._copy = None

    @property
    def resident(self) -> bool:
        return self.b_blocks[0].vals.device == self.device

    @property
    def nnz(self) -> int:
        return sum(int(blk.vals.numel()) for blk in self.b_blocks)

    def _product(self, blocks: list[_Block], x: torch.Tensor) -> torch.Tensor:
        out = torch.empty((self.n, x.shape[1]), dtype=x.dtype, device=x.device)
        stream = self.device.type == "cuda" and not self.resident
        if stream and self._copy is None:
            self._copy = torch.cuda.Stream(self.device)
        copy = self._copy

        def fetch(blk: _Block):
            if not stream:
                return blk.crow, blk.cols, blk.vals, None
            with torch.cuda.stream(copy):
                parts = [
                    t.to(self.device, non_blocking=True) for t in (blk.crow, blk.cols, blk.vals)
                ]
                done = torch.cuda.Event()
                done.record(copy)
            return (*parts, done)

        nxt = fetch(blocks[0])
        used = None
        for j, blk in enumerate(blocks):
            crow, cols, vals, done = nxt
            if done is not None:
                torch.cuda.current_stream(self.device).wait_event(done)
                for t in (crow, cols, vals):  # keep the copies alive until the product ran
                    t.record_stream(torch.cuda.current_stream(self.device))
            if j + 1 < len(blocks):
                if used is not None:
                    # Two blocks in flight at most: the host otherwise queues every copy
                    # before the first product frees its block, and the whole matrix
                    # ends up on the device anyway.
                    used.synchronize()
                nxt = fetch(blocks[j + 1])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)  # "sparse CSR support is in beta"
                m = torch.sparse_csr_tensor(crow, cols, vals, size=(blk.r1 - blk.r0, self.n))
            out[blk.r0 : blk.r1] = m @ x
            if stream:
                used = torch.cuda.Event()
                used.record(torch.cuda.current_stream(self.device))
        return out

    def affinity(self, x: torch.Tensor) -> torch.Tensor:
        """``A x`` with ``A = B B^T`` (the cosine affinity), ``x`` (n, m) float32."""
        return self._product(self.b_blocks, self._product(self.bt_blocks, x))

    def to_dense_b(self) -> torch.Tensor:
        """``B`` as a dense matrix (tests and small problems only)."""
        out = torch.zeros((self.n, self.n), dtype=torch.float32)
        for blk in self.b_blocks:
            rows = torch.repeat_interleave(
                torch.arange(blk.r0, blk.r1), torch.diff(blk.crow.long().cpu())
            )
            out[rows, blk.cols.long().cpu()] = blk.vals.cpu()
        return out


def sparsified_connectivity(
    x: torch.Tensor | np.ndarray,
    keep: float = 0.1,
    *,
    device: torch.device | None = None,
    verbose: bool = True,
    resident: bool | None = None,
    block_nnz: int = 2**27,
) -> SparseRows:
    """Rows of the correlation matrix of ``x`` (n, T), each kept to its top ``keep`` fraction.

    One GEMM per block of rows against all of ``x``, then a top-k: the correlation
    matrix is only ever a block of rows deep. ``resident`` forces where the blocks
    live (None: on the device if both copies take under half its free memory);
    ``block_nnz`` bounds a block of ``B^T``.
    """
    device = device or torch.device("cpu")
    z = _standardise(torch.as_tensor(x, dtype=torch.float32).to(device))
    device = z.device  # "cuda" -> "cuda:0": placement checks compare tensors' devices
    n = z.shape[0]
    k = max(1, int(round(keep * n)))
    total = 2 * 8 * n * k  # both copies: int32 index + float32 value per entry
    if resident is None:
        resident = device.type == "cpu" or total < 0.5 * get_available_memory(device)
    home = device if resident else torch.device("cpu")
    pin = home.type == "cpu" and device.type == "cuda"
    # B^T is gathered by column bucket as B's row blocks are made: rows arrive in
    # ascending order, so each bucket is sorted once at the end, by column, stably.
    n_buckets = max(1, int(np.ceil(n * k / block_nnz)))
    edges = np.linspace(0, n, n_buckets + 1).astype(np.int64)
    edges_dev = torch.as_tensor(edges[1:-1], device=device)
    parts: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = [
        [] for _ in range(n_buckets)
    ]

    def put(t: torch.Tensor) -> torch.Tensor:
        if home == t.device:
            return t
        out = torch.empty(t.shape, dtype=t.dtype, pin_memory=pin)
        return out.copy_(t)

    # Block: the correlation rows, top-k scratch (sort space ~ 2x) and the kept values.
    per_row = 4 * (3 * n + 6 * k)
    step = int(max(1, min(n, block_nnz // k, 0.35 * get_available_memory(device) // per_row)))
    b_blocks: list[_Block] = []
    for r0 in tqdm(range(0, n, step), desc="sparsify", leave=True, disable=not verbose or n < 8192):
        c = z[r0 : r0 + step] @ z.T
        v, i = torch.topk(c, k, dim=1, sorted=False)
        del c
        # Sorted column indices within a row are what CSR expects.
        i, order = torch.sort(i, dim=1)
        v = torch.gather(v, 1, order).clamp_min_(0)
        del order
        norm = torch.linalg.vector_norm(v, dim=1, keepdim=True)
        v = v / torch.where(norm > 0, norm, torch.ones_like(norm))
        nr = v.shape[0]
        i32 = i.to(torch.int32)
        crow = torch.arange(0, nr * k + 1, k, dtype=torch.int32, device=device)
        b_blocks.append(_Block(r0, r0 + nr, put(crow), put(i32.reshape(-1)), put(v.reshape(-1))))
        # This block's entries, sent to their B^T bucket by column.
        flat_c = i.reshape(-1)
        rows = torch.arange(r0, r0 + nr, dtype=torch.int32, device=device).repeat_interleave(k)
        bucket = torch.bucketize(flat_c, edges_dev, right=True)
        order = torch.argsort(bucket, stable=True)
        counts = torch.bincount(bucket, minlength=n_buckets).cpu().tolist()
        pos = 0
        for bkt, cnt in enumerate(counts):
            if cnt:
                sel = order[pos : pos + cnt]
                parts[bkt].append(
                    (put(flat_c[sel].to(torch.int32)), put(rows[sel]), put(v.reshape(-1)[sel]))
                )
            pos += cnt
        del i, i32, v, flat_c, rows, bucket, order
    del z
    bt_blocks: list[_Block] = []
    for bkt in range(n_buckets):
        c0, c1 = int(edges[bkt]), int(edges[bkt + 1])
        if not parts[bkt]:
            crow = torch.zeros(c1 - c0 + 1, dtype=torch.int32)
            empty_i = torch.empty(0, dtype=torch.int32)
            bt_blocks.append(_Block(c0, c1, put(crow.to(device)), put(empty_i.to(device)),
                                    put(torch.empty(0, device=device))))  # fmt: skip
            continue
        cc, rr, vv = (torch.cat([p[j].to(device) for p in parts[bkt]]) for j in range(3))
        parts[bkt] = []
        order = torch.argsort(cc, stable=True)
        cc, rr, vv = cc[order], rr[order], vv[order]
        crow = torch.zeros(c1 - c0 + 1, dtype=torch.int64, device=device)
        torch.cumsum(torch.bincount((cc - c0).long(), minlength=c1 - c0), 0, out=crow[1:])
        bt_blocks.append(_Block(c0, c1, put(crow.to(torch.int32)), put(rr), put(vv)))
        del cc, rr, vv, order
    return SparseRows(b_blocks, bt_blocks, n, device)


def top_eigenpairs(
    apply: Operator,
    n: int,
    k: int,
    *,
    device: torch.device,
    depth: int = 10,
    tol: float = 1e-6,
    max_restarts: int = 30,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Top ``k`` eigenpairs of a symmetric PSD operator: restarted block Krylov + Rayleigh-Ritz.

    Subspace iteration converges at the eigenvalue ratio, which is close to 1 for
    gradients (lambda_10 / lambda_11 ~ 0.98); a Krylov space ``[V, PV, ..., P^d V]``
    converges at roughly its square root. The basis is float64 (re-orthogonalised
    twice per block) while the products stay float32 on the device. Converged means
    every kept residual ``|P x - w x| < tol * w_max``.
    """
    bsz = k + 8
    gen = torch.Generator().manual_seed(seed)
    v = torch.randn(n, bsz, generator=gen, dtype=torch.float64).to(device)
    w = x = None
    for _ in range(max_restarts):
        blocks = [plinalg.qr(v)[0]]
        for _ in range(depth):
            nxt = apply(blocks[-1].float()).double()
            for _ in range(2):
                for q in blocks:
                    nxt -= q @ (q.T @ nxt)
            blocks.append(plinalg.qr(nxt)[0])
        q = plinalg.qr(torch.cat(blocks, 1))[0]
        pq = apply(q.float()).double()
        h = q.T @ pq
        evals, evecs = plinalg.eigh(0.5 * (h + h.T))
        evals, evecs = evals.flip(0), evecs.flip(1)
        x = q @ evecs[:, :k]
        w = evals[:k]
        res = torch.linalg.vector_norm(pq @ evecs[:, :k] - x * w, dim=0)
        if float(res.max()) <= tol * float(w.abs().max()):
            break
        v = q @ evecs[:, :bsz]
    assert w is not None and x is not None
    return w.cpu().numpy(), x.cpu().numpy()


@dataclass
class Embedding:
    gradients: np.ndarray  # (n, k) scaled diffusion coordinates, first (trivial) dropped
    eigenvalues: np.ndarray  # (k,) of the diffusion operator, matching columns
    explained: np.ndarray  # (k,) eigenvalue / sum of the kept ones (BrainSpace's "lambdas")


def diffusion_embedding(
    affinity: Operator,
    n: int,
    n_components: int = 10,
    *,
    alpha: float = 0.5,
    diffusion_time: float = 0.0,
    device: torch.device,
    tol: float = 1e-6,
) -> Embedding:
    """Diffusion-map embedding of an affinity given only as ``x -> A x``.

    Coifman & Lafon: ``K = D^-alpha A D^-alpha``, then the Markov matrix
    ``D_K^-1 K``, whose eigenvectors come from the symmetric ``D_K^-1/2 K D_K^-1/2``.
    ``diffusion_time = 0`` scales component i by lambda_i / (1 - lambda_i), the
    "automatic" multiscale choice; t > 0 scales by lambda_i ** t.
    """
    one = torch.ones(n, 1, dtype=torch.float32, device=device)
    d = affinity(one)[:, 0].double()
    if (d <= 0).any():
        raise ValueError("a row has no affinity to anything (all-zero row); mask it out first")
    da = d.pow(-alpha).float()[:, None]

    def kernel(v):
        return da * affinity(da * v)

    dk = kernel(one)[:, 0].double()
    s = dk.rsqrt().float()[:, None]

    def sym(v):
        return s * kernel(s * v)

    w, phi = top_eigenpairs(sym, n, n_components + 1, device=device, tol=tol)
    psi = phi / np.sqrt(dk.cpu().numpy())[:, None]
    # The first eigenvector is the trivial constant one (eigenvalue 1).
    w, psi = w[1:], psi[:, 1:]
    psi = psi / np.linalg.norm(psi, axis=0, keepdims=True)
    if diffusion_time > 0:
        scale = w**diffusion_time
    else:
        scale = w / np.clip(1 - w, 1e-12, None)
    return Embedding(psi * scale, w, w / w.sum())


def connectivity_gradients(
    x: torch.Tensor | np.ndarray,
    n_components: int = 10,
    *,
    keep: float = 0.1,
    alpha: float = 0.5,
    diffusion_time: float = 0.0,
    device: torch.device | None = None,
    verbose: bool = True,
) -> Embedding:
    """Gradients of the time series ``x`` (n, T): sparsify, cosine affinity, diffusion map."""
    device = device or torch.device("cpu")
    rows = sparsified_connectivity(x, keep, device=device, verbose=verbose)
    return diffusion_embedding(
        rows.affinity, rows.n, n_components, alpha=alpha, diffusion_time=diffusion_time,
        device=device,
    )  # fmt: skip


def orient_signs(g: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Fix each component's arbitrary sign: positive correlation with ``reference``, else positive skew."""
    g = np.array(g, copy=True)
    for i in range(g.shape[1]):
        if reference is not None:
            flip = np.dot(g[:, i] - g[:, i].mean(), reference[:, i] - reference[:, i].mean()) < 0
        else:
            c = g[:, i] - g[:, i].mean()
            flip = (c**3).sum() < 0
        if flip:
            g[:, i] *= -1
    return g


def procrustes_align(g: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotate ``g`` (n, k) onto ``reference`` (n, k): orthogonal Procrustes, no scaling.

    Eigenvectors with nearly equal eigenvalues come out mixed and in either order
    from one subject to the next; comparing gradients across subjects needs this.
    """
    u, _, vt = np.linalg.svd(g.T @ reference, full_matrices=False)
    return g @ (u @ vt)


def eta2_similarity(
    roi: torch.Tensor | np.ndarray,
    outside: torch.Tensor | np.ndarray,
    *,
    device: torch.device | None = None,
    verbose: bool = True,
) -> torch.Tensor:
    """``(n_roi, n_roi)`` eta^2 similarity between the region voxels' connectivity fingerprints.

    The fingerprint of a region voxel is its correlation with every outside voxel.
    For fingerprints a, b of length K, with m_i the pairwise mean and M the grand mean:

        eta^2 = 1 - sum (a_i - m_i)^2 + (b_i - m_i)^2  /  sum (a_i - M)^2 + (b_i - M)^2
              = 1 - (|a|^2 + |b|^2 - 2 a.b) / 2  /  (|a|^2 + |b|^2 - 2 K M^2)

    so it needs only the Gram ``F F^T``, the row sums and the row norms, all
    accumulated over blocks of outside voxels.
    """
    device = device or torch.device("cpu")
    r = _standardise(torch.as_tensor(roi, dtype=torch.float32).to(device)).double()
    out = torch.as_tensor(outside, dtype=torch.float32)
    n_r, n_o = r.shape[0], out.shape[0]
    gram = torch.zeros((n_r, n_r), dtype=torch.float64, device=device)
    rsum = torch.zeros(n_r, dtype=torch.float64, device=device)
    step = int(max(256, get_available_memory(device) // (8 * (3 * n_r + out.shape[1]))))
    r32 = r.float()
    for o0 in tqdm(range(0, n_o, step), desc="fingerprints", leave=True,
                   disable=not verbose or n_o < 4 * step):  # fmt: skip
        o = _standardise(out[o0 : o0 + step].to(device))
        # float32 products, float64 accumulation: consumer GPUs run float64 GEMMs at
        # 1/64 rate (48 s -> ~1 s for V1 against a whole fsnative cortex).
        f = r32 @ o.T  # (n_r, block): correlations
        gram += (f @ f.T).double()
        rsum += f.sum(1).double()
    sq = torch.diagonal(gram)
    num = 0.5 * (sq[:, None] + sq[None, :] - 2 * gram)
    grand = (rsum[:, None] + rsum[None, :]) / (2 * n_o)
    den = sq[:, None] + sq[None, :] - 2 * n_o * grand**2
    return (1 - num / den.clamp_min(1e-300)).float()


def laplacian_eigenmaps(
    similarity: torch.Tensor, n_components: int = 3, *, knn: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Smallest non-trivial eigenvectors of the normalised graph Laplacian of ``similarity``.

    ``knn`` keeps each node's k strongest edges (symmetrised) first; ``None`` uses the
    full graph. Returned as ``(maps (n, k), eigenvalues (k,))``, eigenvalues of
    ``L_sym`` ascending.
    """
    w = similarity.double().clamp_min(0)
    w.fill_diagonal_(0)
    if knn is not None and knn < w.shape[0] - 1:
        _, idx = torch.topk(w, knn, dim=1)
        keep = torch.zeros_like(w, dtype=torch.bool).scatter_(1, idx, True)
        keep |= keep.T.clone()
        w = torch.where(keep, w, torch.zeros_like(w))
    d = w.sum(1)
    if (d <= 0).any():
        raise ValueError("a node has no edges; raise -knn or check the region")
    s = d.rsqrt()
    norm = s[:, None] * w * s[None, :]
    # Smallest of L_sym = I - norm are the largest of norm.
    vals, vecs = plinalg.eigh(0.5 * (norm + norm.T))
    vals, vecs = vals.flip(0), vecs.flip(1)
    maps = (vecs[:, 1 : n_components + 1] * s[:, None]).cpu().numpy()
    maps /= np.linalg.norm(maps, axis=0, keepdims=True)
    return maps, (1 - vals[1 : n_components + 1]).cpu().numpy()
