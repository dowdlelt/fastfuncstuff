"""Correctness tests for fastfuncstuff.stats.cluster."""

from __future__ import annotations

import numpy as np

from fastfuncstuff.stats.cluster import (
    DEFAULT_ATHR,
    DEFAULT_PTHR,
    ClusterNull,
    _cluster_extent_mass_one,
    _t_critical,
)


def test_cluster_extent_mass_simple_cube():
    """One 3x3x3 hot cube above threshold, NN1 = 27 voxels."""
    shape = (10, 10, 10)
    stat = np.zeros(shape, dtype=np.float32)
    stat[4:7, 4:7, 4:7] = 5.0
    ext, mass, labels, sizes, masses = _cluster_extent_mass_one(
        stat,
        tcrit=3.0,
        sidedness="1-sided",
        nn=1,
    )
    assert ext == 27
    np.testing.assert_allclose(mass, 27 * 5.0)
    assert labels.max() == 1


def test_cluster_nn_differentiates_diagonal_touch():
    """Two cubes touching at a single corner: NN1 splits, NN3 merges."""
    shape = (10, 10, 10)
    stat = np.zeros(shape, dtype=np.float32)
    stat[2:4, 2:4, 2:4] = 4.0  # cube A
    stat[4:6, 4:6, 4:6] = 4.0  # cube B, shares one corner voxel boundary
    ext1, _, lab1, sizes1, _ = _cluster_extent_mass_one(stat, 3.0, "1-sided", 1)
    ext3, _, lab3, sizes3, _ = _cluster_extent_mass_one(stat, 3.0, "1-sided", 3)
    # NN1: two separate 8-voxel cubes; NN3 merges them through the corner.
    assert sizes1.size == 2
    assert int(sizes1.sum()) == 16
    assert sizes3.size == 1
    assert int(sizes3.sum()) == 16
    assert ext1 == 8 and ext3 == 16


def test_cluster_null_table_shape_and_monotonicity():
    rng = np.random.default_rng(0)
    shape = (12, 12, 12)
    dof = 30
    n_perms = 50
    pthr = (0.05, 0.01, 0.001)
    athr = (0.10, 0.05)
    null = ClusterNull(pthr=pthr, athr=athr, nns=(1, 2, 3), sideds=("1-sided",))
    null.init_storage(n_perms)
    for p in range(n_perms):
        stat = rng.standard_normal(shape).astype(np.float32) * 1.5
        for ip, pth in enumerate(pthr):
            tcrit = _t_critical(pth, dof, "1-sided")
            for nn in (1, 2, 3):
                ext, mass, *_ = _cluster_extent_mass_one(stat, tcrit, "1-sided", nn)
                null.max_extent[("1-sided", nn)][p, ip] = ext
                null.max_mass[("1-sided", nn)][p, ip] = mass
    table = null.extent_table("1-sided", 1)
    assert table.shape == (len(pthr), len(athr))
    # Stricter alpha → larger (or equal) cluster threshold across the row.
    for i in range(table.shape[0]):
        assert table[i, 1] >= table[i, 0]


def test_default_grids_present():
    # AFNI 3dClustSim defaults
    assert len(DEFAULT_PTHR) == 29
    assert len(DEFAULT_ATHR) == 10
    assert DEFAULT_PTHR[0] == 0.10
    assert DEFAULT_ATHR[-1] == 0.01


def test_bisided_labels_stay_distinct_past_uint16():
    """cc3d returns uint16 labels for small counts; offsetting the negative
    tail used to wrap past 65535 and merge its clusters into positive ones."""
    stat = np.zeros((80, 80, 44), dtype=np.float32)
    # Isolated single voxels on a stride-2 lattice: 40*40*22 = 35200 per tail.
    stat[0::2, 0::2, 0::2] = 5.0
    stat[1::2, 1::2, 1::2] = -5.0
    _, _, labels, sizes, _ = _cluster_extent_mass_one(stat, 3.0, "bi-sided", 1)
    assert len(sizes) == 70400
    assert int(labels.max()) == 70400
    assert len(np.unique(labels[labels > 0])) == 70400


def test_cluster_nulls_stay_inside_the_thread_budget(monkeypatch):
    """At a 1-thread budget (``-device cpu,1``) no null may fork a pool or widen numba.

    They sized themselves by os.cpu_count(): a 1-thread bench run on a 239-CPU pod
    forked ~250 workers (2026-12-05)."""
    import torch

    import fastfuncstuff.processing.numba_kernels as nk
    from fastfuncstuff.stats import cluster, clustsim
    from fastfuncstuff.stats.clustsim import ACF, simulate_cluster_null

    def no_pool(*a, **k):
        raise AssertionError("process pool started at a 1-thread budget")

    import concurrent.futures

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", no_pool)
    monkeypatch.setattr(cluster, "ProcessPoolExecutor", no_pool, raising=False)
    monkeypatch.setattr(clustsim, "ProcessPoolExecutor", no_pool, raising=False)
    seen = []
    real = nk.numba_threads
    monkeypatch.setattr(nk, "numba_threads", lambda n=None: seen.append(n) or real(n))

    rng = np.random.default_rng(0)
    mask = np.zeros((10, 10, 8), bool)
    mask[2:8, 2:8, 2:6] = True
    t = rng.standard_normal((4, int(mask.sum()))).astype(np.float32)
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        cluster.accumulate_cluster_null(t, mask, 20, verbose=False, fast=False)
        cluster.accumulate_cluster_null(t, mask, 20, verbose=False, fast=True)
        simulate_cluster_null(
            mask, (3.0, 3.0, 3.0), ACF(0.5, 3.0, 4.0), n_iter=8, seed=1,
            device=torch.device("cpu"), on_device=False, verbose=False,
        )  # fmt: skip
    finally:
        torch.set_num_threads(prev)
    assert seen and set(seen) == {1}  # once per progress slice


def test_cluster_fom_runner_and_neighbor_table_match_reference():
    """Fused FOM union-find matches cluster_fom_batched across NN, sidedness, hpow, min_clust."""
    import torch

    from fastfuncstuff.stats.cluster import accumulate_cluster_null
    from fastfuncstuff.stats.cluster_fast import ClusterNullBatchRunner, build_neighbor_table_fast
    from fastfuncstuff.stats.cluster_gpu import build_neighbor_table, cluster_fom_batched

    rng = np.random.default_rng(42)
    mask = np.zeros((16, 18, 14), dtype=bool)
    mask[2:14, 2:16, 2:12] = True
    n_vox = int(mask.sum())
    t = (rng.standard_normal((10, n_vox)) * 2.5).astype(np.float32)
    # Deliberately place adjacent positive and negative spikes to exercise _tails_touch
    t[0, 0] = 6.0
    t[0, 1] = -6.0
    pthr = (0.05, 0.01, 0.001)
    tcrits = {
        "1-sided": np.array([1.7, 2.5, 3.3], dtype=np.float64),
        "2-sided": np.array([2.0, 2.8, 3.6], dtype=np.float64),
        "bi-sided": np.array([2.0, 2.8, 3.6], dtype=np.float64),
    }

    dev = torch.device("cpu")
    for nn in (1, 2, 3):
        fast_tbl = build_neighbor_table_fast(mask, nn)
        ref_tbl = build_neighbor_table(mask, nn, dev).numpy()
        np.testing.assert_array_equal(fast_tbl, ref_tbl)

    nbr = {nn: build_neighbor_table(mask, nn, dev) for nn in (1, 2, 3)}
    tc_dev = {s: torch.from_numpy(np.sort(tcrits[s])[::-1].copy()).float() for s in tcrits}
    order = {s: np.argsort(-tcrits[s], kind="stable") for s in tcrits}
    scratch = torch.full((10 * n_vox,), -1, dtype=torch.int32)

    for sideds in (("1-sided", "2-sided", "bi-sided"), ("2-sided",)):
        runner = ClusterNullBatchRunner(mask, (1, 2, 3), sideds, tcrits, n_threads=2)
        got = runner.run_fom(t, hpows=(0, 1, 2), min_clust=3, dtype=np.float32)
        ref = cluster_fom_batched(
            torch.from_numpy(t), nbr, (1, 2, 3), sideds, tc_dev, (0, 1, 2), 3, scratch
        )
        for (s, nn, h), tab in ref.items():
            ref_arr = np.zeros_like(got[(s, nn, h)])
            ref_arr[:, order[s]] = tab.numpy()
            np.testing.assert_allclose(got[(s, nn, h)], ref_arr, rtol=1e-5, atol=1e-5)

    # accumulate_cluster_null(fast=False) must match ClusterNull.record for extent and mass
    null_fast = accumulate_cluster_null(
        t[:4],
        mask,
        dof=30,
        pthr=pthr,
        nns=(1, 2, 3),
        sideds=("1-sided", "2-sided", "bi-sided"),
        verbose=False,
        fast=False,
    )
    ref_null = ClusterNull(pthr=pthr, nns=(1, 2, 3), sideds=("1-sided", "2-sided", "bi-sided"))
    ref_null.init_storage(4)
    for i in range(4):
        vol = np.zeros(mask.shape, dtype=np.float32)
        vol[mask] = t[i]
        ref_null.record(i, vol, 30)
    for k in ref_null.max_extent:
        np.testing.assert_array_equal(null_fast.max_extent[k], ref_null.max_extent[k])
        np.testing.assert_allclose(
            null_fast.max_mass[k], ref_null.max_mass[k], rtol=1e-5, atol=1e-5
        )
