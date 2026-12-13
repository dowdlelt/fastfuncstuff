"""Nested-nuisance task betas equal a full OLS refit at every count."""

from __future__ import annotations

import numpy as np
import torch

from fastfuncstuff.glm.core import construct_polynomial_matrix, fit_glm
from fastfuncstuff.glm.nested_nuisance import betas_over_nested_nuisance

CPU = torch.device("cpu")


def test_matches_refits_at_every_count():
    rng = np.random.default_rng(0)
    runs, nt, k, nvox = 3, 90, 12, 200
    rs = [r * nt for r in range(runs)]
    task = torch.tensor(rng.normal(size=(runs * nt, k)), dtype=torch.float32)
    nuis = [construct_polynomial_matrix(nt, 2, device=CPU) for _ in range(runs)]
    pcs = [torch.tensor(rng.normal(size=(nt, 4)), dtype=torch.float32) for _ in range(runs)]
    pcs[2] = pcs[2][:, :2]  # a run with fewer components stops adding
    data = torch.tensor(rng.normal(size=(nvox, runs * nt)), dtype=torch.float32)

    got = betas_over_nested_nuisance(data, task, nuis, pcs, rs, n_counts=5, n_out=10)
    assert got is not None
    for n in range(5):
        blocks = [torch.cat([nuis[r], pcs[r][:, :n]], 1) for r in range(runs)]
        design = torch.cat([task, torch.block_diag(*blocks)], 1)
        ref = fit_glm(data, design, tr=1.0, max_poly_degree=-1, device=CPU, verbose=False,
                      task_indices=list(range(k)))  # fmt: skip
        torch.testing.assert_close(got[n], ref.betas[:, :10], rtol=1e-4, atol=1e-4)


def test_gives_up_on_a_singular_task_design():
    rng = np.random.default_rng(1)
    nt = 60
    t = rng.normal(size=(nt, 3))
    task = torch.tensor(np.c_[t, t[:, :1]], dtype=torch.float32)  # duplicated column
    nuis = [construct_polynomial_matrix(nt, 1, device=CPU)]
    data = torch.tensor(rng.normal(size=(20, nt)), dtype=torch.float32)
    assert betas_over_nested_nuisance(data, task, nuis, [None], [0], 2, 4) is None


def test_pc_scores_stream_hrf_groups_in_voxel_order(monkeypatch):
    from fastfuncstuff.glm import nested_nuisance, xval

    rng = torch.Generator().manual_seed(7)
    data = torch.randn(19, 90, generator=rng)
    tasks = torch.randn(2, 90, 13, generator=rng)  # last column is a stimulus vector
    hrf = torch.arange(len(data)) % 2
    nuisance = [construct_polynomial_matrix(30, 1, device=CPU) for _ in range(3)]
    pcs = [torch.randn(30, 2, generator=rng) for _ in range(3)]
    starts = [0, 30, 60]
    conditions = torch.arange(12) % 2
    runs = torch.arange(12) // 4
    splits = xval.generate_cv_splits(3, strategy=1)
    reference = torch.empty(3, len(data), 12)
    for h in range(2):
        rows = hrf == h
        reference[:, rows] = betas_over_nested_nuisance(
            data[rows], tasks[h], nuisance, pcs, starts, 3, 12, device=CPU
        )
    score = xval.single_trial_cv_helper
    expected = score(reference, conditions, runs, splits, metric="sse", device=CPU)["r2"].T
    sizes = []

    def record_size(betas, *args, **kwargs):
        sizes.append(betas.shape[1])
        return score(betas, *args, **kwargs)

    monkeypatch.setattr(xval, "single_trial_cv_helper", record_size)
    monkeypatch.setattr(nested_nuisance, "estimate_chunk_size", lambda *args, **kwargs: 4)
    actual, refits = nested_nuisance.score_single_trial_pcs(
        data,
        tasks,
        nuisance,
        pcs,
        starts,
        3,
        conditions,
        runs,
        splits,
        hrf_indices=hrf,
        tr=1.0,
        metric="sse",
        zscore_by_run=False,
        device=CPU,
    )
    assert refits == 0
    assert max(sizes) == 4 and sum(sizes) == len(data)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_pc_scores_chunk_singular_shared_design(monkeypatch):
    from fastfuncstuff.glm import nested_nuisance, xval

    rng = torch.Generator().manual_seed(5)
    data = torch.randn(11, 60, generator=rng)
    task = torch.randn(60, 8, generator=rng)
    task[:, 1] = task[:, 0]
    nuisance = [construct_polynomial_matrix(30, 1, device=CPU) for _ in range(2)]
    pcs = [torch.randn(30, 1, generator=rng) for _ in range(2)]
    conditions = torch.arange(8) % 2
    runs = torch.arange(8) // 4
    splits = xval.generate_cv_splits(2, strategy=1)
    reference = []
    for n in range(2):
        blocks = [torch.cat([base, pc[:, :n]], 1) for base, pc in zip(nuisance, pcs, strict=True)]
        full = torch.cat([task, torch.block_diag(*blocks)], 1)
        fit = fit_glm(
            data,
            full,
            tr=1.0,
            max_poly_degree=-1,
            device=CPU,
            verbose=False,
            task_indices=list(range(8)),
        )
        reference.append(fit.betas[:, :8])
    expected = xval.single_trial_cv_helper(
        torch.stack(reference), conditions, runs, splits, metric="cod", device=CPU
    )["r2"].T
    monkeypatch.setattr(nested_nuisance, "estimate_chunk_size", lambda *args, **kwargs: 3)
    actual, refits = nested_nuisance.score_single_trial_pcs(
        data,
        task,
        nuisance,
        pcs,
        [0, 30],
        2,
        conditions,
        runs,
        splits,
        hrf_indices=None,
        tr=1.0,
        metric="cod",
        zscore_by_run=False,
        device=CPU,
    )
    assert refits == 1
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_pc_score_budget_includes_variants_and_run_condition_grid(monkeypatch):
    from fastfuncstuff import memory

    budget = 1 << 30
    monkeypatch.setattr(memory, "get_available_memory", lambda *args, **kwargs: budget)

    def chunk(counts, runs, conditions):
        return memory.estimate_chunk_size(
            416000,
            660,
            conditions,
            device=CPU,
            operation="single_trial_pc_cv",
            n_trials=480,
            n_designs=counts,
            n_runs=runs,
            min_chunk_size=1,
        )

    batch = chunk(11, 2, 4)
    assert batch * 480 * 11 * 4 * 3 < budget
    assert chunk(11, 10, 200) < batch < chunk(2, 2, 4)
