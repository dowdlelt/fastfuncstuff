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
