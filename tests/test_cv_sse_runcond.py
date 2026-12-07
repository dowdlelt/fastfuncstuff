"""Beta-space SSE (GLMsingle calcbadness) from (run, condition) sums equals the
fold-by-fold reference path."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from fastfuncstuff.glm.xval import single_trial_cv_helper

CPU = torch.device("cpu")


@pytest.mark.parametrize("test_variant", [0, -1])
def test_runcond_sse_matches_fold_loop(monkeypatch, test_variant):
    rng = np.random.default_rng(3)
    n_var, n_vox, runs = 6, 40, 4
    conds, run_ids = [], []
    for r in range(runs):
        c = rng.integers(0, 5, 18)
        if r == 2:
            c[c == 4] = 3  # condition 4 absent from one run
        conds += c.tolist()
        run_ids += [r] * 18
    cond = torch.tensor(conds)
    run = torch.tensor(run_ids)
    betas = torch.tensor(rng.normal(1.0, 2.0, (n_var, n_vox, len(conds))), dtype=torch.float32)
    splits = [([s for s in range(runs) if s != r], [r]) for r in range(runs)]
    tv = n_var - 1 if test_variant == -1 else 0

    def score():
        return single_trial_cv_helper(betas, cond, run, splits, metric="sse",
                                      reference_variant_idx=tv, test_variant_idx=tv,
                                      device=CPU, verbose=False)["r2"]  # fmt: skip

    new = score()
    monkeypatch.setenv("FFS_RIDGE_CV_LEGACY", "1")
    old = score()
    torch.testing.assert_close(new, old, rtol=2e-4, atol=1e-2)
