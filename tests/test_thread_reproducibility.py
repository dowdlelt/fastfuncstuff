"""Results must not depend on the CPU thread count (GitHub issue #3).

A float32 torch sum or an MKL GEMM splits its work by thread count, which moves the
last bits; where such a value seeds an optimizer (allineate's cmass start) or feeds
every voxel (REML's whitening and X'Y), the bits grew into a different matrix and a
different T map at 2 vs 3 threads.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

THREADS = (1, 2, 3, 4)


@pytest.fixture
def restore_threads():
    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def test_center_of_mass_same_at_any_thread_count(restore_threads):
    from fastfuncstuff.processing.allineate import _center_of_mass

    # (33, 80, 80) gave 5 distinct float32 torch answers over 1-6 threads before the fix.
    torch.manual_seed(1)
    vol = torch.rand(33, 80, 80) ** 3
    weight = (torch.rand(33, 80, 80) > 0.3).float()
    seen = set()
    for n in THREADS:
        torch.set_num_threads(n)
        seen.add(tuple(_center_of_mass(vol, weight).tolist()))
    assert len(seen) == 1, seen


@pytest.mark.skipif(not torch.backends.mkl.is_available(), reason="MKL-specific setting")
def test_gemm_same_at_any_thread_count():
    # A fresh process: MKL_CBWR is read at MKL's first call, which this test process
    # has long since made. Shapes are REML's X'Y on a 2000-voxel chunk, which varied
    # with the thread count without strict CNR (23 of 64 such shapes did).
    code = """
import fastfuncstuff, torch, hashlib
torch.manual_seed(0)
out = set()
for T, k, V in ((146, 4, 2000), (200, 10, 500), (300, 20, 5000)):
    X, D = torch.randn(T, k), torch.randn(V, T)
    for n in (1, 2, 3, 4, 6):
        torch.set_num_threads(n)
        out.add((T, hashlib.md5((X.T @ D.T).numpy().tobytes()).hexdigest()))
print(len(out))
"""
    env = {k: v for k, v in os.environ.items() if k != "MKL_CBWR"}  # the package sets it
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert res.stdout.strip() == "3", res.stdout + res.stderr
