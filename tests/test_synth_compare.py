"""Comparing two sweeps of the same cases: single fits of a case on the edge are coin flips."""

import csv

import numpy as np
import torch

from fastfuncstuff.synth import compare
from fastfuncstuff.synth.geometry import Grid
from fastfuncstuff.synth.suites import Pair, nudged


def _rows(errors, arm="auto", noise=0.02):
    """One case per entry; an entry is that case's error, or one error per nudged fit."""
    out = []
    for seed, e in enumerate(errors):
        for k, v in enumerate(np.atleast_1d(e)):
            out.append({"suite": "allineate", "parent": "p", "parent_sha": "ab", "generator": "4",
                        "seed": seed, "noise": noise, "arm": arm, "tool": "ffs_allineate", "args": "",
                        "nudge": k, "seconds": 2.0, "error": "", "err_p95_mm": v})  # fmt: skip
    return out


def test_only_a_case_whose_fits_agree_is_gained_or_lost():
    old = _rows([[0.1, 0.1], [9.0, 9.0], [0.1, 0.1], [0.1, 9.0]])
    new = _rows([[9.0, 9.0], [0.1, 0.1], [0.1, 9.0], [0.1, 9.0]])
    v = [next(iter(compare.verdicts(r).values())) for r in (old, new)]
    assert [k for k, *_ in compare.changed_cases(*v, ok_mm=0.5)] == ["lost", "gained", "unsteady"]
    assert "gained 1, lost 1, unsteady 1" in compare.report(old, new, 0.5)


def test_one_fit_a_case_is_not_called_settled():
    assert "coin flip" in compare.report(_rows([0.1]), _rows([9.0]), 0.5)
    settled = compare.report(_rows([[0.1, 0.1]]), _rows([[9.0, 9.0]]), 0.5)
    assert "may be a coin flip" not in settled


def test_a_crash_counts_as_wrong_not_as_missing():
    crashed = _rows([float("nan")])
    assert "gained 0, lost 1" in compare.report(_rows([0.1]), crashed, 0.5)


def test_a_table_from_disk_matches_the_same_sweep_in_memory(tmp_path):
    rows = _rows([0.1, 0.2], noise=0.1 + 0.2)  # 0.30000000000000004 is written as 0.3
    with open(tmp_path / "old.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(
            {k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows
        )
    said = compare.report(compare.read_rows(tmp_path / "old.tsv"), rows, 0.5)
    assert "2 cases" in said and "not compared" not in said


def test_cases_are_rebuilt_once_from_a_nudged_table():
    assert len(compare.first_fits(_rows([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2]]))) == 2


def test_a_nudge_moves_only_the_header_and_by_its_distance():
    grid = Grid(np.diag([2.0, 2.0, 2.0, 1.0]), (8, 9, 10))
    x = torch.zeros(grid.shape)
    pair = Pair(x, grid.header(), x, grid.header(), grid, grid, x > 0, np.eye(4))
    moves = [nudged(pair, k, 7).source_header["affine"] - grid.affine for k in (1, 2)]
    for m in moves:
        np.testing.assert_allclose(np.linalg.norm(m[:3, 3]), compare.NUDGE_MM, rtol=1e-3)
        np.testing.assert_array_equal(m[:3, :3], 0)
    assert not np.allclose(moves[0], moves[1], atol=1e-4)
    np.testing.assert_array_equal(pair.source_header["affine"], grid.affine)
