"""The short report's tallies: a tie is within the row's tolerance, wins follow ``better``."""

import pandas as pd
import pytest

from fastfuncstuff.benchmark import paper


def _units(**cols):
    n = len(next(iter(cols.values())))
    return pd.DataFrame(
        {"unit_id": range(n), "dataset": ["a", "b"] * (n // 2) + ["a"] * (n % 2),
         "unverified": False, **cols}
    )  # fmt: skip


def test_judged_lower_is_better_with_ties(monkeypatch):
    # motion-locked variance: lower is better; |diff| <= 0.002 is a tie
    df = _units(**{
        "realdata.motion_r2_ffs": [0.10, 0.10, 0.20, 0.101],
        "realdata.motion_r2_volreg": [0.20, 0.05, 0.20, 0.10],
    })  # fmt: skip
    monkeypatch.setattr(paper, "JUDGED", (paper.Judged(
        "moco", "realdata.motion_r2_{tool}", "ffs", "volreg", "lower", 0.002, "x"),))  # fmt: skip
    t = paper.judged_table({"moco": (None, df, None)}).iloc[0]
    assert (t.win, t.tie, t.loss) == pytest.approx((0.25, 0.5, 0.25))


def test_judged_relative_tie(monkeypatch):
    # tSNR 1% relative tie: 100 vs 100.5 ties, 100 vs 90 is a win for the higher ffs
    df = _units(
        **{"intrinsic.tsnr_median_ffs": [100.5, 100.0], "intrinsic.tsnr_median_ants": [100.0, 90.0]}
    )
    monkeypatch.setattr(paper, "JUDGED", (paper.Judged(
        "locomoco", "intrinsic.tsnr_median_{tool}", "ffs", "ants", "higher", 0.01, "x", rel=True),))  # fmt: skip
    t = paper.judged_table({"locomoco": (None, df, None)}).iloc[0]
    assert (t.win, t.tie, t.loss) == pytest.approx((0.5, 0.5, 0.0))


def test_parity_share_respects_direction(monkeypatch):
    df = _units(**{"reference.aff12_max_trans_mm": [0.1, 0.5, 0.6, None]})
    monkeypatch.setattr(paper, "PARITY", (paper.Parity(
        "moco", "reference.aff12_max_trans_mm", "<=", 0.5, "x"),))  # fmt: skip
    t = paper.parity_table({"moco": (None, df, None)}).iloc[0]
    assert t.n == 3  # a missing score is not a pass or a fail
    assert t.share == pytest.approx(2 / 3)
