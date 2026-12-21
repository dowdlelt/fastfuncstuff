import numpy as np
import pytest

from fastfuncstuff.benchmark.checks.outcount import count_agreement


def test_count_agreement_finds_the_volume_one_tool_would_censor():
    ref = np.array([0.02, 0.099, 0.3, 0.01])
    same = count_agreement(ref, ref.copy())
    assert same["volumes_equal"] == 1 and same["fraction_max_abs_diff"] == 0
    ffs = ref + [0, 0.002, 0, 0]
    got = count_agreement(ref, ffs)
    assert got["censored_differently"] == 1  # 0.099 against 0.101
    assert got["volumes_equal"] == 0.75
    assert got["fraction_max_abs_diff"] == pytest.approx(0.002)


def test_count_agreement_refuses_runs_of_different_length():
    with pytest.raises(ValueError, match="4 volumes"):
        count_agreement(np.zeros(4), np.zeros(5))
