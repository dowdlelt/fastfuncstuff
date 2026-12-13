import pytest

from scripts.score_allineate_capture import score


def runs():
    for seed, errors in enumerate(((4, 1, 8), (1, 5, 2), (6, 5, 7))):
        for cost, error in zip(("auto", "lpa", "lpc"), errors, strict=True):
            yield dict(
                input="epi",
                case="medium",
                contrast="mixed",
                seed=seed,
                device="cpu",
                n_rot=5,
                cost=cost,
                after_mm=error,
                seconds=1,
            )


def test_reference_is_per_case_and_excludes_auto():
    result = score(reversed(list(runs())), ["lpa", "lpc"])
    assert result["avoidable_misses"] == 1
    assert result["summary"]["auto"]["misses"] == 2
    assert [(p["best_cost"], p["gap_mm"]) for p in result["pairs"]] == [
        ("lpa", 3),
        ("lpa", 1),
        ("lpc", -1),
    ]


def test_reject_incomplete_or_mixed_runs():
    rows = list(runs())
    for bad in (
        rows[:-1],
        rows + rows,
        [*rows[:-1], dict(rows[-1], device="cuda")],
        [*rows[:-1], dict(rows[-1], after_mm=float("nan"))],
    ):
        with pytest.raises(ValueError):
            score(bad, ["lpa", "lpc"])
