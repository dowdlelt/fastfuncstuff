"""ffs_laminar on one condition: which depths are DRIVEN, and that event's deveined curves.

Two conditions ask which depths the second one modulates. One condition has nothing to
modulate against, so the model space moves onto the drive ``C``. These tests pin the
design (one block, no padding, an empty modulatory column), the model space (no 'null'),
that the pipeline switches on the design alone, the tables' and figures' wording, and the
CLI's refusals -- plus one slow recovery run that the direction of the answer is right.
"""

from __future__ import annotations

import csv
import dataclasses

import numpy as np
import pytest
import torch

from fastfuncstuff.laminar.experiment import (
    drive_model_names,
    drive_model_targets,
    drive_priors,
    layer_model_names,
)
from fastfuncstuff.laminar.io import DepthCurves, one_condition_data
from fastfuncstuff.laminar.params import ModelSpec
from tests.test_laminar_io import _write_table

K = 5


def _curves(n=10, tr=1.0, start=0.0, scale=1.0):
    t = start + np.arange(n) * tr
    # depth 1 (deepest) first, as the toolbox writes it; the pial end is the largest
    shape = np.exp(-((t - 5) ** 2) / 4)[:, None] * np.linspace(0.6, 1.4, K)[None]
    return DepthCurves(t, scale * shape, "1", "V1", "lh")


def test_a_single_event_is_one_block_with_no_padding_and_no_modulation():
    c = _curves()
    d = one_condition_data(c, duration=2.0)
    assert d.y.shape == (11, K) and d.meta["n_conditions"] == 1 and d.meta["gap"] == 0
    # one zero baseline row, masked; the response after it, superficial first
    assert not d.rows[0] and bool(d.rows[1:].all())
    torch.testing.assert_close(d.y[0], torch.zeros(K, dtype=torch.float64))
    np.testing.assert_allclose(d.y[1:].numpy(), c.values[:, ::-1])
    # the modulatory column stays empty; the drive is the event, end-inclusive
    assert float(d.u[:, 0].abs().sum()) == 0
    on = np.flatnonzero(d.u[:, 1].numpy() > 0) * d.spec.dt
    assert on.min() == pytest.approx(1.0) and on.max() == pytest.approx(3.0)


def test_a_single_event_window_may_start_after_the_event():
    d = one_condition_data(_curves(start=0.5), duration=1.0)
    on = np.flatnonzero(d.u[:, 1].numpy() > 0) * d.spec.dt
    # the first sample is row 1, read at 1 s, which is 0.5 s after the event
    assert on.min() == pytest.approx(0.5, abs=1e-9)


def test_a_single_event_refuses_what_two_conditions_refuse():
    with pytest.raises(ValueError, match="data units"):
        one_condition_data(_curves(scale=500.0), duration=1.0)
    with pytest.raises(ValueError, match="positive"):
        one_condition_data(_curves(), duration=0.0)
    cut = dataclasses.replace(_curves(), coverage=np.array([1, 1, 1, 1, 0.5]))
    with pytest.raises(ValueError, match="inside the EPI"):
        one_condition_data(cut, duration=1.0)


def test_the_drive_space_has_no_null():
    """No drive anywhere predicts a flat line: a straw man that only inflates evidence."""
    assert drive_model_names(3) == layer_model_names(3)[1:]
    assert len(drive_model_targets(3)) == 7 and all(any(t) for t in drive_model_targets(3))


def test_drive_priors_free_what_faes_priors_can():
    spec = ModelSpec(N=3, K=K, n_inputs=2, n_mod=1)
    base, freed = drive_priors(spec, (1, 0, 0)), drive_priors(spec, (1, 0, 0), free=("mu",))
    assert base.pC["mu"] == 0 and freed.pC["mu"] > 0
    with pytest.raises(ValueError, match="cannot free"):
        drive_priors(spec, (1, 0, 0), free=("sigma",))


def test_the_pipeline_picks_the_drive_space_from_the_design():
    """No flag: one condition's data makes drive jobs, and a 'null' target is refused."""
    from fastfuncstuff.laminar.pipeline import effect_of, roi_inversion_jobs

    d = one_condition_data(_curves(), duration=2.0)
    assert effect_of(d) == "drive"
    jobs = roi_inversion_jobs({K: d})
    assert len(jobs) == 7
    for job, target in zip(jobs, drive_model_targets(3), strict=True):
        pC = job[1].pC
        assert torch.all(pC["B"] == 0)
        np.testing.assert_array_equal((pC["C"][:, -1] > 0).numpy(), np.array(target, bool))
    with pytest.raises(ValueError, match="no 'null'"):
        roi_inversion_jobs({K: d}, targets=[(0, 0, 0)])


def _fake_single(fit_fake):
    """A plotting fixture's two-condition fit cut down to one condition."""
    from fastfuncstuff.laminar.pipeline import CurveDetail

    f = fit_fake()
    n = 12
    rows = np.zeros(n, bool)
    rows[1:] = True
    f = dataclasses.replace(
        f, y_obs=f.y_obs[:n], y_hat=f.y_hat[:n], rows=rows, neuronal=f.neuronal[:n],
        model_local=f.model_local[:1], effect="drive", models=drive_model_names(3)[:3],
        targets=drive_model_targets(3)[:3], F=f.F[1:], per_k_F=f.per_k_F[1:],
        p_model=f.p_model[1:] / f.p_model[1:].sum(), best=int(np.argmax(f.F[1:])),
        r2=f.r2[1:], stalled=f.stalled[1:],
        meta={"TR": 2.0, "block": n, "gap": 0, "start": (0.0,), "n_conditions": 1},
    )  # fmt: skip
    f.detail = CurveDetail(
        k=f.W.shape[0], y_obs=f.y_obs, W=f.W, W_inv=np.linalg.pinv(f.W),
        y_fine=np.repeat(f.y_hat, 4, axis=0), steps_per_scan=4, stalled=False,
        model_local=f.model_local,
    )  # fmt: skip
    return f


def test_single_event_tables_say_driven_and_have_one_condition(tmp_path):
    from fastfuncstuff.laminar.pipeline import write_results
    from tests.test_laminar_plots import fake_fit

    f = _fake_single(fake_fit)
    assert f.n_conditions == 1
    prefix = str(tmp_path / "one")
    write_results(prefix, [f])
    with open(f"{prefix}_laminar_depths.tsv") as fh:
        head = fh.readline().rstrip("\n").split("\t")
    assert head[4] == "p_driven" and head[6:] == ["C", "C_sd", "C_lo90", "C_hi90", "P_C_nonzero"]
    for table in ("profiles", "curves", "neuronal"):
        with open(f"{prefix}_laminar_{table}.tsv") as fh:
            assert {r["condition"] for r in csv.DictReader(fh, delimiter="\t")} == {"1"}, table


def test_single_event_figures_render_with_one_condition(tmp_path, monkeypatch):
    """The two-condition default labels must not break a one-condition page, and the
    curves page loses its second row (3 axes, not 5)."""
    import matplotlib.figure as mf

    from fastfuncstuff.laminar.plots import plot_curves, plot_roi, plot_summary
    from tests.test_laminar_plots import fake_fit

    f = _fake_single(fake_fit)
    titles, n_axes = [], {}
    savefig = mf.Figure.savefig

    def spy(self, *a, **kw):
        n_axes[str(a[0])] = len(self.axes)
        titles.extend(ax.get_title() for ax in self.axes)
        return savefig(self, *a, **kw)

    monkeypatch.setattr(mf.Figure, "savefig", spy)
    plot_roi(f, tmp_path / "roi.png")
    plot_curves(f, tmp_path / "c.png", ("flash",))
    plot_summary([f, f], tmp_path / "s.png", ("flash",))
    assert n_axes[str(tmp_path / "c.png")] == 3
    assert any(t.startswith("Drive,") and "P(depth driven)" in t for t in titles)
    assert any(t.startswith("P(depth driven: flash)") for t in titles)
    assert not any("modulat" in t for t in titles)


def test_the_cli_refuses_what_a_single_event_cannot_mean(tmp_path, capsys):
    from fastfuncstuff.cli import laminar

    c = _curves()
    path = _write_table(tmp_path / "f_iresp_flash.tsv", c.times, c.values)
    base = ["-fit_prefix", str(tmp_path / "f"), "-conds", "flash", "-prefix", str(tmp_path / "x")]
    for extra, needle in (
        (["-duration", "2", "-transfer"], "-transfer"),
        (["-duration", "2", "1"], "two values"),
        (["-duration", "2", "-modulation", "reference"], "-modulation"),
        (["-duration", "2", "-pad_rows", "30"], "-pad_rows"),
        (["-duration", "2", "-models", "null", "deep"], "no 'null'"),
    ):
        assert laminar.main([*base, *extra]) == 1, extra
        assert needle in capsys.readouterr().err, extra
    assert laminar.main(["-cond1", str(path), "-conds", "a", "b", "c", "-duration", "2",
                         "-prefix", str(tmp_path / "y")]) == 1  # fmt: skip
    assert "one or two" in capsys.readouterr().err


@pytest.mark.slow  # ~40 s: two models, converged, at one K
def test_a_deep_only_event_is_read_as_deep_driven_and_its_pial_end_as_drained():
    """Simulate a response driven at the deep neuronal depth only, at a realistic noise
    level, and fit 'deep' against 'superficial+deep'. The extra superficial drive must not
    be wanted, and the deveined pial end must sit far below the measured one -- the
    drainage the single-event analysis exists to remove -- while the deep end, which
    nothing drains into, barely moves."""
    from fastfuncstuff.laminar.integrate import integrate
    from fastfuncstuff.laminar.layers import gaussian_depth_kernel
    from fastfuncstuff.laminar.pipeline import fit_roi, profile_pair, reference_p0

    k = 7
    c = DepthCurves(np.arange(16.0), np.zeros((16, k)), "1", "V1", "lh")
    d = one_condition_data(c, duration=2.0, p0=reference_p0())
    truth = {n: v.clone() for n, v in drive_priors(d.spec, (0, 0, 1)).pE.items()}
    kern = torch.as_tensor(gaussian_depth_kernel(0.01, k))
    y = integrate(d.u, truth, d.spec, d.y.shape[0], kernel=kern, **d.integrate_kwargs)
    gen = torch.Generator().manual_seed(1)
    d.y = y + 0.03 * torch.randn(y.shape, generator=gen, dtype=torch.float64)
    d.y[0] = 0
    fit = fit_roi({k: d}, {k: kern}, targets=[(0, 0, 1), (1, 0, 1)], names=None)
    assert fit.effect == "drive" and fit.models == ["deep", "superficial+deep"]
    assert fit.p_depth[2] == pytest.approx(1.0) and fit.p_depth[0] < 0.5
    assert not fit.warnings, fit.warnings
    measured, _ = profile_pair(fit, 0)
    own = fit.model_local[0]
    assert own[0] < 0.2 * measured[0]  # the pial end is mostly drained-in signal
    assert own[-1] == pytest.approx(measured[-1], rel=0.25)  # the deep end is its own
