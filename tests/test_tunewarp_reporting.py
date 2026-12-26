"""Tests for what a tunewarp run leaves behind, and whether it stays interpretable.

A trials table is only useful later if it records what produced it. On 2026-08-16
a fix to the qwarp penalty changed every warp the engine makes, silently
invalidating every table written before it -- with nothing in the file to say so.
These cover the machinery that turns that from a trap into a warning.
"""

from __future__ import annotations

import pytest

from fastfuncstuff.processing.tunestore import (
    BASELINE,
    ConfigResult,
    RunMeta,
    TrialStore,
    comparability_warnings,
    format_bands,
    format_guide,
    format_importance,
    format_results_table,
    format_resume,
    format_runs,
    headline_metric,
    knob_importance,
    margin_subject_sigma,
)


def _meta(run_id=1, **kw):
    base = dict(
        started="2026-08-16T12:00:00",
        commit="aaaaaaa",
        recipe="MNI_T1",
        contrast="same",
        optimize="lpa",
        panel=["ls", "mi", "lncc"],
        search="adaptive",
        subjects=["s1", "s2"],
        shape=(40, 40, 40),
        voxdims=(1.0, 1.0, 1.0),
        n_mask_voxels=1000,
    )
    base.update(kw)
    return RunMeta(run_id=run_id, **base)


def _store(tmp_path, with_baseline=True):
    s = TrialStore(tmp_path / "t.json")
    s.runs.append(_meta())
    if with_baseline:
        for subj in ("s1", "s2"):
            s.add(BASELINE, subj, {}, [], scores={"ls": 0.60, "lncc": -0.05}, seconds=0.0)
    for reg, ls in ((0.0, 0.30), (1.0, 0.45)):
        for subj in ("s1", "s2"):
            s.add(
                "formwarp",
                subj,
                {"total_var": reg},
                [],
                scores={"ls": ls, "lncc": -0.20 + reg / 10},
                seconds=10.0,
            )
    s.compute_consensus(["ls", "lncc"])
    return s


class TestRunMeta:
    def test_records_what_produced_the_trials(self, tmp_path):
        s = TrialStore(tmp_path / "t.json")
        meta = s.begin_run(device="cuda", recipe="MNI_T1", panel=["ls"])
        assert meta.run_id == 1
        assert meta.started and meta.commit  # captured, not blank
        assert meta.device == "cuda"

    def test_trials_are_tagged_with_their_run(self, tmp_path):
        s = TrialStore(tmp_path / "t.json")
        s.begin_run(recipe="MNI_T1")
        s.add("formwarp", "s1", {}, [])
        assert s.trials[-1].run_id == 1
        s.begin_run(recipe="MNI_T1")
        s.add("formwarp", "s2", {}, [])
        assert s.trials[-1].run_id == 2

    def test_survives_a_round_trip(self, tmp_path):
        s = _store(tmp_path)
        s.save()
        again = TrialStore(tmp_path / "t.json")
        assert len(again.runs) == 1
        assert again.runs[0].shape == (40, 40, 40)
        assert again.runs[0].optimize == "lpa"

    def test_reads_a_table_written_before_run_tracking(self, tmp_path):
        """Old trials.json files have no 'runs' key at all."""
        path = tmp_path / "t.json"
        path.write_text(
            '{"config_ids": {}, "trials": [{"trial_id": 1, "config_id": 1, '
            '"backend": "formwarp", "subject": "s1", "config": {}, "command": []}]}'
        )
        s = TrialStore(path)
        assert s.runs == []
        assert "predates run tracking" in format_runs(s)

    def test_voxel_count_is_derived(self):
        assert _meta().n_voxels == 64000


class TestComparability:
    """Restarts fold new data in; they must never silently pretend it is the same."""

    def test_a_single_run_warns_about_nothing(self):
        assert comparability_warnings([_meta()]) == []

    def test_a_different_commit_is_flagged(self):
        w = comparability_warnings([_meta(1, commit="aaaaaaa"), _meta(2, commit="bbbbbbb")])
        assert any("commit" in x for x in w)

    def test_uncommitted_changes_are_flagged(self):
        w = comparability_warnings([_meta(1), _meta(2, dirty=True)])
        assert any("uncommitted" in x for x in w)

    def test_a_different_panel_is_flagged(self):
        w = comparability_warnings([_meta(1), _meta(2, panel=["ls"])])
        assert any("panel" in x for x in w)

    def test_a_different_optimised_cost_is_flagged(self):
        assert any(
            "optimised" in x for x in comparability_warnings([_meta(1), _meta(2, optimize="lpc")])
        )

    def test_a_different_grid_is_flagged_for_timing(self):
        w = comparability_warnings([_meta(1), _meta(2, shape=(80, 80, 80))])
        assert any("timings" in x for x in w)

    def test_a_stale_run_is_flagged(self):
        w = comparability_warnings([_meta(1, started="2025-01-01T00:00:00"), _meta(2)])
        assert any("days older" in x for x in w)

    def test_warnings_never_block(self, tmp_path):
        """The point is to inform, not to refuse: folding in new subjects is normal."""
        s = TrialStore(tmp_path / "t.json")
        s.runs += [_meta(1, commit="aaaaaaa"), _meta(2, commit="bbbbbbb")]
        s.add("formwarp", "s3", {}, [])  # still accepted
        assert s.warnings()
        assert len(s.trials) == 1


class TestBaseline:
    def test_baseline_is_a_row_like_any_other(self, tmp_path):
        s = _store(tmp_path)
        base = s.baseline()
        assert base is not None and base.is_baseline
        assert base.abs_scores["ls"] == pytest.approx(0.60)

    def test_absent_baseline_is_reported_not_faked(self, tmp_path):
        s = _store(tmp_path, with_baseline=False)
        assert s.baseline() is None
        assert "No baseline row" in format_results_table(s.results())

    def test_table_shows_the_improvement_over_doing_nothing(self, tmp_path):
        text = format_results_table(_store(tmp_path).results())
        assert "vs base" in text
        assert "lncc" in text

    def test_guide_states_whether_nonlinear_helped(self, tmp_path):
        text = format_guide(_store(tmp_path), "MNI_T1")
        assert "Is nonlinear worth it" in text
        assert "a change of" in text

    def test_guide_admits_when_it_cannot_say(self, tmp_path):
        text = format_guide(_store(tmp_path, with_baseline=False), "MNI_T1")
        assert "cannot say whether" in text


class TestAbsoluteScoresAndTiming:
    def test_raw_metric_values_are_aggregated(self, tmp_path):
        r = next(x for x in _store(tmp_path).results() if not x.is_baseline)
        assert set(r.abs_scores) >= {"ls", "lncc"}

    def test_timing_is_normalised_to_problem_size(self, tmp_path):
        """Raw seconds do not transfer to another grid; per-megavoxel does."""
        r = next(x for x in _store(tmp_path).results() if not x.is_baseline)
        assert r.seconds_per_mvox == pytest.approx(10.0 / (64000 / 1e6))

    def test_headline_metric_prefers_a_structural_one(self):
        from fastfuncstuff.processing.tunestore import ConfigResult

        rows = [ConfigResult(1, "f", {}, 1, 0.0, 0.0, "pass", [], 1.0, {"ls": 1.0, "lncc": -1.0})]
        assert headline_metric(rows) == "lncc"


class TestKnobImportance:
    def test_ranks_knobs_by_how_much_they_moved_the_score(self, tmp_path):
        items = knob_importance(_store(tmp_path))
        assert items and items[0].key == "total_var"
        assert 0.0 < items[0].share <= 1.0

    def test_a_pinned_knob_is_not_ranked(self, tmp_path):
        s = TrialStore(tmp_path / "t.json")
        for subj in ("s1", "s2"):
            s.add("formwarp", subj, {"fixed": 1.0}, [], scores={"consensus": 1.0})
        assert knob_importance(s) == []

    def test_report_renders_the_ranking(self, tmp_path):
        text = format_importance(knob_importance(_store(tmp_path)))
        assert "total_var" in text
        assert "share" in text

    def test_says_so_when_nothing_varied(self, tmp_path):
        assert "nothing varied" in format_importance([])


class TestLevelTrajectory:
    """The pyramid levels are one trajectory, not independent settings.

    A qwarp run at minpatch 5 passes through 25, 19, 13 and 9 on the way down, so
    one run already contains what each coarser stopping point cost and bought.
    Comparing minpatch values in series re-runs the same coarse levels every time,
    and on a 193^3 pair that is 15-27 s/fit at 25 against 137-240 s at the bottom.
    """

    def _store(self, tmp_path):
        from fastfuncstuff.processing.tunestore import TrialStore

        s = TrialStore(tmp_path / "t.json")
        levels = [
            {
                "level": 1,
                "patch": 25,
                "cost_before": -0.40,
                "cost_after": -0.55,
                "seconds": 4.0,
                "patches_done": 8,
                "patches_skipped": 0,
            },
            {
                "level": 2,
                "patch": 13,
                "cost_before": -0.55,
                "cost_after": -0.60,
                "seconds": 8.0,
                "patches_done": 30,
                "patches_skipped": 2,
            },
            {
                "level": 3,
                "patch": 5,
                "cost_before": -0.60,
                "cost_after": -0.601,
                "seconds": 60.0,
                "patches_done": 900,
                "patches_skipped": 40,
            },
        ]
        s.add("qwarp", "s1", {"minpatch": 5}, [], levels=levels, scores={"consensus": 1.0})
        return s

    def test_reports_gain_and_cost_per_level(self, tmp_path):
        from fastfuncstuff.processing.tunestore import format_level_gains

        text = format_level_gains(self._store(tmp_path))
        assert "25" in text and "13" in text and "5" in text
        assert "gain/sec" in text

    def test_a_level_that_bought_nothing_is_visible(self, tmp_path):
        """The finest level here gains 0.001 for 60s -- the trajectory should have
        stopped above it, and the table has to make that legible."""
        from fastfuncstuff.processing.tunestore import format_level_gains

        text = format_level_gains(self._store(tmp_path))
        line = next(ln for ln in text.splitlines() if " 5 " in ln and "60.0" in ln)
        assert "0.00100" in line or "0.001" in line

    def test_says_so_when_no_trajectory_was_recorded(self, tmp_path):
        from fastfuncstuff.processing.tunestore import TrialStore, format_level_gains

        s = TrialStore(tmp_path / "t.json")
        s.add("formwarp", "s1", {}, [], scores={"consensus": 1.0})
        assert "no per-level trajectory" in format_level_gains(s)


class TestExpansionBounds:
    def test_minpatch_cannot_expand_below_afnis_floor(self):
        """Below 5 an 8-voxel patch carries 24 cubic parameters: underdetermined,
        and it 'passes' only because the box constraint bounds it. It is also where
        the cost explodes -- 137-240 s/fit against 15-27 at minpatch 25."""
        from fastfuncstuff.processing.tuneopt import Axis
        from fastfuncstuff.processing.tunespec import find_param

        axis = Axis.from_param(find_param("qwarp.minpatch"))
        assert axis.lo == 5
        for _ in range(5):
            axis.grow(-1)
        assert min(axis.values) == 5

    def test_an_unbounded_knob_still_expands_freely(self):
        from fastfuncstuff.processing.tuneopt import Axis
        from fastfuncstuff.processing.tunespec import find_param

        axis = Axis.from_param(find_param("optiwarp.total_sigma"))
        before = max(axis.values)
        assert axis.grow(+1)
        assert max(axis.values) > before


class TestGateClearance:
    """A pass by a hair is not the same result as a pass with room."""

    def _store(self, tmp_path):
        """Two configs that both pass, one of them barely.

        The stable pair sets the subject-to-subject spread; the squeaker scores
        better, as an under-regularized warp always does, and clears the gate by
        far less than that spread.
        """
        s = TrialStore(tmp_path / "t.json")
        s.runs.append(_meta())
        for subj, margin in (("s1", 0.50), ("s2", 0.56)):
            s.add("formwarp", subj, {"total_var": 1.0}, [], scores={"ls": 0.45}, gate_margin=margin)
        for subj, margin in (("s1", 0.01), ("s2", 0.07)):
            s.add("formwarp", subj, {"total_var": 0.0}, [], scores={"ls": 0.30}, gate_margin=margin)
        s.compute_consensus(["ls"])
        return s

    def test_spread_is_measured_within_a_config_not_across_them(self, tmp_path):
        sigmas = margin_subject_sigma(self._store(tmp_path).trials)
        # 0.03 either side of each config's own mean; the 0.5 gap *between* the two
        # configs is what the search created on purpose and must not be counted as
        # subject variation.
        assert sigmas[None] == pytest.approx(0.03, abs=1e-9)

    def test_a_blown_up_warp_does_not_set_the_scale(self, tmp_path):
        s = self._store(tmp_path)
        for subj, margin in (("s1", -3.5), ("s2", 0.4)):
            s.add("formwarp", subj, {"total_var": 9.0}, [], scores={"ls": 0.9}, gate_margin=margin)
        assert margin_subject_sigma(s.trials)[None] == pytest.approx(0.03, abs=1e-9)

    def test_a_narrow_pass_sorts_below_a_clean_one_it_outscores(self, tmp_path):
        results = [r for r in self._store(tmp_path).results() if not r.is_baseline]
        assert [r.band for r in results] == ["pass", "narrow"]
        # ... and the demoted one is there on merit: it has the better score.
        assert results[1].score_mean < results[0].score_mean

    def test_clearance_is_reported_in_units_of_that_spread(self, tmp_path):
        clean, narrow = self._store(tmp_path).results()
        assert clean.margin_z == pytest.approx(0.50 / 0.03, rel=1e-6)
        assert narrow.margin_z == pytest.approx(0.01 / 0.03, rel=1e-6)

    def test_a_run_with_no_repeats_declines_to_guess(self, tmp_path):
        s = TrialStore(tmp_path / "t.json")
        s.runs.append(_meta())
        s.add("formwarp", "s1", {"total_var": 0.0}, [], scores={"ls": 0.3}, gate_margin=0.01)
        s.compute_consensus(["ls"])
        assert margin_subject_sigma(s.trials) == {}
        # No estimate means no demotion -- unknown clearance is not narrow clearance.
        assert s.results()[0].band == "pass"

    def test_the_table_explains_a_demotion_it_shows(self, tmp_path):
        table = format_results_table(self._store(tmp_path).results())
        assert "NARROW" in table
        assert "clear" in table


# --- reproduce ---------------------------------------------------------------


def test_commands_for_covers_subjects_the_config_never_met(tmp_path):
    """Adaptive search screens on one brain, so ``-reproduce`` used to yield one file.

    The config an operator most wants to eyeball is an interesting row that was
    never confirmed -- which is exactly the one with a single recorded trial.
    """
    s = TrialStore(tmp_path / "t.json")
    s.runs.append(_meta(subjects=["s1", "s2", "s3"]))
    for subj in ("s1", "s2", "s3"):
        s.add(
            "formwarp",
            subj,
            {"total_var": 1.0},
            [
                "ffs_formwarp",
                "-base",
                f"{subj}_b.nii",
                "-source",
                f"{subj}_s.nii",
                "-prefix",
                "out",
                "-total_var",
                "1.0",
            ],
            scores={"ls": 0.4},
            seconds=1.0,
        )
    # Screened on s2 only.
    s.add(
        "formwarp",
        "s2",
        {"total_var": 0.5},
        [
            "ffs_formwarp",
            "-base",
            "s2_b.nii",
            "-source",
            "s2_s.nii",
            "-prefix",
            "out",
            "-total_var",
            "0.5",
        ],
        scores={"ls": 0.3},
        seconds=1.0,
    )
    cid = s.config_id("formwarp", {"total_var": 0.5})

    assert len(s.commands_for(cid, all_subjects=False)) == 1
    cmds = s.commands_for(cid)
    assert sorted(subj for subj, _ in cmds) == ["s1", "s2", "s3"]
    for subj, cmd in cmds:
        # Right images, and still the config's own knobs.
        assert cmd[cmd.index("-base") + 1] == f"{subj}_b.nii"
        assert cmd[cmd.index("-source") + 1] == f"{subj}_s.nii"
        assert cmd[cmd.index("-total_var") + 1] == "0.5"


# --- the two axes the ranking cannot see ------------------------------------


def _rough_store(tmp_path):
    """Two configs: one slightly more similar, one far smoother. Both sound."""
    s = TrialStore(tmp_path / "t.json")
    s.runs.append(_meta())
    for cfg, ls, bend, jmin in (
        ({"total_var": 0.0}, 0.20, 0.43, 0.06),  # the loosest legal field
        ({"total_var": 1.0}, 0.23, 0.02, 0.47),  # 20x smoother for 3% of score
    ):
        for subj in ("s1", "s2"):
            s.add(
                "formwarp",
                subj,
                cfg,
                [],
                scores={"ls": ls, "lncc": -0.9 + ls / 10},
                seconds=1.0,
                warpqc={"bending_energy": bend, "jac_min": jmin, "jac_neg_count": 0},
            )
    s.compute_consensus(["ls", "lncc"])
    return s


def test_smooth_runner_up_is_on_the_frontier(tmp_path):
    """The scalar ranking cannot express 'as good and 20x smoother'; the frontier can."""
    results = _rough_store(tmp_path).results()
    rough = next(r for r in results if r.config == {"total_var": 0.0})
    smooth = next(r for r in results if r.config == {"total_var": 1.0})

    assert rough.score_mean < smooth.score_mean  # rough still wins the rank
    assert rough.bending_mean > 10 * smooth.bending_mean
    assert rough.jac_min_worst < smooth.jac_min_worst
    assert rough.pareto and smooth.pareto  # neither dominates: it is a real choice


def test_dominated_config_is_not_on_the_frontier(tmp_path):
    s = _rough_store(tmp_path)
    for subj in ("s1", "s2"):  # worse score AND rougher than both
        s.add(
            "formwarp",
            subj,
            {"total_var": 9.0},
            [],
            scores={"ls": 0.90, "lncc": -0.1},
            seconds=1.0,
            warpqc={"bending_energy": 5.0, "jac_min": 0.01, "jac_neg_count": 0},
        )
    s.compute_consensus(["ls", "lncc"])
    results = s.results()
    assert not next(r for r in results if r.config == {"total_var": 9.0}).pareto


def test_results_table_shows_roughness(tmp_path):
    out = format_results_table(_rough_store(tmp_path).results())
    assert "bend" in out and "jacmin" in out
    assert "+" in out  # frontier marker, distinct from the caution '*'
    # The frontier gets its own block, smoothest first -- the ranked table cannot
    # show it, because its interesting half sits below the configs that win on score.
    assert "frontier" in out
    body = out.split("frontier", 1)[1]
    assert body.index("0.0200") < body.index("0.4300")


# --- resting on the fold guard ----------------------------------------------


def _pinned_store(tmp_path):
    """Two sound configs: one running on the guard, one nowhere near it."""
    from fastfuncstuff.processing.warpqc import FOLD_GUARD_FLOOR

    s = TrialStore(tmp_path / "t.json")
    s.runs.append(_meta())
    for cfg, ls, bend, jmin in (
        # Best similarity in the run -- and only legal because the damping held it.
        ({"total_var": 0.0}, 0.20, 1.32, FOLD_GUARD_FLOOR),
        ({"total_var": 2.0}, 0.28, 0.02, 0.85),
    ):
        for subj in ("s1", "s2"):
            s.add(
                "formwarp",
                subj,
                cfg,
                [],
                scores={"ls": ls, "lncc": -0.9 + ls / 10},
                seconds=1.0,
                warpqc={"bending_energy": bend, "jac_min": jmin, "jac_neg_count": 0},
            )
    s.compute_consensus(["ls", "lncc"])
    return s


def test_guard_pinned_config_is_demoted_below_a_clean_pass(tmp_path):
    """The similarity winner loses the top row when the guard is what saved it."""
    from fastfuncstuff.processing.tunestore import PINNED

    results = _pinned_store(tmp_path).results()
    ranked = [r for r in results if not r.is_baseline]
    assert ranked[0].config == {"total_var": 2.0}  # the clean one now leads
    pinned = next(r for r in ranked if r.config == {"total_var": 0.0})
    assert pinned.guard_pinned and pinned.band == PINNED
    assert pinned.grade == "pass"  # it did not fold, so it still cannot FAIL
    assert pinned.score_mean < ranked[0].score_mean  # ... and it still scores better


def test_guard_pinned_config_is_not_offered_on_the_frontier(tmp_path):
    """'Smoother than the one the damping barely saved' is not a trade to offer."""
    results = _pinned_store(tmp_path).results()
    assert not next(r for r in results if r.config == {"total_var": 0.0}).pareto


def test_guard_pinned_is_explained_in_the_table(tmp_path):
    out = format_results_table(_pinned_store(tmp_path).results())
    assert "PINNED" in out and "anti-fold floor" in out


def test_jac_floor_is_one_number_across_the_solvers():
    """The QC's notion of 'on the floor' has to be the floor the solvers target."""
    from fastfuncstuff.processing.formwarp import FOLD_GUARD_FLOOR, SynConfig
    from fastfuncstuff.processing.optiwarp import OptiwarpConfig

    assert SynConfig().jac_floor == FOLD_GUARD_FLOOR
    assert OptiwarpConfig().jac_floor == FOLD_GUARD_FLOOR


def test_guard_pinned_predicate_and_caution():
    from fastfuncstuff.processing.warpqc import (
        FOLD_GUARD_FLOOR,
        WarpQC,
        guard_pinned,
        regularity_cautions,
    )

    def qc(jac_min):
        return WarpQC(
            n_voxels=1000,
            jac_neg_count=0,
            jac_neg_frac=0.0,
            jac_min=jac_min,
            jac_p01=0.9,
            jac_p50=1.0,
            jac_p99=1.1,
            jac_max=1.2,
            bending_energy=0.0,
            disp_mean_mm=0.1,
            disp_p99_mm=0.2,
            disp_max_mm=0.3,
        )

    assert guard_pinned(qc(FOLD_GUARD_FLOOR))
    assert guard_pinned(qc(0.0503))  # what the solver actually returns when pinned
    assert not guard_pinned(qc(0.30))
    assert any("guard-limited" in c for c in regularity_cautions(qc(FOLD_GUARD_FLOOR)))
    assert not any("guard-limited" in c for c in regularity_cautions(qc(0.30)))


# --- resuming a study -------------------------------------------------------


def _resume_store(tmp_path, subjects=("s1", "s2")):
    s = TrialStore(tmp_path / "t.json")
    s.runs.append(_meta(subjects=list(subjects)))
    for i, subj in enumerate(subjects):
        for reg in (0.0, 1.0):
            s.add(
                "formwarp",
                subj,
                {"total_var": reg},
                [],
                scores={"ls": 0.3 + reg / 10},
                seconds=1.0,
                warpqc={"bending_energy": 0.1, "jac_min": 0.5, "jac_neg_count": i},
            )
    return s


def test_screening_goes_to_the_subject_with_the_least_evidence(tmp_path):
    """A newly added brain must not wait its turn behind four already screened."""
    from fastfuncstuff.processing.tunewarp import SubjectPair, _screen_pairs

    store = _resume_store(tmp_path, subjects=("s1", "s2"))
    pairs = [SubjectPair(n, f"{n}_b.nii", f"{n}_s.nii") for n in ("s1", "s2", "s3_new")]
    picked = _screen_pairs(pairs, store, "formwarp", 1, round_no=0)
    assert [p.name for p in picked] == ["s3_new"]


def test_screening_rotation_survives_on_a_balanced_study(tmp_path):
    """With nothing to distinguish them, ties break on the rotation as before."""
    from fastfuncstuff.processing.tunewarp import SubjectPair, _screen_pairs

    store = TrialStore(tmp_path / "t.json")
    store.runs.append(_meta())
    pairs = [SubjectPair(n, f"{n}_b", f"{n}_s") for n in ("a", "b", "c")]
    picked = [_screen_pairs(pairs, store, "formwarp", 1, r)[0].name for r in range(3)]
    assert sorted(picked) == ["a", "b", "c"]


def test_screening_counts_only_this_backend(tmp_path):
    """Evidence about qwarp says nothing about what demons needs to be screened on."""
    from fastfuncstuff.processing.tunewarp import SubjectPair, _screen_pairs

    store = TrialStore(tmp_path / "t.json")
    store.runs.append(_meta())
    for _ in range(20):
        store.add("qwarp", "s1", {"minpatch": 9}, [], scores={"ls": 0.3}, seconds=1.0)
    pairs = [SubjectPair(n, f"{n}_b", f"{n}_s") for n in ("s1", "s2")]
    assert _screen_pairs(pairs, store, "formwarp", 1, round_no=0)[0].name == "s1"


def test_format_resume_names_the_new_subject(tmp_path):
    out = format_resume(_resume_store(tmp_path), ["s1", "s2", "s3_new"])
    assert "Resuming" in out and "4 earlier fit(s)" in out
    assert "NEW this run: s3_new" in out
    assert "carried over: s1, s2" in out


def test_format_resume_flags_a_subject_dropped_from_the_command_line(tmp_path):
    out = format_resume(_resume_store(tmp_path), ["s1"])
    assert "not on this command line: s2" in out


def test_format_resume_is_silent_on_a_fresh_directory(tmp_path):
    s = TrialStore(tmp_path / "t.json")
    s.runs.append(_meta())
    assert format_resume(s, ["s1"]) == ""


# --- what backing off the optimum costs -------------------------------------


def _cfg(cid: int, score: float, bend: float, backend: str = "demons") -> ConfigResult:
    return ConfigResult(
        config_id=cid,
        backend=backend,
        config={"reg": cid},
        n_subjects=3,
        score_mean=score,
        score_spread=0.1,
        grade="pass",
        reasons=[],
        seconds_mean=1.0,
        bending_mean=bend,
    )


class TestBands:
    def test_names_the_smoothest_config_at_a_level_not_the_best_scoring(self):
        rows = [
            _cfg(1, 1.0, 0.9),  # the study's optimum, and its roughest field
            _cfg(2, 1.4, 0.2),  # barely worse, four times smoother -- the point
            _cfg(3, 5.0, 0.5),
            _cfg(4, 7.0, 0.4),
            _cfg(5, 9.0, 0.3),
            _cfg(6, 11.0, 0.1),
        ]
        out = format_bands(rows, 5)
        first = [ln for ln in out.splitlines() if ln.strip().startswith(("1 ", "2 "))]
        assert first and first[0].split()[0] == "2", out

    def test_an_empty_level_is_reported_rather_than_skipped(self):
        """The gap IS the finding: it is where the search never spent a fit."""
        rows = [_cfg(i, s, 0.5) for i, s in enumerate((1.0, 1.2, 1.4, 9.0, 9.2, 20.0), start=1)]
        out = format_bands(rows, 5)
        assert "nothing scored here" in out

    def test_a_backend_with_too_few_configs_is_left_out(self):
        """Cutting three configs into five levels reports structure that is not there."""
        assert "demons" not in format_bands([_cfg(1, 1.0, 0.5), _cfg(2, 2.0, 0.4)], 5)

    def test_folded_and_baseline_configs_never_represent_a_level(self):
        rows = [_cfg(i, float(i), 0.5) for i in range(1, 8)]
        rows.append(_cfg(99, 1.5, 0.0001))
        rows[-1].grade = "fail"
        out = format_bands(rows, 5)
        assert " 99 " not in out, out


def test_a_four_dimensional_input_takes_the_first_volume(tmp_path):
    """load_image returns 4D as (nt, nz, ny, nx), so `[..., 0]` is an x-slice.

    Bug of record: every entry point in the tuner sliced the wrong axis, which
    does not raise -- it hands the engines a stack of slices shaped like a
    volume, and the fit proceeds and reports numbers.
    """
    import nibabel as nib
    import numpy as np
    import torch

    from fastfuncstuff.processing.tunewarp import Referee

    data = np.random.default_rng(0).random((9, 10, 11, 4)).astype(np.float32)
    path = tmp_path / "series.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)

    ref = Referee(str(path), torch.device("cpu"))
    assert tuple(ref.base.shape) == (11, 10, 9)
    assert np.allclose(ref.base.numpy(), data[..., 0].transpose(2, 1, 0))


def test_a_group_row_keeps_the_cohorts_worst_regularity(tmp_path):
    """Bug of record: the group scorer only stored warpqc when a subject's GRADE
    got worse, so a run where nothing folded recorded none at all -- every row
    reported bend 0 and jacmin 1, which blanks the frontier, the Pareto marking
    and the roughness half of the surrogate's objective."""
    import torch

    from fastfuncstuff.processing.tunespec import RECIPES
    from fastfuncstuff.processing.tunestore import COHORT, TrialStore
    from fastfuncstuff.processing.tunewarp import SubjectPair, run_group_trial

    qcs = [
        {"bending_energy": 0.001, "jac_min": 0.40},
        {"bending_energy": 0.009, "jac_min": 0.30},  # roughest
        {"bending_energy": 0.004, "jac_min": 0.05},  # most compressed
    ]

    class _Ref:
        device = torch.device("cpu")
        voxdims = (1.0, 1.0, 1.0)
        base = torch.zeros(4, 4, 4)

        def __init__(self, qc):
            self._qc = qc

        def score(self, *a, **k):
            return {
                "scores": {"lncc": -0.5},
                "grade": "pass",
                "reasons": [],
                "cautions": [],
                "warpqc": self._qc,
                "margin": 1.0,
                "gate_margin": 1.0,
            }

    class _Vols:
        device = torch.device("cpu")

        def __init__(self):
            self.i = -1

        def referee(self, pair):
            self.i += 1
            return _Ref(qcs[self.i])

        def source(self, pair):
            return torch.zeros(4, 4, 4)

        def source_labels(self, pair):
            return None

        def source_affine(self, pair):
            return None

    import fastfuncstuff.processing.tunewarp as tw

    original = tw.DRIVERS["qwarp"]
    tw.DRIVERS["qwarp"] = lambda b, s, c, r, d, v: (torch.zeros(4, 4, 4), None, [])
    try:
        store = TrialStore(tmp_path / "t.json")
        pairs = [SubjectPair(f"s{i}", "tpl", f"s{i}.nii") for i in range(3)]
        run_group_trial("qwarp", pairs, {}, RECIPES["common_T1"], _Vols(), store)
    finally:
        tw.DRIVERS["qwarp"] = original

    row = store.trials[-1]
    assert row.subject == COHORT
    assert row.warpqc["bending_energy"] == pytest.approx(0.009)  # roughest subject
    assert row.warpqc["jac_min"] == pytest.approx(0.05)  # most compressed subject


def test_diagnostic_metric_resolution():
    """Label and group metrics are scored from segmentations, not from one warped
    image against a base, so asking for them here is a category error."""
    from fastfuncstuff.processing.tunewarp import DIAGNOSTIC_METRICS, resolve_diagnostic_metrics

    assert resolve_diagnostic_metrics(None) == list(DIAGNOSTIC_METRICS)
    assert resolve_diagnostic_metrics(["lpa", "mi"]) == ["lpa", "mi"]
    assert resolve_diagnostic_metrics(["lpa", "dice", "xdice"]) == ["lpa"]
    assert len(resolve_diagnostic_metrics(["all"])) > len(DIAGNOSTIC_METRICS)
    with pytest.raises(ValueError, match="unknown metric"):
        resolve_diagnostic_metrics(["not_a_metric"])


def test_diagnostic_tables_carry_the_intensity_columns(tmp_path):
    """We rank on the labels, but the other tools were tuned on these -- a table
    showing only Dice answers a different question from the one they optimised."""
    import csv

    import torch

    from fastfuncstuff.processing.tunewarp import write_diagnostics

    seg = torch.zeros(8, 8, 8, dtype=torch.uint8)
    seg[1:5, 1:5, 1:5] = 1
    segs = [seg, seg.clone(), seg.clone()]
    rows = [
        {
            "subject": f"s{i}",
            "grade": "",
            "bend": None,
            "jacmin": None,
            "seconds": None,
            "metrics": {"lpa": -0.5 - i, "mi": -0.2},
        }
        for i in range(3)
    ]
    write_diagnostics(tmp_path, "Some Tool", segs, ["s0", "s1", "s2"], rows)

    with open(tmp_path / "per_subject.tsv") as fh:
        per_subject = list(csv.DictReader(fh, delimiter="\t"))
    assert [r["method"] for r in per_subject] == ["Some Tool"] * 3
    assert float(per_subject[0]["lpa"]) == pytest.approx(-0.5)
    # Nothing was fitted, so regularity is BLANK rather than a neutral-looking 1.0
    assert per_subject[0]["jacmin"] == ""

    with open(tmp_path / "summary.tsv") as fh:
        summary = list(csv.DictReader(fh, delimiter="\t"))[0]
    assert summary["method"] == "Some Tool"
    assert float(summary["lpa"]) == pytest.approx(-1.5)  # mean over subjects
    assert float(summary["dice_mean"]) == pytest.approx(1.0)


def test_external_warp_regularity_matches_an_analytic_field(tmp_path):
    """Grading another tool's field is only useful if the numbers are right.

    A displacement of A*sin(2*pi*x/L) along x has a det(J) whose extremes are
    known in closed form, so the loader, the unit conversion and
    warp_regularity are all checked against them at once.

    The swing is A*sin(2*pi/L), NOT the continuous 2*pi*A/L: the Jacobian comes
    from a central difference at one-voxel spacing, and on this field the two
    differ by 3%. Worth pinning -- it is the kind of gap that reads as a small
    bug when it is actually the discretisation doing exactly what it should.
    """
    import math

    import torch

    from fastfuncstuff.processing.io import save_warp_field
    from fastfuncstuff.processing.tunewarp import _warp_quality

    n, amp, period = 40, 2.0, 20.0
    x = torch.arange(n, dtype=torch.float32)
    xd = (amp * torch.sin(2 * math.pi * x / period)).view(1, 1, n).expand(n, n, n).contiguous()
    zeros = torch.zeros_like(xd)
    path = tmp_path / "s01_WARP.nii.gz"
    save_warp_field(xd, zeros, zeros.clone(), path)

    out = _warp_quality(str(path), None, "voxel", torch.device("cpu"))
    swing = amp * math.sin(2 * math.pi / period)
    assert out["jac_p01"] == pytest.approx(1 - swing, abs=1e-3)
    assert out["jac_p99"] == pytest.approx(1 + swing, abs=1e-3)
    assert out["jac_neg_frac"] == 0.0
    assert out["grade"] == "pass"
    assert out["disp_p99_mm"] == pytest.approx(amp, abs=1e-3)


def test_unknown_warp_units_are_refused(tmp_path):
    import torch

    from fastfuncstuff.processing.io import save_warp_field
    from fastfuncstuff.processing.tunewarp import _warp_quality

    z = torch.zeros(4, 4, 4)
    path = tmp_path / "w.nii.gz"
    save_warp_field(z, z.clone(), z.clone(), path)
    with pytest.raises(ValueError, match="warp_units"):
        _warp_quality(str(path), None, "furlongs", torch.device("cpu"))
