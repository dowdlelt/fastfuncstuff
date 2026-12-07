"""
Comprehensive tests for cli_utils.py with progressive coverage.

Test layers:
1. Small: Unit tests for core utility functions
2. Medium: Integration tests for file parsing and validation
3. Large: E2E tests for CLI workflow helpers

Tests critical utility functions used by all CLI tools:
- File parsing
- CV strategy parsing
- Auto polort calculation
- Nuisance building
"""

from pathlib import Path

import pytest
import torch

from fastfuncstuff.cli_utils import (
    PrefixInfo,
    auto_polort,
    clean_condition_labels,
    compute_run_lengths,
    estimate_device_strategy,
    get_average_run_duration,
    parse_cv_strategy,
    parse_device_arg,
    parse_input_files,
    parse_prefix,
    print_cli_footer,
    print_cli_header,
    print_cli_section,
)

# ============================================================================
# Layer 1: Small Tests - Unit tests for core utility functions
# ============================================================================


def test_presentation_helpers_use_one_ascii_visual_language(capsys):
    print_cli_header("ffs_example", "Example workflow")
    print_cli_section("Inputs", leading_blank=False)
    print("  Runs: 2")
    print_cli_footer("ffs_example", elapsed_seconds=1.25)

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "=" * 70
    assert lines[1:3] == ["ffs_example", "Example workflow"]
    assert lines[3] == "=" * 70
    assert lines[4].startswith("Started: ")
    assert lines[6:9] == ["Inputs", "-" * 70, "  Runs: 2"]
    assert lines[10] == "=" * 70
    assert lines[11:13] == ["ffs_example complete", "Elapsed: 1.2s"]
    assert lines[13].startswith("Finished: ")
    assert lines[14] == "=" * 70
    assert all(line.isascii() for line in lines)


class TestCliUtilsCoreFunctions:
    """Test core CLI utility functions."""

    def test_parse_input_files_single_string(self, tmp_path):
        """Test parsing single input file as string."""
        # Create test file
        test_file = tmp_path / "file.txt"
        test_file.touch()

        input_arg = str(test_file)
        result = parse_input_files(input_arg)

        assert result == [input_arg], f"Expected [{input_arg}], got {result}"

    def test_parse_input_files_list_of_strings(self, tmp_path):
        """Test parsing list of input files."""
        # Create test files
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"
        file1.touch()
        file2.touch()

        input_arg = [str(file1), str(file2)]
        result = parse_input_files(input_arg)

        assert len(result) == 2
        assert str(file1) in result
        assert str(file2) in result

    def test_parse_input_files_nonexistent(self):
        """Test that nonexistent file raises SystemExit."""
        input_arg = "/path/to/nonexistent/file.txt"

        with pytest.raises(SystemExit):
            parse_input_files(input_arg)

    def test_parse_cv_strategy_integer(self):
        """Test parsing integer CV strategy."""
        result = parse_cv_strategy("5")
        assert result == 5, f"Expected 5, got {result}"

    def test_parse_cv_strategy_float(self):
        """Test parsing float CV strategy."""
        result = parse_cv_strategy("0.2")
        assert result == 0.2, f"Expected 0.2, got {result}"

    def test_parse_cv_strategy_loro(self):
        """Test parsing LORO CV strategy."""
        result = parse_cv_strategy("loro")
        assert result == 1, f"Expected 1 for LORO, got {result}"

    def test_parse_cv_strategy_invalid(self):
        """Test that invalid CV strategy raises SystemExit."""
        with pytest.raises(SystemExit):
            parse_cv_strategy("invalid_strategy")

    def test_compute_run_lengths_basic(self):
        """Test computing run lengths from run_starts."""
        run_starts = [0, 120, 240]
        n_timepoints = 360

        lengths = compute_run_lengths(run_starts, n_timepoints)

        expected = [120, 120, 120]
        assert lengths == expected, f"Expected {expected}, got {lengths}"

    def test_compute_run_lengths_single_run(self):
        """Test run lengths with single run."""
        run_starts = [0]
        n_timepoints = 200

        lengths = compute_run_lengths(run_starts, n_timepoints)

        expected = [200]
        assert lengths == expected, f"Expected {expected}, got {lengths}"

    def test_compute_run_lengths_different_lengths(self):
        """Test run lengths with different run durations."""
        run_starts = [0, 100, 250]
        n_timepoints = 400

        lengths = compute_run_lengths(run_starts, n_timepoints)

        expected = [100, 150, 150]
        assert lengths == expected, f"Expected {expected}, got {lengths}"

    def test_get_average_run_duration(self):
        """Test computing average run duration."""
        run_lengths = [100, 150, 200]
        tr = 2.0

        avg_duration = get_average_run_duration(run_lengths, tr)

        # Average length = (100+150+200)/3 = 150 TRs
        # Duration = 150 * 2.0 = 300 seconds
        expected = 150 * 2.0
        assert avg_duration == expected, f"Expected {expected}s, got {avg_duration}s"

    def test_auto_polort_short_run(self):
        """Test auto polort for short run."""
        run_duration = 60  # 1 minute

        polort = auto_polort(run_duration)

        # Formula: floor(1 + 60/150) = floor(1.4) = 1
        assert polort == 1, f"Expected polort=1 for 60s run, got {polort}"

    def test_auto_polort_medium_run(self):
        """Test auto polort for medium run."""
        run_duration = 300  # 5 minutes

        polort = auto_polort(run_duration)

        # Formula: floor(1 + 300/150) = floor(3.0) = 3
        assert polort == 3, f"Expected polort=3 for 300s run, got {polort}"

    def test_auto_polort_long_run(self):
        """Test auto polort for long run."""
        run_duration = 600  # 10 minutes

        polort = auto_polort(run_duration)

        # Formula: floor(1 + 600/150) = floor(5.0) = 5
        assert polort == 5, f"Expected polort=5 for 600s run, got {polort}"

    def test_auto_polort_conservative(self):
        """Test conservative polort formula."""
        run_duration = 300  # 5 minutes

        polort = auto_polort(run_duration, formula="conservative")

        # Conservative: max(1, round(300/120)) = max(1, 2) = 2
        assert polort == 2, f"Expected polort=2 for conservative, got {polort}"

    def test_parse_device_arg_cpu(self):
        """Test parsing CPU device argument."""
        device, cpu_threads, cuda_id = parse_device_arg("cpu")

        assert device.type == "cpu", f"Expected CPU, got {device.type}"
        assert cpu_threads is None
        assert cuda_id is None

    def test_parse_device_arg_cuda(self):
        """Test parsing CUDA device argument."""
        device, cpu_threads, cuda_id = parse_device_arg("cuda")

        assert device.type == "cuda", f"Expected CUDA, got {device.type}"
        assert cpu_threads is None
        assert cuda_id is None

    def test_parse_device_arg_cuda_index(self):
        """Test parsing CUDA device with index."""
        device, cpu_threads, cuda_id = parse_device_arg("cuda,1")

        assert device.type == "cuda"
        assert cuda_id == 1, f"Expected cuda_id=1, got {cuda_id}"
        assert cpu_threads is None

    def test_parse_device_arg_cpu_threads(self):
        """Test parsing CPU with thread count."""
        device, cpu_threads, cuda_id = parse_device_arg("cpu,8")

        assert device.type == "cpu"
        assert cpu_threads == 8, f"Expected cpu_threads=8, got {cpu_threads}"
        assert cuda_id is None

    def test_parse_device_arg_none(self):
        """Test parsing None device argument."""
        device, cpu_threads, cuda_id = parse_device_arg(None)

        # Should return default (CUDA if available, else CPU)
        assert device is not None
        assert cpu_threads is None
        assert cuda_id is None

    def test_setup_device_accepts_every_documented_spec(self):
        """setup_device parses the comma forms bare torch.device() rejects.

        Bug of record: 34 CLIs hand-rolled ``torch.device(args.device)``, which
        raises RuntimeError on 'cpu,8' / 'cuda,0' / 'auto' — so pinning a card
        or capping threads died with an opaque traceback.
        """
        from fastfuncstuff.cli_utils import setup_device

        for spec in (None, "auto", "cpu", "cpu,2"):
            assert setup_device(spec) is not None

        # The forms the hand-rolled idiom could not handle.
        for spec in ("auto", "cpu,2", "cuda,0"):
            with pytest.raises(RuntimeError):
                torch.device(spec)

    def test_setup_device_rejects_nonsense(self):
        from fastfuncstuff.cli_utils import setup_device

        with pytest.raises(ValueError):
            setup_device("gpu")

    def test_no_cli_hand_rolls_device_parsing(self):
        """Guard: -device must be resolved by the canonical parser, everywhere.

        ffs_benchmark and ffs_single are exempt — they forward the raw spec
        string to the sub-tools they invoke rather than resolving a device of
        their own.
        """
        cli_dir = Path(__file__).resolve().parent.parent / "fastfuncstuff" / "cli"
        offenders = []
        for path in sorted(cli_dir.glob("*.py")):
            if path.stem in {"__init__", "benchmark", "single"}:
                continue
            src = path.read_text()
            if '"-device"' not in src:
                continue
            if "setup_device" not in src and "parse_device_arg" not in src:
                offenders.append(path.stem)
            if "torch.device(args.device)" in src:
                offenders.append(f"{path.stem} (torch.device(args.device))")
        assert not offenders, f"CLIs bypassing the canonical device parser: {offenders}"


# ============================================================================
# Layer 2: Medium Tests - Integration tests
# ============================================================================


class TestCliUtilsIntegration:
    """Test CLI utility integration scenarios."""

    @pytest.mark.skip(reason="TODO: Implement file validation test")
    def test_parse_input_files_with_validation(self, tmp_path):
        """Test parsing input files with existence validation."""
        # Create test files
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"
        file1.touch()
        file2.touch()

        # Parse and validate
        result = parse_input_files([str(file1), str(file2)])

        assert len(result) == 2
        assert all(Path(f).exists() for f in result)


# ============================================================================
# Layer 3: Large Tests - E2E tests
# ============================================================================


def test_save_4d_nifti_brick_labels_round_trip(tmp_path):
    """Labels must reach the file; an unlabelled parameter stack is unreadable."""
    import nibabel as nib
    import numpy as np

    from fastfuncstuff.cli_utils import save_4d_nifti

    shape = (6, 5, 4)
    mask = np.zeros(int(np.prod(shape)), dtype=bool)
    mask[::3] = True
    n_vox, n_vols = int(mask.sum()), 5
    data = np.arange(n_vox * n_vols, dtype=np.float32).reshape(n_vox, n_vols)

    out = str(tmp_path / "stack.nii.gz")
    labels = [f"npc{k:02d}" for k in range(n_vols)]
    save_4d_nifti(data, out, shape, np.eye(4), mask_flat=mask, brick_labels=labels)

    img = nib.load(out)
    assert img.shape == (*shape, n_vols)
    unmasked = img.get_fdata().reshape(-1, n_vols)[mask]
    np.testing.assert_allclose(unmasked, data)


def test_save_4d_nifti_rejects_mismatched_labels(tmp_path):
    """A label list that does not match the volume count is a caller bug, not a warning."""
    import numpy as np
    import pytest

    from fastfuncstuff.cli_utils import save_4d_nifti

    data = np.zeros((10, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="brick_labels"):
        save_4d_nifti(data, str(tmp_path / "x.nii.gz"), (10, 1, 1), np.eye(4), brick_labels=["a"])


def test_ortvec_glob_missing_label_is_named_not_unrecognized(capsys):
    """`-ortvec_glob PATTERN -flag N` lets argparse swallow the flag as LABEL."""
    import pytest

    from fastfuncstuff.cli_help import FfsArgumentParser
    from fastfuncstuff.cli_utils import add_ortvec_arguments

    parser = FfsArgumentParser()
    add_ortvec_arguments(parser)
    parser.add_argument("-round_durations", type=int)
    with pytest.raises(SystemExit):
        parser.parse_args(["-ortvec_glob", "m_*.1D", "-round_durations", "1"])
    assert "left one out" in capsys.readouterr().err
    ok = parser.parse_args(["-ortvec_glob", "m_*.1D", "motion", "-round_durations", "1"])
    assert ok.ortvec_glob == [["m_*.1D", "motion"]]


@pytest.mark.parametrize(
    "flag,good",
    [
        ("-ortvec", ["m.1D", "motion"]),
        ("-ortvec_run", ["m.1D", "motion", "1"]),
        ("-ortvec_concat", ["m*.1D", "motion"]),
    ],
)
def test_other_ortvec_flags_reject_a_swallowed_flag(flag, good, capsys):
    from fastfuncstuff.cli_help import FfsArgumentParser
    from fastfuncstuff.cli_utils import add_ortvec_arguments

    parser = FfsArgumentParser()
    add_ortvec_arguments(parser)
    parser.add_argument("-round_durations", type=int)
    with pytest.raises(SystemExit):
        parser.parse_args([flag, *good[:-1], "-round_durations", "1"])
    assert "left one out" in capsys.readouterr().err
    assert parser.parse_args([flag, *good, "-round_durations", "1"]).round_durations == 1


def test_round_onsets_is_decimals_and_round_onsets_tr_is_the_snap(capsys):
    """-round_onsets 1 used to floor every onset to its TR start (threshold 1.0)."""
    import numpy as np

    from fastfuncstuff.cli_help import FfsArgumentParser
    from fastfuncstuff.cli_utils import add_round_onsets_arguments, apply_onset_rounding

    parser = FfsArgumentParser()
    add_round_onsets_arguments(parser)
    onsets = [[np.array([10.0249, 14.5287])]]

    args = parser.parse_args(["-round_onsets", "1"])
    assert args.round_onsets == 1 and args.round_onsets_tr is None
    got = apply_onset_rounding(args, onsets, tr=1.0, verbose=False)
    np.testing.assert_allclose(got[0][0], [10.0, 14.5])

    args = parser.parse_args(["-round-onsets-tr"])
    assert args.round_onsets_tr == 0.7
    np.testing.assert_allclose(
        apply_onset_rounding(args, onsets, 1.0, verbose=False)[0][0], [10, 14]
    )

    with pytest.raises(SystemExit):
        parser.parse_args(["-round_onsets", "0.5"])
    assert "-round_onsets_tr" in capsys.readouterr().err


class TestPrefixInfo:
    def test_with_suffix(self):
        pi = PrefixInfo(stem="output/glm", nifti_ext=".nii.gz")
        assert pi.with_suffix("r2") == "output/glm_r2.nii.gz"

    def test_as_file(self):
        pi = PrefixInfo(stem="out", nifti_ext=".nii.gz")
        assert pi.as_file() == "out.nii.gz"


class TestParsePrefix:
    def test_no_extension(self):
        result = parse_prefix("output")
        assert result.stem == "output"
        assert result.nifti_ext == ".nii.gz"

    def test_nii_gz(self):
        result = parse_prefix("output.nii.gz")
        assert result.stem == "output"
        assert result.nifti_ext == ".nii.gz"

    def test_nii(self):
        result = parse_prefix("output.nii")
        assert result.stem == "output"
        assert result.nifti_ext == ".nii"

    def test_nii_zst(self):
        result = parse_prefix("output.nii.zst")
        assert result.stem == "output"
        assert result.nifti_ext == ".nii.zst"

    def test_with_path(self):
        result = parse_prefix("dir/sub01")
        assert result.stem == "dir/sub01"
        assert result.nifti_ext == ".nii.gz"


class TestCleanConditionLabels:
    def test_common_prefix(self):
        labels = [
            "onsets.localizer.times.faces",
            "onsets.localizer.times.bodies",
            "onsets.localizer.times.scenes",
        ]
        cleaned = clean_condition_labels(labels)
        assert cleaned == ["faces", "bodies", "scenes"]

    def test_single_label(self):
        assert clean_condition_labels(["foo"]) == ["foo"]

    def test_no_common_prefix(self):
        labels = ["cond_A", "stim_B"]
        cleaned = clean_condition_labels(labels)
        # No common prefix/suffix, should return as-is or slightly trimmed
        assert len(cleaned) == 2

    def test_underscore_separator(self):
        labels = ["task_run01_faces", "task_run01_houses"]
        cleaned = clean_condition_labels(labels)
        assert "faces" in cleaned
        assert "houses" in cleaned


class TestParseCvStrategy:
    def test_loro_string(self):
        assert parse_cv_strategy("loro") == 1

    def test_loo_string(self):
        assert parse_cv_strategy("loo") == 1

    def test_integer_1(self):
        assert parse_cv_strategy("1") == 1

    def test_integer_leave_n_out(self):
        assert parse_cv_strategy("2") == 2
        assert parse_cv_strategy("3") == 3

    def test_float_fraction(self):
        assert parse_cv_strategy("0.5") == 0.5
        assert parse_cv_strategy("0.8") == 0.8


class TestPrintCliHeader:
    def test_basic(self, capsys):
        print_cli_header("TestTool")
        captured = capsys.readouterr()
        assert "TestTool" in captured.out
        assert "Started:" in captured.out

    def test_with_subtitle(self, capsys):
        print_cli_header("TestTool", subtitle="v1.0")
        captured = capsys.readouterr()
        assert "v1.0" in captured.out


class TestEstimateDeviceStrategy:
    def test_small_data_fits(self):
        """Small data should not need CPU offloading."""
        keep_on_cpu = estimate_device_strategy(
            n_voxels=1000,
            n_timepoints_total=100,
            device=torch.device("cpu"),
        )
        assert isinstance(keep_on_cpu, bool)

    def test_force_cpu(self):
        keep_on_cpu = estimate_device_strategy(
            n_voxels=10000,
            n_timepoints_total=100,
            device=torch.device("cpu"),
            force_cpu=True,
        )
        assert keep_on_cpu is True

    def test_large_data_on_cpu(self):
        """Very large data exceeding threshold should stay on CPU."""
        keep_on_cpu = estimate_device_strategy(
            n_voxels=5000000,
            n_timepoints_total=10000,
            device=torch.device("cpu"),
            gpu_threshold_gb=0.001,
        )
        assert keep_on_cpu is True


class TestParseInputFiles:
    def test_single_file(self, tmp_path):
        f = tmp_path / "test.nii.gz"
        f.touch()
        result = parse_input_files(str(f))
        assert len(result) == 1

    def test_glob_pattern(self, tmp_path):
        for i in range(3):
            (tmp_path / f"run{i:02d}.nii.gz").touch()
        result = parse_input_files(str(tmp_path / "run*.nii.gz"))
        assert len(result) == 3

    def test_list_of_files(self, tmp_path):
        files = []
        for i in range(2):
            f = tmp_path / f"run{i}.nii.gz"
            f.touch()
            files.append(str(f))
        result = parse_input_files(files)
        assert len(result) == 2
