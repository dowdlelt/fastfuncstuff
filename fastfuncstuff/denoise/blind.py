"""Subject-specific self-supervised blind 4D fMRI denoising (``ffs_z_blind_denoise``).

Trains a lightweight spatiotemporal denoiser directly on a subject's own 4D
data with zero external pretraining, supporting three self-supervised regimes:

1. ``j_invariant`` (single-echo, single-run or multi-run):
   Autocorrelation-aware blind-spot J-invariant denoising. Combines strictly
   causal (past) and strictly anti-causal (future) dilated temporal towers
   shifted past a temporal exclusion gap ``[t - delta_t, t + delta_t]`` with a
   hollow 3D spatial neighborhood donut (center voxel strictly zeroed).
   Because no path carries information from ``(z, y, x, tau)`` for
   ``|tau - t| <= delta_t`` into the prediction at ``(z, y, x, t)``, the
   network is mathematically J-invariant to the local noise autocorrelation
   footprint.
2. ``cross_run`` (single-echo, multi-run with held-out run validation):
   Noise2Noise across repeated task or naturalistic runs (strictly independent
   thermal noise across runs). When ``R >= 3`` runs are supplied, one held-out
   run (``val_run``) never enters training gradients and serves as the early-
   stopping and empirical LORO referee.
3. ``cross_echo`` (optional multi-echo Noise2Noise):
   Predicts each echo from other echoes (thermally independent noise across
   echoes) after per-voxel standardization to remove TE-dependent amplitude
   decay.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from fastfuncstuff import policy_linalg as plinalg
from fastfuncstuff.design.builder import legendre_polynomials
from fastfuncstuff.glm.xval import project_out_nuisance_per_run
from fastfuncstuff.memory import bytes_per_voxel_blindspot, estimate_chunk_size
from fastfuncstuff.processing.mask import automask
from fastfuncstuff.utils import get_device

if TYPE_CHECKING:
    from fastfuncstuff.surface.volume_depth import RibbonSurfaces

BlindMode = Literal["auto", "j_invariant", "cross_run", "cross_echo"]


# ---------------------------------------------------------------------------
# Configuration & result containers
# ---------------------------------------------------------------------------


@dataclass
class BlindDenoiseConfig:
    """Configuration for subject-specific blind 4D denoising."""

    mode: BlindMode = "auto"
    temporal_gap: int | Literal["auto"] = "auto"
    spatial_blind: bool = True
    spatial_temporal_gap: bool = False
    val_run: int | None = None
    val_voxel_frac: float = 0.15
    epochs: int = 40
    batch_voxels: int | None = None
    hidden_channels: int = 32
    n_temporal_blocks: int = 3
    lr: float = 2e-3
    weight_decay: float = 1e-4
    patience: int = 8
    polort: int = 2
    tr: float = 1.0
    seed: int = 42
    use_automask: bool = True
    pca_baseline_components: int | None = None
    use_amp: bool | None = None
    use_compile: bool | None = None
    verbose: bool = True


@dataclass
class BlindDiagnostics:
    """Residual and signal quality diagnostics for a denoised 4D run."""

    tsnr_raw: np.ndarray  # (Z, Y, X)
    tsnr_denoised: np.ndarray  # (Z, Y, X)
    tsnr_gain: np.ndarray  # (Z, Y, X) ratio denoised / raw inside mask
    ar1_raw: np.ndarray  # (V,)
    ar1_denoised: np.ndarray  # (V,)
    ar1_residual: np.ndarray  # (V,)
    spatial_corr_raw: float
    spatial_corr_denoised: float
    spatial_corr_residual: float
    freqs_hz: np.ndarray  # (F,)
    psd_raw: np.ndarray  # (F,)
    psd_denoised: np.ndarray  # (F,)
    psd_residual: np.ndarray  # (F,)
    residual_carpet: np.ndarray  # (V_sample, T) z-scored residual for carpet plot
    exemplar_voxel_idx: int
    exemplar_raw: np.ndarray  # (T,)
    exemplar_denoised: np.ndarray  # (T,)
    exemplar_residual: np.ndarray  # (T,)
    median_tsnr_raw: float
    median_tsnr_denoised: float
    median_tsnr_gain: float
    median_ar1_raw: float
    median_ar1_denoised: float
    median_ar1_residual: float


@dataclass
class LoroEvaluation:
    """Leave-one-run-out empirical referee comparing raw, blind, and PCA baseline."""

    r2_raw: np.ndarray  # (V,)
    r2_blind: np.ndarray  # (V,)
    r2_pca: np.ndarray | None  # (V,)
    delta_r2_blind: np.ndarray  # (V,) = r2_blind - r2_raw
    delta_r2_pca: np.ndarray | None
    median_r2_raw: float
    median_r2_blind: float
    median_r2_pca: float | None
    median_delta_r2: float
    pct_voxels_improved: float
    used_design: bool
    val_run: int | None = None


@dataclass
class BlindDenoiseResult:
    """Outputs and training/diagnostic metadata from :func:`run_blind_denoise`."""

    denoised_runs: list[torch.Tensor]  # each (T, Z, Y, X) on CPU float32
    residuals: list[torch.Tensor]  # each (T, Z, Y, X) on CPU float32
    mask: torch.Tensor  # (Z, Y, X) bool on CPU
    mode_used: str
    temporal_gap_used: int
    spatial_blind_used: bool
    val_run_used: int | None
    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    best_epoch: int = 0
    diagnostics: BlindDiagnostics | None = None
    loro: LoroEvaluation | None = None


# ---------------------------------------------------------------------------
# Hollow 3D spatial neighborhood features
# ---------------------------------------------------------------------------


def _build_hollow_3d_kernels(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Build 3 radial hollow 3x3x3 kernels (face, edge, corner), center strictly 0."""
    kernels = torch.zeros((3, 1, 3, 3, 3), device=device, dtype=dtype)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                l1 = abs(dz) + abs(dy) + abs(dx)
                if l1 == 1:
                    kernels[0, 0, dz + 1, dy + 1, dx + 1] = 1.0
                elif l1 == 2:
                    kernels[1, 0, dz + 1, dy + 1, dx + 1] = 1.0
                elif l1 == 3:
                    kernels[2, 0, dz + 1, dy + 1, dx + 1] = 1.0
    return kernels


def extract_hollow_spatial_features(
    vol_4d: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Extract 3-channel hollow 3D neighborhood means for a ``(T, Z, Y, X)`` volume.

    Channel 0 averages the 6 face neighbors, channel 1 the 12 edge neighbors,
    and channel 2 the 8 corner neighbors. The center voxel ``(z, y, x)`` has
    weight identically ``0.0`` in all three channels, so the output at
    ``(z, y, x, t)`` has strictly zero dependence on ``vol_4d[:, z, y, x]``.

    Returns
    -------
    torch.Tensor
        Shape ``(T, 3, Z, Y, X)``.
    """
    if vol_4d.ndim != 4:
        raise ValueError(f"Expected 4D volume (T, Z, Y, X), got shape {tuple(vol_4d.shape)}")
    device = vol_4d.device
    dtype = vol_4d.dtype
    kernels = _build_hollow_3d_kernels(device=device, dtype=dtype)

    if mask is not None:
        m = mask.to(device=device, dtype=dtype)
        masked_vol = vol_4d * m.unsqueeze(0)
        counts = F.conv3d(m.unsqueeze(0).unsqueeze(0), kernels, padding=1)  # (1, 3, Z, Y, X)
    else:
        masked_vol = vol_4d
        ones = torch.ones((1, 1, *vol_4d.shape[1:]), device=device, dtype=dtype)
        counts = F.conv3d(ones, kernels, padding=1)

    # conv3d treats T as batch dimension: (T, 1, Z, Y, X) -> (T, 3, Z, Y, X)
    sums = F.conv3d(masked_vol.unsqueeze(1), kernels, padding=1)
    safe_counts = counts.clamp_min(1.0)
    return sums / safe_counts


# ---------------------------------------------------------------------------
# Blind-spot & spatiotemporal network architecture
# ---------------------------------------------------------------------------


class _ChannelNorm1d(nn.Module):
    """Zero-transpose per-timestep channel normalization on ``(B, C, T)``.

    Normalizes strictly across ``dim=1`` (channels) independently at each
    ``(b, t)``. Mathematically identical to ``nn.LayerNorm(channels)`` applied
    over the channel dimension, with strictly zero temporal leakage (preserving
    J-invariance) and zero transpose/copy overhead.
    """

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, channels, 1))
        self.bias = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float() if orig_dtype in (torch.float16, torch.bfloat16) else x
        xc = xf - xf.mean(dim=1, keepdim=True)
        var = xc.pow(2).mean(dim=1, keepdim=True)
        out = xc * torch.rsqrt(var + self.eps) * self.weight + self.bias
        return out.to(orig_dtype) if out.dtype != orig_dtype else out


class _CausalDilatedBlock(nn.Module):
    """Strictly causal 1D dilated residual block with channel-only normalization."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.pad = dilation * (kernel_size - 1)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        # Never use GroupNorm(1, C): it averages over (C, T), which leaks
        # future/center timepoints and breaks J-invariance. _ChannelNorm1d
        # normalizes over C only at each (b, t) with zero transpose overhead.
        self.norm1 = _ChannelNorm1d(channels)
        self.norm2 = _ChannelNorm1d(channels)
        self.scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.conv1(h)
        h = F.gelu(self.norm1(h))
        h = self.conv2(h)
        h = self.norm2(h)
        return x + self.scale * h


class _SymmetricDilatedBlock(nn.Module):
    """Symmetric 1D dilated residual block (for spatial donut or Noise2Noise)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, padding=pad, dilation=dilation
        )
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm1 = _ChannelNorm1d(channels)
        self.norm2 = _ChannelNorm1d(channels)
        self.scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = F.gelu(self.norm1(h))
        h = self.conv2(h)
        h = self.norm2(h)
        return x + self.scale * h


class BlindSpot4DNet(nn.Module):
    """Spatiotemporal 4D denoiser with exact autocorrelation-aware blind-spot mode.

    When ``blind_spot=True``, the prediction at voxel ``v`` and time ``t`` is
    computed strictly from:

    - ``x_vox[v, tau]`` for ``|tau - t| > temporal_gap`` (via shifted strictly
      causal past and strictly anti-causal future dilated towers), and
    - ``x_spatial[v, :]`` (hollow 3D spatial neighbors excluding ``v``), if
      ``use_spatial=True``.

    All normalizations are channel-only (per ``(v, t)``), guaranteeing
    ``d y_hat[v, t] / d x[v, tau] == 0`` for all ``|tau - t| <= temporal_gap``.

    When ``blind_spot=False`` (used for ``cross_run`` / ``cross_echo``
    Noise2Noise where input and target have independent thermal noise), a
    symmetric dilated temporal tower with residual skip is used.
    """

    def __init__(
        self,
        *,
        blind_spot: bool = True,
        temporal_gap: int = 1,
        use_spatial: bool = True,
        spatial_temporal_gap: bool = False,
        spatial_channels: int = 3,
        hidden_channels: int = 32,
        n_temporal_blocks: int = 3,
    ) -> None:
        super().__init__()
        if temporal_gap < 0:
            raise ValueError(f"temporal_gap must be >= 0, got {temporal_gap}")
        self.blind_spot = blind_spot
        self.temporal_gap = temporal_gap
        self.use_spatial = use_spatial
        self.spatial_temporal_gap = spatial_temporal_gap
        self.spatial_channels = spatial_channels
        self.hidden_channels = hidden_channels

        dilations = [2**i for i in range(n_temporal_blocks)]

        if blind_spot:
            self.past_in = nn.Conv1d(1, hidden_channels, kernel_size=1)
            self.past_blocks = nn.ModuleList(
                [_CausalDilatedBlock(hidden_channels, kernel_size=3, dilation=d) for d in dilations]
            )
            self.future_in = nn.Conv1d(1, hidden_channels, kernel_size=1)
            self.future_blocks = nn.ModuleList(
                [_CausalDilatedBlock(hidden_channels, kernel_size=3, dilation=d) for d in dilations]
            )
            fused_channels = 2 * hidden_channels
        else:
            self.temp_in = nn.Conv1d(1, hidden_channels, kernel_size=1)
            self.temp_blocks = nn.ModuleList(
                [
                    _SymmetricDilatedBlock(hidden_channels, kernel_size=3, dilation=d)
                    for d in dilations
                ]
            )
            self.input_skip_scale = nn.Parameter(torch.tensor(0.5))
            fused_channels = hidden_channels

        if use_spatial:
            if blind_spot and spatial_temporal_gap:
                self.sp_past_in = nn.Conv1d(spatial_channels, hidden_channels, kernel_size=1)
                self.sp_past_blocks = nn.ModuleList(
                    [
                        _CausalDilatedBlock(hidden_channels, kernel_size=3, dilation=d)
                        for d in dilations[:2]
                    ]
                )
                self.sp_future_in = nn.Conv1d(spatial_channels, hidden_channels, kernel_size=1)
                self.sp_future_blocks = nn.ModuleList(
                    [
                        _CausalDilatedBlock(hidden_channels, kernel_size=3, dilation=d)
                        for d in dilations[:2]
                    ]
                )
                fused_channels += 2 * hidden_channels
            else:
                self.sp_in = nn.Conv1d(spatial_channels, hidden_channels, kernel_size=1)
                self.sp_blocks = nn.ModuleList(
                    [
                        _SymmetricDilatedBlock(hidden_channels, kernel_size=3, dilation=d)
                        for d in dilations[:2]
                    ]
                )
                fused_channels += hidden_channels

        self.head = nn.Sequential(
            nn.Conv1d(fused_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden_channels, 1, kernel_size=1),
        )

    def _run_causal_shifted(
        self,
        x: torch.Tensor,
        in_proj: nn.Module,
        blocks: nn.ModuleList,
        shift: int,
    ) -> torch.Tensor:
        t_len = x.shape[-1]
        if shift >= t_len:
            shifted = torch.zeros_like(x)
        else:
            shifted = F.pad(x, (shift, 0))[..., :t_len]
        h = F.gelu(in_proj(shifted))
        for blk in blocks:
            h = blk(h)
        return h

    def forward(
        self,
        x_vox: torch.Tensor,
        x_spatial: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict denoised voxel timeseries.

        Parameters
        ----------
        x_vox : torch.Tensor
            Shape ``(B, 1, T)``.
        x_spatial : torch.Tensor, optional
            Hollow 3D neighborhood features of shape ``(B, C_sp, T)``.
        """
        feats: list[torch.Tensor] = []
        shift = self.temporal_gap + 1

        if self.blind_spot:
            h_past = self._run_causal_shifted(x_vox, self.past_in, self.past_blocks, shift)
            x_rev = torch.flip(x_vox, dims=(-1,))
            h_fut_rev = self._run_causal_shifted(x_rev, self.future_in, self.future_blocks, shift)
            h_future = torch.flip(h_fut_rev, dims=(-1,))
            feats.extend([h_past, h_future])
        else:
            h = F.gelu(self.temp_in(x_vox))
            for blk in self.temp_blocks:
                h = blk(h)
            feats.append(h)

        if self.use_spatial:
            if x_spatial is None:
                x_spatial = torch.zeros(
                    (x_vox.shape[0], self.spatial_channels, x_vox.shape[-1]),
                    device=x_vox.device,
                    dtype=x_vox.dtype,
                )
            if self.blind_spot and self.spatial_temporal_gap:
                sp_past = self._run_causal_shifted(
                    x_spatial, self.sp_past_in, self.sp_past_blocks, shift
                )
                sp_rev = torch.flip(x_spatial, dims=(-1,))
                sp_fut = torch.flip(
                    self._run_causal_shifted(
                        sp_rev, self.sp_future_in, self.sp_future_blocks, shift
                    ),
                    dims=(-1,),
                )
                feats.extend([sp_past, sp_fut])
            else:
                hs = F.gelu(self.sp_in(x_spatial))
                for blk in self.sp_blocks:
                    hs = blk(hs)
                feats.append(hs)

        out = self.head(torch.cat(feats, dim=1))
        if not self.blind_spot:
            out = out + self.input_skip_scale * x_vox
        return out

    def forward_volume(
        self,
        vol_4d: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the network directly to a 4D ``(T, Z, Y, X)`` volume."""
        t_len, nz, ny, nx = vol_4d.shape
        device = vol_4d.device
        if mask is None:
            mask_bool = torch.ones((nz, ny, nx), dtype=torch.bool, device=device)
        else:
            mask_bool = mask.to(device=device, dtype=torch.bool)

        flat_idx = mask_bool.reshape(-1)
        x_vox = vol_4d.reshape(t_len, -1)[:, flat_idx].T.unsqueeze(1)  # (V, 1, T)

        x_sp: torch.Tensor | None = None
        if self.use_spatial:
            sp_vol = extract_hollow_spatial_features(vol_4d, mask_bool)  # (T, 3, Z, Y, X)
            # -> (V, 3, T)
            x_sp = sp_vol.reshape(t_len, 3, -1)[:, :, flat_idx].permute(2, 1, 0).contiguous()

        pred_vox = self.forward(x_vox, x_sp).squeeze(1)  # (V, T)
        out = torch.zeros((t_len, nz * ny * nx), device=device, dtype=pred_vox.dtype)
        out[:, flat_idx] = pred_vox.T
        return out.reshape(t_len, nz, ny, nx)


# Alias for non-blind Noise2Noise clarity
SpatiotemporalResNet = BlindSpot4DNet


# ---------------------------------------------------------------------------
# Helper functions: masking, standardization, AR(1) gap estimation, PCA baseline
# ---------------------------------------------------------------------------


def infer_brain_mask(vol_4d: torch.Tensor) -> torch.Tensor:
    """Infer a boolean 3D brain mask ``(Z, Y, X)`` from a 4D ``(T, Z, Y, X)`` tensor."""
    std_map = vol_4d.std(dim=0)
    mean_abs = vol_4d.abs().mean(dim=0)
    mask = (std_map > 1e-6) & (mean_abs > 1e-6)
    if not mask.any():
        mask = torch.ones(vol_4d.shape[1:], dtype=torch.bool, device=vol_4d.device)
    return mask


def auto_brain_mask(vol_4d: torch.Tensor) -> torch.Tensor:
    """Compute a 3D brain mask ``(Z, Y, X)`` using ``automask`` on the temporal mean.

    Falls back cleanly to :func:`infer_brain_mask` on tiny synthetic volumes or
    volumes where morphological peeling removes all voxels.
    """
    vol_cpu = vol_4d.detach().cpu().to(torch.float32)
    mean_vol = vol_cpu.mean(dim=0)
    std_vol = vol_cpu.std(dim=0)

    mask: torch.Tensor | None = None
    if (mean_vol > 0).any() and min(mean_vol.shape) >= 2:
        try:
            cand = automask(mean_vol, device=torch.device("cpu"))
            if cand.any():
                mask = cand
            else:
                # Tiny synthetic volumes can be completely peeled by default erosion
                cand_nop = automask(
                    mean_vol, peelcount=0, gradual=False, device=torch.device("cpu")
                )
                if cand_nop.any():
                    mask = cand_nop
        except Exception:
            mask = None

    if mask is None or not mask.any():
        return infer_brain_mask(vol_cpu)

    # Exclude constant-zero voxels inside filled holes if active voxels remain
    active = mask & (std_vol > 1e-6)
    return active if active.any() else mask


def _bids_sidecar_path(path: str | Path) -> Path:
    """Return the matching BIDS ``.json`` sidecar path for a neuroimaging file."""
    p = Path(path)
    name = p.name
    for ext in (".nii.gz", ".nii.zst", ".nii", ".BRIK.gz", ".BRIK", ".HEAD"):
        if name.endswith(ext):
            return p.with_name(name[: -len(ext)] + ".json")
    return p.with_suffix(".json")


def detect_bids_echo_times(paths: Sequence[str | Path]) -> list[float] | None:
    """Read ``EchoTime`` values from matching BIDS ``.json`` sidecars.

    Returns a list of floats (one per input path) if every input has a readable
    sidecar containing a finite numeric ``EchoTime``; otherwise returns ``None``.
    """
    if not paths:
        return None
    echo_times: list[float] = []
    for raw_path in paths:
        sidecar = _bids_sidecar_path(raw_path)
        if not sidecar.is_file():
            return None
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(meta, dict):
            return None
        te = meta.get("EchoTime")
        if isinstance(te, bool) or not isinstance(te, (int, float)):
            return None
        te_f = float(te)
        if not math.isfinite(te_f) or te_f <= 0.0:
            return None
        echo_times.append(te_f)
    return echo_times


def resolve_auto_mode(
    paths: Sequence[str | Path] | None = None,
    runs: Sequence[torch.Tensor] | None = None,
    requested_mode: BlindMode = "auto",
) -> tuple[str, list[float] | None]:
    """Resolve ``-mode auto`` using BIDS sidecar ``EchoTime`` metadata and run shapes.

    - Distinct ``EchoTime`` values across all inputs -> ``"cross_echo"``
    - ``>= 2`` inputs with matching shapes (same or absent ``EchoTime``) -> ``"cross_run"``
    - Single input (or mismatched ``T`` lengths) -> ``"j_invariant"``
    """
    echo_times = detect_bids_echo_times(paths) if paths else None
    if requested_mode != "auto":
        return requested_mode, echo_times

    n_inputs = len(runs) if runs is not None else (len(paths) if paths is not None else 0)
    if n_inputs <= 1:
        return "j_invariant", echo_times

    if (
        echo_times is not None
        and len(echo_times) == n_inputs
        and len({round(te, 6) for te in echo_times}) == n_inputs
    ):
        return "cross_echo", echo_times

    if runs is not None:
        shape0 = tuple(runs[0].shape)
        if all(tuple(r.shape) == shape0 for r in runs[1:]):
            return "cross_run", echo_times
        return "j_invariant", echo_times

    return "cross_run", echo_times


def extract_tr_from_header(header_info: dict | None, override_tr: float | None = None) -> float:
    """Extract repetition time (seconds) from a NIfTI header, honoring ``override_tr``."""
    if override_tr is not None:
        return float(override_tr)
    header = header_info.get("header") if isinstance(header_info, dict) else None
    if header is not None:
        try:
            zooms = header.get_zooms()
            if len(zooms) >= 4:
                tr = float(zooms[3])
                if math.isfinite(tr) and tr > 0.0:
                    if hasattr(header, "get_xyzt_units"):
                        _, t_unit = header.get_xyzt_units()
                        if t_unit == "msec":
                            tr /= 1000.0
                        elif t_unit == "usec":
                            tr /= 1e6
                    return tr
        except Exception:
            pass
    return 1.0


@dataclass
class RibbonProjectionResult:
    """Cortical-ribbon projection and tSNR diagnostics for one hemisphere."""

    hemi: str
    timeseries: np.ndarray  # (V, T) float32 denoised surface timeseries
    tsnr_raw: np.ndarray  # (V,) float32
    tsnr_denoised: np.ndarray  # (V,) float32
    median_tsnr_raw: float
    median_tsnr_denoised: float
    median_tsnr_gain: float
    n_cortex_vertices: int
    output_path: Path | None = None


def project_volume_to_ribbon(
    raw_4d: torch.Tensor,
    denoised_4d: torch.Tensor,
    affine: np.ndarray,
    surfaces: Sequence[RibbonSurfaces],
    *,
    depth_frac: float = 0.5,
    interp: str = "linear",
    out_prefix: str | Path | None = None,
    run_tag: str | None = None,
    tr: float = 1.0,
) -> list[RibbonProjectionResult]:
    """Project a 4D ``(T, Z, Y, X)`` denoised volume onto cortical ribbon surface(s).

    Computes cortical-ribbon tSNR (before vs after denoising) and optionally
    writes ``.func.gii`` surface timeseries when ``out_prefix`` is provided.
    """
    from fastfuncstuff.io.gifti import mesh_fingerprint, save_gifti_data
    from fastfuncstuff.surface.projection import depth_surfaces
    from fastfuncstuff.surface.sampling import VolumeSampler

    raw_np = raw_4d.detach().cpu().numpy().astype(np.float32, copy=False)
    den_np = denoised_4d.detach().cpu().numpy().astype(np.float32, copy=False)
    t_len = den_np.shape[0]
    aff = np.asarray(affine, dtype=np.float64)

    results: list[RibbonProjectionResult] = []
    for surf in surfaces:
        pts = depth_surfaces(
            surf.white, surf.pial, surf.faces, fractions=[depth_frac], equivolume=True
        )[0]
        if not np.all(np.isfinite(pts)):
            pts = (1.0 - depth_frac) * np.asarray(surf.white, np.float64) + depth_frac * np.asarray(
                surf.pial, np.float64
            )

        n_verts = pts.shape[0]
        raw_vt = np.empty((n_verts, t_len), dtype=np.float32)
        den_vt = np.empty((n_verts, t_len), dtype=np.float32)

        for t in range(t_len):
            raw_xyz = raw_np[t].transpose(2, 1, 0)
            den_xyz = den_np[t].transpose(2, 1, 0)
            raw_vt[:, t] = VolumeSampler(raw_xyz, aff, mode=interp)(pts)
            den_vt[:, t] = VolumeSampler(den_xyz, aff, mode=interp)(pts)

        raw_std = raw_vt.std(axis=1)
        den_std = den_vt.std(axis=1)
        tsnr_raw = np.where(
            raw_std > 1e-6, np.abs(raw_vt.mean(axis=1)) / np.maximum(raw_std, 1e-6), 0.0
        )
        tsnr_den = np.where(
            den_std > 1e-6, np.abs(den_vt.mean(axis=1)) / np.maximum(den_std, 1e-6), 0.0
        )

        cortex_mask = (
            np.asarray(surf.cortex, dtype=bool)
            if surf.cortex is not None
            else np.ones(n_verts, dtype=bool)
        )
        valid = cortex_mask & (raw_std > 1e-6) & (den_std > 1e-6)
        if valid.any():
            med_raw = float(np.median(tsnr_raw[valid]))
            med_den = float(np.median(tsnr_den[valid]))
            med_gain = float(np.median(tsnr_den[valid] / np.maximum(tsnr_raw[valid], 1e-6)))
        else:
            med_raw, med_den, med_gain = 0.0, 0.0, 1.0

        out_path: Path | None = None
        if out_prefix is not None:
            stem = str(out_prefix)
            if run_tag:
                out_path = Path(f"{stem}_{run_tag}.{surf.name}.func.gii")
            else:
                out_path = Path(f"{stem}.{surf.name}.func.gii")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            meta = {
                "mesh_fingerprint": mesh_fingerprint(surf.faces, surf.white.shape[0]),
                "hemisphere": surf.name,
                "depth_frac": f"{depth_frac:.4g}",
                "tr": f"{tr:.6g}",
            }
            save_gifti_data(out_path, den_vt, meta=meta, time_series=True)

        results.append(
            RibbonProjectionResult(
                hemi=surf.name,
                timeseries=den_vt,
                tsnr_raw=tsnr_raw.astype(np.float32),
                tsnr_denoised=tsnr_den.astype(np.float32),
                median_tsnr_raw=med_raw,
                median_tsnr_denoised=med_den,
                median_tsnr_gain=med_gain,
                n_cortex_vertices=int(cortex_mask.sum()),
                output_path=out_path,
            )
        )
    return results


def _compute_ar1_1d(y: torch.Tensor) -> torch.Tensor:
    """Lag-1 autocorrelation per voxel for ``y`` of shape ``(V, T)``."""
    yc = y - y.mean(dim=-1, keepdim=True)
    num = (yc[:, :-1] * yc[:, 1:]).sum(dim=-1)
    den = (yc[:, :-1].pow(2).sum(dim=-1) * yc[:, 1:].pow(2).sum(dim=-1)).sqrt().clamp_min(1e-12)
    return (num / den).clamp(-1.0, 1.0)


def estimate_temporal_gap(vol_4d: torch.Tensor, mask: torch.Tensor) -> int:
    """Auto-estimate temporal blind-spot gap ``delta_t >= 1`` from median AR(1)."""
    t_len = vol_4d.shape[0]
    if t_len < 8:
        return 1
    y = vol_4d.reshape(t_len, -1)[:, mask.reshape(-1)].T  # (V, T)
    ar1 = _compute_ar1_1d(y)
    med_abs = float(ar1.abs().median().item())
    if med_abs >= 0.70:
        gap = 3
    elif med_abs >= 0.45:
        gap = 2
    else:
        gap = 1
    return min(gap, max(1, (t_len // 4) - 1))


def _standardize_volume(
    vol_4d: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Standardize a 4D ``(T, Z, Y, X)`` volume per in-mask voxel.

    Returns ``(norm_vol, mean_3d, std_3d)`` where background voxels are zeroed.
    """
    m = mask.to(device=vol_4d.device)
    mean_3d = vol_4d.mean(dim=0)
    std_3d = vol_4d.std(dim=0)
    valid_stds = std_3d[m]
    fallback = float(valid_stds.median().item()) if valid_stds.numel() > 0 else 1.0
    if not math.isfinite(fallback) or fallback < 1e-6:
        fallback = 1.0
    safe_std = torch.where(std_3d > 1e-6, std_3d, torch.full_like(std_3d, fallback))
    norm = (vol_4d - mean_3d.unsqueeze(0)) / safe_std.unsqueeze(0)
    norm = torch.where(m.unsqueeze(0), norm, torch.zeros_like(norm))
    return norm, mean_3d, safe_std


def pca_baseline_denoise(
    vol_4d: torch.Tensor,
    mask: torch.Tensor,
    n_components: int | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Simple low-rank SVD/PCA denoiser used as an empirical referee baseline.

    Uses :mod:`fastfuncstuff.policy_linalg` so dense SVD follows device policy.
    """
    if device is None:
        device = vol_4d.device
    t_len, nz, ny, nx = vol_4d.shape
    mask_cpu = mask.cpu()
    flat_idx = mask_cpu.reshape(-1)
    y = vol_4d.detach().cpu().reshape(t_len, -1)[:, flat_idx]  # (T, V)
    mean_v = y.mean(dim=0, keepdim=True)
    yc = (y - mean_v).to(device)

    u, s, vh = plinalg.svd(yc, full_matrices=False)
    if n_components is None:
        # Gavish-Donoho optimal hard threshold proxy (median singular value)
        beta = min(yc.shape) / max(yc.shape)
        omega = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
        thresh = omega * float(s.median().item())
        k = int((s > thresh).sum().item())
        k = max(1, min(k, max(1, t_len // 3)))
    else:
        k = max(1, min(int(n_components), s.numel()))

    recon = (u[:, :k] * s[:k].unsqueeze(0)) @ vh[:k, :] + mean_v.to(device)
    out = torch.zeros((t_len, nz * ny * nx), dtype=torch.float32)
    out[:, flat_idx] = recon.detach().cpu().to(torch.float32)
    return out.reshape(t_len, nz, ny, nx)


# ---------------------------------------------------------------------------
# Diagnostics & Empirical LORO Referee
# ---------------------------------------------------------------------------


def _neighbor_spatial_corr(vol_4d: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean adjacent-voxel temporal correlation along Z, Y, X inside ``mask``."""
    t_len = vol_4d.shape[0]
    yc = vol_4d - vol_4d.mean(dim=0, keepdim=True)
    norm = yc.pow(2).sum(dim=0).sqrt().clamp_min(1e-12)
    yn = yc / norm.unsqueeze(0)

    corrs: list[torch.Tensor] = []
    for axis in (1, 2, 3):
        if vol_4d.shape[axis] < 2:
            continue
        sl_a = [slice(None)] * 4
        sl_b = [slice(None)] * 4
        sl_a[axis] = slice(0, -1)
        sl_b[axis] = slice(1, None)
        msl_a = sl_a[1:]
        msl_b = sl_b[1:]
        pair_mask = mask[tuple(msl_a)] & mask[tuple(msl_b)]
        if pair_mask.any():
            c = (yn[tuple(sl_a)] * yn[tuple(sl_b)]).sum(dim=0)[pair_mask]
            corrs.append(c)
    if not corrs or t_len < 2:
        return 0.0
    return float(torch.cat(corrs).mean().item())


def compute_blind_diagnostics(
    raw: torch.Tensor,
    denoised: torch.Tensor,
    mask: torch.Tensor,
    *,
    tr: float = 1.0,
    max_carpet_voxels: int = 250,
) -> BlindDiagnostics:
    """Compute tSNR, AR(1), spatial smoothness, PSD, and residual carpet diagnostics."""
    raw_c = raw.detach().cpu().to(torch.float32)
    den_c = denoised.detach().cpu().to(torch.float32)
    res_c = raw_c - den_c
    m = mask.detach().cpu().to(torch.bool)

    t_len = raw_c.shape[0]
    eps = 1e-6

    mean_raw = raw_c.mean(dim=0)
    std_raw = raw_c.std(dim=0).clamp_min(eps)
    tsnr_raw = torch.where(m, mean_raw.abs() / std_raw, torch.zeros_like(mean_raw))

    mean_den = den_c.mean(dim=0)
    std_den = den_c.std(dim=0).clamp_min(eps)
    tsnr_den = torch.where(m, mean_den.abs() / std_den, torch.zeros_like(mean_den))

    tsnr_gain = torch.where(m, tsnr_den / tsnr_raw.clamp_min(eps), torch.zeros_like(tsnr_raw))

    flat_m = m.reshape(-1)
    y_raw = raw_c.reshape(t_len, -1)[:, flat_m].T  # (V, T)
    y_den = den_c.reshape(t_len, -1)[:, flat_m].T
    y_res = res_c.reshape(t_len, -1)[:, flat_m].T

    ar1_raw = _compute_ar1_1d(y_raw)
    ar1_den = _compute_ar1_1d(y_den)
    ar1_res = _compute_ar1_1d(y_res)

    sp_raw = _neighbor_spatial_corr(raw_c, m)
    sp_den = _neighbor_spatial_corr(den_c, m)
    sp_res = _neighbor_spatial_corr(res_c, m)

    # PSD via rfft over demeaned in-brain voxels
    def _mean_psd(y: torch.Tensor) -> np.ndarray:
        yc = y - y.mean(dim=-1, keepdim=True)
        spec = torch.fft.rfft(yc, dim=-1)
        power = (spec.real.pow(2) + spec.imag.pow(2)) / max(1, t_len)
        return power.mean(dim=0).numpy()

    freqs_hz = torch.fft.rfftfreq(t_len, d=tr).numpy()
    psd_raw = _mean_psd(y_raw)
    psd_den = _mean_psd(y_den)
    psd_res = _mean_psd(y_res)

    # Exemplar voxel: highest denoised variance (most structured signal)
    den_var = y_den.var(dim=-1)
    exemplar_idx = int(torch.argmax(den_var).item()) if y_den.shape[0] > 0 else 0

    # Residual carpet plot (subsample evenly up to max_carpet_voxels, z-scored per voxel)
    n_vox = y_res.shape[0]
    if n_vox > max_carpet_voxels:
        idx = torch.linspace(0, n_vox - 1, steps=max_carpet_voxels).long()
        carpet_raw = y_res[idx]
    else:
        carpet_raw = y_res
    c_mean = carpet_raw.mean(dim=-1, keepdim=True)
    c_std = carpet_raw.std(dim=-1, keepdim=True).clamp_min(eps)
    carpet = ((carpet_raw - c_mean) / c_std).numpy()

    tsnr_raw_m = tsnr_raw[m]
    tsnr_den_m = tsnr_den[m]
    tsnr_gain_m = tsnr_gain[m]

    return BlindDiagnostics(
        tsnr_raw=tsnr_raw.numpy(),
        tsnr_denoised=tsnr_den.numpy(),
        tsnr_gain=tsnr_gain.numpy(),
        ar1_raw=ar1_raw.numpy(),
        ar1_denoised=ar1_den.numpy(),
        ar1_residual=ar1_res.numpy(),
        spatial_corr_raw=sp_raw,
        spatial_corr_denoised=sp_den,
        spatial_corr_residual=sp_res,
        freqs_hz=freqs_hz,
        psd_raw=psd_raw,
        psd_denoised=psd_den,
        psd_residual=psd_res,
        residual_carpet=carpet,
        exemplar_voxel_idx=exemplar_idx,
        exemplar_raw=y_raw[exemplar_idx].numpy(),
        exemplar_denoised=y_den[exemplar_idx].numpy(),
        exemplar_residual=y_res[exemplar_idx].numpy(),
        median_tsnr_raw=float(tsnr_raw_m.median().item()) if tsnr_raw_m.numel() else 0.0,
        median_tsnr_denoised=float(tsnr_den_m.median().item()) if tsnr_den_m.numel() else 0.0,
        median_tsnr_gain=float(tsnr_gain_m.median().item()) if tsnr_gain_m.numel() else 1.0,
        median_ar1_raw=float(ar1_raw.median().item()) if ar1_raw.numel() else 0.0,
        median_ar1_denoised=float(ar1_den.median().item()) if ar1_den.numel() else 0.0,
        median_ar1_residual=float(ar1_res.median().item()) if ar1_res.numel() else 0.0,
    )


def evaluate_loro_r2(
    raw_runs: list[torch.Tensor],
    denoised_runs: list[torch.Tensor],
    mask: torch.Tensor,
    *,
    design_per_run: list[torch.Tensor] | torch.Tensor | None = None,
    pca_runs: list[torch.Tensor] | None = None,
    polort: int = 2,
    val_run: int | None = None,
    device: torch.device | None = None,
) -> LoroEvaluation:
    """Empirical LORO / held-out R² referee comparing Raw vs Blind vs PCA baseline.

    Follows the zero-leakage protocol of :mod:`fastfuncstuff.denoise.heldout`:
    - Nuisance (Legendre polynomials via :func:`legendre_polynomials`) is
      projected out **fold-locally** per run via
      :func:`project_out_nuisance_per_run`.
    - Held-out test runs are ALWAYS scored against the **raw** (un-denoised,
      drift-projected) held-out data so every arm shares the exact same
      denominator ``SS_tot``.
    - If ``design_per_run`` is provided, OLS betas are fit on the training runs
      and evaluated on the held-out run(s). Otherwise, repeated-run template
      prediction (mean of training runs predicting the raw held-out run) is used.
    """
    n_runs = len(raw_runs)
    if n_runs < 2:
        raise ValueError("evaluate_loro_r2 requires at least 2 runs")
    if device is None:
        device = torch.device("cpu")

    m = mask.detach().cpu().to(torch.bool).reshape(-1)

    def _extract_runs(runs: list[torch.Tensor]) -> list[torch.Tensor]:
        # List of (V, T_r) on CPU float32
        return [r.detach().cpu().to(torch.float32).reshape(r.shape[0], -1)[:, m].T for r in runs]

    raw_v = _extract_runs(raw_runs)
    den_v = _extract_runs(denoised_runs)
    pca_v = _extract_runs(pca_runs) if pca_runs is not None else None

    designs: list[torch.Tensor] | None = None
    if design_per_run is not None:
        if isinstance(design_per_run, torch.Tensor):
            designs = [design_per_run.detach().cpu().to(torch.float32) for _ in range(n_runs)]
        else:
            designs = [d.detach().cpu().to(torch.float32) for d in design_per_run]

    # Fold-local Legendre polynomial nuisance per run
    nuisance_per_run = [
        torch.from_numpy(
            legendre_polynomials(raw_runs[r].shape[0], max(0, polort), normalize=False)
        ).to(torch.float32)
        for r in range(n_runs)
    ]

    # Project each run fold-locally once (identical across folds since per-run)
    def _proj_single(y_vt: torch.Tensor, x_tc: torch.Tensor | None, nuis: torch.Tensor):
        dummy_x = x_tc if x_tc is not None else torch.zeros((y_vt.shape[1], 1), dtype=torch.float32)
        yp, xp = project_out_nuisance_per_run(
            data=y_vt,
            design=dummy_x,
            nuisance_per_run=[nuis],
            run_starts=[0],
            device=device,
        )
        return yp.cpu(), (xp.cpu() if x_tc is not None else None)

    raw_proj: list[torch.Tensor] = []
    den_proj: list[torch.Tensor] = []
    pca_proj: list[torch.Tensor] | None = [] if pca_v is not None else None
    des_proj: list[torch.Tensor] | None = [] if designs is not None else None

    for r in range(n_runs):
        x_r = designs[r] if designs is not None else None
        rp, xp = _proj_single(raw_v[r], x_r, nuisance_per_run[r])
        dp, _ = _proj_single(den_v[r], None, nuisance_per_run[r])
        raw_proj.append(rp)
        den_proj.append(dp)
        if pca_v is not None and pca_proj is not None:
            pp, _ = _proj_single(pca_v[r], None, nuisance_per_run[r])
            pca_proj.append(pp)
        if des_proj is not None and xp is not None:
            des_proj.append(xp)

    # If a specific val_run was held out from training, score on that run;
    # otherwise score full LORO across all runs.
    eval_folds = [val_run] if val_run is not None else list(range(n_runs))

    def _score_arm(train_source: list[torch.Tensor]) -> np.ndarray:
        n_v = raw_proj[0].shape[0]
        ss_res = torch.zeros(n_v, dtype=torch.float64)
        ss_tot = torch.zeros(n_v, dtype=torch.float64)
        for test_r in eval_folds:
            train_ids = [r for r in range(n_runs) if r != test_r]
            y_test = raw_proj[test_r].to(torch.float64)  # ALWAYS raw held-out target!
            if des_proj is not None:
                x_tr = torch.cat([des_proj[r] for r in train_ids], dim=0).to(device)
                y_tr = torch.cat([train_source[r] for r in train_ids], dim=1).to(device)
                # Solve OLS via policy_linalg lstsq (handles rank-deficiency cleanly)
                betas = plinalg.lstsq(x_tr, y_tr.T).solution  # (C, V)
                y_hat = (des_proj[test_r].to(device) @ betas).T.cpu().to(torch.float64)
            else:
                # Repeated-run template prediction: mean of training runs predicts held-out run
                y_hat = torch.stack([train_source[r] for r in train_ids], dim=0).mean(dim=0)
                y_hat = y_hat.to(torch.float64)
            ss_res += (y_test - y_hat).pow(2).sum(dim=1)
            ss_tot += y_test.pow(2).sum(dim=1)
        r2 = 1.0 - ss_res / ss_tot.clamp_min(1e-12)
        return r2.clamp(-1.0, 1.0).to(torch.float32).numpy()

    r2_raw = _score_arm(raw_proj)
    r2_blind = _score_arm(den_proj)
    r2_pca = _score_arm(pca_proj) if pca_proj is not None else None
    delta_blind = r2_blind - r2_raw
    delta_pca = (r2_pca - r2_raw) if r2_pca is not None else None

    return LoroEvaluation(
        r2_raw=r2_raw,
        r2_blind=r2_blind,
        r2_pca=r2_pca,
        delta_r2_blind=delta_blind,
        delta_r2_pca=delta_pca,
        median_r2_raw=float(np.median(r2_raw)) if r2_raw.size else 0.0,
        median_r2_blind=float(np.median(r2_blind)) if r2_blind.size else 0.0,
        median_r2_pca=float(np.median(r2_pca)) if (r2_pca is not None and r2_pca.size) else None,
        median_delta_r2=float(np.median(delta_blind)) if delta_blind.size else 0.0,
        pct_voxels_improved=float(100.0 * np.mean(delta_blind > 0.0)) if delta_blind.size else 0.0,
        used_design=des_proj is not None,
        val_run=val_run,
    )


# ---------------------------------------------------------------------------
# Training & chunked inference engine
# ---------------------------------------------------------------------------


def _prepare_voxel_features(
    norm_vol: torch.Tensor,
    mask: torch.Tensor,
    use_spatial: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract ``(V, 1, T)`` voxel series and optional ``(V, 3, T)`` hollow spatial features."""
    t_len = norm_vol.shape[0]
    flat_idx = mask.reshape(-1)
    x_vox = norm_vol.reshape(t_len, -1)[:, flat_idx].T.unsqueeze(1).contiguous()
    if not use_spatial:
        return x_vox, None
    sp_vol = extract_hollow_spatial_features(norm_vol, mask)  # (T, 3, Z, Y, X)
    x_sp = sp_vol.reshape(t_len, 3, -1)[:, :, flat_idx].permute(2, 1, 0).contiguous()
    return x_vox, x_sp


def _choose_chunk_size(
    n_voxels: int,
    n_timepoints: int,
    hidden_channels: int,
    n_blocks: int,
    device: torch.device,
    override: int | None,
) -> int:
    """Use ``fastfuncstuff.memory.estimate_chunk_size`` to size voxel mini-batches/chunks."""
    if override is not None:
        return max(1, min(int(override), n_voxels))
    est = estimate_chunk_size(
        n_voxels=n_voxels,
        n_timepoints=n_timepoints,
        n_regressors=hidden_channels,
        device=device,
        bytes_per_item=bytes_per_voxel_blindspot(n_timepoints, hidden_channels, n_blocks),
        min_chunk_size=min(256, n_voxels),
        max_chunk_size=min(4096, n_voxels),
    )
    return max(1, min(est, n_voxels))


def _resolve_amp(use_amp: bool | None, device: torch.device) -> bool:
    """Resolve whether CUDA bfloat16 autocast should be enabled."""
    if device.type != "cuda":
        return False
    if use_amp is False:
        return False
    return bool(torch.cuda.is_bf16_supported())


def _amp_context(enabled: bool) -> contextlib.AbstractContextManager[object]:
    """Return a CUDA bfloat16 autocast context when enabled, else a no-op."""
    if enabled:
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@contextlib.contextmanager
def _cuda_tf32_context(device: torch.device) -> Generator[None]:
    """Enable TF32 matmul/cuDNN locally on CUDA and restore previous settings."""
    if device.type != "cuda":
        yield
        return
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _maybe_compile_model(
    model: BlindSpot4DNet,
    *,
    use_compile: bool | None,
    n_voxels: int,
    epochs: int,
    device: torch.device,
) -> Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]:
    """Optionally compile ``model`` with ``torch.compile`` on real workloads."""
    if use_compile is False:
        return model
    should_compile = (
        True
        if use_compile is True
        else (device.type == "cuda" and n_voxels >= 2048 and epochs >= 10)
    )
    if not should_compile or not hasattr(torch, "compile"):
        return model
    try:
        return torch.compile(model)
    except Exception:
        return model


def _train_model_on_pairs(
    model: BlindSpot4DNet,
    train_pairs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]],
    val_pairs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]],
    *,
    config: BlindDenoiseConfig,
    device: torch.device,
) -> tuple[list[float], list[float], int]:
    """Train ``model`` on ``(x_vox, x_sp, y_target)`` pairs with AdamW + cosine + early stop."""
    model.to(device)
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.lr,
                weight_decay=config.weight_decay,
                fused=True,
            )
        except (RuntimeError, TypeError):
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config.lr, weight_decay=config.weight_decay
            )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.epochs), eta_min=config.lr * 0.05
    )

    n_vox_ref = train_pairs[0][0].shape[0]
    t_len = train_pairs[0][0].shape[-1]
    batch_size = _choose_chunk_size(
        n_voxels=n_vox_ref,
        n_timepoints=t_len,
        hidden_channels=config.hidden_channels,
        n_blocks=config.n_temporal_blocks,
        device=device,
        override=config.batch_voxels,
    )

    amp_enabled = _resolve_amp(config.use_amp, device)
    run_model = _maybe_compile_model(
        model,
        use_compile=config.use_compile,
        n_voxels=n_vox_ref,
        epochs=config.epochs,
        device=device,
    )
    compiled_checked = run_model is model

    def _forward_model(xb: torch.Tensor, sb: torch.Tensor | None) -> torch.Tensor:
        nonlocal run_model, compiled_checked
        if not compiled_checked:
            try:
                out = run_model(xb, sb)
            except Exception:
                run_model = model
                out = model(xb, sb)
            compiled_checked = True
            return out
        return run_model(xb, sb)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(config.seed)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    pbar = tqdm(
        range(config.epochs),
        desc=f"blind_denoise ({config.mode})",
        leave=True,
        disable=(not config.verbose) or config.epochs <= 5,
    )
    with _cuda_tf32_context(device):
        for epoch in pbar:
            model.train()
            tr_sum = torch.zeros((), device=device, dtype=torch.float32)
            tr_count = 0

            for x_vox, x_sp, y_tgt in train_pairs:
                n_v = x_vox.shape[0]
                perm = torch.randperm(n_v, generator=gen)
                for start in range(0, n_v, batch_size):
                    idx = perm[start : start + batch_size]
                    xb = x_vox[idx].to(device, non_blocking=True)
                    sb = x_sp[idx].to(device, non_blocking=True) if x_sp is not None else None
                    yb = y_tgt[idx].to(device, non_blocking=True)

                    optimizer.zero_grad(set_to_none=True)
                    with _amp_context(amp_enabled):
                        pred = _forward_model(xb, sb)
                    loss = F.mse_loss(pred.float(), yb.float())
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()

                    bs = xb.shape[0]
                    tr_sum.add_(loss.detach(), alpha=bs)
                    tr_count += bs

            scheduler.step()
            tr_loss = float(tr_sum.item()) / max(1, tr_count)
            train_losses.append(tr_loss)

            # Validation pass
            model.eval()
            val_sum = torch.zeros((), device=device, dtype=torch.float32)
            val_count = 0
            with torch.no_grad():
                for x_vox, x_sp, y_tgt in val_pairs:
                    n_v = x_vox.shape[0]
                    for start in range(0, n_v, batch_size):
                        xb = x_vox[start : start + batch_size].to(device, non_blocking=True)
                        sb = (
                            x_sp[start : start + batch_size].to(device, non_blocking=True)
                            if x_sp is not None
                            else None
                        )
                        yb = y_tgt[start : start + batch_size].to(device, non_blocking=True)
                        with _amp_context(amp_enabled):
                            pred = _forward_model(xb, sb)
                        loss = F.mse_loss(pred.float(), yb.float())
                        bs = xb.shape[0]
                        val_sum.add_(loss.detach(), alpha=bs)
                        val_count += bs

            val_loss = float(val_sum.item()) / max(1, val_count)
            val_losses.append(val_loss)

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

            pbar.set_postfix(train=f"{tr_loss:.4f}", val=f"{val_loss:.4f}", best=best_epoch)
            if no_improve >= config.patience:
                break

    model.load_state_dict(best_state)
    return train_losses, val_losses, best_epoch


@torch.no_grad()
def _infer_volume_chunked(
    model: BlindSpot4DNet,
    norm_vol: torch.Tensor,
    mean_3d: torch.Tensor,
    std_3d: torch.Tensor,
    mask: torch.Tensor,
    *,
    config: BlindDenoiseConfig,
    device: torch.device,
) -> torch.Tensor:
    """Run memory-chunked inference on a normalized 4D volume and restore scale."""
    model.eval()
    t_len, nz, ny, nx = norm_vol.shape
    x_vox, x_sp = _prepare_voxel_features(norm_vol, mask, use_spatial=model.use_spatial)
    n_v = x_vox.shape[0]
    chunk_size = _choose_chunk_size(
        n_voxels=n_v,
        n_timepoints=t_len,
        hidden_channels=config.hidden_channels,
        n_blocks=config.n_temporal_blocks,
        device=device,
        override=config.batch_voxels,
    )
    amp_enabled = _resolve_amp(config.use_amp, device)

    preds = torch.empty((n_v, t_len), dtype=torch.float32)
    with _cuda_tf32_context(device):
        for start in range(0, n_v, chunk_size):
            end = min(start + chunk_size, n_v)
            xb = x_vox[start:end].to(device, non_blocking=True)
            sb = x_sp[start:end].to(device, non_blocking=True) if x_sp is not None else None
            with _amp_context(amp_enabled):
                pred = model(xb, sb)
            preds[start:end] = pred.squeeze(1).float().cpu()

    flat_idx = mask.reshape(-1)
    out = torch.zeros((t_len, nz * ny * nx), dtype=torch.float32)
    out[:, flat_idx] = preds.T
    out_4d = out.reshape(t_len, nz, ny, nx)
    # Restore per-voxel mean and std inside mask
    restored = out_4d * std_3d.unsqueeze(0) + mean_3d.unsqueeze(0)
    return torch.where(mask.unsqueeze(0), restored, torch.zeros_like(restored))


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_blind_denoise(
    runs: torch.Tensor | list[torch.Tensor],
    *,
    mask: torch.Tensor | None = None,
    config: BlindDenoiseConfig | None = None,
    design_per_run: list[torch.Tensor] | torch.Tensor | None = None,
    device: torch.device | None = None,
) -> BlindDenoiseResult:
    """Run subject-specific self-supervised blind 4D fMRI denoising.

    Parameters
    ----------
    runs : torch.Tensor or list of torch.Tensor
        One or more 4D volumes of shape ``(T, Z, Y, X)``.
    mask : torch.Tensor, optional
        3D boolean/numeric brain mask ``(Z, Y, X)``. Auto-inferred if omitted.
    config : BlindDenoiseConfig, optional
        Algorithm configuration.
    design_per_run : torch.Tensor or list of torch.Tensor, optional
        Optional task design matrix ``(T, C)`` (or list per run) used solely by
        the empirical LORO referee to verify out-of-sample prediction gains.
    device : torch.device, optional
        Compute device. Defaults to :func:`fastfuncstuff.utils.get_device`.
    """
    cfg = config or BlindDenoiseConfig()
    if device is None:
        device = get_device()

    run_list = [runs] if isinstance(runs, torch.Tensor) else list(runs)
    if len(run_list) == 0:
        raise ValueError("runs must contain at least one 4D tensor")
    for idx, r in enumerate(run_list):
        if r.ndim != 4:
            raise ValueError(f"Run {idx} must be 4D (T, Z, Y, X), got shape {tuple(r.shape)}")
        if r.shape[1:] != run_list[0].shape[1:]:
            raise ValueError(
                f"Spatial shape mismatch: run 0 has {run_list[0].shape[1:]}, "
                f"run {idx} has {r.shape[1:]}"
            )

    # Keep master copies on CPU float32 and stream chunks to compute device
    raw_cpu = [r.detach().cpu().to(torch.float32) for r in run_list]
    n_runs = len(raw_cpu)

    # Resolve mode
    if cfg.mode == "auto":
        t0 = raw_cpu[0].shape[0]
        if n_runs >= 2 and all(r.shape[0] == t0 for r in raw_cpu[1:]):
            mode_used: str = "cross_run"
        else:
            mode_used = "j_invariant"
    else:
        mode_used = cfg.mode

    if mode_used in ("cross_run", "cross_echo") and n_runs < 2:
        raise ValueError(f"Mode '{mode_used}' requires at least 2 input volumes, got {n_runs}")
    if mode_used in ("cross_run", "cross_echo"):
        t0 = raw_cpu[0].shape[0]
        if any(r.shape[0] != t0 for r in raw_cpu):
            raise ValueError(f"Mode '{mode_used}' requires all inputs to have the same T ({t0})")

    # Build/normalize mask on CPU
    if mask is None:
        mask_fn = auto_brain_mask if cfg.use_automask else infer_brain_mask
        mask_bool = mask_fn(raw_cpu[0])
        for r in raw_cpu[1:]:
            mask_bool = mask_bool | mask_fn(r)
    else:
        mask_bool = mask.detach().cpu().to(torch.bool)
        if mask_bool.shape != raw_cpu[0].shape[1:]:
            raise ValueError(
                f"Mask shape {tuple(mask_bool.shape)} does not match volume spatial shape "
                f"{tuple(raw_cpu[0].shape[1:])}"
            )
        if not mask_bool.any():
            raise ValueError("Mask contains zero active voxels")

    # Standardize each run/echo independently on CPU
    norm_runs: list[torch.Tensor] = []
    means: list[torch.Tensor] = []
    stds: list[torch.Tensor] = []
    for r in raw_cpu:
        nv, mu, sd = _standardize_volume(r, mask_bool)
        norm_runs.append(nv)
        means.append(mu)
        stds.append(sd)

    # Determine temporal gap
    if mode_used == "j_invariant":
        if cfg.temporal_gap == "auto":
            gap_used = estimate_temporal_gap(norm_runs[0], mask_bool)
        else:
            gap_used = int(cfg.temporal_gap)
    else:
        gap_used = 0

    torch.manual_seed(cfg.seed)
    blind_spot = mode_used == "j_invariant"
    model = BlindSpot4DNet(
        blind_spot=blind_spot,
        temporal_gap=gap_used,
        use_spatial=cfg.spatial_blind,
        spatial_temporal_gap=cfg.spatial_temporal_gap,
        hidden_channels=cfg.hidden_channels,
        n_temporal_blocks=cfg.n_temporal_blocks,
    )

    # Extract per-run voxel + hollow spatial features on CPU
    run_feats = [
        _prepare_voxel_features(nv, mask_bool, use_spatial=cfg.spatial_blind) for nv in norm_runs
    ]
    n_voxels = run_feats[0][0].shape[0]

    # Helper for reproducible voxel train/val split
    def _voxel_split() -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator(device="cpu")
        g.manual_seed(cfg.seed)
        perm = torch.randperm(n_voxels, generator=g)
        n_val = max(1, min(n_voxels - 1, int(round(n_voxels * cfg.val_voxel_frac))))
        if n_voxels < 2:
            return perm, perm
        return perm[n_val:], perm[:n_val]

    train_pairs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = []
    val_pairs: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]] = []
    val_run_used: int | None = None

    if mode_used == "j_invariant":
        tr_idx, va_idx = _voxel_split()
        for xv, xsp in run_feats:
            train_pairs.append((xv[tr_idx], xsp[tr_idx] if xsp is not None else None, xv[tr_idx]))
            val_pairs.append((xv[va_idx], xsp[va_idx] if xsp is not None else None, xv[va_idx]))

    elif mode_used == "cross_run":
        if n_runs >= 3:
            val_run_used = (n_runs - 1) if cfg.val_run is None else (cfg.val_run % n_runs)
            train_ids = [r for r in range(n_runs) if r != val_run_used]
            # Strict held-out run: val_run_used NEVER appears in train_pairs!
            for ra in train_ids:
                xa, spa = run_feats[ra]
                for rb in train_ids:
                    if ra == rb:
                        continue
                    xb, _ = run_feats[rb]
                    train_pairs.append((xa, spa, xb))
            x_val_tgt, _ = run_feats[val_run_used]
            for ra in train_ids:
                xa, spa = run_feats[ra]
                val_pairs.append((xa, spa, x_val_tgt))
        else:
            # R == 2: voxel-level held-out split so early stopping never leaks
            tr_idx, va_idx = _voxel_split()
            for ra, rb in ((0, 1), (1, 0)):
                xa, spa = run_feats[ra]
                xb, _ = run_feats[rb]
                train_pairs.append(
                    (xa[tr_idx], spa[tr_idx] if spa is not None else None, xb[tr_idx])
                )
                val_pairs.append((xa[va_idx], spa[va_idx] if spa is not None else None, xb[va_idx]))

    elif mode_used == "cross_echo":
        tr_idx, va_idx = _voxel_split()
        for ea in range(n_runs):
            xa, spa = run_feats[ea]
            for eb in range(n_runs):
                if ea == eb:
                    continue
                xb, _ = run_feats[eb]
                train_pairs.append(
                    (xa[tr_idx], spa[tr_idx] if spa is not None else None, xb[tr_idx])
                )
                val_pairs.append((xa[va_idx], spa[va_idx] if spa is not None else None, xb[va_idx]))

    else:
        raise ValueError(f"Unknown mode: {mode_used!r}")

    train_losses, val_losses, best_epoch = _train_model_on_pairs(
        model,
        train_pairs,
        val_pairs,
        config=cfg,
        device=device,
    )

    # Chunked inference on every run/echo
    denoised_runs: list[torch.Tensor] = []
    residuals: list[torch.Tensor] = []
    for idx in range(n_runs):
        den = _infer_volume_chunked(
            model,
            norm_runs[idx],
            means[idx],
            stds[idx],
            mask_bool,
            config=cfg,
            device=device,
        )
        denoised_runs.append(den)
        residuals.append(raw_cpu[idx] - den)

    # Diagnostics on primary/held-out run
    diag_idx = val_run_used if val_run_used is not None else 0
    diagnostics = compute_blind_diagnostics(
        raw_cpu[diag_idx],
        denoised_runs[diag_idx],
        mask_bool,
        tr=cfg.tr,
    )

    # Empirical LORO referee when >= 2 runs (cross_run or multi-run j_invariant)
    loro: LoroEvaluation | None = None
    if n_runs >= 2 and mode_used != "cross_echo":
        pca_runs = [
            pca_baseline_denoise(
                r, mask_bool, n_components=cfg.pca_baseline_components, device=device
            )
            for r in raw_cpu
        ]
        loro = evaluate_loro_r2(
            raw_cpu,
            denoised_runs,
            mask_bool,
            design_per_run=design_per_run,
            pca_runs=pca_runs,
            polort=cfg.polort,
            val_run=val_run_used,
            device=device,
        )

    return BlindDenoiseResult(
        denoised_runs=denoised_runs,
        residuals=residuals,
        mask=mask_bool,
        mode_used=mode_used,
        temporal_gap_used=gap_used,
        spatial_blind_used=cfg.spatial_blind,
        val_run_used=val_run_used,
        train_losses=train_losses,
        val_losses=val_losses,
        best_epoch=best_epoch,
        diagnostics=diagnostics,
        loro=loro,
    )


# ---------------------------------------------------------------------------
# Synthetic 4D generator (for -demo and reproducible validation)
# ---------------------------------------------------------------------------


def make_synthetic_fmri_4d(
    *,
    shape: tuple[int, int, int, int] = (64, 6, 8, 8),
    n_runs: int = 1,
    snr: float = 0.8,
    ar1_rho: float = 0.45,
    baseline: float = 1000.0,
    signal_amp: float = 25.0,
    echo_scales: list[float] | None = None,
    seed: int = 0,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate synthetic 4D fMRI run(s) with nonlinear spatiotemporal BOLD + AR(1)/white noise.

    Returns ``(noisy_runs, clean_signal_4d, mask_3d, design_matrix_tc)``.
    """
    t_len, nz, ny, nx = shape
    rng = np.random.default_rng(seed)

    # Smooth 3D spatial brain mask (ellipsoid inside volume)
    zz, yy, xx = np.meshgrid(
        np.linspace(-1, 1, nz),
        np.linspace(-1, 1, ny),
        np.linspace(-1, 1, nx),
        indexing="ij",
    )
    mask_np = (zz**2 + yy**2 + xx**2) <= 0.95
    if mask_np.sum() < 16:
        mask_np = np.ones((nz, ny, nx), dtype=bool)

    # 2 task-like hemodynamic/nonlinear temporal basis functions
    t = np.linspace(0.0, 1.0, t_len, dtype=np.float32)
    s1 = np.sin(2.0 * np.pi * 3.0 * t) + 0.35 * np.tanh(2.5 * np.cos(2.0 * np.pi * 6.0 * t))
    s2 = np.cos(2.0 * np.pi * 2.0 * t) + 0.30 * np.sin(2.0 * np.pi * 5.0 * t) ** 2
    s1 = (s1 - s1.mean()) / (s1.std() + 1e-8)
    s2 = (s2 - s2.mean()) / (s2.std() + 1e-8)
    design = np.stack([s1, s2], axis=1).astype(np.float32)  # (T, 2)

    # Smooth spatial weights for the two networks
    w1 = np.exp(-1.5 * ((zz - 0.25) ** 2 + (yy + 0.2) ** 2 + (xx - 0.15) ** 2))
    w2 = np.exp(-1.5 * ((zz + 0.25) ** 2 + (yy - 0.25) ** 2 + (xx + 0.2) ** 2))
    clean = (
        baseline
        + signal_amp
        * (
            s1[:, None, None, None] * w1[None, :, :, :]
            + s2[:, None, None, None] * w2[None, :, :, :]
        )
    ).astype(np.float32)
    clean[:, ~mask_np] = 0.0

    sig_std = float(clean[:, mask_np].std())
    noise_std = sig_std / max(snr, 1e-3)

    n_out = len(echo_scales) if echo_scales is not None else n_runs
    noisy_runs: list[torch.Tensor] = []
    for r in range(n_out):
        scale = echo_scales[r] if echo_scales is not None else 1.0
        # AR(1) colored noise + white thermal noise
        eps_white = rng.standard_normal(shape).astype(np.float32)
        eps_ar = np.zeros(shape, dtype=np.float32)
        ar_innov = rng.standard_normal(shape).astype(np.float32) * math.sqrt(
            max(1e-6, 1.0 - ar1_rho**2)
        )
        eps_ar[0] = ar_innov[0]
        for ti in range(1, t_len):
            eps_ar[ti] = ar1_rho * eps_ar[ti - 1] + ar_innov[ti]
        noise = noise_std * (0.6 * eps_white + 0.4 * eps_ar)
        vol = clean * scale + noise
        vol[:, ~mask_np] = 0.0
        noisy_runs.append(torch.from_numpy(vol.astype(np.float32)))

    return (
        noisy_runs,
        torch.from_numpy(clean),
        torch.from_numpy(mask_np),
        torch.from_numpy(design),
    )


__all__ = [
    "BlindDenoiseConfig",
    "BlindDenoiseResult",
    "BlindDiagnostics",
    "BlindMode",
    "BlindSpot4DNet",
    "LoroEvaluation",
    "RibbonProjectionResult",
    "SpatiotemporalResNet",
    "auto_brain_mask",
    "compute_blind_diagnostics",
    "detect_bids_echo_times",
    "estimate_temporal_gap",
    "evaluate_loro_r2",
    "extract_hollow_spatial_features",
    "extract_tr_from_header",
    "infer_brain_mask",
    "make_synthetic_fmri_4d",
    "pca_baseline_denoise",
    "project_volume_to_ribbon",
    "resolve_auto_mode",
    "run_blind_denoise",
]
