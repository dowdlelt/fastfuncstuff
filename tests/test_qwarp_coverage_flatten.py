"""qwarp -coverage and -flatten: two ways an EPI made it bend tissue that had not moved."""

import pytest
import torch

from fastfuncstuff.processing.warp import QwarpConfig, _drop_empty_bloks, qwarp
from fastfuncstuff.processing.weight import _gaussian_smooth_3d, flatten_brightness
from fastfuncstuff.synth.acquire import bias_field
from tests.test_synth import _parent

CPU = torch.device("cpu")


def _pair():
    par = _parent()
    g = torch.Generator().manual_seed(0)
    # an EPI: tissue contrast weak next to its mean, and a background that is never zero
    img = (
        (0.6 + 0.4 * par.image) * par.mask + 0.02 * torch.rand(par.image.shape, generator=g) + 0.01
    )
    return img, par


def _moved(base, source, mask, **kw) -> tuple[float, torch.Tensor]:
    out, *d = qwarp(base, source, config=QwarpConfig(minpatch=13, **kw), device=CPU, pad=False)
    return float(torch.stack(d).norm(dim=0)[mask].mean()), out


def test_missing_slices_no_longer_pull_tissue_and_stay_missing_in_the_output():
    img, par = _pair()
    src = img.clone()
    src[:14] = 0
    off, _ = _moved(img, src, par.mask)
    on, out = _moved(img, src, par.mask, coverage=True)
    assert off > 0.3 and on < 0.1 * off
    assert float(out[:10].abs().max()) < 0.05  # the base was not pasted into the result


def test_a_smooth_brightness_difference_is_not_read_as_shape():
    img, par = _pair()
    src = img * bias_field(par.grid, 0.5, 1, CPU)
    off, _ = _moved(img, src, par.mask)
    on, out = _moved(img, src, par.mask, flatten_sigma=(5.0, 5.0, 5.0))
    assert off > 0.2 and on < 0.6 * off
    assert float(out[par.mask].mean()) == pytest.approx(float(src[par.mask].mean()), rel=0.05)


def test_flatten_removes_a_bias_and_uses_mm_per_axis():
    img, par = _pair()
    bias = bias_field(par.grid, 0.5, 1, CPU)
    a, b = (flatten_brightness(v, 9.0, (1.5, 1.5, 1.5)) for v in (img, img * bias))
    m = par.mask
    assert float((b / a)[m].std()) < 0.4 * float(bias[m].std())
    spike = torch.zeros(21, 21, 21)
    spike[10, 10, 10] = 1
    s = _gaussian_smooth_3d(spike, (0.0, 1.0, 3.0))
    assert s[9, 10, 10] == 0 and 0 < s[10, 13, 10] < s[10, 10, 13]


def test_coverage_changes_nothing_when_nothing_is_missing():
    """The work grid's own padding was once counted as missing, which cost accuracy on
    complete images."""
    img, par = _pair()
    src = torch.roll(img, 1, 2)
    a, b = (
        qwarp(img, src, config=QwarpConfig(minpatch=13, coverage=c), device=CPU)
        for c in (False, True)
    )
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-6)


def test_a_blok_with_a_few_data_voxels_is_ignored():
    """3 data voxels in a blok of 614 stopped a whole -coverage -lpa fit from moving."""
    index = torch.tensor([0] * 100 + [1] * 100 + [-1] * 5)
    base = torch.zeros(205)
    base[:3] = 1  # blok 0: 3% data
    base[100:160] = 1  # blok 1: 60% data
    out = _drop_empty_bloks(index, 2, base)
    assert (out[:100] == -1).all() and (out[100:200] == 1).all() and (out[200:] == -1).all()
