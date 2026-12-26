"""The final REML fit in float32 keeps the digits a large baseline would cost it."""

import pytest
import torch
from torch.testing import assert_close

from fastfuncstuff.glm.arma import fit_glm_arma11


class TestBaselineDoesNotCostDigits:
    """A task effect of 1 on a mean of 800 lost 0.3% of t to float32 sums (ds004645, 2,247
    volumes); 3dREMLfit, in float64, lost nothing."""

    @pytest.mark.parametrize("use_qr", [False, True])
    def test_t_and_beta_match_float64(self, use_qr):
        g = torch.Generator().manual_seed(0)
        n, v = 1200, 24
        t = torch.linspace(-1, 1, n, dtype=torch.float64)
        block = ((torch.arange(n) // 60) % 2).double()
        x = torch.stack([torch.ones(n, dtype=torch.float64), t, 1.5 * t**2 - 0.5, block], 1)
        e = torch.randn(v, n, generator=g, dtype=torch.float64) * 15
        for k in range(1, n):
            e[:, k] += 0.6 * e[:, k - 1]
        y = 800 + 40 * t + 2.0 * block + e
        kw = {"tr": 1.0, "device": torch.device("cpu"), "verbose": False, "use_qr": use_qr}
        ab = torch.tensor([[0.6, 0.0]]).expand(v, 2)
        lo = fit_glm_arma11(y.float(), x.float(), precomputed_arma_params=ab, **kw)
        hi = fit_glm_arma11(y, x, precomputed_arma_params=ab.double(), use_double=True, **kw)
        for name in ("betas", "tstats"):
            a, b = getattr(lo, name).double(), getattr(hi, name).double()
            assert_close(a[:, 3], b[:, 3], rtol=2e-4, atol=2e-4)
            assert_close(a[:, 0], b[:, 0], rtol=1e-5, atol=1e-3)
