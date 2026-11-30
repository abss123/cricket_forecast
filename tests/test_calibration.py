"""DLS-form fit recovers its parameters; CORP decomposition adds up and flags a shifted forecast."""

from __future__ import annotations

import numpy as np
from scipy import stats

from src.experiments.calibration import corp, dls_z, fit_dls
from src.rps import THRESHOLDS


def test_fit_dls_recovers_parameters():
    rng = np.random.default_rng(0)
    F = np.r_[1.0, 1 - np.arange(1, 10) / 11, 0.0]
    u, w = rng.choice([30, 60, 84, 120], 4000), rng.integers(0, 10, 4000)
    r = dls_z(u, w, 220.0, 0.008, F) + rng.normal(0, 5, 4000)
    z0, b, F_hat = fit_dls(u, w, r)
    assert abs(z0 / 220 - 1) < 0.05 and abs(b / 0.008 - 1) < 0.05
    assert np.abs(F_hat - F).max() < 0.05
    assert np.all(dls_z(u, np.full_like(w, 10), z0, b, F_hat) == 0)


def test_corp_identity_and_miscalibration():
    rng = np.random.default_rng(1)
    mu = rng.normal(150, 20, 1500)
    y = np.round(rng.normal(mu, 20))

    def cdf(shift):
        return stats.norm.cdf((THRESHOLDS[None, :] + 0.5 - mu[:, None] - shift) / 20)

    rps, mcb, dsc, unc = corp(cdf(0), y)
    assert np.isclose(rps, mcb - dsc + unc) and mcb >= 0 and dsc > 0
    assert mcb < 0.2 * corp(cdf(15), y)[1]
