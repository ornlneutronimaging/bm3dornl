"""Check the scoring formulas used by the multiscale threshold study."""

import numpy as np

from benchmarks.multiscale_threshold import THRESHOLDS, scores, stripe_sites, summarize


def test_shared_noise_and_detail_have_separate_scores():
    truth = np.full((8, 8), 0.5)
    noisy = truth + np.array([0.125, -0.125] * 4)[:, None]
    striped = noisy + np.array([0.25, -0.25, 0.0, 0.0, 0.5, -0.5, 0.0, 0.0])
    stripe, near, far, change, rmse, _ = scores(
        truth, noisy, striped, noisy, near=[0, 1], far=[4, 5]
    )
    assert np.isclose(stripe, np.sqrt((2 * 0.25**2 + 2 * 0.5**2) / 8))
    assert np.isclose(near, 0.25)
    assert np.isclose(far, 0.5)
    assert change == 0
    assert np.isclose(rmse, np.hypot(stripe, 0.125))

    stripe, near, far, change, rmse, ssim = scores(
        truth, noisy, truth, truth, near=[0, 1], far=[4, 5]
    )
    assert (stripe, near, far) == (0, 0, 0)
    assert change == 0.125
    assert rmse == 0
    assert ssim == 1


def test_disc_far_stripes_sit_more_than_64_columns_from_walls():
    near, far = stripe_sites(321)
    assert min(abs(col - wall) for col in near for wall in (40, 280)) == 0
    assert min(abs(col - wall) for col in far for wall in (40, 280)) > 64


def test_summary_separates_measured_residuals_from_simulations():
    rows = [
        ["head", "500", "0", str(t), "0", "0", "0", "0", "0", "1"] for t in THRESHOLDS
    ]
    rows.append(["sim", "", "", "3.5", "1", "", "", "0", "1", "0"])
    assert "Measured" not in summarize(rows)
    rows.extend(
        ["10_160_390", "", "", str(t), str(t / 100), "1", "2", "3", "", ""]
        for t in reversed(THRESHOLDS)
    )
    summary = summarize(rows)
    assert "\nsim |" not in summary
    assert "10_160_390 | 0.020000 | 0.027000 | 0.030000 | 0.035000" in summary
