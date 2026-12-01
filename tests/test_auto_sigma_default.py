"""The default sigma_random estimates the noise level, for 2D input and for stacks."""

import numpy as np
import pytest

import bm3dornl.bm3d as bm3d_module
from bm3dornl.bm3d import bm3d_ring_artifact_removal


def clean_and_noisy(seed, shape=(48, 64)):
    """Crossing sinusoids, and the same with column streaks and a little random noise."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[: shape[0], : shape[1]]
    clean = np.sin(rows / 5.0 + cols / 9.0) + np.cos(rows / 7.0 - cols / 4.0)
    streaks = 0.05 * rng.normal(size=(1, shape[1]))
    noise = 0.01 * rng.normal(size=shape)
    return clean.astype(np.float32), (clean + streaks + noise).astype(np.float32)


def structured_sinogram(seed, shape=(48, 64)):
    return clean_and_noisy(seed, shape)[1]


@pytest.mark.parametrize("mode", ["streak", "generic"])
def test_default_equals_explicit_zero_for_2d(mode):
    sino = structured_sinogram(1)
    default = bm3d_ring_artifact_removal(sino, mode=mode)
    explicit = bm3d_ring_artifact_removal(sino, mode=mode, sigma_random=0.0)
    np.testing.assert_array_equal(default, explicit)


def test_default_equals_explicit_zero_for_multiscale():
    sino = structured_sinogram(2, shape=(48, 96))
    default = bm3d_ring_artifact_removal(sino, multiscale=True)
    explicit = bm3d_ring_artifact_removal(sino, multiscale=True, sigma_random=0.0)
    np.testing.assert_array_equal(default, explicit)


def record_stack_kernels(monkeypatch):
    """Replace the estimator and both stack kernels; return the recorded calls."""
    calls = {"estimates": 0, "hard": [], "wiener": []}
    estimates = iter([0.011, 0.022, 0.033, 0.044])

    def fake_estimate(image):
        assert image.ndim == 2
        calls["estimates"] += 1
        return next(estimates)

    def fake_hard(noisy, pilot, psd, sigma_map, sigma, *args, **kwargs):
        calls["hard"].append((noisy.shape[0], sigma))
        return noisy.copy()

    def fake_wiener(noisy, pilot, psd, sigma_map, sigma, *args, **kwargs):
        calls["wiener"].append((noisy.shape[0], sigma))
        callback = kwargs.get("progress_callback")
        if callback is not None:
            for k in range(noisy.shape[0]):
                callback(k + 1, noisy.shape[0])
        return noisy.copy()

    monkeypatch.setattr(
        bm3d_module.bm3d_rust, "estimate_noise_sigma_rust", fake_estimate
    )
    monkeypatch.setattr(
        bm3d_module.bm3d_rust, "bm3d_hard_thresholding_stack", fake_hard
    )
    monkeypatch.setattr(
        bm3d_module.bm3d_rust, "bm3d_wiener_filtering_stack", fake_wiener
    )
    return calls


def test_stack_default_estimates_sigma_for_each_slice(monkeypatch):
    calls = record_stack_kernels(monkeypatch)
    stack = np.stack([structured_sinogram(s) for s in range(3)])
    progress = []

    bm3d_ring_artifact_removal(
        stack, batch_size=2, progress=lambda done, total: progress.append((done, total))
    )

    assert calls["estimates"] == 3
    assert calls["hard"] == [(1, 0.011), (1, 0.022), (1, 0.033)]
    assert calls["wiener"] == calls["hard"]
    assert progress == [(1, 3), (2, 3), (3, 3)]


def test_stack_estimates_on_the_normalized_streak_subtracted_slice(monkeypatch):
    stack = np.stack([structured_sinogram(s) for s in range(2)])
    seen = []
    real_estimate = bm3d_module.bm3d_rust.estimate_noise_sigma_rust

    def recording_estimate(image):
        seen.append(image.copy())
        return real_estimate(image)

    monkeypatch.setattr(
        bm3d_module.bm3d_rust, "estimate_noise_sigma_rust", recording_estimate
    )
    bm3d_ring_artifact_removal(stack)

    low, high = float(stack.min()), float(stack.max())
    for image, slice_ in zip(seen, stack, strict=True):
        normalized = (slice_ - low) / (high - low)
        profile = bm3d_module.estimate_streak_profile(
            normalized, sigma_smooth=3.0, iterations=2
        )
        np.testing.assert_allclose(image, normalized - profile, atol=1e-6)


def test_shared_sigma_map_serves_every_slice_and_batch():
    stack = np.stack([structured_sinogram(s) for s in range(3)])
    shared = np.zeros((1, 1, 1), dtype=np.float32)
    for sigma in (0.0, 0.01):
        out = bm3d_ring_artifact_removal(
            stack, sigma_random=sigma, sigma_map=shared, batch_size=2
        )
        assert out.shape == stack.shape


def test_sigma_map_with_too_few_slices_is_rejected_for_any_batch_size():
    stack = np.stack([structured_sinogram(s) for s in range(4)])
    short = np.zeros((3, 1, stack.shape[2]), dtype=np.float32)
    for batch_size in (2, 4):
        with pytest.raises(ValueError, match="sigma_map must have shape"):
            bm3d_ring_artifact_removal(stack, sigma_map=short, batch_size=batch_size)


def test_stack_and_2d_agree_on_the_auto_cutoff(monkeypatch):
    calls = record_stack_kernels(monkeypatch)
    stack = np.stack([structured_sinogram(s) for s in range(2)])
    bm3d_ring_artifact_removal(stack, sigma_random=1.00000001e-6)
    assert calls["estimates"] == 2


@pytest.mark.parametrize("shape", [(48, 64), (2, 48, 64)])
@pytest.mark.parametrize("kwargs", [{}, {"multiscale": True}, {"mode": "generic"}])
def test_negative_sigma_is_rejected_everywhere(shape, kwargs):
    with pytest.raises(ValueError, match="sigma_random must be >= 0"):
        bm3d_ring_artifact_removal(
            np.ones(shape, np.float32), sigma_random=-0.1, **kwargs
        )


def test_nan_input_does_not_abort_the_default_stack_call():
    stack = np.stack([structured_sinogram(s) for s in range(2)])
    stack[0, 5, 7] = np.nan
    out = bm3d_ring_artifact_removal(
        stack, mode="generic", sigma_map=np.zeros((1, 1, 1), np.float32)
    )
    assert out.shape == stack.shape


def test_stack_with_manual_sigma_does_not_estimate(monkeypatch):
    calls = record_stack_kernels(monkeypatch)
    stack = np.stack([structured_sinogram(s) for s in range(3)])

    bm3d_ring_artifact_removal(stack, sigma_random=0.05, batch_size=2)

    assert calls["estimates"] == 0
    assert calls["hard"] == [(2, 0.05), (1, 0.05)]
    assert calls["wiener"] == calls["hard"]


def test_stack_default_improves_the_input_and_a_high_manual_sigma_damages_it():
    # Tall enough that the signal averages out along each column, as in a sinogram.
    pairs = [clean_and_noisy(s, shape=(480, 320)) for s in range(2)]
    clean = np.stack([c for c, _ in pairs])
    stack = np.stack([n for _, n in pairs])

    def error(result):
        return np.abs(result - clean).mean()

    default = bm3d_ring_artifact_removal(stack)
    heavy = bm3d_ring_artifact_removal(stack, sigma_random=0.5)

    assert error(default) < error(stack) < error(heavy)
