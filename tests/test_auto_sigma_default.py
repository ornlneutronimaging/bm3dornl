"""The default sigma_random estimates the noise level, for 2D input and for stacks."""

import numpy as np
import pytest

from stack_reference import assert_stack_reference, stack_reference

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


def test_stack_default_estimates_sigma_for_each_slice():
    stack = np.stack([structured_sinogram(s) for s in range(3)])
    progress = []
    actual = bm3d_ring_artifact_removal(
        stack, batch_size=2, progress=lambda done, total: progress.append((done, total))
    )
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert actual.tobytes() == stack_reference(stack).tobytes()
    np.testing.assert_array_equal(
        actual, bm3d_ring_artifact_removal(stack, batch_size=1)
    )


def test_weak_stack_matches_reference_with_nonzero_restoration():
    counts = np.random.default_rng(228).poisson(20, (2, 96, 32))
    stack = -np.log(np.maximum(counts, 1) / 20).astype(np.float32)
    low, high = float(stack.min()), float(stack.max())
    for plane in (stack - low) / (high - low):
        _, restore = bm3d_module.bm3d_rust.estimate_streak_profile_and_restore_rust(
            plane, 3.0, 2
        )
        assert np.any(np.abs(restore) > 0)

    expected = stack_reference(stack)
    actual = bm3d_ring_artifact_removal(stack)
    assert actual.tobytes() == expected.tobytes()


def test_stack_estimates_on_the_normalized_streak_subtracted_slice():
    stack = np.stack([structured_sinogram(s) for s in range(3)])
    low, high = float(stack.min()), float(stack.max())
    actual = bm3d_ring_artifact_removal(stack)
    estimates = []
    for i, image in enumerate(stack):
        normalized = (image - low) / (high - low)
        profile = bm3d_module.bm3d_rust.estimate_streak_profile_rust(
            np.ascontiguousarray(normalized, dtype=np.float32),
            3.0,
            2,
            shrink_by_significance=False,
        )
        sigma = bm3d_module.bm3d_rust.estimate_noise_sigma_rust(normalized - profile)
        estimates.append(sigma)
        expected = bm3d_ring_artifact_removal(stack, sigma_random=sigma)
        np.testing.assert_array_equal(actual[i], expected[i])
    assert len(set(estimates)) == len(stack)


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


def test_stack_and_2d_agree_on_the_auto_cutoff():
    stack = np.stack([structured_sinogram(s) for s in range(2)])
    for data in (stack, stack[0]):
        np.testing.assert_array_equal(
            bm3d_ring_artifact_removal(data, sigma_random=1.00000001e-6),
            bm3d_ring_artifact_removal(data),
        )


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


def test_stack_manual_sigma_is_independent_of_batch_size():
    stack = np.stack([structured_sinogram(s) for s in range(3)])
    actual = bm3d_ring_artifact_removal(stack, sigma_random=0.05, batch_size=2)
    np.testing.assert_array_equal(
        actual, bm3d_ring_artifact_removal(stack, sigma_random=0.05, batch_size=1)
    )
    assert actual.tobytes() == stack_reference(stack, sigma_random=0.05).tobytes()
    assert not np.array_equal(actual, bm3d_ring_artifact_removal(stack))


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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["generic", "streak"])
@pytest.mark.parametrize("map_rows", [None, 1, 19])
@pytest.mark.parametrize("sigma", [0.0, 0.03])
def test_stack_matches_independent_passes(dtype, mode, map_rows, sigma):
    rng = np.random.default_rng(131)
    stack = rng.uniform(0.2, 0.85, (3, 19, 67)).astype(dtype)
    stack[0] *= 0.6
    maps = None
    if map_rows is not None:
        maps = rng.uniform(0.01, 0.08, (3, map_rows, 67)).astype(dtype)
    settings = dict(
        patch_size=8,
        step_size=4,
        search_window=21,
        max_matches=12,
        sigma_random=sigma,
        threshold=2.3,
        streak_sigma_smooth=2.5,
        streak_iterations=3,
        sigma_map_smoothing=4.6,
        streak_sigma_scale=1.4,
        psd_width=0.94,
        search_step=2,
    )
    expected = stack_reference(stack, mode, sigma_map=maps, **settings)
    if dtype == np.float32:
        actual = bm3d_ring_artifact_removal(
            stack, mode, batch_size=2, sigma_map=maps, **settings
        )
    else:
        bounds = (stack.min(), stack.max())
        actual = np.concatenate(
            [
                bm3d_module.bm3d_rust.filter_stack_f64(
                    stack[i : i + 2],
                    bounds,
                    mode == "streak",
                    sigma_map=None if maps is None else maps[i : i + 2],
                    **settings,
                )
                for i in (0, 2)
            ]
        )
    assert_stack_reference(actual, expected, settings["sigma_map_smoothing"])


@pytest.mark.parametrize(
    "key,value", [("threshold", -0.1), ("search_window", 0), ("sigma_map_smoothing", 0)]
)
@pytest.mark.parametrize("mode", ["generic", "streak"])
def test_invalid_stack_setting_names_the_parameter(mode, key, value):
    with pytest.raises(ValueError, match=key):
        bm3d_ring_artifact_removal(
            np.ones((2, 16, 24), np.float32), mode, **{key: value}
        )


@pytest.mark.parametrize(
    "kwargs", [{}, {"mode": "generic"}, {"mode": "fourier_svd"}, {"multiscale": True}]
)
@pytest.mark.parametrize("size", [0, -1])
def test_invalid_stack_batch_size_precedes_output_allocation(monkeypatch, size, kwargs):
    stack = np.ones((3, 16, 24), dtype=np.float32)
    monkeypatch.setattr(
        np, "empty_like", lambda *a, **kw: pytest.fail("allocated output")
    )
    with pytest.raises(ValueError, match="batch_size"):
        bm3d_ring_artifact_removal(stack, batch_size=size, **kwargs)


def test_unknown_stack_mode_names_the_argument():
    stack = np.ones((3, 16, 24), dtype=np.float32)
    with pytest.raises(ValueError, match="mode.*NotAFilter"):
        bm3d_ring_artifact_removal(stack, mode="NotAFilter")


@pytest.mark.parametrize("mode", ["generic", "streak"])
def test_stack_span_beyond_float32_is_rejected(mode):
    stack = np.zeros((2, 16, 24), dtype=np.float32)
    stack[0, 0, 0], stack[1, 0, 0] = -1e38, 3e38
    with pytest.raises(ValueError, match="span"):
        bm3d_ring_artifact_removal(stack, mode=mode, sigma_random=0.01)
