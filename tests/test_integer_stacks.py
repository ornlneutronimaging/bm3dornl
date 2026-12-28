"""Integer input gives the float32 result of the same data converted first."""

import numpy as np
import pytest

from bm3dornl import bm3d_ring_artifact_removal, bm3d_rust
from bm3dornl.fourier_svd import fourier_svd_removal

INTEGERS = [np.uint8, np.uint16, np.int16, np.uint32, np.int64]
MODES = [
    {},
    {"sigma_random": 0.1},
    {"mode": "generic", "sigma_random": 0.1},
    {"mode": "fourier_svd"},
    {"multiscale": True, "num_scales": 1},
]


def low_counts(dtype, shape=(3, 96, 240)):
    """Counts near zero with a bright object and column gain errors."""
    rng = np.random.default_rng(1)
    rate = np.ones(shape)
    rate[..., 90:150] = 400
    counts = rng.poisson(rate * rng.normal(1, 0.03, shape[-1]))
    return counts.clip(0, 255).astype(dtype)


def assert_same_float32(actual, expected):
    assert actual.dtype == expected.dtype == np.float32
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("dtype", INTEGERS)
@pytest.mark.parametrize("kwargs", MODES)
def test_integer_stack_equals_float32_stack(dtype, kwargs):
    stack = low_counts(dtype)
    actual = bm3d_ring_artifact_removal(stack, batch_size=2, **kwargs)
    expected = bm3d_ring_artifact_removal(
        stack.astype(np.float32), batch_size=2, **kwargs
    )
    assert_same_float32(actual, expected)
    assert np.any(actual != np.rint(actual))


@pytest.mark.parametrize("kwargs", MODES)
def test_boolean_stack_equals_float32_stack(kwargs):
    stack = low_counts(np.bool_)
    assert 0 < stack.mean() < 1
    assert_same_float32(
        bm3d_ring_artifact_removal(stack, batch_size=2, **kwargs),
        bm3d_ring_artifact_removal(stack.astype(np.float32), batch_size=2, **kwargs),
    )


@pytest.mark.parametrize("dtype", INTEGERS)
def test_values_below_zero_do_not_wrap(dtype):
    stack = low_counts(dtype)
    output = bm3d_ring_artifact_removal(stack)
    assert output.min() < -1
    assert output.max() < 2 * float(stack.max())


def test_signed_stack_keeps_negative_fractions():
    stack = low_counts(np.int16) - np.int16(3)
    assert_same_float32(
        bm3d_ring_artifact_removal(stack),
        bm3d_ring_artifact_removal(stack.astype(np.float32)),
    )


@pytest.mark.parametrize("mode", ["streak", "generic"])
def test_integers_above_the_exact_float32_range_round_first(mode):
    stack = low_counts(np.uint32) * np.uint32(40_001) + np.uint32(2**24 + 1)
    assert np.any(stack.astype(np.float32).astype(np.uint32) != stack)
    assert_same_float32(
        bm3d_ring_artifact_removal(stack, mode=mode, sigma_random=0.05),
        bm3d_ring_artifact_removal(
            stack.astype(np.float32), mode=mode, sigma_random=0.05
        ),
    )


@pytest.mark.parametrize("dtype", [np.uint32, np.int64])
@pytest.mark.parametrize("mode", ["streak", "generic"])
def test_bounds_round_like_the_pixels(monkeypatch, dtype, mode):
    steps = np.random.default_rng(4).integers(0, 2, (2, 24, 32), dtype=dtype)
    stack = steps + dtype(16_777_217)
    assert (stack.min(), stack.max()) == (16_777_217, 16_777_218)
    kernel = bm3d_rust.filter_stack
    bounds = []

    def record(images, limits, *args, **kwargs):
        bounds.append(limits)
        return kernel(images, limits, *args, **kwargs)

    monkeypatch.setattr(bm3d_rust, "filter_stack", record)
    kwargs = {"mode": mode, "sigma_random": 0.05}
    assert_same_float32(
        bm3d_ring_artifact_removal(stack, **kwargs),
        bm3d_ring_artifact_removal(stack.astype(np.float32), **kwargs),
    )
    assert bounds == [(16_777_216.0, 16_777_218.0)] * 2


@pytest.mark.parametrize("kwargs", MODES[:3])
def test_floating_stack_keeps_its_dtype(kwargs):
    stack = low_counts(np.float32)
    single = bm3d_ring_artifact_removal(stack, **kwargs)
    double = bm3d_ring_artifact_removal(stack.astype(np.float64), **kwargs)
    assert single.dtype == np.float32
    assert double.dtype == np.float64
    np.testing.assert_array_equal(double, single)


@pytest.mark.parametrize("dtype", [*INTEGERS, np.bool_])
@pytest.mark.parametrize("rows", [96, 8])
def test_fourier_svd_removal_returns_float32_for_integers(dtype, rows):
    image = low_counts(dtype)[0, :rows]
    assert_same_float32(
        fourier_svd_removal(image), fourier_svd_removal(image.astype(np.float32))
    )
