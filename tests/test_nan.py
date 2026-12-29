"""NaN marks missing pixels: it stays NaN and does not disturb valid pixels."""

import numpy as np
import pytest

from bm3dornl import bm3d_ring_artifact_removal
from bm3dornl.fourier_svd import fourier_svd_removal

MODES = [
    {**mode, "sigma_random": sigma}
    for mode in (
        {"mode": "streak"},
        {"mode": "generic"},
        {"mode": "fourier_svd"},
        {"multiscale": True},
    )
    for sigma in (0.0, 0.03)
]


def sinograms(dtype=np.float32):
    """Three slices of about 200 to 1000 with column gain errors and noise."""
    rng = np.random.default_rng(7)
    level = 600 + 400 * np.sin(np.arange(96) / 12)
    noise = rng.normal(0, 12, (3, 48, 96))
    stack = level * rng.normal(1, 0.02, 96) + noise
    stack[0, 0, :2] = 100, 1100
    return stack.astype(dtype)


@pytest.mark.parametrize("kwargs", MODES)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gaps_stay_nan_and_leave_the_rest_alone(kwargs, dtype):
    stack = sinograms(dtype)
    complete = bm3d_ring_artifact_removal(stack, **kwargs)
    gaps = np.zeros(stack.shape, bool)
    gaps[1] = np.random.default_rng(8).random(stack.shape[1:]) < 0.01
    gaps[1, :, 40] = True
    stack[gaps] = np.nan

    output = bm3d_ring_artifact_removal(stack, batch_size=2, **kwargs)
    assert output[[0, 2]].tobytes() == complete[[0, 2]].tobytes()
    np.testing.assert_array_equal(np.isnan(output), gaps)
    error = (output - complete)[1][~gaps[1]]
    assert np.sqrt(np.mean(error**2)) < 6

    image = bm3d_ring_artifact_removal(stack[1], **kwargs)
    np.testing.assert_array_equal(np.isnan(image), gaps[1])


@pytest.mark.parametrize("kwargs", MODES)
def test_empty_and_constant_slices(kwargs):
    stack = sinograms()
    complete = bm3d_ring_artifact_removal(stack, **kwargs)
    stack[1] = np.nan
    stack[2] = 500
    stack[2, 5, 6] = np.nan
    output = bm3d_ring_artifact_removal(stack, **kwargs)
    assert output[0].tobytes() == complete[0].tobytes()
    np.testing.assert_array_equal(np.isnan(output), np.isnan(stack))
    np.testing.assert_allclose(output[2][~np.isnan(stack[2])], 500, rtol=1e-5)
    assert np.isnan(bm3d_ring_artifact_removal(stack[1:2], **kwargs)).all()


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_fourier_svd_removal_keeps_nan_and_dtype(dtype):
    image = sinograms(dtype)[1]
    image[20, 50] = np.nan
    output = fourier_svd_removal(image)
    assert output.dtype == dtype
    np.testing.assert_array_equal(np.isnan(output), np.isnan(image))


def moving_disk(seed):
    """Transmission of a disk that moves over the views, and the same with gain errors and noise."""
    rng = np.random.default_rng(seed)
    x = np.linspace(-1, 1, 256)
    center = 0.25 * np.cos(np.linspace(0, np.pi, 180))[:, None]
    disk = np.sqrt(np.clip(0.2 - (x - center) ** 2, 0, None))
    truth = np.exp(-0.9 * np.sqrt(np.clip(0.52 - x**2, 0, None)) - disk)
    noisy = truth * rng.normal(1, 0.02, 256) + rng.normal(0, 0.01, truth.shape)
    return truth, noisy.astype(np.float32)


@pytest.mark.parametrize(
    "remove",
    [
        bm3d_ring_artifact_removal,
        lambda image: bm3d_ring_artifact_removal(image[None])[0],
        lambda image: bm3d_ring_artifact_removal(image, mode="fourier_svd"),
        fourier_svd_removal,
        lambda image: fourier_svd_removal(image.astype(np.float64)),
    ],
    ids=["streak", "streak-stack", "fourier-svd", "svd-f32", "svd-f64"],
)
@pytest.mark.parametrize("columns", [slice(64, 192), slice(0, 80)])
def test_wide_gap_cleans_the_rest_like_complete_data(remove, columns):
    truth, image = moving_disk(3)
    valid = np.ones(256, bool)
    valid[columns] = False

    def error(result):
        return np.sqrt(np.mean((result - truth)[:, valid] ** 2))

    complete = error(remove(image))
    gapped = image.copy()
    gapped[:, columns] = np.nan
    result = remove(gapped)
    np.testing.assert_array_equal(np.isnan(result), ~np.tile(valid, (180, 1)))
    assert complete < 0.9 * error(image)
    assert error(result) < 1.1 * complete
