"""Tests for volumetric BM4D through the Python API."""

import math
import mmap
import os
import random
import subprocess
import sys
import warnings
from concurrent.futures import CancelledError
from decimal import Decimal

import numpy as np
import pytest

from bm3dornl import __version__, bm4d_denoise, bm3d_rust


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_bm4d_info(precision, tmp_path):
    x = np.random.default_rng(8).normal(20, 3, (8, 9, 10)).astype(precision)
    opts = dict(
        profile="modified",
        cube_size=4,
        step_size=2,
        search_window=3,
        max_matches=6,
        threshold=2.5,
        signal_range=64.0,
        slab_depth=4,
        precision=precision,
        detail=0.5,
    )
    out = np.memmap(tmp_path / "out", dtype=precision, mode="w+", shape=x.shape)
    expected = bm4d_denoise(x, sigma=2.25, **opts)
    result, info = bm4d_denoise(x, sigma=2.25, out=out, return_info=True, **opts)
    assert result is out and expected.tobytes() == out.tobytes()
    assert (
        info.items()
        >= dict(
            method="BM4D",
            version=__version__,
            sigma=2.25,
            sigma_source="supplied",
            **opts,
        ).items()
    )
    _, auto = bm4d_denoise(x, precision=precision, return_info=True)
    _, scaled = bm4d_denoise(4 * x, sigma=0, precision=precision, return_info=True)
    assert auto["sigma_source"] == scaled["sigma_source"] == "estimated"
    assert auto["sigma"] > 0
    assert scaled["sigma"] == pytest.approx(4 * auto["sigma"])
    for sigma in (None, 1.25):
        _, constant = bm4d_denoise(np.ones_like(x), sigma=sigma, return_info=True)
        assert constant["sigma"] == (sigma or 0)


def test_bm4d_return_info_requires_boolean():
    x = np.ones((8, 8, 8))
    with pytest.raises(TypeError) as error:
        bm4d_denoise(x, return_info=1)
    assert str(error.value) == "return_info must be a bool"
    result, info = bm4d_denoise(x, return_info=np.bool_(True))
    assert info["method"] == "BM4D"
    np.testing.assert_array_equal(result, bm4d_denoise(x, return_info=np.bool_(False)))


def test_bm4d_info_records_supplied_sigma_at_working_precision():
    x = np.arange(512, dtype=np.float32).reshape((8, 8, 8))
    _, info = bm4d_denoise(x, sigma=0.1, precision="float32", return_info=True)
    assert info["precision"] == "float32"
    assert info["sigma_source"] == "supplied"
    assert info["sigma"] == float(np.float32(0.1))


def test_bm4d_memory_warning_before_allocation(monkeypatch):
    x = np.ones((8, 9, 10), dtype=np.float32)
    monkeypatch.setattr(bm3d_rust, "available_memory", lambda: 1)
    with warnings.catch_warnings(), monkeypatch.context() as patch:
        warnings.simplefilter("error", RuntimeWarning)
        patch.setattr(np, "empty", lambda *a, **kw: pytest.fail("allocated output"))
        with pytest.raises(RuntimeWarning, match="BM4D"):
            bm4d_denoise(x)
    with pytest.warns(RuntimeWarning, match="BM4D.*available.*crop"):
        np.testing.assert_array_equal(bm4d_denoise(x), x)
    monkeypatch.setattr(bm3d_rust, "available_memory", lambda: None)
    with pytest.warns(RuntimeWarning, match="unavailable"):
        np.testing.assert_array_equal(bm4d_denoise(x), x)
    monkeypatch.setattr(bm3d_rust, "available_memory", lambda: 1 << 30)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        np.testing.assert_array_equal(bm4d_denoise(x), x)


def test_rounded_integers_reaches_the_memory_estimate():
    import re

    def needed(rounded):
        message = bm3d_rust.bm4d_memory_warning(
            (32, 4096, 4096),
            "float64",
            "normal",
            1.0,
            False,
            3,
            None,
            1,
            1,
            None,
            4,
            1,
            rounded,
        )
        return float(re.search(r"need ([0-9.]+) GiB", message).group(1))

    assert needed(True) > needed(False)


def test_memory_warning_counts_the_column_tails_of_a_blend():
    # The last column join of a blend can hold 88 planes of 128 MiB.
    message = bm3d_rust.bm4d_memory_warning(
        (96, 4096, 4096), "float64", "normal", 0.5, False, 2, None, 11 << 30, 6, 1, 2, 1
    )
    assert "BM4D may need" in message


def test_memory_warning_ignores_column_buffers_below_88_planes():
    code = (
        "from bm3dornl import bm3d_rust\n"
        "print(bm3d_rust.bm4d_memory_warning((64, 512, 512), 'float32', 'normal',"
        " 0.5, False, 3, None, 346 << 20, None, None, None, None))"
    )
    # The estimate grows with the number of workers, which is fixed per process.
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "RAYON_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "None"


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("sigma", [None, 0.1])
def test_odd_blend_is_the_same_in_single_planes_and_in_one_slab(precision, sigma):
    noisy = np.random.default_rng(33).normal(0.5, 0.1, (33, 128, 128))

    def run(slab_depth):
        return bm4d_denoise(
            noisy,
            sigma=sigma,
            detail=0.5,
            precision=precision,
            signal_range=1.0,
            cube_size=2,
            step_size=2,
            search_window=1,
            max_matches=1,
            slab_depth=slab_depth,
        )

    np.testing.assert_array_equal(run(1), run(33))


def test_bm4d_one_batch_warns_with_mapped_output(monkeypatch, tmp_path):
    x = np.arange(32**3, dtype=np.float32).reshape((32,) * 3)
    out = np.memmap(tmp_path / "out", mode="w+", dtype=x.dtype, shape=x.shape)
    monkeypatch.setattr(bm3d_rust, "available_memory", lambda: 576 * 1024)
    with pytest.warns(RuntimeWarning, match=r"BM4D.*0\.56 MiB available"):
        assert bm4d_denoise(x, sigma=1.0, out=out) is out
    monkeypatch.setattr(bm3d_rust, "available_memory", lambda: 1 << 20)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert bm4d_denoise(x, sigma=1.0, max_matches=1, out=out) is out
        with pytest.raises(RuntimeWarning, match="BM4D"):
            bm4d_denoise(x, sigma=1.0, out=out)


def test_bm4d_memory_warning_for_prethreshold_table(monkeypatch, tmp_path):
    x = np.linspace(0, 1, 24**3, dtype=np.float32).reshape((24,) * 3)
    out = np.memmap(tmp_path / "out", mode="w+", dtype=x.dtype, shape=x.shape)
    monkeypatch.setattr(bm3d_rust, "available_memory", lambda: 6 << 20)
    monkeypatch.setattr(
        bm3d_rust, "bm4d_denoise_3d", lambda *a, **kw: pytest.fail("started filtering")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="BM4D.*available"):
            bm4d_denoise(
                x,
                sigma=1,
                signal_range=1,
                cube_size=8,
                max_matches=2,
                slab_depth=24,
                out=out,
            )


def test_bm4d_memory_warning_for_large_groups(monkeypatch):
    x = np.linspace(0, 1e-6, 64**3, dtype=np.float32).reshape((64,) * 3)
    monkeypatch.setattr(bm3d_rust, "available_memory", lambda: 128 << 20)
    monkeypatch.setattr(np, "empty", lambda *a, **kw: pytest.fail("allocated output"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="BM4D.*available"):
            bm4d_denoise(x, sigma=1, signal_range=1, search_window=21, max_matches=8192)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_detail_retains_small_features(precision):
    z, y, x = np.indices((24, 24, 24)) % 12 - 6
    pore = x**2 + y**2 + z**2 <= 4
    noisy = np.random.default_rng(117).normal(1.0, 0.1, pore.shape)
    noisy[pore] -= 0.2
    noisy = noisy.astype(precision)
    outputs = [
        bm4d_denoise(noisy, precision=precision, detail=d) for d in (0.0, 0.5, 1.0)
    ]
    assert outputs[0].tobytes() == bm4d_denoise(noisy, precision=precision).tobytes()
    np.testing.assert_array_equal(outputs[1], 0.75 * outputs[0] + 0.25 * outputs[2])
    contrast = [out[~pore].mean() - out[pore].mean() for out in outputs]
    assert 0 < contrast[0] < contrast[1] < contrast[2]


def _streak_volume(depth, width):
    from scipy.ndimage import gaussian_filter

    white = np.random.default_rng(44).standard_normal((depth, width, width), dtype="f")
    noise = gaussian_filter(white, (0, 0.9, 0.9)) + 0.14 * white
    y, x = np.indices(white.shape[1:])
    clean = np.where(x + 0.15 * y < width / 4, 0, 2).astype("f")
    angle = np.deg2rad(38)
    center = width // 2
    distance = np.abs((y - center) * np.cos(angle) + (x - center) * np.sin(angle))
    core = distance <= 1.35
    noisy = clean + noise / noise.std()
    noisy[9] -= 6 * np.where(core, 1, np.where(distance <= 2.5, -0.62, 0))
    return noisy, clean, core


def test_streak_echoes_and_flat_region_noise():
    noisy, clean, core = _streak_volume(32, 128)
    error = bm4d_denoise(noisy) - clean
    assert np.max(np.abs(error[[7, 8, 10, 11]][:, core].mean(axis=1))) < 0.03 * 6
    assert error[:6].std() < 0.1
    assert error[:6, :, -32:].std() < 0.05


def test_streak_with_two_binned_levels():
    noisy, clean, core = _streak_volume(64, 256)
    totals = []
    result = bm4d_denoise(
        noisy,
        cube_size=4,
        step_size=4,
        search_window=3,
        max_matches=4,
        progress=lambda _, total: totals.append(total),
    )
    # Two stages of disjoint 4³ cubes at full, half and quarter resolution.
    assert totals[-1] == 2 * (16 * 64**2 + 8 * 32**2 + 4 * 16**2)
    error = result[[7, 8, 10, 11]] - clean
    assert np.max(np.abs(error[:, core].mean(axis=1))) < 0.06 * 6


def _correlated_noise(shape):
    white = np.random.default_rng(48).normal(0, 0.17, shape).astype(np.float32)
    return white + 0.36 * np.roll(white, 1, axis=2)


def test_detail_is_continuous_across_different_wiener_grids():
    noisy = _correlated_noise((26, 26, 26))
    options = dict(signal_range=1.0, search_window=3, max_matches=2)
    totals = []

    def run(detail):
        return bm4d_denoise(
            noisy, detail=detail, progress=lambda _, n: totals.append(n), **options
        )

    def rms(a):
        return np.sqrt(np.mean(a**2, dtype=np.float64))

    smooth = run(0.0)
    smooth_count = totals[-1]
    fine = run(1.0)
    assert smooth_count != totals[-1]
    span = rms(fine - smooth)
    previous = smooth
    for d in sorted([i / 100 for i in range(1, 100)] + [0.335, 1.0]):
        current = run(d)
        # Squared weights change by at most 0.0199 for a 0.01 slider step.
        assert rms(current - previous) <= 0.02 * span
        assert rms(current) >= rms(previous)
        assert rms(noisy - current) <= rms(noisy - previous)
        previous = current


def test_intermediate_progress_and_cancellation():
    noisy = _correlated_noise((12, 12, 12))
    updates = []
    options = dict(
        sigma=0.17,
        search_window=1,
        detail=0.5,
        slab_depth=3,
        progress=lambda done, total: updates.append((done, total)),
    )
    bm4d_denoise(noisy, **options)
    total = 4 * 4**3
    assert updates[-1] == (total, total)
    assert all(n == total for _, n in updates)
    assert updates == sorted(set(updates))

    updates.clear()
    with pytest.raises(CancelledError):
        bm4d_denoise(
            noisy,
            cancel=lambda: bool(updates) and updates[-1][0] >= total // 2,
            **options,
        )
    assert total // 2 <= updates[-1][0] < total


def test_detail_blends_strong_deviation_in_a_detected_column():
    noisy = _correlated_noise((88, 128, 128))
    z = np.arange(88)[:, None, None]
    # Broad offsets survive binning. The narrow column alternates every plane.
    noisy[:, 48:80, 48:80] += 0.13 * (1 - 2 * ((z // 2) % 2))
    noisy[:, 60:68, 60:68] += 0.20 * (1 - 2 * (z % 2))
    centre = (44, 64, 64)
    noisy[centre] = 5.0
    options = dict(signal_range=1.0, search_window=3, max_matches=2)
    # At 87 planes the detector has only 63 differences and must stay off.
    control = bm4d_denoise(noisy[:-1], detail=1.0, **options)
    assert control[centre] > 1.0
    smooth, mid, fine = [
        bm4d_denoise(noisy, detail=d, **options) for d in (0.0, 0.5, 1.0)
    ]
    assert smooth[centre] > 1.0
    assert abs(fine[centre]) < 0.01
    np.testing.assert_array_equal(mid, 0.75 * smooth + 0.25 * fine)


@pytest.mark.parametrize(
    "detail",
    [
        -0.1,
        1.00000001,
        math.inf,
        math.nan,
        10**400,
        Decimal("NaN"),
        True,
        False,
        np.bool_(True),
        np.array(True),
        np.array("0.5"),
        np.array(0.5j),
        np.array([0.5]),
        None,
        "0.5",
        1j,
        np.timedelta64(1, "D"),
    ],
)
def test_invalid_detail(detail):
    with pytest.raises(ValueError, match="detail"):
        bm4d_denoise(np.zeros((8, 8, 8)), detail=detail)


@pytest.mark.parametrize(
    "detail",
    [0, 1, np.int64(1), np.float32(0.5), np.array(1), np.array(0.5), Decimal("0.25")],
)
def test_numeric_detail(detail):
    volume = _correlated_noise((8, 8, 8))
    result = bm4d_denoise(volume, detail=detail)
    assert result.tobytes() == bm4d_denoise(volume, detail=float(detail)).tobytes()


def _estimate(volume):
    if volume.dtype == np.float32:
        return bm3d_rust.estimate_noise_sigma_3d_rust(volume)
    return bm3d_rust.estimate_noise_sigma_3d_rust_f64(volume)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("fixture", ["wave", "quantized", "sphere"])
def test_bm4d_preserves_psnr(precision, fixture):
    rng = np.random.default_rng(8162)
    shape = (24, 24, 24)
    if fixture == "wave":
        z, y, x = np.indices(shape)
        phase = (x + 2 * y + 3 * z) / (57 * np.sqrt(14))
        truth = 0.5 + 0.5 * np.sin(2 * np.pi * phase)
        noisy = truth + rng.normal(0, 0.01, shape)
    elif fixture == "sphere":
        radius = np.linalg.norm(np.indices(shape) - 12, axis=0)
        truth = np.where(radius < 8, 200.0, 40.0)
        noisy = np.rint(truth + rng.normal(0, 0.2, shape))
    else:
        truth = np.full(shape, 32.0)
        truth[4:20, 4:20, 4:20] = 100
        truth[8:16, 8:16, 8:16] = rng.choice([10, 230], size=(8, 8, 8))
        noisy = np.rint(truth + rng.normal(0, 0.2, shape))
    noisy = noisy.astype(precision)
    sigma = _estimate(noisy)
    assert sigma == pytest.approx((noisy - truth).std(), rel=0.2)
    for supplied in (None, sigma):
        out = bm4d_denoise(noisy, precision=precision, sigma=supplied)
        assert np.mean((out - truth) ** 2) <= np.mean((noisy - truth) ** 2)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize(
    "period, direction, correlated",
    [
        (20, (1, -1, 0), False),
        (40, (1, 1, 1), False),
        (40, (1, 2, 3), False),
        (80, (1, 2, 6), False),
        (40, (1, 2, 3), True),
    ],
)
def test_bm4d_oblique_wave(precision, period, direction, correlated):
    from scipy.ndimage import gaussian_filter

    shape = (12, 64, 64)
    phase = np.einsum("i,i...->...", direction, np.indices(shape))
    truth = 0.5 + 0.5 * np.sin(2 * np.pi * phase / (period * np.linalg.norm(direction)))
    noise = np.random.default_rng(919).normal(size=shape)
    if correlated:
        noise = gaussian_filter(noise, 0.8, mode="wrap")
    noise *= 0.01 / noise.std()
    noisy = (truth + noise).astype(precision)
    assert _estimate(noisy) == pytest.approx(noise.std(), rel=0.1)
    out = bm4d_denoise(noisy, precision=precision)
    assert np.mean((out - truth) ** 2) <= np.mean((noisy - truth) ** 2)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("rate, side", [(0.02, 24), (0.05, 24), (0.15, 16)])
def test_bm4d_filters_sparse_counts(precision, rate, side):
    counts = np.random.default_rng(112).poisson(rate, (side,) * 3).astype(precision)
    assert _estimate(counts) == pytest.approx(counts.std(), rel=0.1)
    out = bm4d_denoise(counts, precision=precision)
    assert np.mean((out - rate) ** 2) < np.mean((counts - rate) ** 2)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("repeat", [1, 2])
def test_bm4d_rounded_neighbors(precision, repeat):
    rng = random.Random(919)
    samples = [rng.gauss(0, 0.2) for _ in range(32**3 // repeat)]
    rounded = 32 + np.rint(samples).reshape(32, 32, -1).repeat(repeat, axis=2)
    assert _estimate(rounded.astype(precision)) == pytest.approx(
        rounded.std(), rel=0.05
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_bm4d_counts_near_flat_cube_limit(precision):
    rng = random.Random(112)

    def poisson():
        n = 0
        p = rng.random()
        while p > math.exp(-0.1):
            n += 1
            p *= rng.random()
        return n

    counts = np.array([poisson() for _ in range(24**3)], dtype=precision).reshape(
        (24,) * 3
    )
    assert _estimate(counts) == pytest.approx(counts.std(), rel=0.05)
    out = bm4d_denoise(counts, precision=precision)
    assert np.mean((out - 0.1) ** 2) < np.mean((counts - 0.1) ** 2)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize(
    "seed, plateau, width, mse_limit",
    [
        (112, 1, 4, 0.000792),
        (112, 1, 12, 0.000742),
        (112, 1, 20, 0.001138),
        (112, 1, 28, 0.001258),
        (112, 0, 4, 0.013501),
        (112, 0, 12, 0.022842),
        (112, 0, 20, 0.012346),
        (112, 0, 28, 0.001977),
        (919, 0, 28, 0.000535),
        (112, 2, 12, 0.0261),
        (112, 4, 4, 0.0144),
    ],
)
def test_bm4d_noisy_quantized_object(precision, seed, plateau, width, mse_limit):
    _, y, x = np.indices((16, 32, 40))
    inside = x < width
    truth = np.where(inside, 100 + y // plateau if plateau else 100, 32)
    # Rounding gives an object SD near 0.35 and a background SD near 0.11.
    noise = np.random.default_rng(seed).normal(size=x.shape)
    noisy = np.rint(truth + noise * np.where(inside, 0.325, 0.2)).astype(precision)
    sigma = (noisy - truth)[inside].std()
    assert _estimate(noisy) == pytest.approx(sigma, rel=0.1)
    out = bm4d_denoise(noisy, precision=precision)
    assert np.mean((out - truth) ** 2) <= mse_limit


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize(
    "shape, fill, object_mse_limit",
    [
        ((24, 48, 48), 0.2, 0.003),
        ((32, 64, 64), 0.1, 0.003),
        ((24, 48, 48), 0.5, 0.0021),
    ],
)
def test_bm4d_quantized_box(precision, shape, fill, object_mse_limit):
    coords = np.indices(shape)
    inside = np.ones(shape, dtype=bool)
    for axis, size in zip(coords, shape):
        width = int(size * fill ** (1 / 3))
        start = (size - width) // 2
        inside &= (axis >= start) & (axis < start + width)
    truth = np.where(inside, 100 + coords[1], 32)
    noise = np.random.default_rng(112).normal(size=shape)
    noisy = np.rint(truth + noise * np.where(inside, 0.325, 0.2)).astype(precision)
    sigma = (noisy - truth)[inside].std()
    assert _estimate(noisy) == pytest.approx(sigma, rel=0.1)
    out = bm4d_denoise(noisy, precision=precision)
    assert np.mean((out - truth)[inside] ** 2) < object_mse_limit


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("start", [21, 22])
def test_bm4d_thin_ramp_between_cube_origins(precision, start):
    _, y, x = np.indices((24, 48, 48))
    inside = (x >= start) & (x < 26)
    noise = np.random.default_rng(112).normal(size=x.shape)
    noisy = np.rint(np.where(inside, 100 + y + 0.325 * noise, 32 + 0.2 * noise))
    assert _estimate(noisy.astype(precision)) == pytest.approx(0.35, rel=0.1)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_bm4d_uniform_rounding_noise_across_a_sphere(precision):
    z, y, x = np.indices((64,) * 3) - 32
    truth = np.where(x**2 + y**2 + z**2 < 21**2, 200, 40)
    noise = np.rint(np.random.default_rng(8162).normal(0, 0.2, truth.shape))
    assert _estimate((truth + noise).astype(precision)) == pytest.approx(
        noise.std(), rel=0.1
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_bm4d_noise_on_curved_ramp(precision):
    x = np.arange(32)
    noise = np.random.default_rng(919).normal(size=(32,) * 3)
    for amplitude in (0, 40):
        noisy = 2 * x + amplitude * np.cos(np.pi * (x - 1.5) / 4) + noise
        assert _estimate(noisy.astype(precision)) == pytest.approx(noise.std(), rel=0.1)


def test_bm4d_precision_parity_and_slabs():
    noisy = np.random.default_rng(42).normal(2.0, 0.2, (9, 8, 7))[:, ::-1, :]
    options = dict(sigma=0.2, search_window=3, max_matches=4, profile="modified")
    single = bm4d_denoise(noisy, **options)
    double = bm4d_denoise(noisy, precision="float64", **options)
    assert single.dtype == np.float32
    assert double.dtype == np.float64
    assert single.shape == noisy.shape
    np.testing.assert_allclose(single, double, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(single, bm4d_denoise(noisy, slab_depth=2, **options))


def test_bm4d_estimates_sigma_with_default_signal_range_and_reports_progress():
    noisy = np.random.default_rng(7).normal(2.0, 0.1, (8, 8, 8))
    updates = []
    denoised = bm4d_denoise(
        noisy,
        search_window=3,
        progress=lambda completed, total: updates.append((completed, total)),
    )
    assert np.isfinite(denoised).all()
    assert denoised.var() < noisy.var()
    assert updates[-1] == (54, 54)
    assert [current for current, _ in updates] == sorted(
        {current for current, _ in updates}
    )
    assert all(total == 54 for _, total in updates)


def test_bm4d_tqdm_progress(monkeypatch):
    auto = pytest.importorskip("tqdm.auto")
    bars = []

    class ProgressBar(auto.tqdm):
        def reset(self, total=None):
            bars.append((self.n, self))
            super().reset(total=total)

    monkeypatch.setattr(auto, "tqdm", ProgressBar)
    volume = np.arange(8**3).reshape((8, 8, 8))
    bm4d_denoise(volume, sigma=1.0, signal_range=512, search_window=1, progress=True)

    ((planes, bar),) = bars
    assert planes == volume.shape[0]
    assert bar.unit == "cube"
    assert bar.n == bar.total == 54
    assert bar.disable


def test_bm4d_uses_percentile_endpoints_through_public_api():
    noisy = (
        np.random.default_rng(28).integers(10, 18, size=(8, 8, 8)).astype(np.float64)
    )
    noisy[0, 0, 0] = -100
    noisy[-1, -1, -1] = 100
    options = dict(sigma=1.0, search_window=3, precision="float64")
    inferred = bm4d_denoise(noisy, **options)
    percentile_scaled = bm4d_denoise(noisy - 10, signal_range=7, **options) + 10
    full_span = bm4d_denoise(noisy + 100, signal_range=200, **options) - 100
    np.testing.assert_array_equal(inferred, percentile_scaled)
    assert np.max(np.abs(inferred - full_span)) > 1e-3


@pytest.mark.parametrize(
    ("volume", "options", "message"),
    [
        (np.zeros((4, 4)), {}, "3D"),
        (np.zeros((3, 4, 4)), {}, "volume dimensions"),
        (np.zeros((4, 4, 4)), {"profile": "modified"}, "volume dimensions"),
        (np.full((4, 4, 4), np.nan), {}, "finite"),
        (np.full((4, 4, 4), np.inf), {}, "finite"),
        (np.zeros((4, 4, 4), dtype=complex), {}, "real"),
        (np.zeros((4, 4, 4)), {"precision": "float16"}, "precision"),
        (np.zeros((4, 4, 4)), {"profile": "unknown"}, "profile"),
    ],
)
def test_bm4d_rejects_invalid_volume_or_mode(volume, options, message):
    with pytest.raises(ValueError, match=message):
        bm4d_denoise(volume, **options)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("cube_size", 3),
        ("step_size", 0),
        ("step_size", 5),
        ("step_size", 2.5),
        ("search_window", 4),
        ("max_matches", 0),
        ("sigma", -1),
        ("threshold", np.nan),
        ("signal_range", 0),
        ("slab_depth", -1),
        ("progress", None),
    ],
)
def test_bm4d_rejects_invalid_parameters(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        bm4d_denoise(np.zeros((4, 4, 4)), **{parameter: value})


def test_bm4d_propagates_progress_interrupt():
    def interrupt(completed, total):
        raise KeyboardInterrupt

    noisy = np.arange(64).reshape((4, 4, 4))
    with pytest.raises(KeyboardInterrupt):
        bm4d_denoise(noisy, sigma=1.0, progress=interrupt)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_memmap_input_and_output_match_in_memory(tmp_path, precision):
    volume = np.random.default_rng(8).integers(
        950, 1050, size=(14, 8, 7), dtype=np.uint16
    )
    source_path = tmp_path / "input.npy"
    np.save(source_path, volume)
    source = np.load(source_path, mmap_mode="r")
    target = np.lib.format.open_memmap(
        tmp_path / "output.npy",
        "w+",
        dtype=precision,
        shape=volume.shape,
        fortran_order=precision == "float64",
    )
    options = dict(search_window=3, max_matches=4, slab_depth=3, precision=precision)
    expected = bm4d_denoise(volume, **options)
    np.testing.assert_array_equal(bm4d_denoise(source, **options), expected)
    assert bm4d_denoise(source, out=target, **options) is target
    target.flush()
    np.testing.assert_array_equal(np.load(target.filename), expected)

    alias = np.load(target.filename, mmap_mode="r")
    with pytest.raises(ValueError, match="separate file"):
        bm4d_denoise(np.asarray(alias), out=target, **options)


def test_private_memmap_input_keeps_unsaved_edits(tmp_path):
    path = tmp_path / "input.dat"
    shape = (48, 64, 64)
    rng = np.random.default_rng(12)
    rng.normal(0.5, 0.05, shape).astype(np.float32).tofile(path)
    source = np.memmap(path, mode="c", dtype=np.float32, shape=shape)
    # Copy-on-write pages that differ from the file on disk.
    source[::2] += 0.25
    edited = np.array(source)
    out = np.memmap(tmp_path / "out", mode="w+", dtype=np.float32, shape=shape)
    options = dict(sigma=0.05, search_window=3, max_matches=4, slab_depth=2)
    expected = bm4d_denoise(edited, **options)
    np.testing.assert_array_equal(bm4d_denoise(source, out=out, **options), expected)
    np.testing.assert_array_equal(source, edited)


@pytest.mark.parametrize("mode", ["r", "c", "copy"])
def test_rejects_output_without_a_writable_file_mapping(tmp_path, mode):
    volume = np.full((4, 4, 4), 3, dtype=np.float32)
    path = tmp_path / "output.dat"
    target = np.memmap(path, mode="w+", dtype=volume.dtype, shape=volume.shape)
    if mode == "copy":
        destination = target.copy()
    else:
        destination = np.memmap(path, mode=mode, dtype=volume.dtype, shape=volume.shape)
    with pytest.raises(ValueError, match="writable file"):
        bm4d_denoise(volume, out=destination)


@pytest.mark.parametrize("layout", ["reversed", "zero-stride"])
def test_rejects_noncontiguous_output_before_copy_through(tmp_path, layout):
    volume = np.ones((4, 4, 4), dtype=np.float32)
    path = tmp_path / "output.dat"
    target = np.memmap(path, mode="w+", dtype=volume.dtype, shape=volume.shape)
    target.fill(-1)
    target.flush()
    original = path.read_bytes()
    if layout == "reversed":
        destination = target[::-1]
    else:
        destination = np.lib.stride_tricks.as_strided(
            target, strides=(0, *target.strides[1:]), subok=True
        )
    assert isinstance(destination, np.memmap) and destination.flags.writeable
    with pytest.raises(ValueError, match="contiguous"):
        bm4d_denoise(volume, out=destination)
    assert path.read_bytes() == original


def test_rejects_unidentifiable_mmap_input_without_writing(tmp_path):
    volume = np.random.default_rng(31).normal(size=(31, 11, 14)).astype(np.float32)
    path = tmp_path / "volume.dat"
    original = volume.tobytes()
    path.write_bytes(original)
    target = np.memmap(path, mode="r+", dtype=volume.dtype, shape=volume.shape)
    with (
        path.open("rb") as file,
        mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapping,
    ):
        source = np.frombuffer(mapping, dtype=volume.dtype).reshape(volume.shape)
        with pytest.raises(ValueError, match="cannot establish the backing file"):
            bm4d_denoise(source, out=target, slab_depth=3)
        del source
    assert path.read_bytes() == original


def test_normalization_overflow_leaves_output_untouched(tmp_path):
    volume = np.ones((31, 4, 4), dtype=np.float32)
    volume[-1, -1, -1] = 1e30
    path = tmp_path / "output.dat"
    target = np.memmap(path, mode="w+", dtype=volume.dtype, shape=volume.shape)
    target.fill(-1)
    target.flush()
    original = path.read_bytes()
    with pytest.raises(
        ValueError, match="normalized volume intensities must be finite"
    ):
        bm4d_denoise(volume, out=target, sigma=0.01, signal_range=1e-10, slab_depth=3)
    assert path.read_bytes() == original


@pytest.mark.parametrize("failing_callback", ["read", "write"])
def test_rust_slab_io_preserves_python_exceptions(failing_callback):
    def fail(*args):
        raise OSError("slab I/O failed")

    def read(start, stop):
        return np.ones((stop - start, 4, 4), dtype=np.float32)

    def write(start, stop, slab):
        pass

    with pytest.raises(OSError, match="slab I/O failed"):
        bm3d_rust.bm4d_denoise_3d(
            (4, 4, 4),
            slab_io=(
                fail if failing_callback == "read" else read,
                fail if failing_callback == "write" else write,
            ),
        )


@pytest.mark.parametrize("value", [True, np.bool_(True)])
@pytest.mark.parametrize(
    "name", ["cube_size", "step_size", "search_window", "max_matches", "slab_depth"]
)
def test_geometry_rejects_booleans(name, value):
    with pytest.raises(ValueError, match=name):
        bm4d_denoise(np.zeros((4, 4, 4)), **{name: value})


def test_rejects_masked_volume_and_oversized_slab_depth():
    volume = np.ones((4, 4, 4))
    with pytest.raises(ValueError, match="masked array"):
        bm4d_denoise(np.ma.array(volume, mask=False))
    with pytest.raises(ValueError, match="slab_depth is too large"):
        bm4d_denoise(volume, slab_depth=2**100)


def test_full_span_fallback_at_100_voxels():
    volume = np.arange(100, dtype=np.float64).reshape((4, 5, 5)) + 50
    options = dict(sigma=2.0, search_window=3, precision="float64")
    expected = bm4d_denoise(volume - 50, signal_range=99, **options) + 50
    np.testing.assert_array_equal(bm4d_denoise(volume, **options), expected)


def test_explicit_max_matches_and_threshold_are_preserved_in_high_noise():
    noisy = np.random.default_rng(19).normal(0.5, 0.15, (10, 10, 10))
    common = dict(sigma=0.15, signal_range=1.0, search_window=5, precision="float64")
    auto = bm4d_denoise(noisy, **common)
    capped = bm4d_denoise(noisy, max_matches=16, **common)
    fixed_thresh = bm4d_denoise(noisy, threshold=2.7, **common)
    assert not np.array_equal(auto, capped)
    assert not np.array_equal(auto, fixed_thresh)


def _bin2(v):
    d, h, w = (n // 2 for n in v.shape)
    return v[: 2 * d, : 2 * h, : 2 * w].reshape(d, 2, h, 2, w, 2).mean((1, 3, 5))


def _upsample2(coarse, shape):
    # Trilinear weights 3/4 and 1/4 between cell centers, edges replicated.
    for axis, n in enumerate(shape):
        i = np.arange(n)
        last = coarse.shape[axis] - 1
        near = np.minimum(i // 2, last)
        far = np.where(i // 2 > last, last, np.clip(i // 2 + 2 * (i % 2) - 1, 0, last))
        coarse = 0.75 * coarse.take(near, axis) + 0.25 * coarse.take(far, axis)
    return coarse


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_supplied_sigma_takes_coarse_scales_from_a_binned_guide(precision):
    shape = (33, 129, 131)
    noisy = np.random.default_rng(239).normal(0.5, 0.05, shape)
    noisy[:, 40:90, 50:100] += 0.3
    noisy = noisy.astype(precision)
    options = dict(precision=precision, signal_range=4.0, step_size=4, max_matches=1)
    result, info = bm4d_denoise(noisy, sigma=0.05, return_info=True, **options)
    assert info["sigma_source"] == "supplied"
    assert info["search_window"] == "auto"
    assert info["effective_search_window"] == 7

    # Full detail filters one level at 90% of sigma. One cube per group makes the
    # result independent of the search width.
    fine = bm4d_denoise(noisy, sigma=0.05 / 0.9, detail=1, **options).astype(float)
    tolerance = 1e-5 if precision == "float32" else 1e-12

    def combine(sigma):
        guide = bm4d_denoise(_bin2(noisy), sigma=sigma, **options)
        return fine + _upsample2(guide - _bin2(fine), shape)

    np.testing.assert_allclose(
        result, combine(0.05 / np.sqrt(8)), rtol=0, atol=tolerance
    )
    assert np.abs(result - combine(0.05)).max() > 100 * tolerance

    _, info = bm4d_denoise(
        noisy, sigma=0.05, search_window=11, return_info=True, **options
    )
    assert info["effective_search_window"] == 11


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_supplied_sigma_detail_uses_the_guide_only_below_one(precision):
    noisy = np.random.default_rng(240).normal(0.5, 0.05, (32, 128, 128))

    def run(detail):
        totals = set()
        out = bm4d_denoise(
            noisy,
            sigma=0.05,
            detail=detail,
            precision=precision,
            step_size=4,
            max_matches=1,
            progress=lambda _, total: totals.add(total),
        )
        return out, max(totals)

    smooth, smooth_total = run(0)
    fine, fine_total = run(1)
    mixed, mixed_total = run(0.5)
    assert fine_total == 2 * 8 * 32 * 32
    assert smooth_total == fine_total + 2 * 4 * 16 * 16
    assert mixed_total == smooth_total + fine_total
    tolerance = 1e-6 if precision == "float32" else 1e-12
    np.testing.assert_allclose(
        mixed, 0.75 * smooth + 0.25 * fine, rtol=0, atol=tolerance
    )


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_supplied_sigma_finer_filter_keeps_the_wide_search(precision):
    noisy = np.random.default_rng(241).normal(0.5, 0.05, (32, 128, 128))
    noisy[:, 40:90, 50:100] += 0.3

    def run(detail, search_window=None):
        return bm4d_denoise(
            noisy,
            sigma=0.05,
            detail=detail,
            precision=precision,
            step_size=4,
            search_window=search_window,
            return_info=True,
        )

    smooth, info = run(0)
    assert info["effective_search_window"] == 7
    assert "fine_search_window" not in info
    fine, info = run(1)
    assert info["effective_search_window"] == 11
    assert "fine_search_window" not in info
    np.testing.assert_array_equal(fine, run(1, 11)[0])
    assert not np.array_equal(fine, run(1, 7)[0])

    mixed, info = run(0.5)
    assert info["effective_search_window"] == 7
    assert info["fine_search_window"] == 11
    weight = np.dtype(precision).type(0.25)
    np.testing.assert_array_equal(mixed, (1 - weight) * smooth + weight * fine)

    _, info = run(0.5, 5)
    assert (info["effective_search_window"], info["fine_search_window"]) == (5, 5)


def test_explicit_cube_size_is_preserved_under_high_colored_noise():
    raw = np.random.default_rng(77).normal(0.0, 0.25, (18, 18, 18))
    colored = 0.5 * raw[1:-1, 1:-1, 1:-1] + 0.35 * (
        raw[1:-1, 1:-1, :-2] + raw[1:-1, 1:-1, 2:]
    )
    common = dict(signal_range=1.0, search_window=5, step_size=4, precision="float64")
    auto = bm4d_denoise(colored, **common)
    fixed_cube = bm4d_denoise(colored, cube_size=4, **common)
    assert not np.array_equal(auto, fixed_cube)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_cancel_during_scan_and_filtering(precision):
    volume = np.arange(8**3).reshape((8, 8, 8))
    checks = iter([False, False, True])
    with pytest.raises(CancelledError):
        bm4d_denoise(
            volume, precision=precision, slab_depth=2, cancel=lambda: next(checks)
        )

    counts = []
    with pytest.raises(CancelledError):
        bm4d_denoise(
            volume,
            precision=precision,
            sigma=1.0,
            progress=lambda done, total: counts.append((done, total)),
            cancel=lambda: bool(counts),
        )
    assert counts == [(0, 54)]


def test_callback_exception_retains_type():
    def fail(done, total):
        raise RuntimeError("stop here")

    with pytest.raises(RuntimeError, match="stop here"):
        bm4d_denoise(np.ones((4, 4, 4)), progress=fail)
    with pytest.raises(ValueError, match="cancel"):
        bm4d_denoise(np.ones((4, 4, 4)), cancel=True)


@pytest.mark.parametrize(
    ("precision", "kernel"),
    [
        ("float32", bm3d_rust.bm4d_denoise_3d),
        ("float64", bm3d_rust.bm4d_denoise_3d_f64),
    ],
)
def test_public_defaults_match_rust(precision, kernel):
    volume = np.random.default_rng(8).normal(size=(7, 8, 9)).astype(precision)
    np.testing.assert_array_equal(
        bm4d_denoise(volume, precision=precision), kernel(volume)
    )


def test_column_correction_reduces_noise_and_keeps_nearby_contrast():
    rng = np.random.default_rng(71038)
    white = rng.standard_normal((88, 128, 128), dtype=np.float32)
    neighbors = sum(np.roll(white, i, axis) for axis in (1, 2) for i in (-1, 1))
    noisy = (white - 0.18 * neighbors) / np.float32(np.sqrt(1 + 4 * 0.18**2))
    column = np.s_[:, 60:68, 60:68]
    noisy[column] += (0.65 * rng.standard_normal(88))[:, None, None]
    feature = np.s_[32:56, 56:72, 76:92]
    background = np.s_[32:56, 56:72, 36:52]
    noisy[feature] += 0.6

    updates = []
    result = bm4d_denoise(
        noisy,
        step_size=4,
        search_window=1,
        max_matches=1,
        progress=lambda done, total: updates.append((done, total)),
    )

    # Exclude the axial filter boundaries.
    def column_sd(volume):
        return volume[column].mean(axis=(1, 2))[8:80].std()

    assert column_sd(result) < 0.5 * column_sd(noisy)
    assert result[feature].mean() - result[background].mean() == pytest.approx(
        0.6, abs=0.06
    )
    total = 2 * (22 * 32**2 + 11 * 16**2)
    assert updates[-1] == (total, total)
    assert [done for done, _ in updates] == sorted({done for done, _ in updates})


def _fixture_ball(sigma):
    from scipy.ndimage import gaussian_filter

    center = np.array([23.3, 23.6, 23.4])[:, None, None, None]
    radius = np.linalg.norm(np.indices((48, 48, 48)) - center, axis=0)
    return gaussian_filter(np.where(radius < 16, 200.0, 10.0), sigma)


@pytest.mark.parametrize(
    ("precision", "estimate", "run_sigma"),
    [
        ("float32", 0.7412898540496826, 0.7412990718148649),
        ("float64", 0.7412898443291327, 0.7412898443291339),
    ],
)
def test_default_estimates_on_a_rounded_ball_are_pinned(precision, estimate, run_sigma):
    volume = np.rint(_fixture_ball(1.75)).astype(precision)
    assert _estimate(volume) == estimate
    _, info = bm4d_denoise(volume, precision=precision, return_info=True)
    assert info["sigma"] == run_sigma
    assert info["sigma_source"] == "estimated"
    assert "rounded_integers" not in info


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_rounded_integers_estimates_rounding_error(precision):
    clean = _fixture_ball(1.75)
    volume = np.rint(clean).astype(precision)
    estimate = bm3d_rust.estimate_noise_sigma_3d_rust
    if precision == "float64":
        estimate = bm3d_rust.estimate_noise_sigma_3d_rust_f64
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sigma = estimate(volume, rounded_integers=True)
        _, info = bm4d_denoise(
            volume, precision=precision, return_info=True, rounded_integers=True
        )
    truth = (np.rint(clean) - clean).std()
    assert sigma == pytest.approx(truth, rel=0.1)
    assert info["sigma_source"] == "rounding"
    assert info["rounded_integers"] is True
    assert info["sigma"] == pytest.approx(sigma, rel=1e-6)
    assert "rounding_fallback" not in info


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_rounded_integers_falls_back_with_a_warning(precision):
    volume = (np.rint(_fixture_ball(1.75)) + 0.5).astype(precision)
    estimate = bm3d_rust.estimate_noise_sigma_3d_rust
    if precision == "float64":
        estimate = bm3d_rust.estimate_noise_sigma_3d_rust_f64
    with pytest.warns(RuntimeWarning, match="rounded_integers ignored"):
        assert estimate(volume, rounded_integers=True) == estimate(volume)
    with pytest.warns(RuntimeWarning, match="rounded_integers ignored"):
        _, info = bm4d_denoise(
            volume, precision=precision, return_info=True, rounded_integers=True
        )
    _, default = bm4d_denoise(volume, precision=precision, return_info=True)
    assert info["sigma"] == default["sigma"]
    assert info["sigma_source"] == "estimated"
    assert info["rounding_fallback"] == "values are not all integers from 0 to 255"


def test_rounded_integers_requires_boolean():
    with pytest.raises(TypeError, match="rounded_integers must be a bool"):
        bm4d_denoise(np.zeros((8, 8, 8)), rounded_integers=1)
