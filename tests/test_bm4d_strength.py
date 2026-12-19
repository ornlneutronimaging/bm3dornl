"""BM4D noise strength and working precision."""

import hashlib

import numpy as np
import pytest

from bm3dornl import bm4d_denoise


@pytest.mark.parametrize(
    "precision,digest",
    [
        ("float32", "7cbe0b0d3739f2389d44d63b11eac147594676f0fdf75b856e01892f10b548ea"),
        ("float64", "60d75dcd35936e54e99a1404f8c44359607515a9a95a837776088821b91b95be"),
    ],
)
def test_strength_default_matches_0140(precision, digest):
    x = np.random.default_rng(341).integers(-128, 128, (8, 9, 10))
    y = bm4d_denoise(x, precision=precision)
    assert hashlib.sha256(y.tobytes()).hexdigest() == digest
    assert bm4d_denoise(x, precision=precision, strength=1).tobytes() == y.tobytes()


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_strength_scales_smoothing(precision):
    x = np.random.default_rng(35).normal(size=(12, 16, 16))
    levels = []
    for strength in (1.0, 0.85, 0.7, 0.6, 0.5):
        y, info = bm4d_denoise(
            x, precision=precision, strength=strength, return_info=True
        )
        assert info["strength"] == pytest.approx(strength)
        assert info["sigma_source"] == "estimated"
        levels.append((info["sigma"], y.std()))
    assert len({sigma for sigma, _ in levels}) == 1
    assert np.all(np.diff([sd for _, sd in levels]) > 0)
    replay = bm4d_denoise(x, precision=precision, sigma=0, strength=info["strength"])
    assert replay.tobytes() == y.tobytes()


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, -np.inf, True])
def test_strength_domain(value):
    with pytest.raises(ValueError, match="strength"):
        bm4d_denoise(np.zeros((8, 8, 8)), strength=value)


def test_strength_requires_estimation():
    with pytest.raises(ValueError, match="strength"):
        bm4d_denoise(np.ones((8, 8, 8)), sigma=0.2, strength=0.7)
