import warnings

import numpy as np
import pytest

from bm3dornl._env import DEPRECATED_ENV_SETTINGS
from bm3dornl.bm3d import bm3d_ring_artifact_removal
from bm3dornl.utils import estimate_noise_sigma

IMAGE = np.zeros((32, 32), np.float32)


@pytest.mark.parametrize(
    "call",
    [
        lambda: bm3d_ring_artifact_removal(IMAGE, mode="generic"),
        lambda: estimate_noise_sigma(IMAGE),
    ],
    ids=["bm3d_ring_artifact_removal", "estimate_noise_sigma"],
)
def test_deprecated_env_setting_warns(monkeypatch, call):
    monkeypatch.setenv("BM3D_PROFILE_TIMING", "0")
    with pytest.warns(DeprecationWarning, match="BM3D_PROFILE_TIMING"):
        call()


def test_no_warning_without_env_settings(monkeypatch):
    for name in DEPRECATED_ENV_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        bm3d_ring_artifact_removal(IMAGE, mode="generic")
        estimate_noise_sigma(IMAGE)


def test_invalid_arguments_raise_before_the_warning(monkeypatch):
    monkeypatch.setenv("BM3D_PROFILE_TIMING", "0")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(TypeError):
            bm3d_ring_artifact_removal(IMAGE, mode=3)


def test_tuning_argument_reaches_auto_sigma():
    rng = np.random.default_rng(5)
    image = (rng.normal(0.0, 0.05, (32, 96)) + np.arange(96) % 5 * 0.02).astype(
        np.float32
    )

    def run(cap):
        return bm3d_ring_artifact_removal(
            image,
            mode="generic",
            sigma_random=0.0,
            tuning={"sigma_estimate_max_columns": cap},
        )

    np.testing.assert_array_equal(run(0), run(96))
    assert not np.array_equal(run(0), run(7))


def test_tuning_argument_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown tuning key"):
        bm3d_ring_artifact_removal(IMAGE, mode="generic", tuning={"tile": 64})


def test_estimate_noise_sigma_max_columns():
    rng = np.random.default_rng(6)
    image = rng.normal(size=(32, 300)).astype(np.float32)
    assert estimate_noise_sigma(image, max_columns=0) == estimate_noise_sigma(
        image, max_columns=300
    )
    assert estimate_noise_sigma(image, max_columns=0) != estimate_noise_sigma(
        image, max_columns=40
    )
