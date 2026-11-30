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
