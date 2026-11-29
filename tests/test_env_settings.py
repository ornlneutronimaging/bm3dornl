import warnings

import numpy as np
import pytest

from bm3dornl.bm3d import bm3d_ring_artifact_removal


def test_deprecated_env_setting_warns(monkeypatch):
    monkeypatch.setenv("BM3D_PROFILE_TIMING", "0")
    with pytest.warns(DeprecationWarning, match="BM3D_PROFILE_TIMING"):
        bm3d_ring_artifact_removal(np.zeros((32, 32), np.float32), mode="generic")


def test_no_warning_without_env_settings(monkeypatch):
    for name in (
        "BM3D_AGGREGATION_TILE_SIZE",
        "BM3D_TRANSFORM_CACHE_CAPACITY",
        "BM3D_PROFILE_TIMING",
        "BM3D_USE_HADAMARD",
        "BM3D_SIGMA_EST_MAX_COLUMNS",
    ):
        monkeypatch.delenv(name, raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        bm3d_ring_artifact_removal(np.zeros((32, 32), np.float32), mode="generic")
