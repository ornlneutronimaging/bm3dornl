import sys
import warnings

import numpy as np
import pytest

from bm3dornl import bm3d_rust
from bm3dornl._env import DEPRECATED_ENV_SETTINGS
from bm3dornl.bm3d import bm3d_ring_artifact_removal
from bm3dornl.utils import estimate_noise_sigma

IMAGE = np.zeros((32, 32), np.float32)


@pytest.fixture
def clean_env(monkeypatch):
    for name in DEPRECATED_ENV_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    "call",
    [
        lambda: bm3d_ring_artifact_removal(IMAGE, mode="generic"),
        lambda: estimate_noise_sigma(IMAGE),
    ],
    ids=["bm3d_ring_artifact_removal", "estimate_noise_sigma"],
)
def test_deprecated_env_setting_warns_with_its_replacement(clean_env, call):
    clean_env.setenv("BM3D_PROFILE_TIMING", "0")
    with pytest.warns(
        DeprecationWarning, match=r"BM3D_PROFILE_TIMING: tuning\['profile_timing'\]"
    ):
        call()


def test_hadamard_setting_names_no_python_replacement(clean_env):
    clean_env.setenv("BM3D_USE_HADAMARD", "0")
    with pytest.warns(
        DeprecationWarning, match="BM3D_USE_HADAMARD: no Python replacement"
    ):
        bm3d_ring_artifact_removal(IMAGE, mode="generic")


def test_no_warning_without_env_settings(clean_env):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        bm3d_ring_artifact_removal(IMAGE, mode="generic")
        estimate_noise_sigma(IMAGE)


@pytest.mark.parametrize(
    "call, error",
    [
        (lambda: bm3d_ring_artifact_removal(IMAGE, mode=3), TypeError),
        (lambda: bm3d_ring_artifact_removal(IMAGE, tuning={"tile": 64}), ValueError),
        (
            lambda: bm3d_ring_artifact_removal(
                IMAGE, tuning=[("profile_timing", True)]
            ),
            TypeError,
        ),
        (lambda: estimate_noise_sigma(IMAGE, max_columns=-1), OverflowError),
    ],
    ids=["mode", "tuning key", "tuning type", "max_columns"],
)
def test_argument_errors_raise_before_the_warning(clean_env, call, error):
    clean_env.setenv("BM3D_PROFILE_TIMING", "0")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(error):
            call()


def test_unknown_tuning_key_raises_for_an_empty_multiscale_stack():
    empty = np.zeros((0, 32, 64), np.float32)
    with pytest.raises(ValueError, match="unknown tuning key"):
        bm3d_ring_artifact_removal(empty, multiscale=True, tuning={"tile": 64})


def test_tuning_sigma_cap_reaches_auto_sigma():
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


TIMING = {"profile_timing": True}
SMALL = np.random.default_rng(7).random((32, 64))


@pytest.mark.parametrize(
    "call, marker",
    [
        (
            lambda: bm3d_ring_artifact_removal(SMALL.astype(np.float32), tuning=TIMING),
            "bm3d_orch_profile",
        ),
        (
            lambda: bm3d_ring_artifact_removal(
                np.stack([SMALL] * 2).astype(np.float32), tuning=TIMING
            ),
            "bm3d_profile",
        ),
        (
            lambda: bm3d_ring_artifact_removal(
                SMALL.astype(np.float32), multiscale=True, num_scales=1, tuning=TIMING
            ),
            "size=32x32",
        ),
        (
            lambda: bm3d_rust.bm3d_ring_artifact_removal_2d_f64(
                SMALL, "streak", tuning=TIMING
            ),
            "bm3d_orch_profile",
        ),
        (
            lambda: bm3d_rust.multiscale_bm3d_streak_removal_2d_f64(
                SMALL, num_scales=1, tuning=TIMING
            ),
            "size=32x32",
        ),
    ],
    ids=["2d", "stack", "multiscale", "2d f64", "multiscale f64"],
)
def test_tuning_reaches_the_rust_pipeline(clean_env, capfd, call, marker):
    call()
    assert marker in capfd.readouterr().err


def test_estimate_noise_sigma_max_columns():
    rng = np.random.default_rng(6)
    image = rng.normal(size=(32, 300)).astype(np.float32)
    assert estimate_noise_sigma(image, max_columns=0) == estimate_noise_sigma(
        image, max_columns=300
    )
    assert estimate_noise_sigma(image, max_columns=0) != estimate_noise_sigma(
        image, max_columns=40
    )


@pytest.mark.parametrize(
    "tuning, error",
    [
        ({"transform_cache_capacity": -1}, ValueError),
        ({"aggregation_tile_size": 1.5}, ValueError),
        ({"aggregation_tile_size": True}, ValueError),
        ({"profile_timing": 1}, TypeError),
        ({1: 0, "typo": 0}, ValueError),
        ({"aggregation_tile_size": 1 << 100}, ValueError),
    ],
)
def test_invalid_tuning_values_raise_for_any_stack_length(tuning, error):
    for shape in [(0, 32, 64), (1, 32, 64)]:
        with pytest.raises(error):
            bm3d_ring_artifact_removal(
                np.zeros(shape, np.float32), multiscale=True, tuning=tuning
            )


@pytest.mark.parametrize(
    "tuning, error",
    [
        ({"sigma_estimate_max_columns": True}, ValueError),
        ({"sigma_estimate_max_columns": np.bool_(True)}, ValueError),
        ({"aggregation_tile_size": sys.maxsize + 1}, ValueError),
        ({1: 0}, ValueError),
        ({"typo": 0}, ValueError),
    ],
)
def test_bindings_reject_what_the_wrapper_rejects(tuning, error):
    with pytest.raises(error):
        bm3d_rust.bm3d_ring_artifact_removal_2d(
            SMALL.astype(np.float32), "generic", tuning=tuning
        )


def test_huge_cache_capacity_does_not_overflow():
    out = bm3d_ring_artifact_removal(
        np.random.default_rng(8).random((16, 16)).astype(np.float32),
        mode="generic",
        tuning={"transform_cache_capacity": sys.maxsize},
    )
    assert out.shape == (16, 16)


def test_numpy_scalars_are_accepted_everywhere():
    tuning = {"aggregation_tile_size": np.int64(64), "profile_timing": np.bool_(False)}
    bm3d_ring_artifact_removal(SMALL.astype(np.float32), mode="generic", tuning=tuning)
    bm3d_rust.bm3d_ring_artifact_removal_2d(
        SMALL.astype(np.float32), "generic", tuning=tuning
    )
