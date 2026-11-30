"""Deprecation warning for the BM3D_* environment settings, and `tuning` validation."""

import functools
import operator
import os
import sys
import warnings

import numpy as np

TUNING_KEYS = (
    "aggregation_tile_size",
    "transform_cache_capacity",
    "profile_timing",
    "sigma_estimate_max_columns",
)

# Replacement named in the warning for each deprecated setting.
DEPRECATED_ENV_SETTINGS = {
    "BM3D_AGGREGATION_TILE_SIZE": "tuning['aggregation_tile_size']",
    "BM3D_TRANSFORM_CACHE_CAPACITY": "tuning['transform_cache_capacity']",
    "BM3D_PROFILE_TIMING": "tuning['profile_timing']",
    "BM3D_SIGMA_EST_MAX_COLUMNS": (
        "tuning['sigma_estimate_max_columns'], or max_columns in estimate_noise_sigma"
    ),
    "BM3D_USE_HADAMARD": "no Python replacement; Python then always uses the FFT transform",
}


def check_tuning(tuning):
    """Raise when `tuning` is not None or a dict of known keys with valid values."""
    if tuning is None:
        return
    if not isinstance(tuning, dict):
        raise TypeError(f"tuning must be a dict or None, got {type(tuning).__name__}")
    unknown = [key for key in tuning if key not in TUNING_KEYS]
    if unknown:
        raise ValueError(
            f"unknown tuning key(s) {unknown}; expected {', '.join(TUNING_KEYS)}"
        )
    for key, value in tuning.items():
        if value is None:
            continue
        if key == "profile_timing":
            if not isinstance(value, (bool, np.bool_)):
                raise TypeError(f"tuning['{key}'] must be a bool or None")
            continue
        message = f"tuning['{key}'] must be an int from 0 to {sys.maxsize}, or None"
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(message)
        try:
            number = operator.index(value)
        except TypeError:
            raise ValueError(message) from None
        if not 0 <= number <= sys.maxsize:
            raise ValueError(message)


def warns_on_deprecated_env_settings(func):
    """Warn the caller after `func` returns when a deprecated setting is in the environment."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        present = [name for name in DEPRECATED_ENV_SETTINGS if name in os.environ]
        if present:
            guidance = "; ".join(
                f"{name}: {DEPRECATED_ENV_SETTINGS[name]}" for name in present
            )
            warnings.warn(
                "BM3D_* environment settings are deprecated and stop working in the "
                f"release after 0.13.0. Replacements: {guidance}.",
                DeprecationWarning,
                stacklevel=2,
            )
        return result

    return wrapper
