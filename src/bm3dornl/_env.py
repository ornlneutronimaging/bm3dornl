"""Deprecation warning for the BM3D_* environment settings."""

import os
import warnings

DEPRECATED_ENV_SETTINGS = (
    "BM3D_AGGREGATION_TILE_SIZE",
    "BM3D_TRANSFORM_CACHE_CAPACITY",
    "BM3D_PROFILE_TIMING",
    "BM3D_USE_HADAMARD",
    "BM3D_SIGMA_EST_MAX_COLUMNS",
)


def warn_deprecated_env_settings():
    """Warn the caller's caller when any deprecated setting is present in the environment."""
    names = [name for name in DEPRECATED_ENV_SETTINGS if name in os.environ]
    if names:
        warnings.warn(
            f"Environment settings {', '.join(names)} are deprecated and stop "
            "working in the release after 0.13.0. Pass the `tuning` argument "
            "(`max_columns` for estimate_noise_sigma) instead.",
            DeprecationWarning,
            stacklevel=3,
        )
