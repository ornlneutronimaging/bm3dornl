"""Measure faint-box contrast and column artifacts through the BM4D default.

The default seed has a stored control without column averaging. For other seeds,
use --save-baseline with a build omitting only the final column blend, then
--baseline with the default build.
"""

import argparse
from pathlib import Path

import numpy as np

from bm3dornl import bm4d_denoise


LEVELS = np.array([0.1, 0.2, 0.3, 0.5])
CENTERS = (72, 216)
CONTROL_SEED = 61007
# Signed response divided by injected contrast, near and far, without the blend.
CONTROL_CONTRAST = np.array(
    [
        [0.5811382174, 0.5851420133],
        [0.8145112510, 0.8139595068],
        [0.8952224114, 0.8952492626],
        [0.9434845291, 0.9438162460],
    ]
)
CONTROL_RMS = 0.2184522209


def phantom(seed):
    """Return matched backgrounds with a noisy column and paired signed boxes."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal((192, 144, 144), dtype=np.float32)
    neighbors = sum(np.roll(white, i, axis) for axis in (1, 2) for i in (-1, 1))
    # Unit variance after in-plane filtering keeps contrasts in noise SD units.
    tile = (white - 0.18 * neighbors) / np.float32(np.sqrt(1 + 4 * 0.18**2))
    background = np.tile(tile, (1, 1, 2))
    z = np.arange(len(tile))
    column = 0.65 * rng.standard_normal(len(tile)) + 0.08 * np.sin(2 * np.pi * z / 32)
    background[:, 68:76, 68:76] += column[:, None, None]
    signal = np.zeros_like(background)
    for i, level in enumerate(LEVELS):
        for x in CENTERS:
            for sign in (-1, 1):
                signal[box(i, x, sign)] = sign * level
    return background, signal


def box(i, x, sign):
    """Index a 24 × 16 × 16 box displaced 24 voxels from the column axis."""
    z = 24 + 48 * i
    cx = x + sign * 24
    return np.s_[z - 12 : z + 12, 64:80, cx - 8 : cx + 8]


def measure(seed):
    """Return recovered fractions of injected contrast and column mean RMS."""
    background, signal = phantom(seed)
    plain = bm4d_denoise(background)
    result = bm4d_denoise(background + signal)
    # Paired subtraction removes the response to the same noise realization.
    response = result - plain
    contrasts = np.empty((len(LEVELS), 2))
    for i, level in enumerate(LEVELS):
        for j, x in enumerate(CENTERS):
            contrasts[i, j] = sum(
                sign * response[box(i, x, sign)].mean(dtype=float) for sign in (-1, 1)
            ) / (2 * level)
    column = result[:, 68:76, 68:76].mean(axis=(1, 2), dtype=float)
    return contrasts, np.sqrt(np.mean(column**2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=CONTROL_SEED)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-baseline", type=Path, help="save the no-blend control")
    group.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    reference, reference_rms = CONTROL_CONTRAST, CONTROL_RMS
    if args.baseline:
        with np.load(args.baseline) as baseline:
            if args.seed != baseline["seed"]:
                parser.error("baseline seed must match --seed")
            reference = baseline["contrast"]
            reference_rms = baseline["rms"].item()
    elif args.seed != CONTROL_SEED and not args.save_baseline:
        parser.error("custom seeds need a paired control")

    contrast, rms = measure(args.seed)
    print("Contrast fractions near and far", contrast, "column RMS", rms)
    if args.save_baseline:
        np.savez(args.save_baseline, seed=args.seed, contrast=contrast, rms=rms)
        return
    if (
        reference.shape != contrast.shape
        or not np.all(reference > 0)
        or reference_rms <= 0
    ):
        parser.error("invalid control")
    retained = contrast / reference
    print("Retained fractions near and far", retained)
    print("Column RMS reduction", 1 - rms / reference_rms)
    if not rms < reference_rms:
        raise AssertionError("column RMS did not decrease")
    np.testing.assert_allclose(contrast[:, 0], contrast[:, 1], rtol=0, atol=0.03)
    np.testing.assert_allclose(retained[:, 0], retained[:, 1], rtol=0, atol=0.03)
    if not np.all(retained >= 0.97):
        raise AssertionError(
            "faint-box contrast fell by more than three percentage points"
        )


if __name__ == "__main__":
    main()
