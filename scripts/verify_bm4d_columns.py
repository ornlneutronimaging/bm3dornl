"""Measure faint-box contrast and column artifacts through the BM4D default.

For a new seed, use --save-baseline with a build omitting only the final
column blend, then --baseline with the default build and the same seed.
"""

import argparse
from pathlib import Path

import numpy as np

from bm3dornl import bm4d_denoise


LEVELS = np.array([0.1, 0.2, 0.3, 0.5])
CENTERS = (72, 216)
# No-blend responses by SD and location (near, far, on), then no-feature column RMS.
CONTROLS = {
    71038: (
        np.array(
            [
                [
                    0.575757687,
                    0.573805604,
                    0.574056770,
                    0.575030854,
                    0.450791718,
                    1.256400313,
                ],
                [
                    0.838291415,
                    0.820994247,
                    0.839265179,
                    0.821893990,
                    0.441676484,
                    0.788888825,
                ],
                [
                    0.920587281,
                    0.899757459,
                    0.921259047,
                    0.899739917,
                    0.116210467,
                    0.755827657,
                ],
                [
                    0.938866576,
                    0.965457355,
                    0.938639104,
                    0.965478661,
                    0.774257444,
                    0.444036023,
                ],
            ]
        ),
        0.28383526607012505,
    ),
    71040: (
        np.array(
            [
                [
                    0.516172829,
                    0.650683145,
                    0.509343925,
                    0.652579107,
                    0.823028580,
                    0.565065286,
                ],
                [
                    0.794265765,
                    0.778718764,
                    0.792967216,
                    0.780533610,
                    0.530896307,
                    0.527438183,
                ],
                [
                    0.874176760,
                    0.902388745,
                    0.874945781,
                    0.902890902,
                    0.390113622,
                    0.249979611,
                ],
                [
                    0.944522869,
                    0.949231450,
                    0.943989006,
                    0.949646900,
                    0.675575795,
                    0.493701210,
                ],
            ]
        ),
        0.18221626922691436,
    ),
}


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


def footprint(i, seed):
    """Place an 8 × 8 × 24 box on the column, varying depth and plane-pair alignment."""
    z = 24 + 48 * ((i + seed) % 4) + (seed // 4) % 2
    return np.s_[z - 12 : z + 12, 68:76, 68:76]


def measure(seed):
    """Return signed box responses, column mean RMS and the no-feature footprint."""
    background, signal = phantom(seed)
    plain = bm4d_denoise(background)
    response = bm4d_denoise(background + signal) - plain
    contrasts = np.empty((len(LEVELS), 6))
    for j, sign in enumerate((-1, 1)):
        signal.fill(0)
        for i, level in enumerate(LEVELS):
            for k, x in enumerate(CENTERS):
                contrasts[i, 2 * k + j] = (
                    sign * response[box(i, x, sign)].mean(dtype=float) / level
                )
            signal[footprint(i, seed)] = sign * level
        overlap = bm4d_denoise(background + signal) - plain
        for i, level in enumerate(LEVELS):
            contrasts[i, 4 + j] = (
                sign * overlap[footprint(i, seed)].mean(dtype=float) / level
            )

    column = plain[:, 68:76, 68:76]
    rms = np.sqrt(np.mean(column.mean(axis=(1, 2), dtype=float) ** 2))
    return (
        contrasts,
        rms,
        np.stack([plain[footprint(i, seed)] for i in range(len(LEVELS))]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, help="run one seed instead of both stored controls"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--save-baseline", type=Path, help="save the no-blend control")
    group.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.seed is None and (args.baseline or args.save_baseline):
        parser.error("a baseline file needs an explicit --seed")
    if args.seed is None:
        before, after = [], []
        for seed, (reference, rms) in CONTROLS.items():
            before.append(rms)
            after.append(verify(seed, reference, rms))
        # Every seed contributes the same number of noise-only planes.
        reduction = 1 - np.linalg.norm(after) / np.linalg.norm(before)
        print("Pooled column RMS reduction", reduction)
        if reduction < 0.2:
            raise AssertionError("pooled column RMS reduction below 20%")
        return
    if args.save_baseline:
        contrast, rms, column = measure(args.seed)
        np.savez(
            args.save_baseline, seed=args.seed, contrast=contrast, rms=rms, plain=column
        )
        return
    plain = None
    if args.baseline:
        with np.load(args.baseline) as baseline:
            if args.seed != baseline["seed"]:
                parser.error("baseline seed must match --seed")
            reference = baseline["contrast"]
            reference_rms = baseline["rms"].item()
            plain = baseline["plain"]
    elif args.seed in CONTROLS:
        reference, reference_rms = CONTROLS[args.seed]
    else:
        parser.error("custom seeds need a paired control")
    verify(args.seed, reference, reference_rms, plain)


def verify(seed, reference, reference_rms, plain=None):
    """Check contrast, column RMS and correction activity against a matched control."""
    contrast, rms, column = measure(seed)
    print("Seed", seed, "rows", LEVELS, "columns near -/+, far -/+, on -/+")
    print("Contrast fractions", contrast, "column RMS", rms)
    if (
        reference.shape != contrast.shape
        or not np.isfinite(reference).all()
        or not np.all(reference > 0)
        or not np.isfinite(reference_rms)
        or reference_rms <= 0
        or (plain is not None and plain.shape != column.shape)
    ):
        raise ValueError("invalid control")
    retained = contrast / reference
    print("Retained fractions", retained)
    print("Column RMS reduction", 1 - rms / reference_rms)
    if plain is not None:
        changed = np.count_nonzero(plain != column, axis=(1, 2, 3))
        print("Changed voxels per no-feature footprint", changed)
        if not np.all(changed):
            raise AssertionError("inactive correction in a tested footprint")
    if not rms < reference_rms:
        raise AssertionError("column RMS did not decrease")
    np.testing.assert_allclose(
        contrast[:, :2].mean(axis=1), contrast[:, 2:4].mean(axis=1), rtol=0, atol=0.03
    )
    np.testing.assert_allclose(retained[:, :4], 1, rtol=0, atol=1e-6)
    if not np.all(retained[:, 4:] >= 0.97):
        raise AssertionError("on-column contrast retention below 97%")
    return rms


if __name__ == "__main__":
    main()
