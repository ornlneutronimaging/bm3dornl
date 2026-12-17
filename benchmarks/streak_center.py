"""Measure central peaks and column bias after single-scale streak filtering and ramp FBP."""

import argparse
import csv
import sys
from itertools import product

import numpy as np
from scipy.ndimage import shift
from skimage.transform import iradon

from bm3dornl.bm3d import bm3d_ring_artifact_removal


def phantom(offset, size=193):
    angles = np.linspace(0, np.pi, 180, endpoint=False)[:, None]
    x = np.arange(size) - size // 2 - offset

    def chord(radius, cx, cy):
        distance = x - cx * np.cos(angles) - cy * np.sin(angles)
        return np.sqrt(np.maximum(0, 1 - (distance / radius) ** 2))

    return 1.2 * chord(72, 0, 0) + 0.4 * chord(12, 39, 11) - 0.25 * chord(7, -32, 26)


def observe(truth, counts, seed):
    rng = np.random.default_rng(seed)
    photons = rng.poisson(counts * np.exp(-truth))
    return -np.log(np.maximum(photons, 0.5) / counts)


def reconstruct(sinogram, offset):
    aligned = shift(sinogram, (0, -offset), order=1, mode="nearest")
    return iradon(
        aligned.T, theta=np.arange(len(sinogram)), filter_name="ramp", circle=True
    )


def center_scores(error):
    y, x = np.indices(error.shape)
    radius = np.hypot(y - error.shape[0] // 2, x - error.shape[1] // 2)
    background = error[(radius >= 10) & (radius < 22)]
    centered = error - background.mean()
    radial = [centered[np.rint(radius) == i].mean() for i in range(7)]
    return centered[radius <= 3].mean(), max(radial), background.std()


def ring_error(error):
    y, x = np.indices(error.shape)
    r_bin = np.rint(np.hypot(y - error.shape[0] // 2, x - error.shape[1] // 2)).astype(
        int
    )
    limit = error.shape[0] // 2
    inside = r_bin < limit
    bins = r_bin[inside]
    counts = np.bincount(bins, minlength=limit)
    sums = np.bincount(bins, weights=error[inside], minlength=limit)
    radial_mean = np.divide(
        sums, counts, out=np.zeros(limit, dtype=np.float64), where=counts > 0
    )
    return float(np.sqrt(np.mean(radial_mean[bins] ** 2)))


def low_frequency(error):
    # A vertical stripe contributes to the zero angular frequency row.
    spectrum = np.fft.rfft(error.mean(axis=0), norm="forward")
    return spectrum[0].real, np.linalg.norm(spectrum[1:6])


def rms(x):
    return np.sqrt(np.mean(x**2))


def sweep():
    for offset in (0, 0.5, -1.5, 2):
        truth = phantom(offset)
        target = reconstruct(truth, offset)
        for counts, seed in product((20, 100, 500, 5000), range(4)):
            noisy = observe(truth, counts, seed)
            before = reconstruct(noisy, offset)
            bias, peak, scatter = center_scores(before - target)
            for width, patch in product((0.3, 0.6, 1.2), (4, 8, 16)):
                filtered = bm3d_ring_artifact_removal(
                    noisy, mode="streak", psd_width=width, patch_size=patch
                )
                after = reconstruct(filtered, offset)
                post_bias, post_peak, _ = center_scores(after - target)
                yield (
                    offset,
                    counts,
                    seed,
                    width,
                    patch,
                    bias,
                    post_bias,
                    peak,
                    post_peak,
                    scatter,
                    rms(noisy - truth),
                    rms(filtered - truth),
                    rms(before - target),
                    rms(after - target),
                    ring_error(before - target),
                    ring_error(after - target),
                    rms((noisy - truth).mean(axis=0)),
                    rms((filtered - truth).mean(axis=0)),
                    *low_frequency(noisy - truth),
                    *low_frequency(filtered - truth),
                    *low_frequency(filtered - noisy),
                )


def shell(offset):
    x = np.arange(256) - 128 - offset
    angles = np.deg2rad(np.arange(360))[:, None]

    def chord(radius):
        d = (x - 3 * np.cos(angles)) / radius
        return np.sqrt(np.maximum(0, 1 - d**2))

    return 0.18 * (chord(85) - chord(81) * 81 / 85)


def shell_sweep():
    for counts, seed, offset in product((200, 1000, 5000), range(8), (0, 0.5, 3.5)):
        truth = shell(offset)
        target = reconstruct(truth, offset)
        noisy = observe(truth, counts, seed + 100)
        gain = np.random.default_rng(seed + 77).normal(0, 0.004, truth.shape[1])
        gain[[75, 198]] += [0.018, -0.018]
        striped = noisy + gain
        rows = np.arange(len(truth))
        cols = np.argmax(np.abs(np.diff(truth[:, 150:], axis=1)), axis=1) + 150

        def edge(image):
            return np.mean(image[rows, cols + 1] - image[rows, cols])

        def scores(image):
            error = reconstruct(image, offset) - target
            return (
                *center_scores(error),
                rms(image - truth),
                rms(error),
                ring_error(error),
                *low_frequency(image - truth),
                rms((image - truth).mean(axis=0)),
                rms((image - noisy).mean(axis=0)),
                edge(image) / edge(truth),
            )

        yield (
            counts,
            seed,
            offset,
            *scores(striped),
            *scores(bm3d_ring_artifact_removal(striped)),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shell",
        action="store_true",
        help="Use a weak shell with detector gain errors.",
    )
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    if args.shell:
        names = "bias peak scatter sino fbp ring dc low col_truth stripe sharp".split()
        writer.writerow(
            ["counts", "seed", "offset", *names, *["post_" + n for n in names]]
        )
        writer.writerows(shell_sweep())
        sys.exit()
    writer.writerow(
        "offset counts seed width patch bias post_bias peak post_peak scatter "
        "sino post_sino fbp post_fbp ring post_ring col_truth post_col_truth "
        "dc low post_dc post_low delta_dc delta_low".split()
    )
    writer.writerows(sweep())
