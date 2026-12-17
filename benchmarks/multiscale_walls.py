"""Score each wall independently. Run once per build and join by case and side.

The full gap sweep makes 8,748 filter calls. The controls and disc are smaller.
"""

import argparse
import csv
import sys
from itertools import product

import numpy as np

from bm3dornl import bm3d_rust


def remove(x, sigma, logged=False):
    return bm3d_rust.multiscale_bm3d_streak_removal_2d(
        np.ascontiguousarray(x, dtype=np.float32),
        num_scales=3,
        sigma_random=sigma,
        log_domain_input=logged,
    )


def rms(x):
    return np.sqrt(np.mean(x**2))


def edge_cases():
    for gap, contrast, width, seed, mirror in product(
        range(27), (0.05, 0.1, 0.3), (1, 4, 5, 6, 8, 12), range(3), (0, 1)
    ):
        truth = np.ones((128, 384))
        truth[:, 72:280] -= contrast
        x = truth + np.random.default_rng(100 + seed).normal(0, 0.01, truth.shape)
        x[:, 280 + gap : 280 + gap + width] -= 0.035
        x[:, 72 - gap - width : 72 - gap] += 0.035
        x = x.astype(np.float32)
        for sigma in (0.0, 0.01, 0.1):
            y = remove(x[:, ::-1] if mirror else x, sigma)
            if mirror:
                y = y[:, ::-1]
            for side, sign, inside, outside, start in [
                ("R" if mirror else "L", 1, 72, 71, 72 - gap - width),
                ("L" if mirror else "R", -1, 279, 280, 280 + gap),
            ]:
                scores = []
                for image in (x, y):
                    bias = (image - truth).mean(axis=0)
                    scores.extend(
                        [
                            (image[:, outside] - image[:, inside]).mean() / contrast,
                            np.abs(bias[start : start + width]).mean(),
                            rms(image - truth),
                        ]
                    )
                yield contrast, width, gap, seed, mirror, sigma, side, sign, *scores


def disc(seed, crop):
    x = np.arange(725) - 362
    chord = np.sqrt(np.maximum(0, 1 - (x / 289) ** 2))
    truth = np.broadcast_to(np.exp(-1.8 * chord), (401, 725))
    stripes = np.zeros(725)
    stripes[[120, 385, 640, 655, 665, 677, 695]] = [
        -0.04,
        0.04,
        0.05,
        0.04,
        -0.05,
        0.05,
        -0.05,
    ]
    noisy = truth + stripes + np.random.default_rng(seed).normal(0, 0.01, truth.shape)
    region = np.s_[:, crop : 725 - crop]
    return truth[region], noisy[region].astype(np.float32)


def disc_cases():
    for seed, crop, sigma in product(range(4), (0, 7, 19, 32), (0.0, 0.01, 0.1, 1.0)):
        truth, x = disc(seed, crop)
        y = remove(x, sigma)
        for side, outside, inside in [
            ("L", 73 - crop, 74 - crop),
            ("R", 651 - crop, 650 - crop),
        ]:
            contrast = truth[0, outside] - truth[0, inside]

            def edge(image):
                return (image[:, outside] - image[:, inside]).mean() / contrast

            bias = (y - truth).mean(axis=0)
            yield (
                seed,
                crop,
                sigma,
                side,
                edge(x),
                edge(y),
                rms(y - truth),
                *(
                    bias[j - crop] if crop <= j < 725 - crop else ""
                    for j in (120, 385, 640, 655, 665, 677, 695)
                ),
            )


def controls():
    t, x = np.indices((128, 384))
    for name, steps in [
        ("can", [(88, -0.6), (91, 0.4), (290, -0.4), (293, 0.6)]),
        ("close", [(120, -0.2), (128, -0.2)]),
        ("pin", [(152, -0.2), (232, 0.2)]),
        ("border", [(3, -0.2), (381, 0.2)]),
        ("slope", [(192, -0.2)]),
    ]:
        truth = sum(delta * (x >= pos) for pos, delta in steps)
        if name == "slope":
            truth += 0.002 * x
        yield name, truth, [pos for pos, _ in steps]
    for motion in (1, 2, 3):
        edge = 192 + np.rint(motion * np.cos(t[:, 0] * np.pi / 64)).astype(int)
        yield f"motion{motion}", -0.2 * (x >= edge[:, None]), [edge]


def control_cases():
    rows = np.arange(128)
    for name, truth, edges in controls():
        for seed, noise in product(range(3), (0.0, 0.005, 0.01, 0.02)):
            x = truth + np.random.default_rng(seed).normal(0.0, noise, truth.shape)
            if name == "slope":
                x[:, 201:209] += 0.08
            x = x.astype(np.float32)
            for sigma in (0.0, 0.01, 0.1):
                y = remove(x, sigma, logged=True)
                for i, edge in enumerate(edges):

                    def jump(z):
                        return (z[rows, edge] - z[rows, edge - 1]).mean()

                    near = edge[:, None] if np.ndim(edge) else edge
                    sites = np.clip(near + np.arange(-5, 5), 0, x.shape[1] - 1)
                    change = (y - x)[rows[:, None], sites]
                    if name == "slope":
                        change = (y - x)[:, np.r_[192:201, 209:218]]
                    yield (
                        name,
                        seed,
                        noise,
                        sigma,
                        i,
                        jump(x) / jump(truth),
                        jump(y) / jump(truth),
                        np.max(np.abs(change)),
                        rms(y - truth),
                        np.abs((y - truth)[:, 201:209].mean(axis=0)).mean()
                        if name == "slope"
                        else "",
                    )


def weak_stripe_cases():
    views, cols = 1200, 384
    bin_factor = 5
    for contrast, noise, mult, seed in product(
        (0.05, 0.2), (0.01, 0.02, 0.03), (0.25, 0.5, 0.75, 1.0, 2.0), range(3)
    ):
        sigma_b = noise / np.sqrt(bin_factor)
        amp = mult * sigma_b
        truth = np.zeros((views, cols))
        truth[:, :128] = contrast
        noisy = truth + np.random.default_rng(300 + seed).normal(
            0.0, noise, truth.shape
        )
        x = noisy.copy()
        x[:, 138:140] -= amp
        x = x.astype(np.float32)
        for sigma in (0.0, 0.01, 0.03):
            y = remove(x, sigma, logged=True)
            in_edge = (x[:, 127] - x[:, 128]).mean() / contrast
            out_edge = (y[:, 127] - y[:, 128]).mean() / contrast
            in_stripe = np.abs((x - truth)[:, 138:140].mean(axis=0)).mean()
            out_stripe = np.abs((y - truth)[:, 138:140].mean(axis=0)).mean()
            yield (
                contrast,
                noise,
                round(sigma_b, 6),
                mult,
                round(amp, 6),
                seed,
                sigma,
                in_edge,
                out_edge,
                in_stripe,
                out_stripe,
                rms(y - truth),
            )


if __name__ == "__main__":
    suites = {
        "edges": (
            edge_cases,
            "contrast width gap seed mirror sigma side sign input_edge input_bias input_rmse edge bias rmse",
        ),
        "disc": (
            disc_cases,
            "seed crop sigma side input_edge edge rmse col120 col385 col640 col655 col665 col677 col695",
        ),
        "controls": (
            control_cases,
            "case seed noise sigma edge_index input_edge edge max_change rmse stripe",
        ),
        "weak_stripes": (
            weak_stripe_cases,
            "contrast noise sigma_binned mult amplitude seed sigma input_edge edge input_stripe stripe rmse",
        ),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=suites)
    generate, columns = suites[parser.parse_args().suite]
    writer = csv.writer(sys.stdout)
    writer.writerow(columns.split())
    writer.writerows(generate())
