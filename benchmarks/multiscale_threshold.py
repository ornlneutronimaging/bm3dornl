"""Sweep multiscale hard thresholds on paired clean and striped sinograms.

Without --data this runs 480 multiscale filter calls (24 phantom cases across
10 thresholds, striped and unstriped). Supplying --data with sino.npy and
tomostack_small.h5 adds 130 calls across the simulated and measured scans.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from skimage.metrics import structural_similarity

from bm3dornl.bm3d import bm3d_ring_artifact_removal
from bm3dornl.phantom import generate_sinogram, shepp_logan_phantom

THRESHOLDS = (2.0, 2.7, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0)
COLUMNS = (
    "case",
    "counts",
    "seed",
    "threshold",
    "stripe",
    "near_stripe",
    "far_stripe",
    "control_change",
    "rmse",
    "ssim",
)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def phantoms():
    projection, _ = generate_sinogram(shepp_logan_phantom(size=192), 2.0)
    yield "head", np.exp(-1.5 * projection)
    angles = np.arange(180)[:, None] * (np.pi / 180)
    x = np.arange(321) - 160
    for name, offset in (("disc", 0), ("moving", 24 * np.cos(angles))):
        length = np.sqrt(np.maximum(0, 1 - ((x - offset) / 120) ** 2))
        yield name, np.broadcast_to(np.exp(-1.5 * length), (180, len(x)))


def stripe_sites(width):
    mid = width // 2
    near = [*range(40, 44), *range(width - 32, width - 30)]
    far = [*range(mid - 20, mid - 16), *range(mid + 18, mid + 20)]
    return near, far


def pair(truth, seed, counts):
    rng = np.random.default_rng(seed)
    noisy = rng.poisson(truth * counts) / counts
    width = truth.shape[1]
    near, far = stripe_sites(width)
    gain = rng.normal(0, 0.015, width)
    gain[40:44] -= 0.06
    gain[width - 32 : width - 30] += 0.06
    mid = width // 2
    gain[mid - 20 : mid - 16] -= 0.06
    gain[mid + 18 : mid + 20] += 0.06
    return noisy, noisy * np.exp(gain), near, far


def scores(truth, noisy, filtered, control, near=None, far=None):
    # Shared shot noise cancels in the column bias. The unstriped control
    # measures how much the filter changes the underlying projection.
    bias = (filtered - noisy).mean(axis=0)
    near_score = "" if near is None else rms(bias[near])
    far_score = "" if far is None else rms(bias[far])
    return (
        rms(bias),
        near_score,
        far_score,
        rms(control - noisy),
        rms(filtered - truth),
        float(structural_similarity(truth, filtered, data_range=1.0)),
    )


def remove(x, threshold, logged=False):
    return bm3d_ring_artifact_removal(
        x, multiscale=True, threshold=threshold, log_domain_input=logged
    )


def sweep(data):
    for name, truth in phantoms():
        for counts in (500, 5000):
            for seed in range(4):
                noisy, striped, near, far = pair(truth, seed, counts)
                for threshold in THRESHOLDS:
                    output = remove(striped, threshold)
                    control = remove(noisy, threshold)
                    yield (
                        name,
                        counts,
                        seed,
                        threshold,
                        *scores(truth, noisy, output, control, near, far),
                    )
    if data is None:
        return
    simulated = np.load(data / "sino.npy")
    truth, _ = generate_sinogram(shepp_logan_phantom(size=512), 0.5)
    if simulated.shape != truth.shape or not (
        0 <= simulated.min() <= simulated.max() <= 1
    ):
        raise ValueError("Expected normalized 720 by 725 projections")
    # The fixture applies multiplicative gain to normalized line integrals.
    # Compare the gain model with the additive attenuation interpretation.
    for name, logged in (("sim", False), ("sim_attenuation", True)):
        for threshold in THRESHOLDS:
            output = remove(simulated, threshold, logged)
            control = remove(truth, threshold, logged)
            yield name, "", "", threshold, *scores(truth, truth, output, control)
    with h5py.File(data / "tomostack_small.h5", "r") as scan:
        for index in (10, 250, 270):
            original = scan["noisy_tomostack"][:, index, :]
            placements = [(160, 390)]
            if index == 10:
                placements.extend([(220, 415), (125, 365), (190, 405)])
            for threshold in THRESHOLDS:
                control = remove(original, threshold, logged=True)
                for start, single in placements:
                    striped = original.copy()
                    striped[:, start : start + 4] += 0.025
                    striped[:, single] -= 0.025
                    output = remove(striped, threshold, logged=True)
                    # Only the added stripes have a known reference on measured data.
                    residual = (output - control).mean(axis=0)
                    label = f"{index}_{start}_{single}"
                    near_sites = [*range(start, start + 4)]
                    far_sites = [single]
                    sites = near_sites + far_sites
                    yield (
                        label,
                        "",
                        "",
                        threshold,
                        rms(residual[sites]),
                        rms(residual[near_sites]),
                        rms(residual[far_sites]),
                        rms(control - original),
                        "",
                        "",
                    )


def summarize(rows):
    phant = [r for r in rows if r[1] != ""]
    by_thr = defaultdict(list)
    for r in phant:
        by_thr[float(r[3])].append(r)
    ref = {(r[0], int(r[1]), int(r[2])): r for r in by_thr[3.5]}

    lines = [
        "threshold | stripe | near_stripe | far_stripe | control | rmse | ssim | worse_rmse_vs_3.5"
    ]
    for thr in THRESHOLDS:
        grp = by_thr[thr]
        worse = sum(
            1 for r in grp if float(r[8]) > float(ref[(r[0], int(r[1]), int(r[2]))][8])
        )
        lines.append(
            f"{thr:9.1f} | "
            f"{np.mean([float(r[4]) for r in grp]):.6f} | "
            f"{np.mean([float(r[5]) for r in grp]):.6f} | "
            f"{np.mean([float(r[6]) for r in grp]):.6f} | "
            f"{np.mean([float(r[7]) for r in grp]):.6f} | "
            f"{np.mean([float(r[8]) for r in grp]):.6f} | "
            f"{np.mean([float(r[9]) for r in grp]):.6f} | "
            f"{worse:2d}/24"
        )

    head_hi_diff = sum(
        float(r[8]) - float(ref[(r[0], int(r[1]), int(r[2]))][8])
        for r in by_thr[6.0]
        if r[0] == "head" and int(r[1]) == 5000
    )
    other_diff = sum(
        float(r[8]) - float(ref[(r[0], int(r[1]), int(r[2]))][8])
        for r in by_thr[6.0]
        if not (r[0] == "head" and int(r[1]) == 5000)
    )
    lines.append(
        f"6.0 vs 3.5 summed RMSE delta: head@5000 (4 cases) = {head_hi_diff:+.6f}, "
        f"other 20 cases = {other_diff:+.6f}, all 24 = {head_hi_diff + other_diff:+.6f}"
    )
    measured = defaultdict(dict)
    for row in rows:
        if row[8] == "":
            measured[row[0]][float(row[3])] = float(row[4])
    if measured:
        lines.append("\nMeasured stripe residual RMS by threshold")
        lines.append("slice_start_single | " + " | ".join(map(str, THRESHOLDS)))
        for label, residuals in measured.items():
            values = " | ".join(f"{residuals[t]:.6f}" for t in THRESHOLDS)
            lines.append(f"{label} | {values}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        help="Optional directory with sino.npy and tomostack_small.h5 fixtures",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        help="Summarize an existing CSV file instead of running the sweep",
    )
    args = parser.parse_args()
    if args.summary is not None:
        with args.summary.open() as fh:
            reader = csv.reader(fh)
            next(reader)
            print(summarize(list(reader)))
        sys.exit(0)
    writer = csv.writer(sys.stdout)
    writer.writerow(COLUMNS)
    writer.writerows(sweep(args.data))
