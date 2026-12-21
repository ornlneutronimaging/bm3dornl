"""Check volumetric estimates and compare supplied-sigma and BM3D outputs across local builds.

Use --save-baseline with the reference build, then --baseline with the candidate on the same machine.
Add --mixed to both commands to compare PSNR for spatially confined noise.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter

from bm3dornl import bm3d_ring_artifact_removal, bm3d_rust, bm4d_denoise


def phantom(shape=(64, 64, 64), levels=(0.0, 0.4, 0.8, 0.15), blur=0.6):
    z, y, x = np.indices(shape, dtype=np.float64)
    cz, cy, cx = [(n - 1) / 2 for n in shape]
    s = min(shape)
    v = np.full(shape, levels[0], dtype=np.float64)
    r = np.sqrt((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2)
    v[r < 0.42 * s] = levels[1]
    e = (
        ((z - cz) / (0.15 * s)) ** 2
        + ((y - cy + 0.12 * s) / (0.2 * s)) ** 2
        + ((x - cx - 0.1 * s) / (0.12 * s)) ** 2
    )
    v[e < 1] = levels[2]
    v[
        int(cz - 0.1 * s) : int(cz + 0.1 * s),
        int(cy + 0.1 * s) : int(cy + 0.25 * s),
        int(cx - 0.25 * s) : int(cx - 0.05 * s),
    ] = levels[3]
    return gaussian_filter(v, blur) if blur else v


def grid(shape):
    return [g - (n - 1) / 2 for g, n in zip(np.indices(shape, dtype=np.float64), shape)]


def volumes(shape):
    z, y, x = grid(shape)
    s = min(shape)
    r3 = np.sqrt(x**2 + y**2 + z**2)
    r2 = np.sqrt(x**2 + y**2)
    return {
        "nested_spheres_10_100_200": np.where(
            r3 < 0.2 * s, 200.0, np.where(r3 < 0.42 * s, 100.0, 10.0)
        ),
        "nested_cylinders_0_100_200": np.where(
            r2 < 0.25 * s, 200.0, np.where(r2 < 0.4 * s, 100.0, 0.0)
        ),
        "five_shells": 10.0
        + 40.0 * np.digitize(r3, np.linspace(0.12 * s, 0.42 * s, 4)),
        "cylinder_two_levels_0_150": np.where(r2 < 0.4 * s, 150.0, 0.0),
        "oblique_slabs_50_120_200": np.where(
            x + 0.37 * y + 0.21 * z > 0.15 * s,
            200.0,
            np.where(x + 0.37 * y + 0.21 * z > -0.15 * s, 120.0, 50.0),
        ),
        "sphere_with_two_inserts_10_100_40_200": np.where(
            np.sqrt((x - 0.15 * s) ** 2 + y**2 + z**2) < 0.1 * s,
            200.0,
            np.where(
                np.sqrt((x + 0.15 * s) ** 2 + y**2 + z**2) < 0.1 * s,
                40.0,
                np.where(r3 < 0.42 * s, 100.0, 10.0),
            ),
        ),
    }


def check(clean, noisy, limit, denoise=True, rounded=False):
    for precision, estimate in [
        ("float32", bm3d_rust.estimate_noise_sigma_3d_rust),
        ("float64", bm3d_rust.estimate_noise_sigma_3d_rust_f64),
    ]:
        v = noisy.astype(precision)
        sigma = estimate(v, rounded_integers=rounded)
        assert limit[0] <= sigma <= limit[1], (precision, sigma, limit)
        if denoise:
            out = bm4d_denoise(v, precision=precision, rounded_integers=rounded)
            if limit[1] == 0:
                np.testing.assert_array_equal(out, v)
            else:
                assert np.mean((out - clean) ** 2) <= np.mean((v - clean) ** 2) + 1e-12


def materials():
    levels = (10.0, 100.0, 200.0, 40.0)
    for shape in [(64,) * 3, (96, 128, 128)]:
        cases = volumes(shape)
        cases["inserts"] = phantom(shape, levels, 0)
        for name, clean in cases.items():
            print(name, shape, flush=True)
            noisy = np.rint(clean + np.random.default_rng(31).normal(0, 0.2, shape))
            for scale in (1, 1 / 255):
                check(clean * scale, clean * scale, (0, 0))
                check(
                    clean * scale,
                    noisy * scale,
                    (0.08 * scale, 0.15 * scale),
                    shape[0] == 64,
                )
    check(phantom(blur=0), phantom(blur=0), (0, 0))
    rng = np.random.default_rng(909)
    for blur in (0, 0.3, 0.6, 1.0, 1.5):
        clean = phantom(levels=levels, blur=blur)
        for sd in (0.0, 0.2, 0.35):
            print(blur, sd, flush=True)
            noisy = np.rint(clean + rng.normal(0, sd, clean.shape))
            if blur == 1.5 and sd == 0.0:
                # The default estimate on the opt-in input equals next's.
                for precision, expected in [
                    ("float32", 0.3706449270248413),
                    ("float64", 0.37064492216456635),
                ]:
                    estimate = bm3d_rust.estimate_noise_sigma_3d_rust
                    if precision == "float64":
                        estimate = bm3d_rust.estimate_noise_sigma_3d_rust_f64
                    assert estimate(noisy.astype(precision)) == expected, precision
            check(
                clean,
                noisy,
                {0.0: (0.0, 0.2), 0.2: (0.08, 0.4), 0.35: (0.25, 1.6)}[sd],
                # Rounding is the only error in this case.
                rounded=blur == 1.5 and sd == 0.0,
            )
    for clean in (255 * phantom(), phantom((96, 128, 128), levels)):
        noisy = np.rint(clean + rng.normal(0, 0.2, clean.shape)).clip(0, 255)
        check(clean, noisy, (0.08, 0.4))


def waves():
    z, y, x = np.indices((64,) * 3, dtype=float)
    for clean in (
        0.5
        + 0.15
        * (
            np.sin(2 * np.pi * x / 57)
            + np.sin(2 * np.pi * y / 57 + 1)
            + np.sin(2 * np.pi * z / 57 + 2)
        ),
        0.5 + 0.45 * np.sin(2 * np.pi * (x + 2 * y + 3 * z) / (57 * np.sqrt(14))),
    ):
        for sd in (0.0, 1e-8, 1e-6, 1e-4):
            noisy = clean + np.random.default_rng(32).normal(0, sd, clean.shape)
            check(clean, noisy, (0.8 * sd, max(2e-5, 1.2 * sd)), sd >= 1e-4)
        check(clean, clean.astype("f"), (0.0, 2e-5), False)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def identities(folder, *, extended=False):
    rng = np.random.default_rng(71)
    clean = phantom()
    noisy = clean + rng.normal(0, 0.05, clean.shape)
    results = {}

    def run(key, v, sigma, mapped=False, **kwargs):
        precision = v.dtype.name
        out = None
        if mapped:
            out = np.memmap(folder / "out", dtype=v.dtype, mode="w+", shape=v.shape)
        result = bm4d_denoise(v, sigma=sigma, precision=precision, out=out, **kwargs)
        results[f"{precision}_{key}"] = sha(result)

    def mapped_input(v):
        src = folder / "src"
        v.tofile(src)
        return np.memmap(src, dtype=v.dtype, mode="r", shape=v.shape)

    for dtype in ("float32", "float64"):
        v = noisy.astype(dtype)
        run("in_memory", v, 0.05)
        run("modified", v, 0.05, profile="modified")
        run("unit", v, 0.05, signal_range=1.0)
        run("mapped", mapped_input(v), 0.05, True)
        run("mapped_out", v, 0.05, True)
        assert (
            results[dtype + "_in_memory"]
            == results[dtype + "_mapped"]
            == results[dtype + "_mapped_out"]
        )
    gl = phantom(levels=(10.0, 100.0, 200.0, 40.0))
    q = np.rint(gl + rng.normal(0, 0.2, gl.shape)).clip(0, 255)
    run("quantized", q.astype("f"), 0.22)
    z, y, x = np.indices(clean.shape, dtype=float)
    w = 0.5 + 0.15 * (
        np.sin(2 * np.pi * x / 57)
        + np.sin(2 * np.pi * y / 57 + 1)
        + np.sin(2 * np.pi * z / 57 + 2)
    )
    v = (w + rng.normal(0, 0.01, w.shape)).astype("f")
    run("wave", v, 0.01)
    run("wave", v.astype(float), 0.01)
    big = phantom((96, 128, 128)) + rng.normal(0, 0.1, (96, 128, 128))
    run("large", big.astype("f"), 0.1)
    run("large", mapped_input(big), 0.1, True)
    if extended:
        from bm4d_gate.fixtures import GREY, LARGE, quantize, rng_for, waves
        from bm4d_gate.fixtures import phantom as rounded_phantom

        clean = rounded_phantom()
        noisy = clean + rng_for("5b").normal(0, 0.05, clean.shape)
        w = waves()[0] + rng_for("5bwave").normal(0, 0.01, clean.shape)
        grey = rounded_phantom(levels=GREY)
        run("5b_quantized", quantize(grey, 0.2, ("5b8",)).astype("f"), 0.22)
        big = rounded_phantom(LARGE) + rng_for("5blarge").normal(0, 0.1, LARGE)
        for dtype in ("float32", "float64"):
            v = noisy.astype(dtype)
            run("5b_in_memory", v, 0.05)
            run("5b_modified", v, 0.05, profile="modified")
            run("5b_unit", v, 0.05, signal_range=1.0)
            run("5b_mapped", mapped_input(v), 0.05, True)
            run("5b_mapped_out", v, 0.05, True)
            run("5b_wave", w.astype(dtype), 0.01)
            run("5b_large", big.astype(dtype), 0.1)
            run("5b_large_out", big.astype(dtype), 0.1, True)

    rng = np.random.default_rng(20261212)
    rows, cols = 128, 160
    yy, xx = np.indices((rows, cols), dtype=np.float64)
    img = (
        0.5
        + 0.25 * np.sin(2 * np.pi * (xx - 80) * np.cos(np.pi * yy / rows) / 90)
        + 0.1 * np.exp(-((xx - 60 - 30 * np.sin(np.pi * yy / rows)) ** 2) / 50)
    )
    streak = np.zeros(cols)
    idx = rng.choice(cols, 12, replace=False)
    streak[idx] = rng.normal(0, 0.06, 12)
    if extended:
        rng_recheck = np.random.default_rng(20261212)
        second = np.zeros(cols)
        second[rng_recheck.choice(cols, 12, replace=False)] = rng_recheck.normal(
            0, 0.06, 12
        )
        other = img + second[None, :] + rng_recheck.normal(0, 0.02, img.shape)
        results.update(
            {"5c_" + key: value for key, value in bm3d_identities(other).items()}
        )
    img = img + streak[None, :] + rng.normal(0, 0.02, img.shape)
    results.update(bm3d_identities(img))
    return results


def bm3d_identities(img):
    results = {}
    i32 = img.astype(np.float32)
    stack = np.stack([i32, i32[::-1], np.roll(i32, 5, axis=1)])
    results.update(
        {
            "f32_streak_default": sha(bm3d_ring_artifact_removal(i32)),
            "f32_generic_sigma0.05": sha(
                bm3d_ring_artifact_removal(i32, mode="generic", sigma_random=0.05)
            ),
            "f32_streak_multiscale": sha(
                bm3d_ring_artifact_removal(i32, multiscale=True)
            ),
            "f64_input_streak": sha(bm3d_ring_artifact_removal(img)),
            "f32_stack_streak": sha(bm3d_ring_artifact_removal(stack)),
            "f64_stack_generic": sha(
                bm3d_ring_artifact_removal(
                    stack.astype(np.float64), mode="generic", sigma_random=0.05
                )
            ),
            "sigma2d_f32": repr(float(bm3d_rust.estimate_noise_sigma_rust(i32))),
            "sigma2d_f64": repr(float(bm3d_rust.estimate_noise_sigma_rust_f64(img))),
            "streak_profile_f32": sha(
                np.asarray(bm3d_rust.estimate_streak_profile_rust(i32, 3.0, 2))
            ),
            "fourier_svd_f32": sha(np.asarray(bm3d_rust.fourier_svd_removal_rust(i32))),
            "kernel_f32_streak": sha(
                np.asarray(bm3d_rust.bm3d_ring_artifact_removal_2d(i32, "streak"))
            ),
            "kernel_f64_streak": sha(
                np.asarray(bm3d_rust.bm3d_ring_artifact_removal_2d_f64(img, "streak"))
            ),
            "kernel_f64_generic_sigma0.05": sha(
                np.asarray(
                    bm3d_rust.bm3d_ring_artifact_removal_2d_f64(
                        img, "generic", sigma_random=0.05
                    )
                )
            ),
            "kernel_f64_multiscale": sha(
                np.asarray(bm3d_rust.multiscale_bm3d_streak_removal_2d_f64(img))
            ),
        }
    )
    return results


def mixed_volumes():
    rng = np.random.default_rng(60412)
    shape = (32, 32, 32)
    coords = np.indices(shape) - 15.5
    for count in range(2, 6):
        for layout in ("slabs", "shells", "cells"):
            if layout == "slabs":
                field = np.einsum("i,i...->...", rng.normal(size=3), coords)
            elif layout == "shells":
                offset = rng.uniform(-2, 2, (3, 1, 1, 1))
                field = np.linalg.norm(coords - offset, axis=0)
            else:
                seeds = rng.uniform(-14, 14, (count, 3, 1, 1, 1))
                field = np.linalg.norm(coords - seeds, axis=1).argmin(axis=0)
            if layout == "cells":
                labels = field
            else:
                cuts = rng.dirichlet(np.full(count, 2.0)).cumsum()[:-1]
                labels = np.digitize(field, np.quantile(field, cuts))
            clean = rng.permutation(np.linspace(10, 190, count))[labels]
            for sd in (0, 0.001, 0.05, 0.2, 0.35, 0.5):
                fraction = rng.integers(1, count)
                mask = rng.permutation(count)[labels] < fraction
                noise = rng.normal(size=shape) * mask * sd
                for rounded in [False, True] if sd >= 0.2 else [False]:
                    noisy = clean + noise
                    if rounded:
                        noisy = np.rint(noisy)
                    yield (
                        f"{layout}_{count}_{sd}_{rounded}",
                        clean,
                        noisy,
                        float(mask.mean()),
                    )


def mixed_results():
    results = {}
    for key, clean, noisy, occupancy in mixed_volumes():
        for precision in ("float32", "float64"):
            name = f"{key}_{precision}"
            v = noisy.astype(precision)
            out = bm4d_denoise(v, precision=precision)
            estimate = (
                bm3d_rust.estimate_noise_sigma_3d_rust
                if precision == "float32"
                else bm3d_rust.estimate_noise_sigma_3d_rust_f64
            )
            results[name] = [
                occupancy,
                float(estimate(v)),
                float(np.mean((v - clean) ** 2)),
                float(np.mean((out - clean) ** 2)),
            ]
    return results


def compare_mixed(expected, actual):
    assert expected.keys() == actual.keys()
    for name, (fraction, sigma, mse_in, mse_out) in actual.items():
        other_fraction, _, other_input, other_output = expected[name]
        assert (fraction, mse_in) == (other_fraction, other_input), name
        if mse_in > 0:
            assert sigma > 0, name
        # For the same peak, lower MSE is equivalent to higher PSNR.
        assert mse_out <= other_output, (name, mse_out, other_output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--baseline", type=Path)
    target.add_argument("--save-baseline", type=Path)
    parser.add_argument("--mixed", action="store_true")
    args = parser.parse_args()
    if args.baseline or args.save_baseline:
        if args.mixed:
            actual = mixed_results()
        else:
            with TemporaryDirectory() as directory:
                actual = identities(Path(directory))
        if args.save_baseline:
            args.save_baseline.write_text(json.dumps(actual, indent=2))
        else:
            expected = json.loads(args.baseline.read_text())
            if args.mixed:
                compare_mixed(expected, actual)
            else:
                assert actual == expected, actual.items() ^ expected.items()
    elif args.mixed:
        parser.error("--mixed requires --baseline or --save-baseline")
    else:
        materials()
        waves()
