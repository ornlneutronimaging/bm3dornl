"""Numerical volume fixtures for the two BM4D estimator entry points."""

import hashlib
import math
import random

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter, zoom
from verify_bm4d_estimator import mixed_volumes, volumes
from verify_bm4d_estimator import phantom as inserts

SEED = 20261213
CUBE = (64, 64, 64)
LARGE = (96, 128, 128)
GREY = (10.0, 100.0, 200.0, 40.0)
FLOAT = (0.0, 0.4, 0.8, 0.15)


def grid(shape):
    return [g - (n - 1) / 2 for g, n in zip(np.indices(shape, dtype=np.float64), shape)]


def phantom(shape=CUBE, levels=FLOAT, blur=0.6):
    z, y, x = grid(shape)
    s = min(shape)
    v = np.full(shape, levels[0], dtype=np.float64)
    v[np.sqrt(z**2 + y**2 + x**2) < 0.42 * s] = levels[1]
    ellipsoid = (
        (z / (0.15 * s)) ** 2
        + ((y + 0.12 * s) / (0.2 * s)) ** 2
        + ((x - 0.1 * s) / (0.12 * s)) ** 2
    )
    v[ellipsoid < 1] = levels[2]
    box = (
        (np.abs(z) < 0.1 * s)
        & (y > 0.1 * s)
        & (y < 0.25 * s)
        & (x > -0.25 * s)
        & (x < -0.05 * s)
    )
    v[box] = levels[3]
    return gaussian_filter(v, blur) if blur else v


def shapes(shape):
    z, y, x = grid(shape)
    s = min(shape)
    r3 = np.sqrt(x**2 + y**2 + z**2)
    r2 = np.sqrt(x**2 + y**2)
    t = x + 0.37 * y + 0.21 * z
    return {
        "nested_spheres": np.where(
            r3 < 0.2 * s, 200.0, np.where(r3 < 0.42 * s, 100.0, 10.0)
        ),
        "nested_cylinders": np.where(
            r2 < 0.25 * s, 200.0, np.where(r2 < 0.4 * s, 100.0, 0.0)
        ),
        "oblique_slabs": np.where(
            t > 0.15 * s, 200.0, np.where(t > -0.15 * s, 120.0, 50.0)
        ),
        "two_inserts": np.where(
            np.sqrt((x - 0.15 * s) ** 2 + y**2 + z**2) < 0.1 * s,
            200.0,
            np.where(
                np.sqrt((x + 0.15 * s) ** 2 + y**2 + z**2) < 0.1 * s,
                40.0,
                np.where(r3 < 0.42 * s, 100.0, 10.0),
            ),
        ),
        "two_level_cylinder": np.where(r2 < 0.4 * s, 150.0, 0.0),
    }


def waves(shape=CUBE, wavelength=57.0):
    z, y, x = np.indices(shape, dtype=np.float64)
    k = 2 * np.pi / wavelength
    three_axis = 0.5 + 0.15 * (np.sin(k * x) + np.sin(k * y + 1) + np.sin(k * z + 2))
    oblique = 0.5 + 0.45 * np.sin(k * (x + 2 * y + 3 * z) / np.sqrt(14))
    return (three_axis, oblique)


def quadratics(shape=CUBE):
    z, y, x = grid(shape)
    r2 = x**2 + y**2
    r3 = x**2 + y**2 + z**2
    ramp = x + 2 * y + 3 * z
    return {
        "r2": r2 / r2.max(),
        "r2_curv4": r2 / r2.max() / 4,
        "r2_curv64": r2 / r2.max() / 64,
        "r2_3d": r3 / r3.max(),
        "ramp": (ramp - ramp.min()) / (ramp.max() - ramp.min()),
    }


def rng_for(*key):
    digest = hashlib.sha256(repr(key).encode()).digest()
    return np.random.default_rng([SEED, int.from_bytes(digest[:4], "little")])


def quantize(clean, sd, key, clip=True):
    noise = rng_for(*key).normal(0, sd, clean.shape) if sd else 0.0
    q = np.rint(clean + noise)
    return q.clip(0, 255) if clip else q


def f1(row):
    hard = phantom(CUBE, GREY, 0)
    for sd in (0, 0.2, 0.35):
        row(f"f1_phantom_hard_{sd}", hard, quantize(hard, sd, ("f1p", sd)), 255)
    soft = phantom(CUBE, GREY, 0.3)
    row("f1_phantom_blur0.3_0", soft, quantize(soft, 0, ()), 255)
    vols = shapes(CUBE)
    plan = [
        ("nested_spheres", "Nested spheres 10/100/200", (0, 0.2, 0.5)),
        ("nested_cylinders", "Nested cylinders 0/100/200", (0, 0.2)),
        ("oblique_slabs", "Oblique slabs 50/120/200", (0, 0.2)),
        ("two_inserts", "Sphere with two inserts 10/100/40/200", (0, 0.2)),
        ("two_level_cylinder", "Two-level cylinder 0/150", (0.2,)),
    ]
    for tag, name, sds in plan:
        for sd in sds:
            row(
                f"f1_{tag}_{sd}",
                vols[tag],
                quantize(vols[tag], sd, ("f1", tag, sd), clip=False),
                255,
            )
    for tag, name in (
        ("nested_cylinders", "Nested cylinders 0/100/200, clipped at 0 (extra)"),
        ("two_level_cylinder", "Two-level cylinder 0/150, clipped at 0 (extra)"),
    ):
        row(
            f"f1_{tag}_0.2_clipped",
            vols[tag],
            quantize(vols[tag], 0.2, ("f1", tag, 0.2)),
            255,
        )
    fhard = phantom(CUBE, FLOAT, 0)
    row("f1_float32_phantom_hard_0", fhard, fhard, 1.0)
    fs = vols["nested_spheres"]
    fs = np.where(fs == 200.0, 0.8, np.where(fs == 100.0, 0.4, 0.0))
    row("f1_float32_nested_spheres_0", fs, fs, 1.0)
    for sd in (0.0001, 0.001, 0.01):
        noisy = fhard + rng_for("f1float", sd).normal(0, sd, fhard.shape)
        row(f"f1_float32_phantom_hard_{sd}", fhard, noisy, 1.0)
    big = shapes(LARGE)
    for tag, name in (
        ("nested_spheres", "Nested spheres 10/100/200"),
        ("nested_cylinders", "Nested cylinders 0/100/200"),
        ("oblique_slabs", "Oblique slabs 50/120/200"),
    ):
        for sd in (0, 0.2):
            row(
                f"f1_large_{tag}_{sd}",
                big[tag],
                quantize(big[tag], sd, ("f1large", tag, sd), clip=False),
                255,
            )


def f2(row):
    for blur, sds in (
        (0.6, (0.2, 0, 0.35, 0.5, 1.0)),
        (0.3, (0.2,)),
        (1.0, (0.2, 0)),
        (1.5, (0.2, 0)),
    ):
        clean = phantom(CUBE, GREY, blur)
        for sd in sds:
            row(
                f"f2_blur{blur}_{sd}", clean, quantize(clean, sd, ("f2", blur, sd)), 255
            )
    off = 255 * phantom(CUBE, FLOAT, 0.6)
    row("f2_blur0.6_offgrid_0.2", off, quantize(off, 0.2, ("f2off",)), 255)
    off = phantom(CUBE, (10.3, 100.7, 200.4, 40.6), 0.6)
    row("f2_blur0.6_offgrid2_0.2", off, quantize(off, 0.2, ("f2off2",)), 255)
    big = phantom(LARGE, GREY, 0.6)
    row("f2_blur0.6_large_0.2", big, quantize(big, 0.2, ("f2large",)), 255)
    clean = phantom(CUBE, GREY, 0.6)
    for sd in (0.25, 0.3, 0.4, 0.45):
        row(f"f2_blur0.6_{sd}_extra", clean, quantize(clean, sd, ("f2", 0.6, sd)), 255)
    fclean = phantom(CUBE, FLOAT, 0.6)
    row("f2_float32_blur0.6_0", fclean, fclean, 1.0)
    wide = phantom(CUBE, tuple(257 * g for g in GREY), 0.6)
    noisy = np.rint(wide + rng_for("f2wide").normal(0, 51, wide.shape)).clip(0, 65535)
    row("f2_16bit_blur0.6_51", wide, noisy, 65535)


def f3(row):
    three, oblique = waves()
    for tag, name, w in (
        ("three", "Three-axis sinusoid", three),
        ("oblique", "Oblique sinusoid", oblique),
    ):
        row(f"f3_{tag}_f64_0", w, w, 1.0)
        row(f"f3_{tag}_f32_0", w, w, 1.0)
        row(f"f3_{tag}_f32as64_0", w, w.astype(np.float32), 1.0)
        for sd in (1e-08, 1e-06, 0.0001):
            noisy = w + rng_for("f3", tag, sd).normal(0, sd, w.shape)
            row(f"f3_{tag}_f64_{sd}", w, noisy, 1.0)
    for tag, q in quadratics().items():
        for precision in ("float32", "float64"):
            row(f"f3_{tag}_{precision}_0", q, q, 1.0)
    flat = np.full(CUBE, 0.37)
    for precision in ("float32", "float64"):
        row(f"f3_constant_{precision}", flat, flat, 1.0)


def s5a(row):
    three, oblique = waves()
    three114, oblique114 = waves(wavelength=114.0)
    three228, _ = waves(wavelength=228.0)
    plan = [
        ("three57", three, (0.001, 0.01, 0.03, 0.05)),
        ("oblique57", oblique, (0.001, 0.01, 0.03, 0.05)),
        ("three114", three114, (0.01,)),
        ("oblique114", oblique114, (0.01,)),
        ("three228", three228, (0.01,)),
    ]
    q = quadratics()
    plan += [("r2", q["r2"], (0.001, 0.01, 0.05)), ("r2_curv4", q["r2_curv4"], (0.01,))]
    for tag, clean, sds in plan:
        for sd in sds:
            noisy = (clean + rng_for("5a", tag, sd).normal(0, sd, clean.shape)).astype(
                np.float32
            )
            row(f"5a_{tag}_{sd}", clean, noisy, 1.0)


def s5d(row):
    clean = phantom()
    for sd in (0.01, 0.05, 0.2):
        noisy = (clean + rng_for("5d", sd).normal(0, sd, clean.shape)).astype(
            np.float32
        )
        row(f"5d_white_{sd}", clean, noisy, 1.0)
    rng = rng_for("5dpoissonlike")
    noisy = (
        clean + 0.1 * np.sqrt(clean.clip(0) + 0.05) * rng.normal(0, 1, clean.shape)
    ).astype(np.float32)
    row("5d_poisson_like", clean, noisy, 1.0)
    mean = 20 + 200 * clean.clip(0, 0.8)
    counts = rng_for("5dcounts").poisson(mean).astype(np.float32)
    row("5d_poisson_counts", mean, counts, 180.0)
    c = gaussian_filter(rng_for("5dcorr").normal(0, 1, clean.shape), 1.0)
    noisy = (clean + 0.05 * c / c.std()).astype(np.float32)
    row("5d_correlated_1.0_0.05", clean, noisy, 1.0)
    noisy = clean + rng_for("5df64").normal(0, 0.05, clean.shape)
    row("5d_white_0.05_f64", clean, noisy, 1.0)
    big = phantom(LARGE)
    noisy = (big + rng_for("5dlarge").normal(0, 0.05, LARGE)).astype(np.float32)
    row("5d_large_white_0.05", big, noisy, 1.0)
    c = gaussian_filter(rng_for("5dlargecorr").normal(0, 1, LARGE), (0, 1.0, 1.0))
    noisy = (big + 0.1 * c / c.std()).astype(np.float32)
    row("5d_large_inplane_corr_0.1", big, noisy, 1.0)


def corr(row):
    three, _ = waves()
    q = quadratics()
    backgrounds = {
        "constant": np.full(CUBE, 0.5),
        "phantom": phantom(),
        "three57": three,
        "r2": q["r2"],
        "ramp": q["ramp"],
    }
    for tag, clean in backgrounds.items():
        for width in (1.0, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0):
            c = gaussian_filter(
                rng_for("corr", tag, width).normal(0, 1, clean.shape), width
            )
            noisy = (clean + 0.03 * c / c.std()).astype(np.float32)
            row(f"corr_{tag}_w{width}", clean, noisy, 1.0)
    for sd in (0.01, 0.1):
        c = gaussian_filter(rng_for("corr", "phantom", 3.0, sd).normal(0, 1, CUBE), 3.0)
        clean = backgrounds["phantom"]
        noisy = (clean + sd * c / c.std()).astype(np.float32)
        row(f"corr_phantom_w3.0_sd{sd}", clean, noisy, 1.0)
    big = phantom(LARGE)
    c = gaussian_filter(rng_for("corr", "large").normal(0, 1, LARGE), 3.0)
    row(
        "corr_large_phantom_w3.0",
        big,
        (big + 0.03 * c / c.std()).astype(np.float32),
        1.0,
    )
    c = gaussian_filter(rng_for("corr", "f64").normal(0, 1, CUBE), 3.0)
    clean = backgrounds["phantom"]
    row("corr_phantom_w3.0_f64", clean, clean + 0.03 * c / c.std(), 1.0)
    small = np.full((32, 32, 32), 0.5)
    c = gaussian_filter(rng_for("corr32").normal(0, 1, small.shape), 3.0, mode="wrap")
    noisy = (small + 0.03 * c / c.std()).astype(np.float32)
    row("corr_constant32_w3_periodic", small, noisy, 1.0)


def controls(row):
    def auto_case(name, noisy, clean, peak):
        row(name, clean, noisy, peak)

    rng = np.random.default_rng(20261212)
    gl = inserts(levels=(10.0, 100.0, 200.0, 40.0))
    for label, sd in [
        ("u8_noise0.2", 0.2),
        ("u8_round_only", 0.0),
        ("u8_noise0.5", 0.5),
        ("u8_noise1.0", 1.0),
    ]:
        noisy = np.clip(np.rint(gl + rng.normal(0, sd, gl.shape)), 0, 255).astype(
            np.uint8
        )
        auto_case("A_" + label, noisy.astype(np.float32), gl, 255.0)
    zz, yy, xx = np.indices((64,) * 3) - 32
    sphere = np.where(xx**2 + yy**2 + zz**2 < 21**2, 200.0, 40.0)
    noisy = np.rint(sphere + rng.normal(0, 0.2, sphere.shape)).astype(np.float32)
    auto_case("A_u8_hard_sphere_noise0.2", noisy, sphere, 255.0)
    fl = inserts()
    auto_case("A_f32_blurred_phantom_noise_free", fl.astype(np.float32), fl, 1.0)
    auto_case(
        "A_f32_hard_phantom_noise_free",
        inserts(blur=0).astype(np.float32),
        inserts(blur=0),
        1.0,
    )
    auto_case(
        "A_f32_blurred_phantom_1e-4",
        (fl + rng.normal(0, 0.0001, fl.shape)).astype(np.float32),
        fl,
        1.0,
    )
    z, y, x = np.indices((64,) * 3, dtype=np.float64)

    def waves(period):
        return 0.5 + 0.15 * (
            np.sin(2 * np.pi * x / period)
            + np.sin(2 * np.pi * y / period + 1.0)
            + np.sin(2 * np.pi * z / period + 2.0)
        )

    def oblique(period):
        return 0.5 + 0.45 * np.sin(
            2 * np.pi * (x + 2 * y + 3 * z) / (period * np.sqrt(14))
        )

    for kind, make in [("axes", waves), ("oblique", oblique)]:
        for period, sds in [
            (57, (0.0, 0.001, 0.01, 0.03, 0.05)),
            (114, (0.0, 0.01)),
            (228, (0.01,)),
        ]:
            clean = make(period)
            for sd in sds:
                noisy = (clean + rng.normal(0, sd, clean.shape)).astype(np.float32)
                auto_case(f"A_sin_{kind}_{period}_sd{sd}", noisy, clean, 1.0)
    r2 = ((x - 31.5) ** 2 + (y - 31.5) ** 2) / (2 * 31.5**2)
    for scale, sds in [
        (1.0, (0.0, 0.001, 0.01, 0.05)),
        (0.25, (0.0, 0.01)),
        (1 / 64, (0.0,)),
    ]:
        clean = r2 * scale
        for sd in sds:
            noisy = (clean + rng.normal(0, sd, clean.shape)).astype(np.float32)
            auto_case(f"A_r2_scale{scale:.4g}_sd{sd}", noisy, clean, 1.0)
    r3 = ((x - 31.5) ** 2 + (y - 31.5) ** 2 + (z - 31.5) ** 2) / (3 * 31.5**2)
    auto_case("A_r2_3d_sd0.0", r3.astype(np.float32), r3, 1.0)
    ramp = (x + 0.5 * y + 0.25 * z) / (1.75 * 63)
    auto_case("A_ramp_sd0.0", ramp.astype(np.float32), ramp, 1.0)
    auto_case(
        "A_ramp_sd0.01",
        (ramp + rng.normal(0, 0.01, ramp.shape)).astype(np.float32),
        ramp,
        1.0,
    )
    auto_case(
        "A_constant",
        np.full((32,) * 3, 0.7, dtype=np.float32),
        np.full((32,) * 3, 0.7),
        1.0,
    )
    rng = np.random.default_rng(4242)
    fl = inserts()
    for sd in (0.01, 0.05, 0.2):
        auto_case(
            f"D_white{sd}",
            (fl + rng.normal(0, sd, fl.shape)).astype(np.float32),
            fl,
            1.0,
        )
    pn = 0.1 * np.sqrt(fl.clip(0) + 0.05) * rng.normal(size=fl.shape)
    auto_case("D_poisson_like", (fl + pn).astype(np.float32), fl, 1.0)
    counts = rng.poisson(200 * (fl + 0.1)).astype(np.float32)
    auto_case(
        "D_poisson_counts_mean20to180", counts, 200 * (fl + 0.1), float(200 * 0.9)
    )
    cn = gaussian_filter(rng.normal(size=fl.shape), 1.0)
    cn *= 0.05 / cn.std()
    auto_case("D_correlated_w1.0_sd0.05", (fl + cn).astype(np.float32), fl, 1.0)
    d64 = fl + rng.normal(0, 0.05, fl.shape)
    auto_case("D_white0.05_float64", d64, fl, 1.0)
    big = inserts((96, 128, 128))
    auto_case(
        "D_96x128x128_white0.05",
        (big + rng.normal(0, 0.05, big.shape)).astype(np.float32),
        big,
        1.0,
    )
    cb = gaussian_filter(rng.normal(size=big.shape), (0, 0.8, 0.8))
    cb *= 0.1 / cb.std()
    auto_case(
        "D_96x128x128_inplane_corr_sd0.1", (big + cb).astype(np.float32), big, 1.0
    )
    rng = np.random.default_rng(909)
    GL = (10.0, 100.0, 200.0, 40.0)
    for blur in (0, 0.3, 0.6, 1.0, 1.5):
        clean = inserts(levels=GL, blur=blur)
        for sd in (0.0, 0.2, 0.35):
            noisy = np.clip(
                np.rint(clean + rng.normal(0, sd, clean.shape)), 0, 255
            ).astype(np.float32)
            auto_case(f"P1_u8_blur{blur}_sd{sd}", noisy, clean, 255.0)
    clean = inserts(blur=0.6) * 255.0
    for sd in (0.0, 0.2):
        noisy = np.clip(np.rint(clean + rng.normal(0, sd, clean.shape)), 0, 255).astype(
            np.float32
        )
        auto_case(f"P1_u8_scaled255_blur0.6_sd{sd}", noisy, clean, 255.0)
    clean = inserts((96, 128, 128), levels=GL, blur=0.6)
    noisy = np.clip(np.rint(clean + rng.normal(0, 0.2, clean.shape)), 0, 255).astype(
        np.float32
    )
    auto_case("P1_u8_96x128x128_blur0.6_sd0.2", noisy, clean, 255.0)
    clean = inserts(levels=tuple(257.0 * g for g in GL), blur=0.6)
    noisy = np.rint(clean + rng.normal(0, 0.2 * 257, clean.shape)).astype(np.float32)
    auto_case("P1_u16_blur0.6_sd51GL16", noisy, clean, 65535.0)
    z, y, x = np.indices((64,) * 3) - 31.5
    r = np.sqrt(x**2 + y**2 + z**2)
    shapes = {
        "sphere_int": np.where(r < 21, 200.0, 40.0),
        "sphere_float": np.where(r < 21, 0.8, 0.2),
        "phantom_int": inserts(levels=GL, blur=0),
        "phantom_float": inserts(blur=0),
        "sphere_only_float": np.where(r < 0.42 * 64, 0.4, 0.0),
        "two_spheres_float": np.where(r < 12, 0.8, np.where(r < 27, 0.4, 0.0)),
        "box_float": np.where((abs(x) < 20) & (abs(y) < 14) & (abs(z) < 9), 0.5, 0.1),
        "nested_box_float": np.where(
            (abs(x) < 8) & (abs(y) < 8) & (abs(z) < 8),
            0.8,
            np.where((abs(x) < 20) & (abs(y) < 20) & (abs(z) < 20), 0.4, 0.0),
        ),
        "slanted_plane_float": np.where(x + 0.37 * y + 0.21 * z > 0, 0.7, 0.2),
    }
    for name, clean in shapes.items():
        auto_case(
            f"P2_{name}_noise_free",
            clean.astype(np.float32),
            clean,
            255.0 if name.endswith("int") else 1.0,
        )
    hard = inserts(blur=0)
    for sd in (0.0001, 0.001, 0.01):
        auto_case(
            f"P2_phantom_float_sd{sd}",
            (hard + rng.normal(0, sd, hard.shape)).astype(np.float32),
            hard,
            1.0,
        )
    soft = inserts()
    for sd in (0.001, 0.003):
        auto_case(
            f"P2_blurred_float_sd{sd}",
            (soft + rng.normal(0, sd, soft.shape)).astype(np.float32),
            soft,
            1.0,
        )
    z, y, x = np.indices((64,) * 3, dtype=np.float64)
    smooth = {
        "sin_axes_57": 0.5
        + 0.15
        * (
            np.sin(2 * np.pi * x / 57)
            + np.sin(2 * np.pi * y / 57 + 1.0)
            + np.sin(2 * np.pi * z / 57 + 2.0)
        ),
        "sin_oblique_57": 0.5
        + 0.45 * np.sin(2 * np.pi * (x + 2 * y + 3 * z) / (57 * np.sqrt(14))),
        "sin_axes_114": 0.5
        + 0.15
        * (
            np.sin(2 * np.pi * x / 114)
            + np.sin(2 * np.pi * y / 114 + 1.0)
            + np.sin(2 * np.pi * z / 114 + 2.0)
        ),
        "r2": ((x - 31.5) ** 2 + (y - 31.5) ** 2) / (2 * 31.5**2),
    }
    for name, clean in smooth.items():
        for kind, v in (
            ("pure_f64", clean),
            ("f32_values_as_f64", clean.astype(np.float32).astype(np.float64)),
        ):
            auto_case(f"P3_{name}_{kind}", v, clean, 1.0)
        auto_case(
            f"P3_{name}_f32_input_precision_f64", clean.astype(np.float32), clean, 1.0
        )
        auto_case(
            f"P3_{name}_f64_sd0.01",
            clean + rng.normal(0, 0.01, clean.shape),
            clean,
            1.0,
        )
    for shape in (CUBE, LARGE):
        for name, clean in volumes(shape).items():
            for sd in (0.0, 0.2, 0.5):
                noisy = np.rint(clean + np.random.default_rng(31).normal(0, sd, shape))
                row(f"Q_{shape[0]}_{name}_sd{sd}", clean, noisy, 255.0)
    for name in ("sin_axes_57", "sin_oblique_57"):
        clean = smooth[name]
        for sd in (0.0, 1e-08, 1e-06, 0.0001):
            noisy = clean + np.random.default_rng(32).normal(0, sd, clean.shape)
            row(f"R_{name}_sd{sd}", clean, noisy, 1.0)


def curved(row):
    rng = np.random.default_rng(94017)
    coords = np.indices((32,) * 3)
    for count in range(2, 6):
        for kind in ("spheres", "coated", "shells"):
            labels = np.zeros((32,) * 3, dtype=int)
            if kind == "spheres":
                for i in range(1, count):
                    origin = rng.uniform(6, 26, (3, 1, 1, 1))
                    d = np.linalg.norm(coords - origin, axis=0)
                    labels[d < rng.uniform(4, 8)] = i
            else:
                n = 1 if kind == "shells" else 6
                origins = rng.uniform(8, 24, (n, 3, 1, 1, 1))
                radii = np.linalg.norm(coords - origins, axis=1).min(axis=0)
                width = 14 if n == 1 else 8
                cuts = np.arange(1, count) * width / (count - 1) + rng.uniform(
                    -0.4, 0.4, count - 1
                )
                labels = np.digitize(radii, cuts)
            levels = rng.permutation(np.rint(np.linspace(12, 236, count)))
            clean = levels[labels]
            assert len(np.unique(clean)) == count
            mask = rng.permutation(count)[labels] < rng.integers(1, count)
            for sd in (0, 0.001, 0.05, 0.2, 0.35, 0.5):
                noisy = clean + rng.normal(0, sd, clean.shape) * mask
                key = f"curve_{kind}_{count}_{sd}"
                row(key + "_float", clean / 255, noisy / 255, 1.0)
                row(key + "_rounded", clean, np.rint(noisy), 255.0)


def layers(row):
    line = np.repeat([10, 200, 100, 101, 100, 200], [4, 4, 1, 1, 1, 5])
    layer = np.broadcast_to(line, (68, 16, 16))
    row("repeated_layer", layer, layer, 255.0)
    wide = np.broadcast_to(np.tile(line, 4), CUBE)
    for contrast in (1, 2, 5, 10):
        clean = np.where(wide == 101, 100 + contrast, wide)
        row(f"repeated_layer_x_{contrast}", clean, clean, 255.0)
    along_z = np.moveaxis(wide, 2, 0)
    row("repeated_layer_z", along_z, along_z, 255.0)
    row("repeated_layer_noisy", wide, quantize(wide, 0.2, ("layer", 0.2)), 255.0)


def sparse(row):
    from scipy.stats import poisson

    for rate, n in ((0.15, 16), (0.02, 24), (0.05, 24)):
        v = np.random.default_rng(112).poisson(rate, (n,) * 3)
        row(f"counts_{rate}", np.full(v.shape, rate), v, 1.0)
    rng = random.Random(112)
    v = poisson.ppf(
        np.array([rng.random() for _ in range(24**3)]).reshape((24,) * 3), 0.1
    )
    row("counts_0.1", np.full(v.shape, 0.1), v, 1.0)
    for repeat in (1, 2):
        rng = random.Random(919)
        a = [rng.gauss(0, 0.2) for _ in range(32**3 // repeat)]
        v = 32 + np.rint(np.repeat(a, repeat).reshape((32,) * 3))
        row(f"repeat_{repeat}", np.full(v.shape, 32.0), v, 255.0)
    white = np.random.default_rng(919).normal(size=(32,) * 3)
    for width in (0.8, 1.5, 3.0):
        c = gaussian_filter(white, width, radius=8, mode="wrap")
        row(f"periodic_{width}", np.zeros(c.shape), c / c.std(), 1.0)
    x = np.indices(white.shape)[2]
    for amp in (0, 40):
        clean = 2 * x + amp * np.cos(np.pi * (x - 1.5) / 4)
        row(f"curved_ramp_{amp}", clean, clean + white, 255.0)
    z, y, x = np.indices((12, 32, 32))
    t = 2 * np.pi * (x + 2 * y + 3 * z) / (57 * np.sqrt(14))
    clean = 0.5 + 0.2 * np.sin(t) + 0.1 * np.sin(2 * t)
    row("harmonics", clean, clean, 1.0)
    z, y, x = np.indices((8,) * 3)
    for width in (1, 2):
        v = ((z % 4 == 1) & (y % 4 == 1) & (x % 4 > 0) & (x % 4 <= width)) * (
            1 + z // 4
        )
        row(f"adjacent_{width}", np.zeros(v.shape), v, 1.0)
    clean = (x % 4 >= 2).astype(float)
    row("split", clean, clean + ((z % 4 == 1) & (y % 4 == 1) & (x % 4 == 2)), 1.0)
    clean = np.zeros((80, 28, 28))
    clean[36:76, 4:24, 4:24] = 50
    clean[40:72, 8:20, 8:20] = 0
    v = clean.copy()
    for z in (41, 49, 61):
        for y in (9, 17):
            v[z, y, 9] = 1
            v[z, y, 17] = -1
    row("unsampled", clean, v, 50.0)
    clean = np.zeros((24,) * 3)
    clean[12:] = 100
    clean[9:11, 9:11, 9:11] = 50
    v = clean.copy()
    v[9:11, 9:11, 9:11] += 0.1 * (-1.0) ** np.indices((2,) * 3).sum(0)
    row("subcube", clean, v, 100.0)


def smooth(row):
    rng = np.random.default_rng(207)
    clean = inserts()
    z, y, x = np.indices(CUBE, dtype=float)
    for seed in (101, 102, 103):
        noise = np.random.default_rng(seed).normal(size=CUBE)
        row(f"white_{seed}", clean, clean + noise * 0.05, 1.0)
    for name, v in (("constant", np.full(CUBE, 0.5)), ("phantom", clean)):
        for sd in (0, 0.0001, 0.01, 0.05, 0.1, 0.2):
            row(f"{name}_{sd}", v, v + sd * rng.normal(size=CUBE), 1.0)
        for w in (0.6, 1.0, 1.5, (0, 1.0, 1.0)):
            c = gaussian_filter(rng.normal(size=CUBE), w)
            for sd in (0.05, 0.1):
                row(f"{name}_{w}_{sd}", v, v + sd * c / c.std(), 1.0)
    v = np.full(CUBE, 1000.0)
    row("offset", v, v + 50 * rng.normal(size=CUBE), 1000.0)
    for i, scale in enumerate(
        (
            0.04 * (1 + 0.5 * clean),
            0.04 * (1 + clean),
            0.04 * (1 + 2 * clean),
            0.08 * (1 + 2 * clean),
            0.1 * np.sqrt(clean + 0.05),
            0.03 + 0.04 * x / 63,
            np.where(x < 32, 0.03, 0.09),
        )
    ):
        row(f"hetero_{i}", clean, clean + scale * rng.normal(size=CUBE), 1.0)
    for axis in (x, z, x + y + z):
        v = axis / axis.max()
        row(f"linear_{axis[1, 0, 0]}_{axis[0, 1, 0]}", v, v, 1.0)
    for period in (57, 114, 228, 456):
        for index, v in enumerate(waves(wavelength=period)):
            row(f"wave_{period}_{index}", v, v, 1.0)
    for depth in (64, 72, 84, 87, 88, 96):
        rng = np.random.default_rng(71038)
        white = rng.standard_normal((depth, 128, 128), dtype=np.float32)
        neighbors = sum(np.roll(white, i, axis) for axis in (1, 2) for i in (-1, 1))
        base = (white - 0.18 * neighbors) / np.float32(np.sqrt(1 + 4 * 0.18**2))
        offsets = rng.standard_normal(depth)
        for amp in (0, 0.3, 0.65):
            truth = np.zeros_like(base)
            truth[:, 60:68, 60:68] = (amp * offsets).astype(np.float32)[:, None, None]
            row(f"column_{depth}_{amp}", truth, base + truth, 1.0)
        if depth == 72:
            row("column_clean", truth, truth, 1.0)


def probes(row):
    three, _ = waves()
    backgrounds = {
        "constant": np.full(CUBE, 0.5),
        "phantom": phantom(),
        "three57": three,
    }

    def add(key, name, clean, field):
        noisy = (clean + 0.03 * field / field.std()).astype(np.float32)
        row(key, clean, noisy, 1.0)

    for tag, clean in backgrounds.items():
        for width in (5.0, 6.0, 8.0):
            white = rng_for("probe", tag, width).normal(0, 1, CUBE)
            add(
                f"probe_{tag}_w{width}",
                f"{tag}, isotropic width {width}",
                clean,
                gaussian_filter(white, width),
            )
        for seed in (1, 2):
            white = rng_for("probe", tag, "seed", seed).normal(0, 1, CUBE)
            add(
                f"probe_{tag}_w3.0_seed{seed}",
                f"{tag}, isotropic width 3.0, seed {seed}",
                clean,
                gaussian_filter(white, 3.0),
            )
        for widths, text in (
            ((0, 3.0, 3.0), "in-plane width 3.0"),
            ((3.0, 0, 0), "axial width 3.0"),
            ((1.0, 3.0, 3.0), "widths 1.0 axial, 3.0 in-plane"),
        ):
            white = rng_for("probe", tag, widths).normal(0, 1, CUBE)
            add(
                f"probe_{tag}_aniso_{'_'.join(str(w) for w in widths)}",
                f"{tag}, {text}",
                clean,
                gaussian_filter(white, widths),
            )
    for tag in ("constant", "phantom"):
        white = rng_for("probe", tag, "box").normal(0, 1, CUBE)
        add(
            f"probe_{tag}_box5",
            f"{tag}, 5-voxel box average",
            backgrounds[tag],
            uniform_filter(white, 5),
        )
        coarse = rng_for("probe", tag, "zoom").normal(0, 1, (16, 16, 16))
        add(
            f"probe_{tag}_zoom4",
            f"{tag}, white noise upsampled 4x (cubic)",
            backgrounds[tag],
            zoom(coarse, 4, order=3),
        )
        coarse = rng_for("probe", tag, "zoom2").normal(0, 1, (32, 32, 32))
        add(
            f"probe_{tag}_zoom2",
            f"{tag}, white noise upsampled 2x (linear)",
            backgrounds[tag],
            zoom(coarse, 2, order=1),
        )

    z, y, x = np.indices(CUBE, dtype=float)
    k = 2 * np.pi / 57
    t = 2 * np.pi * (x + 2 * y + 3 * z) / (57 * np.sqrt(14))
    single = 0.5 + 0.2 * np.sin(t)
    cube = 0.5 + (0.2 * np.sin(t) + 0.1 * np.sin(2 * t))
    three = (
        0.5
        + 0.1 * (np.sin(k * x) + np.sin(k * y + 1) + np.sin(k * z + 2))
        + 0.05 * (np.sin(2 * k * x) + np.sin(2 * k * y + 1) + np.sin(2 * k * z + 2))
    )
    mixed = (
        0.5
        + 0.2 * np.sin(k * (x + 2 * y + 3 * z) / np.sqrt(14))
        + 0.1 * np.sin(2 * np.pi / 41 * (3 * x - y + 2 * z) / np.sqrt(14) + 0.7)
    )
    gz, gy, gx = grid(CUBE)
    blob = np.exp(-(gz**2 + gy**2 + gx**2) / (2 * 20.0**2))
    cubic = 0.5 + 0.4 * (gx / 32) ** 3 + 0.2 * (gy / 32) ** 2 * (gz / 32)
    for key, v in (
        ("h1", single),
        ("h12", cube),
        ("h13", 0.5 + (0.2 * np.sin(t) + 0.1 * np.sin(3 * t))),
        ("three", three),
        ("mixed", mixed),
        ("blob", blob),
        ("cubic", cubic),
    ):
        row("smooth_" + key, v, v, 1.0)
    for sd in (1e-4, 1e-2):
        noisy = cube + rng_for("smooth", sd).normal(0, sd, cube.shape)
        row(f"smooth_h12_{sd}", cube, noisy, 1.0)
        row(f"smooth_h12_{sd}_cast", cube, noisy.astype(np.float32), 1.0)


def quantized(row):
    def object_noise(name, inside, level, seed=112):
        truth = np.where(inside, level, 32)
        noise = np.random.default_rng(seed).normal(size=truth.shape)
        row(name, truth, np.rint(truth + noise * np.where(inside, 0.325, 0.2)), 255.0)

    _, y, x = np.indices((16, 32, 40))
    for seed, plateau, widths in (
        (112, 1, (4, 12, 20, 28)),
        (112, 0, (4, 12, 20, 28)),
        (919, 0, (28,)),
        (112, 2, (12,)),
        (112, 4, (4,)),
    ):
        for width in widths:
            object_noise(
                f"plateau_{seed}_{plateau}_{width}",
                x < width,
                100 + y // plateau if plateau else 100,
                seed,
            )

    for size in (24, 32, 64):
        shape = (size, 2 * size, 2 * size)
        coords = np.indices(shape)
        _, y, x = coords
        for fraction in (0.1, 0.2, 0.3, 0.5, 0.7):
            for layout in ("slab", "boxfloor"):
                inside = np.ones(shape, dtype=bool)
                for i, (axis, n) in enumerate(zip(coords, shape)):
                    if layout == "slab" and i != 2:
                        continue
                    width = (
                        round(n * fraction)
                        if layout == "slab"
                        else int(n * fraction ** (1 / 3))
                    )
                    start = (n - width) // 2
                    inside &= (axis >= start) & (axis < start + width)
                object_noise(
                    f"{layout}_{size}_{round(100 * fraction)}", inside, 100 + y
                )
        if size == 24:
            for start in (21, 22):
                object_noise(f"thin_{start}", (x >= start) & (x < 26), 100 + y)
    for seed in (11, 22, 33, 44, 8162):
        for radius in (5, 8, 10, 21):
            if radius == 21 and seed != 8162:
                continue
            side = 64 if radius == 21 else 24
            r = np.linalg.norm(np.indices((side,) * 3) - side // 2, axis=0)
            truth = np.where(r < radius, 200, 40)
            v = np.rint(truth + np.random.default_rng(seed).normal(0, 0.2, truth.shape))
            row(f"round_sphere_{seed}_{radius}", truth, v, 255.0)
    rng = np.random.default_rng(8162)
    clean = np.full((24,) * 3, 32.0)
    clean[4:20, 4:20, 4:20] = 100
    clean[8:16, 8:16, 8:16] = rng.choice([10, 230], size=(8,) * 3)
    row("quant_texture", clean, np.rint(clean + rng.normal(0, 0.2, clean.shape)), 255.0)
    rng = random.Random(112)

    def count():
        n = 0
        p = rng.random()
        while p > math.exp(-0.1):
            n += 1
            p *= rng.random()
        return n

    v = np.array([count() for _ in range(24**3)]).reshape((24,) * 3)
    row("count_product", np.full(v.shape, 0.1), v, 1.0)
    shape = (12, 64, 64)
    for period, d, correlated in (
        (20, (1, -1, 0), False),
        (40, (1, 1, 1), False),
        (40, (1, 2, 3), False),
        (80, (1, 2, 6), False),
        (40, (1, 2, 3), True),
    ):
        phase = np.einsum("i,i...->...", d, np.indices(shape))
        clean = 0.5 + 0.5 * np.sin(2 * np.pi * phase / (period * np.linalg.norm(d)))
        noise = np.random.default_rng(919).normal(size=shape)
        if correlated:
            noise = gaussian_filter(noise, 0.8, mode="wrap")
        row(
            f"target_{period}_{d}_{correlated}",
            clean,
            clean + noise * (0.01 / noise.std()),
            1.0,
        )


def verification(row):
    rng = np.random.default_rng(207)
    for shape in ((48,) * 3, (40, 128, 128)):
        clean = inserts(shape)
        g = rng.normal(size=shape)
        c = gaussian_filter(g, 1.0)
        row(f"det_{shape[0]}_corr", clean, clean + 0.12 * c / c.std(), 1.0)
        if shape[0] == 48:
            row("det_white", clean, clean + 0.08 * g, 1.0)
    x, y, z = grid(CUBE)
    for name, v in (
        ("x", z),
        ("z", x),
        ("diag", x + y + z),
        ("456", waves(wavelength=456)[0]),
    ):
        if name != "456":
            v = (v - v.min()) / np.ptp(v)
        for sd in (0.001, 0.01, 0.05):
            row(f"ramp_{name}_{sd}", v, v + rng.normal(0, sd, CUBE), 1.0)
    clean = inserts()
    for name, sd in (
        ("z_ramp", 0.03 + 0.04 * (x + 31.5) / 63),
        ("z_step", np.where(x < 0, 0.03, 0.09)),
    ):
        row(name, clean, clean + sd * rng.normal(size=CUBE), 1.0)
    rng = np.random.default_rng(71038)
    white = rng.standard_normal((72, 128, 128), dtype=np.float32)
    neighbors = sum(np.roll(white, i, axis) for axis in (1, 2) for i in (-1, 1))
    base = (white - 0.18 * neighbors) / np.float32(np.sqrt(1 + 4 * 0.18**2))
    truth = np.zeros_like(base)
    truth[:, 32:40, 32:40] = 1
    truth[:, 88:96, 88:96] = -1
    row("constant_columns", truth, base + truth, 1.0)


def cases(row):
    layers(row)
    quantized(row)
    verification(row)
    for fn in (curved, sparse, controls, f1, f2, f3, s5a, s5d, corr, smooth, probes):
        fn(row)
    for key, clean, noisy, _ in mixed_volumes():
        row("mixed_" + key, clean, noisy, 255.0)
