"""Positive controls and weak-scan regressions for single-scale streak removal."""

import base64
import platform
import sys
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter1d, shift
from skimage.transform import iradon

from bm3dornl import bm3d_rust
from bm3dornl.bm3d import bm3d_ring_artifact_removal


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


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
    spectrum = np.fft.rfft(error.mean(axis=0), norm="forward")
    return spectrum[0].real, np.linalg.norm(spectrum[1:6])


def shell(offset):
    x = np.arange(256) - 128 - offset
    angles = np.deg2rad(np.arange(360))[:, None]

    def chord(radius):
        d = (x - 3 * np.cos(angles)) / radius
        return np.sqrt(np.maximum(0, 1 - d**2))

    return 0.18 * (chord(85) - chord(81) * 81 / 85)


def _unrestricted_2d_f32(sinogram_f32, sigma_random=0.0):
    d_min = np.float32(sinogram_f32.min())
    d_max = np.float32(sinogram_f32.max())
    rng32 = np.float32(d_max - d_min)
    if float(rng32) <= 1e-10:
        return np.full_like(sinogram_f32, d_min)
    z = np.ascontiguousarray((sinogram_f32 - d_min) / rng32, dtype=np.float32)
    smap = bm3d_rust.compute_streak_sigma_map_rust(
        z, 20.0, 1.1, shrink_by_significance=False
    )
    prof = bm3d_rust.estimate_streak_profile_rust(
        z, 3.0, 2, shrink_by_significance=False
    )
    z_sub = np.ascontiguousarray(z - prof[None, :], dtype=np.float32)
    sig = (
        float(bm3d_rust.estimate_noise_sigma_rust(z_sub))
        if sigma_random <= 1e-6
        else float(sigma_random)
    )
    freq = np.minimum(np.arange(8), 8 - np.arange(8))
    psd = np.tile(
        np.exp(-0.5 * (freq / 0.6) ** 2)[:, None].astype(np.float32),
        (1, 8),
    )
    ht = bm3d_rust.bm3d_hard_thresholding(
        z_sub, z_sub, psd, smap, sig, 2.7, 8, 4, 24, 16, search_step=4
    )
    wf = bm3d_rust.bm3d_wiener_filtering(
        z_sub, ht, psd, smap, sig, 8, 4, 24, 16, search_step=4
    )
    return wf * rng32 + d_min


def test_centered_detector_error_is_visible_after_back_projection():
    residual = np.zeros((48, 65))
    residual[:, 32] = 0.01
    image = reconstruct(residual, 0)
    _, peak, scatter = center_scores(image)
    assert np.unravel_index(image.argmax(), image.shape) == (32, 32)
    assert peak > 3 * scatter


def test_low_frequency_separates_constant_bias_and_stripes():
    x = np.arange(64)
    residual = np.tile(0.1 + 0.04 * np.cos(2 * np.pi * x / 64), (16, 1))
    np.testing.assert_allclose(low_frequency(residual), [0.1, 0.02])


def _unrestricted_3d_f32(stack_f32, step_size=4, max_matches=16):
    d_min = float(stack_f32.min())
    d_max = float(stack_f32.max())
    z = stack_f32.astype(np.float32)
    if d_max > d_min:
        z = (z - d_min) / (d_max - d_min)
    c_n, c_h, c_w = z.shape
    chunk_map = np.zeros((c_n, c_h, c_w), dtype=np.float32)
    for k in range(c_n):
        slice_f32 = np.ascontiguousarray(z[k], dtype=np.float32)
        rough = bm3d_rust.estimate_streak_profile_rust(
            slice_f32, 5.0, 1, shrink_by_significance=False
        )
        smooth = gaussian_filter1d(rough, 20.0)
        sigma_1d = np.abs(rough - smooth).astype(np.float32)
        chunk_map[k] = np.tile(sigma_1d * 1.1, (c_h, 1))
    chunk_map = np.ascontiguousarray(chunk_map, dtype=np.float32)
    z_sub = z.copy()
    for k in range(c_n):
        prof = bm3d_rust.estimate_streak_profile_rust(
            np.ascontiguousarray(z_sub[k], dtype=np.float32),
            3.0,
            2,
            shrink_by_significance=False,
        )
        z_sub[k] -= prof
    freq = np.minimum(np.arange(8), 8 - np.arange(8))
    psd = np.zeros((8, 8), dtype=np.float32)
    psd_prof = np.exp(-0.5 * (freq / 0.6) ** 2)
    for x in range(8):
        psd[:, x] = psd_prof
    psd = psd.astype(np.float32)
    out = np.empty_like(z_sub)
    for k in range(c_n):
        slice_k = np.ascontiguousarray(z_sub[k : k + 1])
        sig = float(bm3d_rust.estimate_noise_sigma_rust(slice_k[0]))
        map_k = chunk_map[k : k + 1]
        ht = bm3d_rust.bm3d_hard_thresholding_stack(
            slice_k,
            slice_k,
            psd,
            map_k,
            sig,
            2.7,
            8,
            step_size,
            24,
            max_matches,
            search_step=step_size,
        )
        wf = bm3d_rust.bm3d_wiener_filtering_stack(
            slice_k,
            ht,
            psd,
            map_k,
            sig,
            8,
            step_size,
            24,
            max_matches,
            search_step=step_size,
        )
        out[k] = wf[0]
    if d_max > d_min:
        out = out * (d_max - d_min) + d_min
    return out


# IEEE-754 little-endian float32 reference outputs (0.14.0, linux-aarch64) for dyadic inputs.
_FROZEN_0140_2D_B64 = (
    "eNpt1E9Ik3Ecx3FJIwutTaQMOtipVQYLZkn5+OxgtHQHIYkOHiTsz0GotMM0U0sFkwUdJDp48GC0Y"
    "uDaPHQwXOFBIWqFgtEKRQ8LrEb0H/vz/uUneIhOb54dXnz3/f2eJxlx2fktces5raO7pl12IDdhn"
    "Sxy2yu9CWuhxm3X30tYn+kIXVfrttOx1d/HRxNW2WG3HToWty5Xuu2pGzHrmtdtVz8bta7SCJ3AL"
    "cCdkb8bv9rhv8YJ4n6iEboWP4O/yPN9fA9+h/wUflj+gMM386dokHrwg/in8D/iz8v/O38e/pJ8M"
    "/9O+d34k475B/6Z3+yn3rGf047563C/0GHtZx5/Sf4O/G78Tvlmfr/8KJ3C9eHO0g75DZo/i/9C+"
    "/+u+dfjF9Blnpfw9+AP4vfgR/CN68Hto4N0GrcR9xUdo3vxO+Qva34/3jf6mBbjV+g8vPyPA/gj+"
    "Ffwh/G7cPNxO2k3fYJ7E3eepmk5fj/+GfyMYz8r8rfgN+u5Gb8af1zn24t/ETebGrXaaRO+2UsKd"
    "5GWtMYtH/6w/LRjP79ohm7FH6IbaBT/EH4avw+/Gb8VN4l/gQbwzbkm8RdoDr5X+zmBfx3/KW6p9"
    "pOkm3HDtJDG8GsdfhD/LO4Ifgv1av8h/Dka1f304B/F9+NPm3uC84GGcItwfTSXhvj9CH4Mvws/o"
    "Pkj+KZl+I9wK3X/z9Ht+Jk1CavG3J+ehDWB24vzhgZwC3DztH+/9jMk3y9/SPsx9+gB7sr5+J97W"
    "orvwh/ErzL7wY8aV9+DbGz1/ZqkX3nOobbj/fLit+GG8c05b8NPmP3jJ2mWFpr7j78Pvx7/Fk4+z"
    "kvt6ScN0yyd4/4fxG/Q++XT/enX/SnGj+OO4z6kGfnH5Qfxb+PkyTfn+YP203d0Br8Cv1Hze/4zv"
    "/Encc05LNON8svxG/DvaA9pc380vzmPtzSNX6n5L+GX4bfLb3PMPybf7GcTfhP+fvl3cVyafyq2e"
    "m/Mft7r+1Alv0t+m2M/Jfi/AcWpZXY="
)
_FROZEN_0140_3D_B64 = (
    "eNpt1GFM1HUcx/HrdmN/2c3umg9cO4wHPEA6ChkSOf73p9QgdXrigYjosLFkxhq4HvTArdKzaGN2"
    "LQJEm1akaMRdXFsYYGfRQsSNFm084IEPesDDNpzjgaPev933P767fPTZ3YPX//v//L7/X+WNgNPa"
    "OWbvIYfIi3cDzuJTafvOM0Ency5tb9sbdPyptL2P9JBHyelk2o6RneSV2qBT3Dhm36sOOpv7UvaN"
    "sqDTMZ+0r5H/kJW4TTn+Av5v+JP4ZTg+3L3ynGPkJG4D2Upexi/En8P34xu3E/c6+ZDcruYfJvvw"
    "l/CnxS/FCeC+Ls9pJudxD5Et4pv578v812T+b5TfIv6I+A/wf5V+zPyW9OOTfjIyfxN5CT+MP4sf"
    "wB+W+Y2/Stq4CdwD5JL0E/Cm7d/xp8UvxD1AFsn8S7gHyRqyH9+PP4O/Cd/0kpB+An8k7Vdx53Eb"
    "yVDXmP01fhn+PP7f+NtxysRvI0+QD5PZ9wmTCXyP+MX4I7hD+OY9wvi7cTfhHiNj5DB+FP9P/Mfi"
    "x1LZeQfED0hfFv5H+A8axuw7+FX43+HO4N8k6/Cj4p4ge8lv8bvx/8K34mn7JbMnqWzfC2Sb9FRL"
    "Lo+m7ffxM/hT+LvwU9J70pyz8o+TA+RN/A7px/T/Ak4VXtTsPfkGGSJ3mj3CP4N/Ff8n/LD0syzz"
    "t+LvxPXhHiF3kV/g+/F/wW/DLzJz00MdGZf9X+X3bnIO/z38y/jj+KufZ8/3B/yvpP+I7I15Dwu/"
    "H3+a/RzH9+A/i5PAc8g6/BbTSzLbz6L004P/I/4C/pe4cfwrpAf/ZdlPc87T5Mf47fjX8ONn07bP"
    "9INXIXtzmJxJZvuZwf8A/138JH4Kvw+3Cf8iuUiWy/flkN3kOfwi/EH8Gvy1PcyBVyL3QiM5ovqJ"
    "K78H/1PcYtxecpwsE/8VMk7Gxb8k/mPxS+Vei4pfK/55/DP43+N3ix9WfrncPzUy/1n8zfj9+NUy"
    "/+ro+vzm3rxKvmbOXfx28c38nyjfnHOF6qeHPC++28+/Mv82de8MiW/O90PpZxQ/gf9Zjt9SuiFy"
    "cCnkNJKN5MDTGyJHl0OONWdFQivkgBW5/Sjk5JO3SD858Sj7v8nOC1Zkq6fA8Z62Iif9Bc6Oeit"
    "yL1jgVEs248aU34ffjJ+HX4Dvw5kS36T+bZ7bgV+C78F/U/y7uBHxjyu/gRzEP6J8K2de407Kb5N"
    "v4xfL/O1PmN/0U49bL36f+Pn4z4l/S7k+9bxJ1U+e+FW4c8Fsat/Mf0j5gZz5A5J50otf/NPST56"
    "a3/VnpX/jRtX5Nsv8W1bWz9N1LfXb9beqfqpy+nH7r1fna/bHL/34n9D7lPg/k+8o/y38SnHd92i"
    "SfmLyHmb+JtWPuzd+8VzX3R9zvs+r/THz3w+un3OL8utz/JD4xtuoztf9HiaU7+6/9mfFN3Pvy/m"
    "+3P7dvv3yHu7e5Of075H+K2RuvT9mL/eLP6i+r8KV//dtqedkpP8S5Zcrf07N7+7PBXW+W9T3u1F"
    "8rzqPTM79cErtj/se7ndl8jCZEN+r7odJtZ8+tZ9Tcj+Y73eta70f07+7R03ix2T+Xvm+LPV93Vb"
    "3j5VzH7nzu36l9OI+p1n8qGSvzO/eP17lTkg/GXXPncJ/UfyTqv8dOfPvV/Mb35fje6Unr7zPWv/"
    "6fobxV7uy++/O7Z7vfyMCJhg="
)
_FROZEN_0140_WEAK2D_CLEAR_B64 = (
    "eNoV0otPFAQcB/ADTjgQ2skYkSSdgHBuhnATaHW/7w/NiKcSULv0gAPBHYh4pAUiKhMFlIsxIWKaD"
    "Q4k5kwvw0WMyWFKBYRwuxqiI+KVEA8fcBwPofoTPtunQ7OR9fGONKN+Are7WfQswoGlIjWUfy+j+"
    "acCGq1dRehOG6SV23KT803SLAk49XYnaTJmcPGvNAwFTaMyaAuZIm24+00dGSsssFx9SH/0zMK/d"
    "oBSJ9fx5MpRnDBu4ubgPAqdn4SoOZvGeRxn7XVUObyITMs/1DA2hfxDBtpzeA255/cTWTbz6IFc9"
    "Fw2Q7mhiOqPjaDjgRLXlqx5cCALYdpR+H2qgip4EQVKCZkNyzDYmeXf73Rnx+hXKSvPk1UxbfTyp"
    "D1vlAkxeHwUuQoT1XZJuCTpa3l+0xzKt/8sP1YyD5fgcAyv9kNRkUD7ypeRO/tSvuNbT86vD6SLs"
    "zOokoVCi0XoFUaq7HsOsT6WpP1bOOxUMx2+Y8PNvXJU3R9Db9UXtGTZyl8t1dEu5ylI/nM51nmwq"
    "iSNMjqeQCVIpguXPFkyEUcFOgmXnfTFdP9mls4I8fTAGATfHacjRdYsrHMnTecUxCMG+YnPpVz1m"
    "QpRcT5c6XaJboU/gvrP66TUi1gaFE7pjl489851Ek08h7ehiHqV3qw+HU0Z0SOIshTSOT9vFm8bo"
    "vZ4W4567EUKd1vONWZDcEjE+3wiIIt0YP2v/rT79gSEugbKWWfFITd7aFLtyGLDbyT1WENItoKWv"
    "7Fji+SG/MEFb55K8cPBfBuujgN8N3jy43EzrX7ixZrwJBpYXIXClENffuDN2k5vinJaggwCdMf5c"
    "piuRd6omUNiYiRkuyWsyotHl4s1d78XSImxW1kSHEAdhZvY//dK0mVMoz7JFWcGVxAiVtPB9Q48r"
    "IpFQLmIlYFC0lgtQF0RT2dyhhHy2sck2mvP9Qn2FNG/AnHUBGmLn8G0vYFWeRg1P5RR+Y+DSLF"
    "LQGuAGYaU/fApnoO2rpR8AsdQ07qHwjxGUG33PiR3rDjqijPuXXkBKe6SwDKFJictxRgfQtjgBNn"
    "kAsJ2naOPzP9/DYVy+QVKhOkQty+i8f6HNLfZDNnbmXC19+T+vcnUUuDO8vSjuLd+Bd3jYUidELL"
    "et5UyexfgMjRDfRByatcaDWb4cmV1FcUIZ5B4WgBT8RJqTNeoodSMbX2F9Er7JDTRYlK97snyNh0"
    "9irTiX9oUdLn2DRbsuNFypFXAb9U1kcg8jv55I11915rdzmbSqeQ1iG51UX2piLvLXMjVJGB5ni8"
    "NTkn4aWO3/F8sSLn5"
)
_FROZEN_0140_WEAK3D_CLEAR_B64 = (
    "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"
    "GS+LgBptOsSHWiEEambOn/+p5G5w=="
)


def _decode_frozen_f32(b64_text, shape):
    raw = zlib.decompress(base64.b64decode(b64_text))
    return raw, np.frombuffer(raw, dtype="<f4").reshape(shape)


def test_frozen_0140_release_byte_equivalence_2d_and_3d():
    r = np.arange(16, dtype=np.float32)[:, None]
    c = np.arange(24, dtype=np.float32)[None, :]
    dome0 = 0.5 - ((r - 7.5) ** 2) / 256.0 - ((c - 11.5) ** 2) / 512.0
    dome1 = 0.375 + ((r - 7.5) * (c - 11.5)) / 512.0
    alt = np.where((np.arange(24) % 2) == 0, np.float32(0.25), np.float32(-0.25))[
        None, :
    ]
    s2d = np.ascontiguousarray(dome0 + alt, dtype=np.float32)
    s3d = np.ascontiguousarray(
        np.stack([dome0 + alt, dome1 - alt], axis=0), dtype=np.float32
    )

    rw = np.arange(128, dtype=np.uint64)[:, None]
    cw = np.arange(48, dtype=np.uint64)[None, :]
    x_hash = (
        rw * np.uint64(6364136223846793005)
        + cw * np.uint64(1442695040888963407)
        + np.uint64(1)
    )
    x_hash = (x_hash ^ (x_hash >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h_int = ((x_hash >> np.uint64(32)) % np.uint64(8)).astype(np.int64)
    skew_noise = np.where(
        h_int < 2,
        np.float32(0.125),
        np.float32(-0.015625) * ((h_int - 2).astype(np.float32)),
    )
    sw0 = np.float32(0.25) + skew_noise
    sw1 = np.float32(0.3125) + np.roll(skew_noise, 5, axis=0)
    sw0[:, [6, 41]] += np.array([0.375, -0.375], dtype=np.float32)
    sw1[:, [6, 41]] += np.array([-0.375, 0.375], dtype=np.float32)
    sw2d = np.ascontiguousarray(sw0, dtype=np.float32)
    sw3d = np.ascontiguousarray(np.stack([sw0, sw1], axis=0), dtype=np.float32)

    out_2d = bm3d_ring_artifact_removal(s2d, mode="streak")
    out_3d = bm3d_ring_artifact_removal(s3d, mode="streak")
    out_w2d = bm3d_ring_artifact_removal(
        sw2d, mode="streak", step_size=8, max_matches=1
    )
    out_w3d = bm3d_ring_artifact_removal(
        sw3d, mode="streak", step_size=8, max_matches=1
    )

    raw_2d, arr_2d = _decode_frozen_f32(_FROZEN_0140_2D_B64, s2d.shape)
    raw_3d, arr_3d = _decode_frozen_f32(_FROZEN_0140_3D_B64, s3d.shape)
    raw_w2d, arr_w2d = _decode_frozen_f32(_FROZEN_0140_WEAK2D_CLEAR_B64, (128, 2))
    raw_w3d, arr_w3d = _decode_frozen_f32(_FROZEN_0140_WEAK3D_CLEAR_B64, (2, 128, 2))

    # Exact byte checks on every platform:
    # 1) clear-column restoration entries are IEEE-754 +0.0f32 (0x00000000 bytes),
    # 2) 2D streak matches the zero-scale multiscale Rust entry byte for byte, and
    # 3) 3D stack matches the unrestricted 3D reference byte for byte on clear columns.
    z2d = (s2d - np.float32(s2d.min())) / (
        np.float32(s2d.max()) - np.float32(s2d.min())
    )
    _, rest_2d = bm3d_rust.estimate_streak_profile_and_restore_rust(
        np.ascontiguousarray(z2d, dtype=np.float32), 3.0, 2
    )
    assert rest_2d.astype("<f4").tobytes() == b"\x00" * (4 * s2d.shape[1])
    out_2d_k0 = bm3d_ring_artifact_removal(
        s2d,
        mode="streak",
        multiscale=True,
        num_scales=0,
        log_domain_input=True,
        threshold=2.7,
    )
    assert out_2d.astype("<f4").tobytes() == out_2d_k0.astype("<f4").tobytes()
    assert (
        out_3d.astype("<f4").tobytes()
        == _unrestricted_3d_f32(s3d).astype("<f4").tobytes()
    )
    assert (
        np.ascontiguousarray(out_w3d[:, :, [6, 41]], dtype="<f4").tobytes()
        == np.ascontiguousarray(
            _unrestricted_3d_f32(sw3d, step_size=8, max_matches=1)[:, :, [6, 41]],
            dtype="<f4",
        ).tobytes()
    )

    zw = (sw2d - np.float32(sw2d.min())) / (
        np.float32(sw2d.max()) - np.float32(sw2d.min())
    )
    prof_w, rest_w = bm3d_rust.estimate_streak_profile_and_restore_rust(
        np.ascontiguousarray(zw, dtype=np.float32), 3.0, 2
    )
    assert np.array_equal(
        prof_w,
        bm3d_rust.estimate_streak_profile_rust(
            np.ascontiguousarray(zw, dtype=np.float32),
            3.0,
            2,
            shrink_by_significance=False,
        ),
    )
    assert rest_w[[6, 41]].astype("<f4").tobytes() == b"\x00" * 8
    assert np.any(rest_w != 0.0)
    assert abs(float(np.median(rest_w[rest_w != 0.0]))) > 0.0

    # The stored 0.14.0 denoised buffers were recorded on linux-aarch64; other OS/CPU
    # targets differ by 1-3 f32 ULPs inside BM3D transforms and Gaussian kernels due to
    # non-correctly-rounded libm expf, NEON vs SSE/AVX FMA and FFT butterflies, and
    # SciPy's float64-to-float32 1D Gaussian slice-map blur.
    if (sys.platform, platform.machine()) == ("linux", "aarch64"):
        assert out_2d.astype("<f4").tobytes() == raw_2d
        assert out_3d.astype("<f4").tobytes() == raw_3d
        assert (
            np.ascontiguousarray(out_w2d[:, [6, 41]], dtype="<f4").tobytes() == raw_w2d
        )
        assert (
            np.ascontiguousarray(out_w3d[:, :, [6, 41]], dtype="<f4").tobytes()
            == raw_w3d
        )
    else:
        np.testing.assert_allclose(out_2d, arr_2d, rtol=0.0, atol=5e-7)
        np.testing.assert_allclose(out_3d, arr_3d, rtol=0.0, atol=5e-7)
        np.testing.assert_allclose(out_w2d[:, [6, 41]], arr_w2d, rtol=0.0, atol=5e-7)
        np.testing.assert_allclose(out_w3d[:, :, [6, 41]], arr_w3d, rtol=0.0, atol=5e-7)


def test_clear_stripes_match_unrestricted_pipeline_bit_for_bit():
    angles = np.linspace(0, np.pi, 96, endpoint=False)[:, None]
    cols = np.arange(64)[None, :]
    clean = 0.35 + 0.25 * np.sin(angles) * np.cos(cols / 9.0)
    stripes = np.zeros(64, dtype=np.float64)
    stripes[[12, 28, 45, 56]] = [0.12, -0.10, 0.14, -0.11]
    sino32 = np.ascontiguousarray(clean + stripes[None, :], dtype=np.float32)

    d_min = np.float32(sino32.min())
    rng32 = np.float32(sino32.max()) - d_min
    z_norm = np.ascontiguousarray((sino32 - d_min) / rng32, dtype=np.float32)
    prof, rest = bm3d_rust.estimate_streak_profile_and_restore_rust(z_norm, 3.0, 2)
    unres_prof = bm3d_rust.estimate_streak_profile_rust(
        z_norm, 3.0, 2, shrink_by_significance=False
    )
    assert np.array_equal(prof, unres_prof)
    assert np.all(rest == 0.0)

    ref_2d = _unrestricted_2d_f32(sino32)
    ref_3d = _unrestricted_3d_f32(sino32[None])
    out_2d = bm3d_ring_artifact_removal(sino32, mode="streak")
    out_3d = bm3d_ring_artifact_removal(sino32[None], mode="streak")
    out_k0 = bm3d_ring_artifact_removal(
        sino32,
        mode="streak",
        multiscale=True,
        num_scales=0,
        log_domain_input=True,
        threshold=2.7,
    )
    assert np.array_equal(out_3d, ref_3d)
    assert np.array_equal(out_2d, out_k0)
    np.testing.assert_allclose(out_2d, ref_2d, rtol=0.0, atol=2e-7)


def test_weak_shell_reduces_truth_column_and_ring_error_and_matches_3d_and_f64():
    truth = shell(0.0)
    target = reconstruct(truth, 0.0)
    noisy = observe(truth, 200, 100)
    gain = np.random.default_rng(77).normal(0, 0.004, truth.shape[1])
    gain[[75, 198]] += [0.018, -0.018]
    striped32 = (noisy + gain).astype(np.float32)
    striped64 = (noisy + gain).astype(np.float64)

    out_2d = bm3d_ring_artifact_removal(striped32, mode="streak")
    out_3d = bm3d_ring_artifact_removal(striped32[None], mode="streak")
    out_64 = bm3d_rust.bm3d_ring_artifact_removal_2d_f64(striped64, "streak")
    out_unres = _unrestricted_2d_f32(striped32)

    in_col_truth = rms((striped32 - truth).mean(axis=0))
    unres_col_truth = rms((out_unres - truth).mean(axis=0))
    out_col_truth_32 = rms((out_2d - truth).mean(axis=0))
    out_col_truth_3d = rms((out_3d[0] - truth).mean(axis=0))
    out_col_truth_64 = rms((out_64 - truth).mean(axis=0))
    assert out_col_truth_32 <= in_col_truth
    assert out_col_truth_3d <= in_col_truth
    assert out_col_truth_64 <= in_col_truth
    assert out_col_truth_32 < unres_col_truth
    assert out_col_truth_3d < unres_col_truth

    in_ring = ring_error(reconstruct(striped32, 0.0) - target)
    out_ring = ring_error(reconstruct(out_2d, 0.0) - target)
    assert out_ring < in_ring

    assert abs((out_2d[:, 75] - truth[:, 75]).mean()) < abs(gain[75])
    assert rms(out_3d[0] - out_2d) < 5e-4
    np.testing.assert_allclose(out_3d[0], out_2d, atol=3e-3)
    assert rms(out_64 - out_2d) < 1e-4
    np.testing.assert_allclose(out_64, out_2d, atol=2e-3)


def test_short_scan_correlated_views_and_moving_edge_over_stripe():
    rng = np.random.default_rng(515)

    # Short scan (24 views)
    short_truth = shell(0.0)[::15]
    short_noisy = observe(short_truth, 200, 31).astype(np.float32)
    short_out = bm3d_ring_artifact_removal(short_noisy, mode="streak")
    short_unres = _unrestricted_2d_f32(short_noisy)
    assert (
        rms((short_out - short_truth).mean(axis=0))
        <= rms((short_unres - short_truth).mean(axis=0)) + 1e-7
    )

    # Long-range angular correlation beyond lag 8 (AR(1) with phi = 0.85)
    corr_truth = shell(0.0)
    eps = rng.normal(0.0, 0.03, size=corr_truth.shape)
    ar = np.zeros_like(eps)
    ar[0] = eps[0]
    step_scale = np.sqrt(1.0 - 0.85**2)
    for r in range(1, len(eps)):
        ar[r] = 0.85 * ar[r - 1] + step_scale * eps[r]
    corr_sino = (corr_truth + ar).astype(np.float32)
    corr_out = bm3d_ring_artifact_removal(corr_sino, mode="streak")
    corr_unres = _unrestricted_2d_f32(corr_sino)
    assert (
        rms((corr_out - corr_truth).mean(axis=0))
        <= rms((corr_unres - corr_truth).mean(axis=0)) + 1e-7
    )

    # Moving sharp pin boundary crossing a static stripe at column 78
    angles = np.linspace(0, 2 * np.pi, 180, endpoint=False)[:, None]
    cols = np.arange(128)[None, :]
    d = (cols - (64.0 + 28.0 * np.cos(angles))) / 10.0
    pin_truth = 0.5 * np.sqrt(np.maximum(0.0, 1.0 - d**2))
    pin_sino = (pin_truth + rng.normal(0.0, 0.02, size=pin_truth.shape)).astype(
        np.float32
    )
    pin_sino[:, 78] += 0.04
    pin_out = bm3d_ring_artifact_removal(pin_sino, mode="streak")
    assert abs((pin_out[:, 78] - pin_truth[:, 78]).mean()) < 0.015


def test_strong_stripe_beside_few_effective_views_column_is_removed():
    rng = np.random.default_rng(42)
    angles = np.linspace(0, np.pi, 180, endpoint=False)[:, None]
    cols = np.arange(64)[None, :]
    truth = 0.35 + 0.08 * np.sin(angles) * np.cos(cols / 10.0)
    base_sino = (truth + rng.normal(0.0, 0.012, size=truth.shape)).astype(np.float32)

    # Column 20 has a +-0.12 mid-scan step plus zero-mean N(0, 0.035) noise across 180 views,
    # reducing its effective view count to <= 2 (infinite median standard error).
    step = np.where(np.arange(180) < 90, 0.12, -0.12)
    step_noise = rng.normal(0.0, 0.035, size=180)
    step_noise -= step_noise.mean()
    base_sino[:, 20] = (truth[:, 20] + step + step_noise).astype(np.float32)

    # Strong detector stripes 2..4 and 8..10 columns away, inside the 16-column smoothing span.
    base_sino[:, 22:25] += np.float32(0.15)
    base_sino[:, 28:31] -= np.float32(0.15)

    for col20_offset in (0.0, 0.15):
        sino = base_sino.copy()
        if col20_offset != 0.0:
            sino[:, 20] += np.float32(col20_offset)

        d_min = np.float32(sino.min())
        rng32 = np.float32(sino.max()) - d_min
        z_norm = np.ascontiguousarray((sino - d_min) / rng32, dtype=np.float32)
        _, rest = bm3d_rust.estimate_streak_profile_and_restore_rust(z_norm, 3.0, 2)
        assert rest[20] == 0.0
        assert np.all(rest[22:25] == 0.0) and np.all(rest[28:31] == 0.0)

        out_2d = bm3d_ring_artifact_removal(sino, mode="streak")
        ref_2d = _unrestricted_2d_f32(sino)
        np.testing.assert_allclose(out_2d[:, 20], ref_2d[:, 20], rtol=0.0, atol=1e-5)
        np.testing.assert_allclose(
            out_2d[:, 22:25], ref_2d[:, 22:25], rtol=0.0, atol=1e-5
        )
        np.testing.assert_allclose(
            out_2d[:, 28:31], ref_2d[:, 28:31], rtol=0.0, atol=1e-5
        )
        max_stripe_res = 0.02 if col20_offset == 0.0 else 0.045
        assert abs((out_2d[:, 23] - truth[:, 23]).mean()) < max_stripe_res
        assert abs((out_2d[:, 29] - truth[:, 29]).mean()) < 0.02

        stack = np.ascontiguousarray(np.stack([sino, sino], axis=0), dtype=np.float32)
        out_3d = bm3d_ring_artifact_removal(stack, mode="streak")
        ref_3d = _unrestricted_3d_f32(stack)
        assert np.array_equal(out_3d[:, :, 20], ref_3d[:, :, 20])
        assert np.array_equal(out_3d[:, :, 22:25], ref_3d[:, :, 22:25])
        assert np.array_equal(out_3d[:, :, 28:31], ref_3d[:, :, 28:31])

        if col20_offset != 0.0:
            err_in = abs(float((sino[:, 20] - truth[:, 20]).mean()))
            err_2d = abs(float((out_2d[:, 20] - truth[:, 20]).mean()))
            err_3d = abs(float((out_3d[0, :, 20] - truth[:, 20]).mean()))
            assert err_2d < err_in - 0.03
            assert err_3d < err_in - 0.03
