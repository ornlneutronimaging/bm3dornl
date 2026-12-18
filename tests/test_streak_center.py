"""Positive controls and weak-scan regressions for single-scale streak removal."""

import base64
import platform
import sys
import zlib

import numpy as np
import pytest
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


def _unrestricted_2d_f32(sinogram_f32, sigma_random=0.0, step_size=4, max_matches=16):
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
        z_sub,
        z_sub,
        psd,
        smap,
        sig,
        2.7,
        8,
        step_size,
        24,
        max_matches,
        search_step=step_size,
    )
    wf = bm3d_rust.bm3d_wiener_filtering(
        z_sub,
        ht,
        psd,
        smap,
        sig,
        8,
        step_size,
        24,
        max_matches,
        search_step=step_size,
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


def _assert_off_aarch64_frozen_close(
    actual,
    expected_arr,
    *,
    pixel_atol=2.5e-6,
    col_mean_atol=2.5e-7,
):
    np.testing.assert_allclose(actual, expected_arr, rtol=0.0, atol=pixel_atol)
    diff = actual.astype(np.float64) - expected_arr.astype(np.float64)
    col_mean_drift = float(np.max(np.abs(diff.mean(axis=-2))))
    assert col_mean_drift <= col_mean_atol, (
        f"column-mean drift {col_mean_drift:.3e} exceeds {col_mean_atol:.3e}"
    )


def _assert_matches_frozen_0140(
    actual,
    expected_raw,
    expected_arr,
    *,
    pixel_atol=2.5e-6,
    col_mean_atol=2.5e-7,
):
    if (sys.platform, platform.machine()) == ("linux", "aarch64"):
        assert np.ascontiguousarray(actual, dtype="<f4").tobytes() == expected_raw
        return
    _assert_off_aarch64_frozen_close(
        actual,
        expected_arr,
        pixel_atol=pixel_atol,
        col_mean_atol=col_mean_atol,
    )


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

    # The stored 0.14.0 denoised buffers were recorded on linux-aarch64. Measured on
    # linux-x86_64 across all six stored buffers (1 to 8 threads), the maximum absolute
    # pixel difference is 1.73e-6 (s2d: 1.73e-6, s3d: 1.43e-6, 0.0 on the max_matches=1
    # buffers) and the largest column-mean drift is 1.34e-7 (s3d: 1.34e-7, s2d: 5.22e-8,
    # 0.0 on the max_matches=1 buffers); off linux-aarch64, enforce pixel_atol=2.5e-6
    # with a separate column-mean bound col_mean_atol=2.5e-7.
    _assert_matches_frozen_0140(out_2d, raw_2d, arr_2d)
    _assert_matches_frozen_0140(out_3d, raw_3d, arr_3d)
    _assert_matches_frozen_0140(out_w2d[:, [6, 41]], raw_w2d, arr_w2d)
    _assert_matches_frozen_0140(out_w3d[:, :, [6, 41]], raw_w3d, arr_w3d)

    shifted_col = arr_2d.copy()
    shifted_col[:, 3] += np.float32(5e-7)
    with pytest.raises(AssertionError, match="column-mean drift"):
        _assert_off_aarch64_frozen_close(shifted_col, arr_2d)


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


_FROZEN_0140_ALLINF2D_B64 = (
    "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"
    "irY="
)

_FROZEN_0140_ALLINF3D_B64 = (
    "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"
)


def _reflect_idx(idx, n):
    if idx < 0:
        return min(-idx - 1, n - 1)
    if idx >= n:
        return max(n - 2 - (idx - n), 0)
    return idx


def _discrete_gaussian_kernel_1d(sigma):
    if sigma <= 0.0:
        return np.array([1.0], dtype=np.float64)
    radius = int(np.ceil(4.0 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / np.sum(k)


def _blur_1d_reflect(arr, sigma, axis=-1):
    k = _discrete_gaussian_kernel_1d(sigma)
    rad = len(k) // 2
    if rad == 0:
        return np.asarray(arr, dtype=np.float64).copy()
    moved = np.moveaxis(np.asarray(arr, dtype=np.float64), axis, -1)
    n = moved.shape[-1]
    padded = moved[..., [_reflect_idx(i, n) for i in range(-rad, n + rad)]]
    out = np.zeros_like(moved)
    for j, w in enumerate(k):
        out += w * padded[..., j : j + n]
    return np.moveaxis(out, -1, axis)


def _geyer_tau_1d(clipped, energy, cap_scale=0.0, b_shift=0.0, rows_fin=0):
    rows = len(clipped)
    if rows <= 2 or energy <= 1e-20 * rows * cap_scale * cap_scale:
        return 1.0
    rf = float(rows_fin if rows_fin > 0 else rows)
    denom_scale = max(1.0 - b_shift, 0.45)
    max_lag = rows // 2
    tau = 1.0
    prev_pair = np.inf
    lag = 1
    while lag <= max_lag:
        rho1 = float(np.dot(clipped[:-lag], clipped[lag:])) / energy
        if b_shift > 0.0:
            rho1 = (rho1 + b_shift * max(0.0, 1.0 - lag / rf)) / denom_scale
        if lag + 1 <= max_lag:
            l2 = lag + 1
            rho2 = float(np.dot(clipped[:-l2], clipped[l2:])) / energy
            if b_shift > 0.0:
                rho2 = (rho2 + b_shift * max(0.0, 1.0 - l2 / rf)) / denom_scale
        else:
            rho2 = 0.0
        pair_sum = min(rho1 + rho2, prev_pair)
        if pair_sum <= 0.0:
            break
        prev_pair = pair_sum
        tau += 2.0 * pair_sum
        lag += 2
    return max(1.0, tau)


def _smoothstep_scalar(val_abs, scale, z_lo, z_hi):
    if not np.isfinite(val_abs) or not np.isfinite(scale) or scale <= 0.0:
        return 0.0
    snr = val_abs / scale
    if snr <= z_lo:
        return 0.0
    if snr >= z_hi:
        return 1.0
    t = (snr - z_lo) / (z_hi - z_lo)
    return float(t * t * (3.0 - 2.0 * t))


def _column_n_eff_and_se_med(z_norm, sigma_smooth=3.0):
    sino64 = np.asarray(z_norm, dtype=np.float64)
    rows, cols = sino64.shape
    res0 = sino64 - _blur_1d_reflect(
        _blur_1d_reflect(sino64, 3.0, axis=1), sigma_smooth, axis=0
    )
    hp_sigma = max(6.0, 2.0 * float(sigma_smooth))
    use_hp = rows >= 24
    if use_hp:
        k_hp = _discrete_gaussian_kernel_1d(hp_sigma)
        h_hp = -k_hp.copy()
        h_hp[len(h_hp) // 2] += 1.0
        hp_autocov = np.array(
            [float(np.dot(h_hp[: len(h_hp) - d], h_hp[d:])) for d in range(len(h_hp))],
            dtype=np.float64,
        )
        f_std = float(np.sqrt(max(hp_autocov[0], 1e-12)))
        hp = res0 - _blur_1d_reflect(res0, hp_sigma, axis=0)
    else:
        hp_autocov = np.array([1.0], dtype=np.float64)
        f_std = 1.0
        hp = res0.copy()

    med_hp = np.median(hp, axis=0)
    mad = np.median(np.abs(hp - med_hp[None, :]), axis=0)
    sigma = 1.4826 * mad / f_std
    zero_s = sigma <= 0.0
    if np.any(zero_s) and rows > 1:
        sigma[zero_s] = np.std(hp[:, zero_s], axis=0, ddof=1) / f_std
    pos = sigma[sigma > 0.0]
    med_sigma = float(np.median(pos)) if len(pos) > 0 else 0.0
    sigma_floor = max(0.5 * med_sigma, 1e-5 * float(np.max(np.abs(res0))), 1e-12)
    sigma_eff = np.maximum(sigma, sigma_floor)

    if rows >= 180:
        hw = 73
        win = float(2 * hw + 1)
        idx1 = [_reflect_idx(i, rows) for i in range(-hw, rows + hw)]
        cs1 = np.vstack([np.zeros((1, cols)), np.cumsum(res0[idx1], axis=0)])
        p1 = (cs1[2 * hw + 1 :] - cs1[: -(2 * hw + 1)]) / win
        cs2 = np.vstack([np.zeros((1, cols)), np.cumsum(p1[idx1], axis=0)])
        ac_res = res0 - (cs2[2 * hw + 1 :] - cs2[: -(2 * hw + 1)]) / win
        w_tri = np.maximum(0.0, win - np.abs(np.arange(-(2 * hw), 2 * hw + 1))) / (
            win * win
        )
        w_det = float(np.sum(w_tri * w_tri)) + 0.5 / rows
    else:
        ac_res = res0 - np.median(res0, axis=0)[None, :]
        w_det = 0.0
    ac_centered = ac_res - np.mean(ac_res, axis=0)[None, :]

    n_eff = np.empty(cols, dtype=np.float64)
    se_med = np.empty(cols, dtype=np.float64)
    for c in range(cols):
        cap_ac = 2.5 * sigma_eff[c]
        clipped = np.clip(ac_centered[:, c], -cap_ac, cap_ac)
        tau1 = _geyer_tau_1d(clipped, float(np.dot(clipped, clipped)), cap_ac)
        if use_hp and tau1 > 1.0:
            phi = np.clip((tau1 - 1.0) / (tau1 + 1.0), 0.0, 0.995)
            d_idx = np.arange(1, len(hp_autocov), dtype=np.float64)
            var_c = hp_autocov[0] + 2.0 * float(np.dot(hp_autocov[1:], phi**d_idx))
            f_corr = float(np.sqrt(max(var_c, 0.04 * hp_autocov[0])))
            sig_c = max(sigma_eff[c] * (f_std / f_corr), sigma_floor)
        else:
            sig_c = sigma_eff[c]
        if tau1 > 2.0 and (not use_hp or sig_c > 1.15 * sigma_eff[c]):
            cap_ac2 = 3.5 * sig_c
            clipped2 = np.clip(ac_centered[:, c], -cap_ac2, cap_ac2)
            unclip2 = float(np.mean(np.abs(ac_centered[:, c]) < cap_ac2))
            uc_w = _smoothstep_scalar(unclip2, 1.0, 0.65, 0.85)
            b_sh = min((tau1 - 1.0) * w_det, 0.30) * uc_w
            e2 = float(np.dot(clipped2, clipped2))
            tau = _geyer_tau_1d(clipped2, e2, cap_ac2, b_sh, rows)
            if tau > 5.0 and w_det * uc_w > 0.0 and rows > 18:
                b_sh2 = min((tau - 1.0) * (w_det * uc_w), 0.35)
                tau = _geyer_tau_1d(clipped2, e2, cap_ac2, b_sh2, rows)
            if use_hp:
                phi = np.clip((tau - 1.0) / (tau + 1.0), 0.0, 0.995)
                d_idx = np.arange(1, len(hp_autocov), dtype=np.float64)
                var_c = hp_autocov[0] + 2.0 * float(np.dot(hp_autocov[1:], phi**d_idx))
                f_corr = float(np.sqrt(max(var_c, 0.04 * hp_autocov[0])))
                sig_c = max(sigma_eff[c] * (f_std / f_corr), sigma_floor)
        else:
            tau = tau1
        ne = rows / tau
        n_eff[c] = ne
        if ne <= 2.0:
            se_med[c] = (
                np.inf
                if rows >= 16
                else np.sqrt(np.pi / (2.0 * rows)) * sig_c * np.sqrt(tau) * 3.0
            )
        else:
            se_med[c] = (
                np.sqrt(np.pi / (2.0 * rows))
                * sig_c
                * np.sqrt(tau)
                * np.sqrt(ne / (ne - 2.0))
            )
    return n_eff, se_med


def test_all_infinite_longer_scan_keeps_0140_bytes_2d_and_3d():
    rows, cols = 180, 32
    ra = np.arange(rows, dtype=np.uint64)[:, None]
    ca = np.arange(cols, dtype=np.uint64)[None, :]
    xh = (
        ra * np.uint64(6364136223846793005)
        + ca * np.uint64(1442695040888963407)
        + np.uint64(17)
    )
    xh = (xh ^ (xh >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    noise_dyadic = (
        ((xh >> np.uint64(32)) % np.uint64(9)).astype(np.float32) - np.float32(4.0)
    ) * np.float32(0.015625)
    half_step = np.where(
        np.arange(rows)[:, None] < (rows // 2),
        np.float32(0.125),
        np.float32(-0.125),
    )
    alt_sign = np.where(
        (np.arange(cols)[None, :] % 2) == 0, np.float32(1.0), np.float32(-1.0)
    )
    ai0 = np.float32(0.5) + alt_sign * half_step + noise_dyadic
    ai1 = np.float32(0.5625) - alt_sign * half_step + np.roll(noise_dyadic, 5, axis=0)
    ai0[:, [8, 23]] += np.array([0.25, -0.1875], dtype=np.float32)
    ai1[:, [8, 23]] += np.array([-0.25, 0.1875], dtype=np.float32)
    ai2d = np.ascontiguousarray(ai0, dtype=np.float32)
    ai3d = np.ascontiguousarray(np.stack([ai0, ai1], axis=0), dtype=np.float32)

    z0 = np.ascontiguousarray(
        (ai2d - np.float32(ai2d.min()))
        / (np.float32(ai2d.max()) - np.float32(ai2d.min())),
        dtype=np.float32,
    )
    z1 = np.ascontiguousarray(
        (ai3d[1] - np.float32(ai3d[1].min()))
        / (np.float32(ai3d[1].max()) - np.float32(ai3d[1].min())),
        dtype=np.float32,
    )
    # Confirm every column in both slices genuinely reaches n_eff <= 2 (infinite se_med),
    # rather than merely triggering scan-wide correlation back-off with finite uncertainty.
    n_eff_0, se_med_0 = _column_n_eff_and_se_med(z0, sigma_smooth=3.0)
    n_eff_1, se_med_1 = _column_n_eff_and_se_med(z1, sigma_smooth=3.0)
    assert np.all(n_eff_0 <= 2.0) and np.all(np.isinf(se_med_0))
    assert np.all(n_eff_1 <= 2.0) and np.all(np.isinf(se_med_1))

    # Also verify through the compiled Rust estimator itself: inside a skewed weak scan
    # with nonzero scan-wide dc_remove, an ordinary correlated column (finite se_prof,
    # n_eff > 2, which also gives zero restoration on a homogeneous scan) receives
    # nonzero dc_remove, whereas an infinite-uncertainty column receives exact +0.0f32.
    w_cols, slot = 192, 96
    rw = np.arange(rows, dtype=np.uint64)[:, None]
    cw = np.arange(w_cols, dtype=np.uint64)[None, :]
    xw = (
        rw * np.uint64(6364136223846793005)
        + cw * np.uint64(1442695040888963407)
        + np.uint64(1)
    )
    xw = (xw ^ (xw >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    hw_int = ((xw >> np.uint64(32)) % np.uint64(8)).astype(np.int64)
    skew_bg = np.float32(0.5) + np.where(
        hw_int < 2,
        np.float32(0.125),
        np.float32(-0.015625) * ((hw_int - 2).astype(np.float32)),
    )
    corr0 = np.float32(0.5) + alt_sign * (np.float32(0.2) * half_step) + noise_dyadic
    z_corr = np.ascontiguousarray(
        (corr0 - np.float32(corr0.min()))
        / (np.float32(corr0.max()) - np.float32(corr0.min())),
        dtype=np.float32,
    )
    n_eff_corr, se_med_corr = _column_n_eff_and_se_med(z_corr, sigma_smooth=3.0)
    assert np.all(n_eff_corr > 10.0) and np.all(np.isfinite(se_med_corr))
    _, rest_corr_homog = bm3d_rust.estimate_streak_profile_and_restore_rust(
        z_corr, 3.0, 2
    )
    assert rest_corr_homog.astype("<f4").tobytes() == b"\x00" * (4 * cols)

    z_corr_centered = (
        z_corr - np.median(z_corr, axis=0, keepdims=True) + np.float32(0.5)
    )
    probe_corr = skew_bg.copy()
    probe_corr[:, slot - 12 : slot + 13] = z_corr_centered[
        :, [_reflect_idx(d, cols) for d in range(-12, 13)]
    ]
    _, rest_probe_corr = bm3d_rust.estimate_streak_profile_and_restore_rust(
        probe_corr, 3.0, 2
    )
    assert abs(float(rest_probe_corr[slot])) > 0.04

    for z_slice in (z0, z1):
        z_centered = (
            z_slice - np.median(z_slice, axis=0, keepdims=True) + np.float32(0.5)
        )
        for col_idx in range(cols):
            idx25 = [_reflect_idx(col_idx + d, cols) for d in range(-12, 13)]
            probe = skew_bg.copy()
            probe[:, slot - 12 : slot + 13] = z_centered[:, idx25]
            _, rest_probe = bm3d_rust.estimate_streak_profile_and_restore_rust(
                probe, 3.0, 2
            )
            assert abs(float(np.median(rest_probe[:40]))) > 0.04
            assert rest_probe[slot].astype("<f4").tobytes() == b"\x00\x00\x00\x00"

    prof_ai, rest_ai = bm3d_rust.estimate_streak_profile_and_restore_rust(z0, 3.0, 2)
    unres_ai = bm3d_rust.estimate_streak_profile_rust(
        z0, 3.0, 2, shrink_by_significance=False
    )
    gated_ai = bm3d_rust.estimate_streak_profile_rust(
        z0, 3.0, 2, shrink_by_significance=True
    )
    assert rest_ai.astype("<f4").tobytes() == b"\x00" * (4 * cols)
    assert prof_ai.astype("<f4").tobytes() == unres_ai.astype("<f4").tobytes()
    assert gated_ai.astype("<f4").tobytes() == unres_ai.astype("<f4").tobytes()
    assert float(prof_ai[8]) > 0.1 and float(prof_ai[23]) < -0.08

    # Separate 2-actual-view guard still skips column subtraction
    two_view = np.ascontiguousarray(ai2d[:2], dtype=np.float32)
    p2, r2 = bm3d_rust.estimate_streak_profile_and_restore_rust(two_view, 3.0, 2)
    assert p2.astype("<f4").tobytes() == r2.astype("<f4").tobytes()
    assert bm3d_rust.estimate_streak_profile_rust(two_view, 3.0, 2).astype(
        "<f4"
    ).tobytes() == b"\x00" * (4 * cols)

    out_2d = bm3d_ring_artifact_removal(ai2d, mode="streak", step_size=8, max_matches=1)
    out_2d_k0 = bm3d_ring_artifact_removal(
        ai2d,
        mode="streak",
        multiscale=True,
        num_scales=0,
        log_domain_input=True,
        threshold=2.7,
        step_size=8,
        max_matches=1,
    )
    out_3d = bm3d_ring_artifact_removal(ai3d, mode="streak", step_size=8, max_matches=1)
    assert out_2d.astype("<f4").tobytes() == out_2d_k0.astype("<f4").tobytes()
    np.testing.assert_allclose(
        out_2d,
        _unrestricted_2d_f32(ai2d, step_size=8, max_matches=1),
        rtol=0.0,
        atol=5e-7,
    )
    assert (
        out_3d.astype("<f4").tobytes()
        == _unrestricted_3d_f32(ai3d, step_size=8, max_matches=1)
        .astype("<f4")
        .tobytes()
    )

    raw_ai2d, arr_ai2d = _decode_frozen_f32(_FROZEN_0140_ALLINF2D_B64, ai2d.shape)
    raw_ai3d, arr_ai3d = _decode_frozen_f32(_FROZEN_0140_ALLINF3D_B64, ai3d.shape)
    _assert_matches_frozen_0140(out_2d, raw_ai2d, arr_ai2d)
    _assert_matches_frozen_0140(out_3d, raw_ai3d, arr_ai3d)


def test_one_and_two_view_scans_skip_presubtraction_2d_and_3d():
    rng = np.random.default_rng(314)
    for rows in (1, 2):
        s0 = (0.3 + 0.08 * rng.standard_normal((rows, 24))).astype(np.float32)
        s1 = (0.4 + 0.08 * rng.standard_normal((rows, 24))).astype(np.float32)
        s0[:, 9] += np.float32(0.55)
        s1[:, 14] -= np.float32(0.50)
        s2d = np.ascontiguousarray(s0, dtype=np.float32)
        s3d = np.ascontiguousarray(np.stack([s0, s1], axis=0), dtype=np.float32)

        out2d = bm3d_ring_artifact_removal(
            s2d, mode="streak", patch_size=rows, step_size=1
        )
        out3d = bm3d_ring_artifact_removal(
            s3d, mode="streak", patch_size=rows, step_size=1
        )

        # Verify 2D matches running BM3D directly on z_norm without column pre-subtraction
        d_min2 = np.float32(s2d.min())
        rng2 = np.float32(s2d.max()) - d_min2
        z2 = np.ascontiguousarray((s2d - d_min2) / rng2, dtype=np.float32)
        smap2 = bm3d_rust.compute_streak_sigma_map_rust(z2, 20.0, 1.1)
        sig2 = float(bm3d_rust.estimate_noise_sigma_rust(z2))
        freq = np.minimum(np.arange(rows), rows - np.arange(rows))
        psd = np.tile(
            np.exp(-0.5 * (freq / 0.6) ** 2)[:, None].astype(np.float32),
            (1, rows),
        )
        ht2 = bm3d_rust.bm3d_hard_thresholding(
            z2, z2, psd, smap2, sig2, 2.7, rows, 1, 24, 16, search_step=1
        )
        wn2 = bm3d_rust.bm3d_wiener_filtering(
            z2, ht2, psd, smap2, sig2, rows, 1, 24, 16, search_step=1
        )
        ref2d_no_sub = wn2 * rng2 + d_min2
        assert np.array_equal(out2d, ref2d_no_sub)

        # Verify 3D stack also skips pre-subtraction on every slice
        d_min3 = float(s3d.min())
        rng3 = float(s3d.max()) - d_min3
        z3 = ((s3d - d_min3) / rng3).astype(np.float32)
        smaps3 = []
        for k in range(2):
            rough = bm3d_rust.estimate_streak_profile_rust(
                np.ascontiguousarray(z3[k]), 5.0, 1, shrink_by_significance=False
            )
            sm = gaussian_filter1d(rough, 20.0)
            smaps3.append(
                np.tile((np.abs(rough - sm).astype(np.float32)) * 1.1, (rows, 1))
            )
        smap3 = np.ascontiguousarray(np.stack(smaps3, axis=0), dtype=np.float32)
        ref3d_no_sub = np.empty_like(s3d)
        for k in range(2):
            zk = np.ascontiguousarray(z3[k : k + 1])
            sigk = float(bm3d_rust.estimate_noise_sigma_rust(zk[0]))
            mk = np.ascontiguousarray(smap3[k : k + 1])
            htk = bm3d_rust.bm3d_hard_thresholding_stack(
                zk, zk, psd, mk, sigk, 2.7, rows, 1, 24, 16, search_step=1
            )
            wnk = bm3d_rust.bm3d_wiener_filtering_stack(
                zk, htk, psd, mk, sigk, rows, 1, 24, 16, search_step=1
            )
            ref3d_no_sub[k] = wnk[0] * rng3 + d_min3
        assert np.array_equal(out3d, ref3d_no_sub)
