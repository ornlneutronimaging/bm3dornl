"""Bitwise C ABI checks for image and stack processing."""

import ctypes as ct
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from stack_reference import assert_stack_reference, stack_reference

from bm3dornl import __version__, bm3d_ring_artifact_removal, bm3d_rust

ROOT = Path(__file__).resolve().parents[1]
SIZE = ct.c_size_t
PTR = ct.c_void_p
PROGRESS = ct.CFUNCTYPE(ct.c_int32, SIZE, SIZE, PTR)


class Config(ct.Structure):
    _fields_ = [
        ("struct_size", SIZE),
        ("mode", ct.c_uint32),
        ("patch_size", ct.c_uint32),
        ("step_size", ct.c_uint32),
        ("search_window", ct.c_uint32),
        ("max_matches", ct.c_uint32),
        ("search_step", ct.c_uint32),
        ("num_scales", ct.c_int32),
        ("log_domain_input", ct.c_uint32),
        ("debin_iterations", ct.c_uint32),
        ("sigma_random", ct.c_double),
        ("threshold", ct.c_double),
        ("filter_strength", ct.c_double),
    ]


class Layout(ct.Structure):
    _fields_ = [
        (field, SIZE)
        for field in (
            "planes",
            "rows",
            "cols",
            "input_row_stride",
            "input_plane_stride",
            "output_row_stride",
            "output_plane_stride",
        )
    ]


@pytest.fixture(scope="module")
def api():
    result = subprocess.run(
        [
            "cargo",
            "build",
            "-p",
            "bm3d_capi",
            "--release",
            "--locked",
            "--message-format=json",
        ],
        cwd=ROOT / "src/rust_core",
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    (path,) = [
        file
        for line in result.stdout.splitlines()
        for file in json.loads(line).get("filenames", [])
        if file.endswith((".so", ".dylib", ".dll")) and "bm3dornl" in Path(file).name
    ]
    lib = ct.CDLL(path)
    lib.bm3dornl_config_init.argtypes = [ct.POINTER(Config), SIZE, ct.c_uint32]
    lib.bm3dornl_version.restype = ct.c_char_p
    lib.bm3dornl_status_string.restype = ct.c_char_p
    lib.bm3dornl_status_string.argtypes = [ct.c_int32]
    for kind in ("image", "stack"):
        for bits in (32, 64):
            func = getattr(lib, f"bm3dornl_{kind}_f{bits}")
            func.argtypes = [ct.POINTER(Config), Layout, PTR, PTR, PTR, PTR]
    return lib


def config(api, mode):
    cfg = Config()
    assert api.bm3dornl_config_init(ct.byref(cfg), ct.sizeof(cfg), mode) == 0
    assert cfg.struct_size == ct.sizeof(cfg)
    return cfg


def reference(x, mode, sigma, step):
    name = "generic" if mode == 2 else "streak"
    kwargs = dict(sigma_random=sigma, search_step=step)
    if mode == 1:
        kwargs.update(num_scales=1, filter_strength=0.85, log_domain_input=True)
    if x.dtype == np.float32:
        return bm3d_ring_artifact_removal(x, mode=name, multiscale=mode == 1, **kwargs)
    if mode == 1:
        multi = bm3d_rust.multiscale_bm3d_streak_removal_2d_f64
        if x.ndim == 2:
            return multi(x, **kwargs)
        return np.stack([multi(plane, **kwargs) for plane in x])
    if x.ndim == 2:
        return bm3d_rust.bm3d_ring_artifact_removal_2d_f64(x, name, **kwargs)
    return bm3d_rust.filter_stack_f64(
        x,
        (x.min(), x.max()),
        mode == 0,
        sigma_random=sigma,
        patch_size=8,
        step_size=4,
        search_window=24,
        max_matches=16,
        threshold=None,
        streak_sigma_smooth=3.0,
        streak_iterations=2,
        sigma_map_smoothing=20.0,
        streak_sigma_scale=1.1,
        psd_width=0.6,
        search_step=step or (4 if mode == 0 else 1),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("planes", [1, 2])
@pytest.mark.parametrize("sigma,step", [(0.0, None), (0.025, 2)])
def test_c_api_bits(api, dtype, mode, planes, sigma, step):
    cfg = config(api, mode)
    cfg.sigma_random = sigma
    cfg.search_step = step or 0
    if mode == 1:
        cfg.num_scales = 1
        cfg.filter_strength = 0.85
        cfg.log_domain_input = 1
    rows, cols = 16, 48
    src = np.full((planes, rows + 1, cols + 3), np.nan, dtype=dtype)
    data = src[:, :rows, :cols]
    data[:] = np.random.default_rng(72).uniform(0.2, 0.9, data.shape)
    data[-1, :, 12] += 0.2
    if planes > 1:
        data[0] *= 0.6
    expected = reference(data[0] if planes == 1 else data, mode, sigma, step)
    if planes > 1 and mode != 1:
        oracle = stack_reference(
            data,
            "streak" if mode == 0 else "generic",
            sigma_random=sigma,
            search_step=step,
        )
        assert_stack_reference(expected, oracle)
    dst = np.full((planes, rows + 2, cols + 7), -9, dtype=dtype)
    layout = Layout(
        planes,
        rows,
        cols,
        cols + 3,
        (rows + 1) * (cols + 3),
        cols + 7,
        (rows + 2) * (cols + 7),
    )
    kind = "image" if planes == 1 else "stack"
    run = getattr(api, f"bm3dornl_{kind}_f{data.itemsize * 8}")
    assert run(ct.byref(cfg), layout, src.ctypes.data, dst.ctypes.data, None, None) == 0
    assert dst[:, :rows, :cols].tobytes() == expected.tobytes()
    assert np.all(dst[:, rows:, :] == -9) and np.all(dst[:, :, cols:] == -9)
    layout.output_row_stride = layout.input_row_stride
    layout.output_plane_stride = layout.input_plane_stride
    assert run(ct.byref(cfg), layout, src.ctypes.data, src.ctypes.data, None, None) == 0
    assert data.tobytes() == expected.tobytes()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_projection_stack(api, dtype, mode):
    angles, height, width = 16, 3, 48
    cfg = config(api, mode)
    cfg.sigma_random = 0.025
    if mode == 1:
        cfg.num_scales = 1
    run = getattr(api, f"bm3dornl_stack_f{np.dtype(dtype).itemsize * 8}")
    planes = (
        np.random.default_rng(43)
        .uniform(0.2, 0.9, (height, angles, width))
        .astype(dtype)
    )
    expected = np.empty_like(planes)
    packed = Layout(height, angles, width, width, angles * width, width, angles * width)
    assert (
        run(ct.byref(cfg), packed, planes.ctypes.data, expected.ctypes.data, None, None)
        == 0
    )

    for pad in (0, 3):
        pitch = width + pad
        stride = height * pitch + pad
        src = np.full((angles, stride), -7, dtype=dtype)
        dst = src.copy()
        wanted = src.copy()
        for y in range(height):
            columns = slice(y * pitch, y * pitch + width)
            src[:, columns] = planes[y]
            wanted[:, columns] = expected[y]
        mixed = Layout(height, angles, width, stride, pitch, width, angles * width)
        sequential = np.empty_like(planes)
        assert (
            run(
                ct.byref(cfg),
                mixed,
                src.ctypes.data,
                sequential.ctypes.data,
                None,
                None,
            )
            == 0
        )
        assert sequential.tobytes() == expected.tobytes()
        layout = Layout(height, angles, width, stride, pitch, stride, pitch)
        assert (
            run(ct.byref(cfg), layout, src.ctypes.data, dst.ctypes.data, None, None)
            == 0
        )
        assert dst.tobytes() == wanted.tobytes()
        assert (
            run(ct.byref(cfg), layout, src.ctypes.data, src.ctypes.data, None, None)
            == 0
        )
        assert src.tobytes() == wanted.tobytes()


def test_larger_config_preserves_extension(api):
    class Extended(ct.Structure):
        _fields_ = [("prefix", Config), ("extra", ct.c_uint64)]

    cfg = Extended(extra=99)
    assert api.bm3dornl_config_init(ct.byref(cfg.prefix), ct.sizeof(cfg), 1) == 0
    assert cfg.prefix.struct_size == ct.sizeof(Config)
    assert cfg.prefix.threshold == 3.5
    assert cfg.extra == 99
    cfg.prefix.struct_size = ct.sizeof(cfg)
    layout = Layout(1, 16, 48, 48, 0, 48, 0)
    image = np.ones((16, 48), dtype=np.float32)
    data = image.ctypes.data
    assert (
        api.bm3dornl_image_f32(ct.byref(cfg.prefix), layout, data, data, None, None)
        == 0
    )
    assert cfg.extra == 99


@pytest.mark.parametrize("kind", ["image", "stack"])
def test_one_plane_in_place_ignores_plane_stride(api, kind):
    cfg = config(api, 0)
    run = getattr(api, f"bm3dornl_{kind}_f32")
    src = np.random.default_rng(17).random((16, 48), dtype=np.float32)
    expected = np.empty_like(src)
    layout = Layout(1, 16, 48, 48, 0, 48, 768)
    assert (
        run(ct.byref(cfg), layout, src.ctypes.data, expected.ctypes.data, None, None)
        == 0
    )
    assert run(ct.byref(cfg), layout, src.ctypes.data, src.ctypes.data, None, None) == 0
    assert src.tobytes() == expected.tobytes()


def test_c_api_errors(api):
    cfg = config(api, 0)
    assert api.bm3dornl_abi_version() == 1
    assert api.bm3dornl_version().decode() == __version__
    assert api.bm3dornl_config_init(None, ct.sizeof(cfg), 0) == 1
    assert api.bm3dornl_config_init(ct.byref(cfg), ct.sizeof(cfg) - 1, 0) == 4
    assert api.bm3dornl_config_init(ct.byref(cfg), ct.sizeof(cfg), 99) == 4
    x = np.ones((2, 16, 16), np.float32)
    y = np.full_like(x, -1)
    a, b = x.ctypes.data, y.ctypes.data
    layout = Layout(2, 16, 16, 16, 256, 16, 256)

    def run(src=a, dst=b, shape=layout, c=ct.byref(cfg), cb=None):
        return api.bm3dornl_stack_f32(c, shape, src, dst, cb, 123)

    assert run(c=None) == run(src=None) == run(dst=None) == 1
    assert run(src=a + 1) == run(dst=b + 1) == 1
    assert run(dst=a + 4) == 3
    for row, plane in [(32, 15), (31, 16), (16, 255)]:
        assert run(shape=Layout(2, 16, 16, row, plane, 32, 16)) == 2
        assert run(shape=Layout(2, 16, 16, 32, 16, row, plane)) == 2
    assert run(dst=a, shape=Layout(2, 16, 16, 32, 16, 16, 256)) == 3
    assert api.bm3dornl_image_f32(ct.byref(cfg), layout, a, b, None, None) == 2
    for name, _ in Layout._fields_:
        bad = Layout.from_buffer_copy(layout)
        setattr(bad, name, 0)
        assert run(shape=bad) == 2
        setattr(bad, name, SIZE(-1).value)
        assert run(shape=bad) == 2
    cfg.struct_size = 1
    assert run() == 4
    cfg.struct_size = ct.sizeof(cfg)
    cfg.threshold = np.nan
    assert run() == 4
    cfg.threshold = 2.7
    x[-1, -1, -1] = np.nan
    assert run() == 5
    assert np.all(y == -1)
    x[-1, -1, -1] = 1
    calls = []

    @PROGRESS
    def callback(done, total, user):
        calls.append((done, total, user))
        return int(done == 1)

    assert run(cb=callback) == 6
    assert calls == [(0, 2, 123), (1, 2, 123)]
    assert np.all(y[1] == -1) and np.all(y[0] != -1)
    assert b"cancel" in api.bm3dornl_status_string(6).lower()
