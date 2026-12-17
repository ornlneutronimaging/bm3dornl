"""Compare bytes and returned metadata of mapped and ordinary BM4D calls."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bm3dornl import bm4d_denoise


def cases():
    for i in range(36):
        rng = np.random.default_rng(234 + i)
        shape = [
            (13, 17, 20),
            (16, 23, 19),
            (11, 12, 15),
            (17, 20, 19),
            (13, 17, 21),
            (24, 26, 28),
        ][i % 6]
        opts = [
            dict(),
            dict(sigma=0.08),
            dict(profile="modified"),
            dict(detail=0.5),
            dict(detail=1.0),
            dict(signal_range=2.0),
        ][i % 6].copy()
        if 6 <= i < 12:
            opts.update(
                cube_size=2, step_size=1, max_matches=5, search_window=3, threshold=2.25
            )
        if 12 <= i < 18:
            opts.update(cube_size=8, step_size=4, max_matches=1, search_window=1)
        if 18 <= i < 24:
            opts.update(threshold=0.0, max_matches=3, search_window=5, step_size=2)
        if 24 <= i < 30:
            opts.update(max_matches=8, step_size=4, search_window=7, threshold=1.9)
        if i >= 30:
            shape = [
                (33, 128, 129),
                (34, 129, 128),
                (65, 257, 256),
                (89, 129, 128),
                (36, 128, 128),
                (88, 128, 128),
            ][i - 30]
            opts = [
                {},
                dict(detail=0.4),
                {},
                dict(detail=0.25),
                dict(detail=1.0),
                dict(signal_range=1.0),
            ][i - 30].copy()
        a = rng.normal(0.5, 0.05 if i % 2 == 0 else 0.2, shape)
        if i in (33, 35):
            from scipy.ndimage import gaussian_filter

            a = gaussian_filter(a, (0, 0.85, 0.85))
            a[:, 54:59, 55:60] += rng.normal(0, 0.7, (shape[0], 5, 5))
        elif i % 4 == 0:
            a[:, 3:6, :] += 0.35
        elif i % 4 == 1:
            a = np.round(1000 * a).astype("i2")
        elif i % 4 == 2:
            a = a[:, :, ::-1]
        else:
            a = np.asfortranarray(a)
        yield i, a, opts


def compare(directory, save, threads):
    with TemporaryDirectory() as work:
        for i, a, params in cases():
            if i >= 30 and threads != [1, 4, 9][i % 3]:
                continue
            slab = (
                [1, 4, 7, 32][(i + [1, 4, 9].index(threads)) % 4]
                if i < 30
                else [7, 16, 32, 13, 11, 31][i - 30]
            )
            for precision in ("float32", "float64"):
                mapped = threads == 4 or i >= 30 or i % 2 == 1
                out = None
                source = a
                if mapped:
                    dest = Path(work) / "in"
                    a.tofile(dest)
                    source = np.memmap(dest, mode="r", dtype=a.dtype, shape=a.shape)
                    out = np.memmap(
                        Path(work) / "out",
                        mode="w+",
                        dtype=precision,
                        shape=a.shape,
                        order="F" if i % 5 == 0 else "C",
                    )
                actual, info = bm4d_denoise(
                    source,
                    out=out,
                    slab_depth=slab,
                    precision=precision,
                    return_info=True,
                    **params,
                )
                record = (
                    json.dumps(info, sort_keys=True).encode() + b"\n" + actual.tobytes()
                )
                target = directory / f"{i}-{precision}-{threads}"
                if save:
                    with open(target, "xb") as f:
                        f.write(record)
                else:
                    assert record == target.read_bytes(), target
                print(i, precision, threads, slab, mapped, flush=True)
                del out, actual, source


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("action", choices=["save", "check"])
    parser.add_argument(
        "--threads",
        type=int,
        default=os.environ.get("RAYON_NUM_THREADS"),
        help="worker threads: 1, 4 or 9 (default: RAYON_NUM_THREADS)",
    )
    args = parser.parse_args()
    if args.threads not in (1, 4, 9):
        parser.error("set --threads or RAYON_NUM_THREADS to 1, 4 or 9")
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    if args.action == "save":
        args.directory.mkdir(exist_ok=True)
    compare(args.directory, args.action == "save", args.threads)
