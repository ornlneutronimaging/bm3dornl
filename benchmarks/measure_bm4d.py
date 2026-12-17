"""Benchmark one mapped volume per fresh Python process on Linux."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
from time import perf_counter
from tempfile import TemporaryDirectory

import numpy as np


def make_volume(path, shape):
    rng = np.random.default_rng(3641)
    depth, h, w = shape
    y, x = np.ogrid[:h, :w]
    radius = ((y - h / 2) / h) ** 2 + ((x - w / 2) / w) ** 2
    with path.open("xb") as f:
        for z in range(depth):
            ring = radius + ((z - depth / 2) / depth) ** 2
            plane = 0.15 + 0.6 * (ring < 0.15) + 0.15 * (ring < 0.04) + 0.05 * x / w
            noise = 0.05 * rng.standard_normal((h, w), dtype="f")
            (plane + noise).astype("f").tofile(f)


def run(root, shape, method, work, threads):
    from bm3dornl import bm4d_denoise, bm3d_ring_artifact_removal, bm3d_rust

    path = root / ("x".join(map(str, shape)) + ".raw")
    if not path.exists():
        make_volume(path, shape)
    source = np.memmap(path, mode="r", shape=shape, dtype="f")
    dest = Path(work) / "out"
    out = np.memmap(dest, mode="w+", shape=shape, dtype="f")
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    info = None
    start = perf_counter()
    if method == "bm3d":
        span = float(source.max()) - float(source.min())
        out[:] = bm3d_ring_artifact_removal(
            source, mode="generic", sigma_random=0.05 / span
        )
    else:
        _, info = bm4d_denoise(source, out=out, return_info=True)
    out.flush()
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    warning = bm3d_rust.bm4d_memory_warning(
        shape, "float32", "normal", 0.0, False, 3, None, 0, None, None, None, None
    )
    with dest.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(
        json.dumps(
            dict(
                method=method,
                threads=threads,
                shape=shape,
                sec=elapsed,
                rss=peak / 1024,
                initial=before / 1024,
                info=info,
                warning=warning if method == "bm4d" else None,
                sha=digest,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("method", choices=["bm3d", "bm4d"])
    p.add_argument("shape", nargs=3, type=int)
    p.add_argument(
        "--threads",
        type=int,
        default=os.environ.get("RAYON_NUM_THREADS"),
        help="worker threads (default: RAYON_NUM_THREADS)",
    )
    a = p.parse_args()
    if a.threads is None or a.threads < 1:
        p.error("set --threads or RAYON_NUM_THREADS to a positive integer")
    os.environ["RAYON_NUM_THREADS"] = str(a.threads)
    a.root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=a.root) as work:
        run(a.root, tuple(a.shape), a.method, work, a.threads)
