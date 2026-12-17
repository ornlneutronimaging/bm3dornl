"""Compare the public and internal estimators and automatic denoising on fixed volumes.

Run with Pixi on one machine. Use --source for a checkout, --baseline for saved results.
Identity checks use the installed extension. Compact clusters require recorded values.
Elsewhere, lower PSNR or higher absolute sigma error fails comparison.
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from bm4d_gate.fixtures import cases, verification
from verify_bm4d_estimator import identities, sha

from bm3dornl import bm4d_denoise

# MSE in squared input units for unfiltered clusters at existing material levels.
CLUSTER_LIMIT_MSE = {
    "cluster_plus5": 231.01234436035156,
    "cluster_plate3x3": 207.1582794189453,
    "cluster_cube3": 298.3928680419922,
}


def determinism():
    results = {}

    def run(name, clean, noisy, peak):
        if not name.startswith("det_"):
            return
        v = noisy.astype("f")
        results[name] = sha(bm4d_denoise(v))
        if name == "det_white":
            results["f64"] = sha(bm4d_denoise(noisy, precision="float64"))
            results["given"] = sha(bm4d_denoise(v, sigma=0.08))
            results["modified"] = sha(bm4d_denoise(v, profile="modified"))
            results["slab"] = sha(bm4d_denoise(v, slab_depth=8))
            assert results["slab"] == results[name]

    verification(run)
    return results


def generate(folder, scans=None):
    folder.mkdir(parents=True, exist_ok=True)
    seen = set()
    with (folder / "index.tsv").open("w") as index:

        def row(name, clean, noisy, peak):
            assert name not in seen and clean.shape == noisy.shape, name
            seen.add(name)
            file = f"{len(seen)}.raw"
            print(file, name, peak, *clean.shape, sep="\t", file=index)
            with (folder / file).open("wb") as f:
                for a in (clean, noisy):
                    np.asarray(a, dtype="<f8").tofile(f)

        cases(row)
        if scans:
            n = 0
            for path in sorted(scans.glob("*.raw")):
                if path.stem not in ("A", "B", "C", "D") and not path.stem.startswith(
                    ("nail_", "concrete_")
                ):
                    continue
                v = np.fromfile(path, dtype="<f4")
                shape = {
                    262144: (64, 64, 64),
                    294912: (32, 96, 96),
                    1572864: (96, 128, 128),
                    1843200: (72, 160, 160),
                }[len(v)]
                row("scan_" + path.stem, v.reshape(shape), v.reshape(shape), 1.0)
                n += 1
            if not n:
                raise ValueError(f"No scan crops or analogues in {scans}")


def run(root, output, workers, folder, scans):
    here = Path(__file__).resolve().parent
    src = folder / "rust_core"
    shutil.copytree(
        root / "src/rust_core", src, ignore=shutil.ignore_patterns("target")
    )
    module = Path("crates/bm3d_core/src/bm4d")
    tests = src / module / "reference/tests"
    (tests / "gate").mkdir(parents=True, exist_ok=True)
    shutil.copy(here / "bm4d_gate/gate.rs", tests)
    for name in ("materials.rs", "controls.rs"):
        shutil.copy(here / "bm4d_gate" / name, tests / "gate")
    shutil.copy(
        here.parent / "src/rust_core" / module / "reference/beads.rs", tests.parent
    )
    ref = src / module / "reference.rs"
    prefix = "" if "mod beads;" in ref.read_text() else "mod beads;\n#[cfg(test)]\n"
    ref.write_text(
        ref.read_text().replace("mod tests {", prefix + "mod tests {\n    mod gate;", 1)
    )
    fixtures = folder / "fixtures"
    generate(fixtures, scans)
    env = dict(
        os.environ,
        RESULTS=str(output.resolve()),
        WORKERS=str(workers),
        FIXTURES=str(fixtures),
    )
    subprocess.run(
        [
            "cargo",
            "test",
            "--locked",
            "--release",
            "-p",
            "bm3d_core",
            "--lib",
            "--",
            "volume_suite",
        ],
        cwd=src,
        env=env,
        check=True,
    )


def read(path):
    result = {}
    with path.open() as f:
        for name, prec, *data in csv.reader(f, delimiter="\t"):
            assert (name, prec) not in result, name
            if data != ["invalid"] and not all(
                math.isfinite(float(v)) for v in data[:3]
            ):
                raise ValueError(f"Nonfinite noise measurement for {name} ({prec})")
            result[name, prec] = data
    assert result
    assert {k for k, p in result if p == "f32"} == {k for k, p in result if p == "f64"}
    return result


def overlaps(path, other):
    return path.resolve() == other.resolve() or (
        path.exists() and other.exists() and path.samefile(other)
    )


def compare(base, head, output):
    if overlaps(output, base) or overlaps(output, head):
        raise ValueError("the comparison report would overwrite a result table")
    old, new = read(base), read(head)
    assert old.keys() == new.keys(), old.keys() ^ new.keys()
    failed = 0
    limits = 0
    with output.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case",
                "precision",
                "sd",
                "base_public",
                "head_public",
                "base_internal",
                "head_internal",
                "input_db",
                "base_db",
                "head_db",
                "delta_db",
                "delta_public_error",
                "delta_internal_error",
                "status",
            ]
        )
        for key in sorted(old):
            a, b = old[key], new[key]
            if a == ["invalid"]:
                assert a == b
                writer.writerow([*key, *[""] * 11, "invalid"])
                continue
            assert a[0] == b[0] and a[4:6] == b[4:6], key
            if key[0].startswith("scan_"):
                same = a[1:4] == b[1:4]
                failed += not same
                writer.writerow(
                    [
                        *key,
                        "",
                        a[1],
                        b[1],
                        a[2],
                        b[2],
                        *[""] * 6,
                        "unchanged" if same else "changed",
                    ]
                )
                continue
            sd, peak = float(a[0]), float(a[4])

            def db(v, peak=peak):
                mse = float(v)
                assert math.isfinite(mse) and mse >= 0
                return 10 * math.log10(peak**2 / mse) if mse else math.inf

            before, after = db(a[6]), db(b[6])
            delta_db = after - before if before != after else 0.0
            errors = [abs(float(b[i]) - sd) - abs(float(a[i]) - sd) for i in (1, 2)]
            issues = []
            if key[0].startswith("grouped_") and min(float(b[1]), float(b[2])) <= 0:
                issues.append("missed flips")
            if float(b[6]) > float(a[6]):
                issues.append("PSNR")
            for label, delta in zip(("public", "internal"), errors):
                if delta > 0:
                    issues.append(label)
            status = "+".join(issues) or "pass"
            if key[0] in CLUSTER_LIMIT_MSE:
                recorded = (
                    b[1:4] == ["0", "0", "false"]
                    and peak == 200
                    and float(b[5]) == float(b[6]) == CLUSTER_LIMIT_MSE[key[0]]
                )
                status = "known limit" if recorded else "changed limit"
                limits += recorded
                failed += not recorded
            else:
                failed += bool(issues)
            writer.writerow(
                [
                    *key,
                    sd,
                    a[1],
                    b[1],
                    a[2],
                    b[2],
                    db(a[5]),
                    before,
                    after,
                    delta_db,
                    *errors,
                    status,
                ]
            )
    print(f"{len(old)} rows, {failed} failures, {limits} known limits")
    return failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="TSV result table or JSON identity file"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("."),
        help="checkout to build for the volume suite",
    )
    parser.add_argument(
        "--scans",
        type=Path,
        help="directory of optional float32 CT crops and analogues",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="parallel single-threaded volume pairs"
    )
    parser.add_argument(
        "--baseline", type=Path, help="reference file to compare against"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compare-only",
        action="store_true",
        help="compare existing tables without building",
    )
    mode.add_argument(
        "--identity",
        action="store_true",
        help="hash supplied-sigma and BM3D outputs in the installed build",
    )
    mode.add_argument(
        "--determinism",
        action="store_true",
        help="hash automatic outputs at the current Rayon thread count",
    )
    byte_mode = parser.add_mutually_exclusive_group()
    byte_mode.add_argument(
        "--save-outputs", type=Path, help="Save full output bytes to a fresh directory"
    )
    byte_mode.add_argument(
        "--check-outputs", type=Path, help="Check each output against the saved bytes"
    )
    args = parser.parse_args()
    if args.save_outputs or args.check_outputs:
        if args.compare_only or args.identity or args.determinism:
            parser.error("Output byte checks require the full volume suite")
        if args.save_outputs:
            args.save_outputs.mkdir()
        elif not args.check_outputs.is_dir():
            parser.error("Missing output directory")
        os.environ["BM4D_OUTPUT_BYTES"] = str(
            (args.save_outputs or args.check_outputs).resolve()
        )
        if args.check_outputs:
            os.environ["BM4D_COMPARE_BYTES"] = "1"
        else:
            os.environ.pop("BM4D_COMPARE_BYTES", None)
    if args.baseline and overlaps(args.baseline, args.output):
        parser.error("choose a separate output for each build")
    report = args.output.with_suffix(".comparison.csv")
    if args.compare_only and not args.baseline:
        parser.error("--compare-only requires --baseline")
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.identity or args.determinism:
        with TemporaryDirectory() as tmp:
            actual = (
                determinism()
                if args.determinism
                else identities(Path(tmp), extended=True)
            )
        args.output.write_text(json.dumps(actual, indent=2))
        if args.baseline:
            assert actual == json.loads(args.baseline.read_text())
    else:
        if not args.compare_only:
            with TemporaryDirectory() as tmp:
                run(args.source, args.output, args.workers, Path(tmp), args.scans)
        if args.baseline:
            raise SystemExit(bool(compare(args.baseline, args.output, report)))
