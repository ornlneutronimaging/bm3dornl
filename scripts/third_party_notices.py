#!/usr/bin/env python3
"""Write the license texts of the third-party code linked into a workspace package.

The active toolchain must be the one that builds the package, with its rust-src component.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent / "src" / "rust_core"
TARGETS = (
    "x86_64-unknown-linux-gnu",
    "aarch64-apple-darwin",
    "x86_64-pc-windows-msvc",
    "aarch64-pc-windows-msvc",
)
LICENSE_FILE = re.compile(r"(un)?licen[cs]e|copying|copyright|notice", re.I)
SOURCE_CODE = {".rs", ".c", ".h", ".cpp", ".py"}


STD_FEATURES = "backtrace,panic-unwind"


def run(*args, cwd=WORKSPACE, **kwargs):
    """Run a command and return its output."""
    return subprocess.run(
        args, cwd=cwd, stdout=subprocess.PIPE, encoding="utf-8", check=True, **kwargs
    ).stdout


def linked(package, targets, *options, **kwargs):
    """Return the (name, version, is_local) of each crate linked on any of the targets."""
    crates = set()
    for target in targets:
        tree = run(
            *("cargo", "tree", "--color", "never", "--locked", "--target", target),
            *("--package", package),
            *("--edges", "normal,no-proc-macro", "--prefix", "none", "--format", "{p}"),
            *options,
            **kwargs,
        )
        for line in tree.splitlines():
            name, version, *rest = line.removesuffix(" (*)").split(maxsplit=2)
            crates.add((name, version.removeprefix("v"), bool(rest)))
    return sorted(crates)


def license_texts(root, license_file=None):
    """Return the normalized text of every license file below a source folder.

    Raises
    ------
    ValueError
        If there is no license file or one of them is empty.
    """
    files = {
        path
        for path in root.rglob("*")
        if path.is_file()
        and LICENSE_FILE.match(path.name)
        and path.suffix not in SOURCE_CODE
    }
    if license_file:
        files.add(root / license_file)
    if not files:
        raise ValueError(f"{root.name}: no license file")
    return [read_license(path) for path in sorted(files)]


def read_license(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    text = "\n".join(line.rstrip() for line in lines).strip("\n")
    if not text:
        raise ValueError(f"{path}: empty license text")
    return text


def locked_crates(package, targets):
    """Return the label, source folder and license file of each linked registry crate.

    Raises
    ------
    ValueError
        If cargo metadata does not describe one of the crates.
    """
    filters = [f"--filter-platform={target}" for target in targets]
    metadata = run("cargo", "metadata", "--locked", "--format-version", "1", *filters)
    known = {(p["name"], p["version"]): p for p in json.loads(metadata)["packages"]}
    crates = []
    for name, version, local in linked(package, targets):
        crate = known.get((name, version))
        if crate is None or local != (crate["source"] is None):
            raise ValueError(f"{name} {version}: no matching package in cargo metadata")
        if not local:
            label = f"{name} {version} ({crate['license']})"
            crates.append(
                (label, Path(crate["manifest_path"]).parent, crate["license_file"])
            )
    return crates


def standard_library(targets):
    """Return the notices of the Rust standard library and of its vendored crates.

    Raises
    ------
    ValueError
        If the rust-src component is missing or lacks one of the linked crates.
    """
    release = re.search(r"^release: (.+)$", run("rustc", "-vV"), re.M)[1]
    sysroot = Path(run("rustc", "--print", "sysroot").strip())
    library = sysroot / "lib/rustlib/src/rust/library"
    unicode = sysroot / "share/doc/rust/licenses/Unicode-3.0.txt"
    if not (library / "vendor").is_dir() or not unicode.is_file():
        raise ValueError(f"{sysroot}: needs a rustup toolchain with rust-src")
    vendor = library / "vendor"
    crates = linked(
        "std",
        targets,
        "--features",
        STD_FEATURES,
        cwd=library,
        env={**os.environ, "RUSTC_BOOTSTRAP": "1"},
    )
    notices = []
    for name, version, local in crates:
        if not local:
            root = vendor / f"{name}-{version}"
            notices.append((f"{name} {version}", license_texts(root)))
    texts = [read_license(unicode)]
    for folder in ("backtrace", "compiler-builtins", "portable-simd", "stdarch"):
        texts += license_texts(library / folder)
    return [(f"Rust standard library {release}", texts), *notices]


def render(package, targets):
    """Return the notices document and the number of crates it covers.

    Raises
    ------
    ValueError
        If a linked crate cannot be matched to its source or to a license text.
    """
    problems, locked = [], []
    for label, root, license_file in locked_crates(package, targets):
        try:
            locked.append((label, license_texts(root, license_file)))
        except ValueError as error:
            problems.append(str(error))
    if problems:
        raise ValueError("\n".join(problems))
    standard = standard_library(targets)
    users = defaultdict(list)
    for label, texts in [*locked, *standard]:
        for text in dict.fromkeys(texts):
            users[text].append(label.split(" (")[0])
    out = [
        f"Third-party code linked into {package}",
        "",
        "This list covers all of these targets. One target may link only part of it.",
        *(f"  {target}" for target in targets),
        "",
        "Crates from Cargo.lock:",
        *(f"  {label}" for label, _ in locked),
        "",
        "Rust standard library and its dependencies:",
        *(f"  {label}" for label, _ in standard),
    ]
    for text, labels in users.items():
        out += ["", "=" * 80, "Applies to: " + ", ".join(labels), "=" * 80, "", text]
    return "\n".join(out) + "\n", len(locked) + len(standard) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--package", default="bm3d_capi")
    parser.add_argument("--target", action="append", help="Rust target, repeatable")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="fail if the file is stale"
    )
    args = parser.parse_args()
    output = args.output or (
        WORKSPACE / "crates" / args.package / "THIRD-PARTY-NOTICES.txt"
    )
    try:
        text, count = render(args.package, args.target or TARGETS)
    except ValueError as error:
        sys.exit(str(error))
    if args.check:
        if not output.exists() or output.read_text(encoding="utf-8") != text:
            sys.exit(f"{output} is stale: run scripts/third_party_notices.py")
    else:
        output.write_text(text, encoding="utf-8", newline="\n")
    print(f"{output.name}: {count} crates, {len(text.encode())} bytes")


if __name__ == "__main__":
    main()
