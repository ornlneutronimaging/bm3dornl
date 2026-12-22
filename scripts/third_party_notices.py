#!/usr/bin/env python3
"""Write the license texts of the locked crates linked into a workspace package."""

import argparse
import json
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


def cargo(*args):
    """Run cargo in the workspace with the locked dependencies and return its output."""
    return subprocess.run(
        ["cargo", *args, "--locked"],
        cwd=WORKSPACE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        check=True,
    ).stdout


def linked_crates(package, targets):
    """Return metadata for each external crate linked on any of the targets."""
    linked = set()
    for target in targets:
        tree = cargo(
            *("tree", "--package", package, "--target", target),
            *("--edges", "normal,no-proc-macro", "--prefix", "none", "--format", "{p}"),
        )
        for line in tree.splitlines():
            name, version = line.split()[:2]
            linked.add((name, version.removeprefix("v")))
    filters = [f"--filter-platform={target}" for target in targets]
    packages = json.loads(cargo("metadata", "--format-version", "1", *filters))[
        "packages"
    ]
    crates = [
        p for p in packages if p["source"] and (p["name"], p["version"]) in linked
    ]
    return sorted(crates, key=lambda p: (p["name"], p["version"]))


def license_texts(crate):
    """Return the normalized text of every license file in the crate source."""
    root = Path(crate["manifest_path"]).parent
    files = {
        path
        for path in root.rglob("*")
        if path.is_file()
        and LICENSE_FILE.match(path.name)
        and path.suffix not in SOURCE_CODE
    }
    if crate["license_file"]:
        files.add(root / crate["license_file"])
    texts = []
    for path in sorted(files):
        lines = path.read_text(encoding="utf-8").splitlines()
        texts.append("\n".join(line.rstrip() for line in lines).strip("\n"))
    return texts


def render(package, targets):
    """Return the notices document and the number of crates it covers.

    Raises
    ------
    ValueError
        If a linked crate contains no license file.
    """
    crates = linked_crates(package, targets)
    users = defaultdict(list)
    missing = []
    for crate in crates:
        label = f"{crate['name']} {crate['version']}"
        texts = license_texts(crate)
        if not texts:
            missing.append(label)
        for text in texts:
            users[text].append(label)
    if missing:
        raise ValueError("no license file in: " + ", ".join(missing))
    out = [
        f"Third-party crates linked into {package}",
        "Targets: " + ", ".join(targets),
        "",
    ]
    out += [f"{c['name']} {c['version']} ({c['license']})" for c in crates]
    for text, labels in users.items():
        out += ["", "=" * 80, "Applies to: " + ", ".join(labels), "=" * 80, "", text]
    return "\n".join(out) + "\n", len(crates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
