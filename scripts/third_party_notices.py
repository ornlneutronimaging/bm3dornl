#!/usr/bin/env python3
"""Write the license texts of the third-party code in the C library, wheels and GUI.

The active toolchain must be the one that builds them, with its rust-src component.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT / "src" / "rust_core"
SUPPLIED = ROOT / "resources" / "licenses"
PACKAGES = ("bm3d_capi", "bm3d_python", "bm3d_gui_egui")
TARGETS = {
    "x86_64-unknown-linux-gnu": "Linux",
    "aarch64-apple-darwin": "macOS",
    "x86_64-pc-windows-msvc": "Windows x64",
    "aarch64-pc-windows-msvc": "Windows ARM64",
}
LICENSE_FILE = re.compile(r"(un)?licen[cs]e|copying|copyright|notice|[ou]fl\b", re.I)
SOURCE_CODE = {".rs", ".c", ".h", ".cpp", ".py"}
FONTS = {".ttf", ".otf", ".woff", ".woff2"}
NOT_LINKED = {"tests", "examples", "benches"}
# Shorter files may hold only a copyright notice or a pointer to a license.
SHORTEST_LICENSE = 600
STD_FEATURES = "backtrace,panic-unwind"


def run(*args, cwd=WORKSPACE, **kwargs):
    """Run a command and return its output."""
    return subprocess.run(
        args, cwd=cwd, stdout=subprocess.PIPE, encoding="utf-8", check=True, **kwargs
    ).stdout


def notices_file(package):
    return WORKSPACE / "crates" / package / "THIRD-PARTY-NOTICES.txt"


def linked(package, *options, **kwargs):
    """Return {(name, version, is_local): systems} for each crate linked on any target."""
    crates = defaultdict(list)
    for target, system in TARGETS.items():
        tree = run(
            *("cargo", "tree", "--color", "never", "--locked", "--target", target),
            *("--package", package),
            *("--edges", "normal,no-proc-macro", "--prefix", "none", "--format", "{p}"),
            *options,
            **kwargs,
        )
        for line in sorted({x.removesuffix(" (*)") for x in tree.splitlines()}):
            name, version, *rest = line.split(maxsplit=2)
            crates[name, version.removeprefix("v"), bool(rest)].append(system)
    return dict(sorted(crates.items()))


def describe(name, version, systems, license_id=None):
    text = f"{name} {version}" + (f" ({license_id})" if license_id else "")
    return (
        text if len(systems) == len(TARGETS) else f"{text} [{', '.join(systems)} only]"
    )


def supplied_texts():
    """Return {crate: [(text, note)]} from the license texts kept in this repository."""
    texts = defaultdict(list)
    for entry in tomllib.loads((SUPPLIED / "sources.toml").read_text("utf-8"))["text"]:
        note = f"Source: {entry['source']}"
        if entry.get("standard"):
            note = f"Standard text, because upstream publishes none. {note}"
        if entry.get("note"):
            note = f"{entry['note']}\n{note}"
        for crate in entry["crates"]:
            texts[crate] += [(read_license(SUPPLIED / f), note) for f in entry["files"]]
    return texts


def shipped_texts(root):
    """Return the license texts below a source folder and whether each font folder has one."""
    paths = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and not NOT_LINKED & set(path.relative_to(root).parts)
    ]
    fonts = {path.parent for path in paths if path.suffix in FONTS}
    files = [
        path
        for path in paths
        if path.suffix not in SOURCE_CODE | FONTS
        and path.name != "egui-icons.txt"  # how to rebuild the font
        and (
            LICENSE_FILE.match(path.name)
            or path.parent.name == "LICENSES"
            or (path.parent in fonts and path.suffix == ".txt")
        )
    ]
    return [(read_license(path), "") for path in files], fonts <= {
        path.parent for path in files
    }


def read_license(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    text = "\n".join(line.rstrip() for line in lines).strip("\n")
    if not text:
        raise ValueError(f"{path}: empty license text")
    return text


def license_texts(crate, root, supplied=()):
    """Return the (text, note) pairs of one crate.

    Raises
    ------
    ValueError
        If no text has 600 characters or more, or if a font folder has no text and the
        crate has no supplied text.
    """
    texts, fonts_covered = shipped_texts(root)
    texts += supplied
    if max((len(text) for text, _ in texts), default=0) < SHORTEST_LICENSE:
        raise ValueError(f"{crate}: no text of {SHORTEST_LICENSE} characters or more")
    if not fonts_covered and not supplied:
        raise ValueError(f"{crate}: a font folder without a text")
    return texts


def locked_crates(package, supplied):
    """Return (label, crate, texts) for each registry crate linked into the package.

    Raises
    ------
    ValueError
        If a crate has no metadata or fails the check of its license texts.
    """
    filters = [f"--filter-platform={target}" for target in TARGETS]
    metadata = run("cargo", "metadata", "--locked", "--format-version", "1", *filters)
    known = {(p["name"], p["version"]): p for p in json.loads(metadata)["packages"]}
    crates, problems = [], []
    for (name, version, local), systems in linked(package).items():
        meta = known.get((name, version))
        if meta is None or local != (meta["source"] is None):
            raise ValueError(f"{name} {version}: no matching package in cargo metadata")
        if local:
            continue
        crate = f"{name} {version}"
        license_id = meta["license"] or meta["license_file"]
        try:
            root = Path(meta["manifest_path"]).parent
            texts = license_texts(crate, root, supplied.get(crate, ()))
        except ValueError as error:
            problems.append(str(error))
            continue
        crates.append((describe(name, version, systems, license_id), crate, texts))
    if problems:
        raise ValueError("\n".join(problems))
    return crates


def standard_library():
    """Return (label, crate, texts) for the Rust standard library and its vendored crates.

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
    env = {**os.environ, "RUSTC_BOOTSTRAP": "1"}
    crates = linked("std", "--features", STD_FEATURES, cwd=library, env=env)
    texts = [(read_license(unicode), "")]
    for folder in ("backtrace", "compiler-builtins", "portable-simd", "stdarch"):
        texts += shipped_texts(library / folder)[0]
    name = f"Rust standard library {release}"
    notices = [(name, name, texts)]
    for (name, version, local), systems in crates.items():
        if not local:
            crate = f"{name} {version}"
            texts = license_texts(crate, library / "vendor" / f"{name}-{version}")
            notices.append((describe(name, version, systems), crate, texts))
    return notices


def render(package, locked, standard):
    """Return the notices document of a package."""
    users = defaultdict(list)
    for _, crate, texts in [*locked, *standard]:
        for text in dict.fromkeys(texts):
            users[text].append(crate)
    out = [
        f"Third-party code linked into {package}",
        "",
        f"This list covers {', '.join(TARGETS.values())}. A crate linked only on some of",
        "them names those. The source of each crate is at https://crates.io/crates/NAME/VERSION.",
        "",
        "Crates from Cargo.lock:",
        *(f"  {label}" for label, _, _ in locked),
        "",
        "Rust standard library and its dependencies:",
        *(f"  {label}" for label, _, _ in standard),
    ]
    for (text, note), crates in users.items():
        out += ["", "=" * 80, "Applies to: " + ", ".join(dict.fromkeys(crates))]
        out += [*([note] if note else []), "=" * 80, "", text]
    return "\n".join(out) + "\n"


def documents():
    """Return {package: (text, crate count)}.

    Raises
    ------
    ValueError
        If a text is missing, or a supplied one belongs to no linked crate.
    """
    supplied = supplied_texts()
    standard = standard_library()
    unused = set(supplied)
    result, problems = {}, []
    for package in PACKAGES:
        try:
            locked = locked_crates(package, supplied)
        except ValueError as error:
            problems.append(f"{package}:\n{error}")
            continue
        unused -= {crate for _, crate, _ in locked}
        count = len({crate for _, crate, _ in [*locked, *standard]}) - 1
        result[package] = render(package, locked, standard), count
    if problems:
        raise ValueError("\n".join(problems) + f"\nSee {SUPPLIED / 'sources.toml'}")
    if unused:
        raise ValueError(f"sources.toml names crates not linked: {sorted(unused)}")
    return result


def members(path, stem):
    """Return the contents of the files with this name, without suffix, in an archive."""
    if path.endswith(".tar.gz"):
        with tarfile.open(path) as archive:
            files = [m for m in archive if m.isfile() and Path(m.name).stem == stem]
            return [archive.extractfile(m).read() for m in files]
    with zipfile.ZipFile(path) as archive:
        return [archive.read(n) for n in archive.namelist() if Path(n).stem == stem]


def check_archives(package, paths):
    """Check that each archive holds the project license and the notices of the package.

    Raises
    ------
    ValueError
        If one lacks a file or holds another version of it.
    """
    for path in paths:
        for source in (ROOT / "LICENSE", notices_file(package)):
            if set(members(path, source.stem)) != {source.read_bytes()}:
                raise ValueError(f"{path}: does not hold {source.name} for {package}")
        print(f"{path}: ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if a file is stale")
    parser.add_argument(
        "--archives",
        nargs="+",
        metavar=("PACKAGE", "ARCHIVE"),
        help="check that built archives hold the project license and the notices",
    )
    args = parser.parse_args()
    try:
        if args.archives:
            check_archives(args.archives[0], args.archives[1:])
            return
        for package, (text, count) in documents().items():
            output = notices_file(package)
            if not args.check:
                output.write_text(text, encoding="utf-8", newline="\n")
            elif not output.exists() or output.read_text(encoding="utf-8") != text:
                raise ValueError(
                    f"{output} is stale: run scripts/third_party_notices.py"
                )
            print(f"{package}: {count} crates, {len(text.encode())} bytes")
    except ValueError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
