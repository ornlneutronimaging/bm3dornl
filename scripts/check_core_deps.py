#!/usr/bin/env python3
"""Fail when a protected crate gains a dependency outside its allowlist."""

import json
import subprocess
import sys
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent.parent / "src" / "rust_core" / "Cargo.toml"

# The core stays pure computation: no IO, UI or Python dependencies.
ALLOWED = {
    "bm3d_core": {"ndarray", "num-traits", "rayon", "rustfft"},
}


def violations(metadata):
    """Return one message per protected crate dependency missing from its allowlist."""
    packages = {p["name"]: p for p in metadata["packages"]}
    out = []
    for crate, allowed in ALLOWED.items():
        if crate not in packages:
            out.append(f"{crate}: crate not found in the workspace")
            continue
        for dep in packages[crate]["dependencies"]:
            if dep["kind"] == "dev":
                continue
            if dep["name"] not in allowed:
                kind = dep["kind"] or "normal"
                out.append(f"{crate}: {kind} dependency `{dep['name']}` is not allowed")
    return out


def main():
    result = subprocess.run(
        [
            "cargo",
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--manifest-path",
            str(MANIFEST),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    problems = violations(json.loads(result.stdout))
    for message in problems:
        print(message, file=sys.stderr)
    if problems:
        print(
            "Move IO, UI and binding code out of the protected crate, "
            "or add the dependency to ALLOWED in scripts/check_core_deps.py.",
            file=sys.stderr,
        )
        return 1
    print("core dependency check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
