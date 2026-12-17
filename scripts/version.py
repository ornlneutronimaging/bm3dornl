#!/usr/bin/env python3
"""Version management script for bm3dornl.

Single source of truth: src/rust_core/Cargo.toml [workspace.package].version

Usage:
    python scripts/version.py show     # Display current version
    python scripts/version.py sync     # Sync package and citation metadata
    python scripts/version.py patch    # Bump patch: 0.6.4 -> 0.6.5
    python scripts/version.py minor    # Bump minor: 0.6.4 -> 0.7.0
    python scripts/version.py major    # Bump major: 0.6.4 -> 1.0.0
"""

import re
import sys
from pathlib import Path

# Repository root (parent of scripts/)
REPO_ROOT = Path(__file__).parent.parent

# Single source of truth
CARGO_WORKSPACE = REPO_ROOT / "src" / "rust_core" / "Cargo.toml"

# Files to sync
PYTHON_MAIN = REPO_ROOT / "pyproject.toml"
PYTHON_GUI = (
    REPO_ROOT / "src" / "rust_core" / "crates" / "bm3d_gui_egui" / "pyproject.toml"
)


def read_version() -> str:
    """Read version from workspace Cargo.toml."""
    content = CARGO_WORKSPACE.read_text()
    match = re.search(r'\[workspace\.package\]\s*\n\s*version\s*=\s*"([^"]+)"', content)
    if not match:
        raise ValueError(
            f"Could not find [workspace.package] version in {CARGO_WORKSPACE}"
        )
    return match.group(1)


def write_cargo_version(version: str) -> None:
    """Write version to workspace Cargo.toml."""
    content = CARGO_WORKSPACE.read_text()
    new_content = re.sub(
        r'(\[workspace\.package\]\s*\n\s*version\s*=\s*)"[^"]+"',
        f'\\1"{version}"',
        content,
    )
    CARGO_WORKSPACE.write_text(new_content)
    print(f"  Updated {CARGO_WORKSPACE.relative_to(REPO_ROOT)}")


def sync_python_main(version: str) -> None:
    """Sync version to main pyproject.toml (package version + optional dep)."""
    content = PYTHON_MAIN.read_text()

    # Update [project].version
    new_content = re.sub(
        r'^(version\s*=\s*)"[^"]+"',
        f'\\1"{version}"',
        content,
        flags=re.MULTILINE,
    )

    # Update optional dependency: gui = ["bm3dornl-gui==X.Y.Z"]
    new_content = re.sub(
        r'(gui\s*=\s*\["bm3dornl-gui)==[^"]+("\])',
        f"\\1=={version}\\2",
        new_content,
    )

    PYTHON_MAIN.write_text(new_content)
    print(f"  Updated {PYTHON_MAIN.relative_to(REPO_ROOT)}")


def sync_python_gui(version: str) -> None:
    """Sync version to GUI pyproject.toml."""
    content = PYTHON_GUI.read_text()
    new_content = re.sub(
        r'^(version\s*=\s*)"[^"]+"',
        f'\\1"{version}"',
        content,
        flags=re.MULTILINE,
    )
    PYTHON_GUI.write_text(new_content)
    print(f"  Updated {PYTHON_GUI.relative_to(REPO_ROOT)}")


def sync_release_docs(version: str) -> None:
    """Update the software citation and the core dependency example."""
    for path, pattern in (
        (REPO_ROOT / "CITATION.cff", r'^(version: )"[^"]+"$'),
        (
            CARGO_WORKSPACE.parent / "crates/bm3d_core/README.md",
            r'^(bm3d_core = )"[^"]+"$',
        ),
    ):
        content, count = re.subn(
            pattern,
            rf'\g<1>"{version}"',
            path.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError(f"Expected one version entry in {path}, found {count}")
        path.write_text(content, encoding="utf-8")
        print(f"  Updated {path.relative_to(REPO_ROOT)}")


def sync_all(version: str) -> None:
    """Sync release metadata to the workspace version."""
    print(f"Syncing version {version}...")
    sync_python_main(version)
    sync_python_gui(version)
    sync_release_docs(version)
    print("Done!")


def bump_version(version: str, component: str) -> str:
    """Bump a version component (major, minor, or patch)."""
    parts = version.split(".")
    if len(parts) != 3:
        raise ValueError(f"Invalid version format: {version} (expected X.Y.Z)")

    major, minor, patch = map(int, parts)

    if component == "major":
        return f"{major + 1}.0.0"
    elif component == "minor":
        return f"{major}.{minor + 1}.0"
    elif component == "patch":
        return f"{major}.{minor}.{patch + 1}"
    else:
        raise ValueError(f"Unknown component: {component}")


def cmd_show() -> None:
    """Show current version."""
    version = read_version()
    print(f"Current version: {version}")


def cmd_sync() -> None:
    """Sync release metadata from the workspace manifest."""
    version = read_version()
    sync_all(version)


def cmd_bump(component: str) -> None:
    """Bump version and sync."""
    old_version = read_version()
    new_version = bump_version(old_version, component)

    print(f"Bumping {component} version: {old_version} -> {new_version}")
    print()

    # Update Cargo.toml first
    print("Updating Cargo workspace...")
    write_cargo_version(new_version)
    print()

    sync_all(new_version)
    print()
    print(f"Version bumped to {new_version}")
    print()
    print("Refresh both lock files with pixi lock and pixi run build.")
    print("Review the release metadata and both lock files with git diff.")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1

    command = sys.argv[1].lower()

    if command == "show":
        cmd_show()
    elif command == "sync":
        cmd_sync()
    elif command in ("patch", "minor", "major"):
        cmd_bump(command)
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
