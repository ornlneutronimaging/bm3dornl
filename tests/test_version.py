"""Check release metadata in an isolated workspace."""

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

CARGO = Path("src/rust_core/Cargo.toml")
GUI = Path("src/rust_core/crates/bm3d_gui_egui/pyproject.toml")
README = Path("src/rust_core/crates/bm3d_core/README.md")


@pytest.fixture
def workspace(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for path in (
        "scripts/version.py",
        "pyproject.toml",
        "CITATION.cff",
        CARGO,
        GUI,
        README,
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, tmp_path / path)

    return tmp_path


def test_version_bump(workspace):
    def manifest(path):
        return tomllib.loads((workspace / path).read_text(encoding="utf-8"))

    major, minor, patch = manifest(CARGO)["workspace"]["package"]["version"].split(".")
    version = f"{major}.{minor}.{int(patch) + 1}"
    subprocess.run(
        [sys.executable, "scripts/version.py", "patch"], cwd=workspace, check=True
    )
    assert manifest(CARGO)["workspace"]["package"]["version"] == version
    project = manifest("pyproject.toml")["project"]
    assert project["version"] == manifest(GUI)["project"]["version"] == version
    assert project["optional-dependencies"]["gui"] == [f"bm3dornl-gui=={version}"]
    citation = (workspace / "CITATION.cff").read_text(encoding="utf-8")
    example = (workspace / README).read_text(encoding="utf-8")
    assert f'version: "{version}"' in citation.splitlines()
    assert f'bm3d_core = "{version}"' in example.splitlines()


@pytest.mark.parametrize(
    "file,pattern",
    [
        ("src/rust_core/Cargo.toml", "[workspace.package]"),
        ("pyproject.toml", "version = "),
        ("pyproject.toml", "bm3dornl-gui=="),
        ("src/rust_core/crates/bm3d_gui_egui/pyproject.toml", "version = "),
        ("CITATION.cff", "\nversion: "),
        ("src/rust_core/crates/bm3d_core/README.md", "bm3d_core = "),
    ],
)
def test_bad_field_leaves_tree_unchanged(workspace, file, pattern):
    path = workspace / file
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(pattern, "missing"), encoding="utf-8")
    before = {p: p.read_bytes() for p in workspace.rglob("*") if p.is_file()}
    result = subprocess.run(
        [sys.executable, "scripts/version.py", "minor"],
        cwd=workspace,
        capture_output=True,
    )
    assert result.returncode != 0
    assert {p: p.read_bytes() for p in before} == before
