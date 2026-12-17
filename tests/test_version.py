"""Check release metadata in an isolated workspace."""

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path


def test_version_bump(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cargo = Path("src/rust_core/Cargo.toml")
    gui = Path("src/rust_core/crates/bm3d_gui_egui/pyproject.toml")
    readme = Path("src/rust_core/crates/bm3d_core/README.md")
    for path in (
        "scripts/version.py",
        "pyproject.toml",
        "CITATION.cff",
        cargo,
        gui,
        readme,
    ):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / path, tmp_path / path)

    def manifest(path):
        return tomllib.loads((tmp_path / path).read_text(encoding="utf-8"))

    major, minor, patch = manifest(cargo)["workspace"]["package"]["version"].split(".")
    version = f"{major}.{minor}.{int(patch) + 1}"
    subprocess.run(
        [sys.executable, "scripts/version.py", "patch"], cwd=tmp_path, check=True
    )
    assert manifest(cargo)["workspace"]["package"]["version"] == version
    project = manifest("pyproject.toml")["project"]
    assert project["version"] == manifest(gui)["project"]["version"] == version
    assert project["optional-dependencies"]["gui"] == [f"bm3dornl-gui=={version}"]
    citation = (tmp_path / "CITATION.cff").read_text(encoding="utf-8")
    example = (tmp_path / readme).read_text(encoding="utf-8")
    assert f'version: "{version}"' in citation.splitlines()
    assert f'bm3d_core = "{version}"' in example.splitlines()
