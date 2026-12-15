import os
import subprocess
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, os.path.abspath("../src"))

project = "bm3dornl"
with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as manifest:
    release = version = tomllib.load(manifest)["project"]["version"]
copyright = "2025, ORNL Neutron Imaging"
author = "Chen Zhang"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
]

html_theme = "sphinx_rtd_theme"
github_ref = os.environ.get("READTHEDOCS_GIT_COMMIT_HASH")
if not github_ref:
    try:
        github_ref = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        github_ref = None

html_context = {
    "display_github": bool(github_ref),
    "github_user": "ornlneutronimaging",
    "github_repo": "bm3dornl",
    "github_version": github_ref,
    "conf_py_path": "/docs/",
}

# Napoleon settings for Google-style docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = True

# Autodoc settings
autodoc_member_order = "bysource"
autodoc_typehints = "description"

# Mock imports for ReadTheDocs (Rust extension won't be available)
autodoc_mock_imports = ["bm3dornl.bm3d_rust"]

# Intersphinx mapping
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}
