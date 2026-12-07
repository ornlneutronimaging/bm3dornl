"""Check a Windows build of bm3dornl-gui.

Checks the GUI subsystem, the embedded icon and version info, the version number,
the CPU architecture, and that the C runtime, zlib and HDF5 are linked statically.

Usage: check_windows_exe.py <exe> --arch {x64,arm64} [--version <x.y.z>]

Without --version, the expected version is read from src/rust_core/Cargo.toml.
"""

import argparse
import sys
import tomllib
from pathlib import Path

import pefile

GUI_SUBSYSTEM = 2
MACHINES = {"x64": 0x8664, "arm64": 0xAA64}
FORBIDDEN_IMPORTS = ("vcruntime", "msvcp", "ucrtbase", "api-ms-win-crt-", "zlib", "hdf5")
WORKSPACE_TOML = Path(__file__).resolve().parents[2] / "src" / "rust_core" / "Cargo.toml"


def workspace_version():
    with open(WORKSPACE_TOML, "rb") as f:
        return tomllib.load(f)["workspace"]["package"]["version"]


def check(path, arch, version):
    pe = pefile.PE(path)
    errors = []

    if pe.OPTIONAL_HEADER.Subsystem != GUI_SUBSYSTEM:
        errors.append(f"subsystem is {pe.OPTIONAL_HEADER.Subsystem}, expected {GUI_SUBSYSTEM} (GUI)")

    machine = pe.FILE_HEADER.Machine
    if machine != MACHINES[arch]:
        errors.append(f"machine is {machine:#06x}, expected {MACHINES[arch]:#06x} ({arch})")

    types = set()
    if hasattr(pe, "DIRECTORY_ENTRY_RESOURCE"):
        types = {entry.id for entry in pe.DIRECTORY_ENTRY_RESOURCE.entries}
    if pefile.RESOURCE_TYPE["RT_GROUP_ICON"] not in types:
        errors.append("no icon resource")
    if pefile.RESOURCE_TYPE["RT_VERSION"] not in types:
        errors.append("no version resource")

    info = {}
    for file_info in getattr(pe, "FileInfo", []):
        for entry in file_info:
            for table in getattr(entry, "StringTable", []):
                info.update({k.decode(): v.decode() for k, v in table.entries.items()})
    file_version = info.get("FileVersion", "")
    if file_version not in (version, f"{version}.0"):
        errors.append(f"FileVersion is {file_version!r}, expected {version!r}")

    imports = sorted(entry.dll.decode().lower() for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", []))
    for dll in imports:
        if dll.startswith(FORBIDDEN_IMPORTS):
            errors.append(f"imports {dll}, expected it linked statically")

    print(f"{path}: subsystem {pe.OPTIONAL_HEADER.Subsystem}, machine {machine:#06x}, resources {sorted(types)}")
    for key in ("ProductName", "FileDescription", "FileVersion", "LegalCopyright"):
        print(f"  {key}: {info.get(key, '')}")
    print(f"  imports: {', '.join(imports)}")
    return errors


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Check a Windows build of bm3dornl-gui.")
    parser.add_argument("exe")
    parser.add_argument("--arch", required=True, choices=sorted(MACHINES))
    parser.add_argument("--version", help="expected version (default: the Cargo workspace version)")
    args = parser.parse_args()

    errors = check(args.exe, args.arch, args.version or workspace_version())
    for error in errors:
        print(f"error: {error}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
