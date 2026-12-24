"""Check the machine type of every Windows library in a Conan package cache.

Usage: check_windows_arch.py <folder> --arch {x64,arm64}
"""

import argparse
import struct
import sys
from pathlib import Path

MACHINES = {"x64": 0x8664, "arm64": 0xAA64}
LIBRARIES = {"bm3dornl_abi1.dll", "bm3dornl_abi1.dll.lib", "bm3dornl_abi1.lib"}


def coff_machine(data):
    """Return the machine field of a COFF object, big object or import record."""
    first, second = struct.unpack_from("<HH", data)
    return (
        struct.unpack_from("<H", data, 6)[0]
        if (first, second) == (0, 0xFFFF)
        else first
    )


def dll_machine(data):
    """Return the machine field of a PE image."""
    header = struct.unpack_from("<I", data, 0x3C)[0]
    if data[:2] != b"MZ" or data[header : header + 4] != b"PE\0\0":
        raise ValueError("not a PE image")
    return struct.unpack_from("<H", data, header + 4)[0]


def member_machines(data):
    """Return the machine field of each object member of a library archive."""
    if data[:8] != b"!<arch>\n":
        raise ValueError("not a library archive")
    machines, offset = [], 8
    while offset + 60 <= len(data):
        name = data[offset : offset + 16].decode("ascii").rstrip()
        size = int(data[offset + 48 : offset + 58])
        offset += 60
        # Names such as "/", "//" and "/<ECSYMBOLS>/" are indexes; "/123" is a long object name.
        if not name.startswith("/") or name[1:].isdigit():
            machines.append(coff_machine(data[offset : offset + 8]))
        offset += size + size % 2
    if not machines:
        raise ValueError("no object members")
    return machines


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--arch", required=True, choices=sorted(MACHINES))
    args = parser.parse_args()

    found = {p.name: p for p in args.folder.rglob("*") if p.name in LIBRARIES}
    errors = [f"{name} not found" for name in sorted(LIBRARIES - found.keys())]
    for name, path in sorted(found.items()):
        data = path.read_bytes()
        machines = (
            [dll_machine(data)] if name.endswith(".dll") else member_machines(data)
        )
        print(
            f"{name}: {len(machines)} machine fields, {sorted({hex(m) for m in machines})}"
        )
        if set(machines) != {MACHINES[args.arch]}:
            errors.append(f"{name} is not only {args.arch}")
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    main()
