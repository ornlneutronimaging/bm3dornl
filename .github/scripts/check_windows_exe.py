"""Check a Windows build of bm3dornl-gui: GUI subsystem, embedded icon, version info."""

import sys

import pefile

GUI_SUBSYSTEM = 2


def main(path):
    pe = pefile.PE(path)
    errors = []

    if pe.OPTIONAL_HEADER.Subsystem != GUI_SUBSYSTEM:
        errors.append(f"subsystem is {pe.OPTIONAL_HEADER.Subsystem}, expected {GUI_SUBSYSTEM} (GUI)")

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
    print(f"{path}: subsystem {pe.OPTIONAL_HEADER.Subsystem}, resources {sorted(types)}")
    for key in ("ProductName", "FileDescription", "FileVersion", "LegalCopyright"):
        print(f"  {key}: {info.get(key, '')}")

    if errors:
        for error in errors:
            print(f"error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1])
