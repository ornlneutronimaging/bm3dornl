"""Check the Conan archives of a release and attach them as one set.

Usage:
  conan_archives.py check <archive> --version <x.y.z> --system <system>
  conan_archives.py attach <folder> --tag <vX.Y.Z>

The check command writes <archive>.sha256. The attach command expects one folder
per system, named conan-<system>, holding that archive and its digest file.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

NOTICES = (
    Path(__file__).resolve().parents[2]
    / "src/rust_core/crates/bm3d_capi/THIRD-PARTY-NOTICES.txt"
)
LICENSE_FOLDER = "share/licenses/bm3dornl"
PLATFORMS = {
    "linux-x86_64": {"os": "Linux", "arch": "x86_64"},
    "macos-arm64": {"os": "Macos", "arch": "armv8"},
    "windows-arm64": {"os": "Windows", "arch": "armv8"},
    "windows-x64": {"os": "Windows", "arch": "x86_64"},
}


def require(condition, message):
    """Raise ValueError with the message unless the condition holds."""
    if not condition:
        raise ValueError(message)


def archive_name(version, system):
    return f"bm3dornl-{version}-conan-{system}.tgz"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(archive, version, system):
    """Check the name, package list and license files of one archive.

    Raises
    ------
    ValueError
        If the archive is not the complete package set for this version and system.
    """
    require(
        archive.name == archive_name(version, system),
        f"unexpected file name {archive.name}",
    )
    require(archive.stat().st_size > 0, f"{archive.name} is empty")
    with tarfile.open(archive) as tar:
        recipes = json.load(tar.extractfile("pkglist.json"))
        require(
            list(recipes) == [f"bm3dornl/{version}"],
            f"{archive.name} holds {list(recipes)}",
        )
        revisions = list(recipes[f"bm3dornl/{version}"]["revisions"].values())
        require(
            len(revisions) == 1,
            f"{archive.name} holds {len(revisions)} recipe revisions",
        )
        packages = list(revisions[0]["packages"].values())
        linkages = sorted(package["info"]["options"]["shared"] for package in packages)
        require(
            linkages == ["False", "True"], f"{archive.name} holds shared={linkages}"
        )
        for package in packages:
            settings = package["info"]["settings"]
            require(
                settings == PLATFORMS[system],
                f"{archive.name} holds a package for {settings}",
            )
            builds = list(package["revisions"].values())
            require(
                len(builds) == 1,
                f"{archive.name} holds {len(builds)} builds of one package",
            )
            folder = f"{builds[0]['package_folder']}/{LICENSE_FOLDER}"
            notices = tar.extractfile(f"{folder}/THIRD-PARTY-NOTICES.txt").read()
            require(
                notices == NOTICES.read_bytes(), f"{folder} holds different notices"
            )
            rust = tar.getmember(f"{folder}/RUST-STANDARD-LIBRARY-NOTICES.html")
            require(rust.size > 0, f"{rust.name} is empty")


def check_set(folder, version):
    """Return the four checked archives, or raise ValueError when the set is not exact."""
    names = sorted(path.name for path in folder.iterdir())
    require(
        names == [f"conan-{system}" for system in PLATFORMS], f"found folders {names}"
    )
    archives = []
    for system in PLATFORMS:
        archive = folder / f"conan-{system}" / archive_name(version, system)
        files = sorted(path.name for path in archive.parent.iterdir())
        expected = [archive.name, f"{archive.name}.sha256"]
        require(
            files == expected,
            f"{archive.parent.name} holds {files}, expected {expected}",
        )
        recorded = Path(f"{archive}.sha256").read_text().split()[0]
        require(
            digest(archive) == recorded,
            f"{archive.name} does not match the digest of its job",
        )
        check(archive, version, system)
        archives.append(archive)
    return archives


def gh(*args):
    return subprocess.run(
        ["gh", "release", *args], check=True, stdout=subprocess.PIPE, text=True
    ).stdout


def release_digests(tag):
    """Return the SHA-256 of each file on the release, or None where GitHub has none."""
    assets = json.loads(gh("view", tag, "--json", "assets"))["assets"]
    return {
        asset["name"]: (asset.get("digest") or "").removeprefix("sha256:") or None
        for asset in assets
    }


def attach(archives, tag):
    """Upload the archives missing from the release and remove them again on any failure.

    Raises
    ------
    ValueError
        If the release already holds a different file under one of the names.
    """
    wanted = {archive.name: digest(archive) for archive in archives}
    present = release_digests(tag)
    for name in wanted.keys() & present.keys():
        require(
            present[name] == wanted[name],
            f"the release already holds a different {name}",
        )
    started = []
    try:
        for archive in archives:
            if archive.name not in present:
                started.append(archive.name)
                gh("upload", tag, str(archive))
        uploaded = release_digests(tag)
        for name, value in wanted.items():
            require(uploaded.get(name) == value, f"the release holds a damaged {name}")
    except BaseException:
        remove(started, tag)
        raise
    print(f"{len(started)} attached, {len(wanted) - len(started)} already present")


def remove(names, tag):
    """Delete the named files from the release and report the ones that remain."""
    for name in names:
        subprocess.run(
            ["gh", "release", "delete-asset", tag, name, "--yes"], check=False
        )
    try:
        left = sorted(release_digests(tag).keys() & set(names))
    except subprocess.CalledProcessError:
        left = names
    print(
        f"remove by hand if present: {left}"
        if left
        else "removed the files this run added",
        file=sys.stderr,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("check")
    one.add_argument("archive", type=Path)
    one.add_argument("--version", required=True)
    one.add_argument("--system", required=True, choices=PLATFORMS)
    release = commands.add_parser("attach")
    release.add_argument("folder", type=Path)
    release.add_argument("--tag", required=True)
    args = parser.parse_args()
    try:
        if args.command == "check":
            check(args.archive, args.version, args.system)
            line = f"{digest(args.archive)}  {args.archive.name}\n"
            Path(f"{args.archive}.sha256").write_bytes(line.encode())
            print(line, end="")
        else:
            attach(check_set(args.folder, args.tag.removeprefix("v")), args.tag)
    except (ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
