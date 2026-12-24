"""Check the Conan archives of a release and attach the ones it lacks.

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

ROOT = Path(__file__).resolve().parents[2]
LICENSES = (
    ROOT / "LICENSE",
    ROOT / "src/rust_core/crates/bm3d_capi/THIRD-PARTY-NOTICES.txt",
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
    """Check one archive and return its recipe revision.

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
        revisions = recipes[f"bm3dornl/{version}"]["revisions"]
        require(
            len(revisions) == 1,
            f"{archive.name} holds {len(revisions)} recipe revisions",
        )
        [(revision, recipe)] = revisions.items()
        packages = list(recipe["packages"].values())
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
            for source in LICENSES:
                name = f"{folder}/{source.name}"
                content = tar.extractfile(name).read()
                require(content == source.read_bytes(), f"{name} differs")
            rust = tar.getmember(f"{folder}/RUST-STANDARD-LIBRARY-NOTICES.html")
            require(rust.size > 0, f"{rust.name} is empty")
    return revision


def check_set(folder, version):
    """Return the four checked archives, or raise ValueError when the set is not exact."""
    names = sorted(path.name for path in folder.iterdir())
    require(
        names == [f"conan-{system}" for system in PLATFORMS], f"found folders {names}"
    )
    archives, revisions = [], set()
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
        revisions.add(check(archive, version, system))
        archives.append(archive)
    require(len(revisions) == 1, f"recipe revisions differ: {sorted(revisions)}")
    return archives


def release_digests(tag):
    """Return the SHA-256 of each file on the release, or None where GitHub has none."""
    command = ["gh", "release", "view", tag, "--json", "assets"]
    view = subprocess.run(command, check=True, stdout=subprocess.PIPE)
    assets = json.loads(view.stdout)["assets"]
    return {
        asset["name"]: (asset.get("digest") or "").removeprefix("sha256:") or None
        for asset in assets
    }


def attach(archives, tag):
    """Upload the archives that the release lacks. Never replace or delete a release file.

    Raises
    ------
    ValueError
        If the release holds other content under one of the names, or still lacks one.
    """
    wanted = {archive.name: digest(archive) for archive in archives}
    present = release_digests(tag)
    other = [name for name in wanted if present.get(name, wanted[name]) != wanted[name]]
    require(not other, f"the release holds other content for {other}")
    for archive in archives:
        if archive.name not in present:
            subprocess.run(["gh", "release", "upload", tag, str(archive)], check=False)
    present = release_digests(tag)
    done = [name for name in wanted if present.get(name) == wanted[name]]
    missing = [name for name in wanted if name not in present]
    other = [name for name in wanted if name not in done + missing]
    print(f"on the release: {done}")
    require(done == list(wanted), f"missing: {missing}, other content: {other}")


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
