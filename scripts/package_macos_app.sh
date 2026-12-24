#!/bin/bash
# Usage: package_macos_app.sh [version]. Writes the app and disk image to release/bundle
# in Cargo's target folder.
set -euo pipefail

version=${1:-dev}
CDPATH='' cd "$(dirname "$0")/../src/rust_core/crates/bm3d_gui_egui"

# Exporting the resolved path makes cargo-bundle write where this script looks.
CARGO_TARGET_DIR=$(cargo metadata --no-deps --format-version 1 |
  python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')
export CARGO_TARGET_DIR
bundle=$CARGO_TARGET_DIR/release/bundle
app=$bundle/osx/bm3dornl.app
dmg=$bundle/dmg/bm3dornl-$version-macos-arm64.dmg

# The GUI links its own static HDF5.
unset HDF5_DIR
rm -rf "$app"
# By default, some cargo-bundle versions also write a disk image with an unsigned app.
cargo bundle --release --format osx

cp ../../../../LICENSE THIRD-PARTY-NOTICES.txt "$app/Contents/Resources/"

# The linker signs only the executable. This seals Info.plist and Resources,
# so it must follow the last change to the bundle.
codesign --force --sign - "$app"

mkdir -p "$bundle/dmg"
hdiutil create -volname "bm3dornl $version" -srcfolder "$app" -ov -format UDZO "$dmg"

mnt=$(mktemp -d)
cleanup() {
  status=$?
  hdiutil detach -force "$mnt" >/dev/null 2>&1 || true
  rmdir "$mnt" 2>/dev/null ||
    echo "warning: cannot remove $mnt; the image may still be mounted" >&2
  exit "$status"
}
trap cleanup EXIT
hdiutil attach -readonly -nobrowse -mountpoint "$mnt" "$dmg" >/dev/null
codesign --verify --deep --strict --verbose=2 "$mnt/bm3dornl.app"
cmp THIRD-PARTY-NOTICES.txt "$mnt/bm3dornl.app/Contents/Resources/THIRD-PARTY-NOTICES.txt"

# A scan of the new volume can keep it busy for a moment.
hdiutil detach "$mnt" >/dev/null || { sleep 5; hdiutil detach "$mnt" >/dev/null; }
# rmdir fails while the image is still mounted.
rmdir "$mnt"
trap - EXIT
echo "Disk image with the signed app: $dmg"
