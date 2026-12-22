#!/bin/bash
# Usage: package_macos_app.sh [version]. Writes the app and disk image to target/release/bundle.
set -euo pipefail

version=${1:-dev}
root=$(cd "$(dirname "$0")/.." && pwd)
bundle=$root/src/rust_core/target/release/bundle
app=$bundle/osx/bm3dornl.app
dmg=$bundle/dmg/bm3dornl-$version-macos-arm64.dmg

# The GUI links its own static HDF5.
unset HDF5_DIR
rm -rf "$app"
(cd "$root/src/rust_core/crates/bm3d_gui_egui" && cargo bundle --release)

# The linker signs only the executable. This seals Info.plist and Resources,
# so it must follow the last change to the bundle.
codesign --force --sign - "$app"

mkdir -p "$bundle/dmg"
hdiutil create -volname "bm3dornl $version" -srcfolder "$app" -ov -format UDZO "$dmg"

mnt=$(mktemp -d)
trap 'hdiutil detach "$mnt" >/dev/null 2>&1 || true; rmdir "$mnt" || true' EXIT
hdiutil attach -readonly -nobrowse -mountpoint "$mnt" "$dmg" >/dev/null
codesign --verify --deep --strict --verbose=2 "$mnt/bm3dornl.app"
echo "Signed disk image: $dmg"
