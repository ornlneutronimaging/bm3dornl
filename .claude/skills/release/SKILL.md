---
name: release
description: Prepare and validate a bm3dornl release, promote it with approval and verify the published artifacts
user-invokable: true
---

# Release bm3dornl

Accept a version `X.Y.Z` without the leading `v`, or propose one for confirmation.
For 0.x use a minor bump for features or behavior changes and a patch bump for
backward-compatible fixes. Obtain explicit authorization before promotion and
before publishing a tag. Keep commits and release notes free of attribution.

## Prepare

1. Start with a clean tree. Fetch origin and branch from the current `origin/next`.
   Check the proposed tag is unused locally and on origin.
2. Review the changes since the last release, including any default changes.
   Check that the planned bump produces exactly the requested version.

```sh
git fetch origin
git switch -c release/X.Y.Z origin/next
git tag --list vX.Y.Z
git ls-remote --tags origin refs/tags/vX.Y.Z
git log "$(git describe --tags --abbrev=0)..HEAD" --oneline
pixi run version-show
```

## Update metadata and validate

Run `pixi run version-minor` or `pixi run version-patch`. The Rust workspace
version applies to all five crates (`bm3d_core`, `bm3d_io`, `bm3d_python`,
`bm3d_gui_egui` and `bm3d_capi`). Check both Python project versions, the
exact GUI extra pin, the software citation and the core README dependency
example.

Roll `## Unreleased` into `## X.Y.Z - YYYY-MM-DD` in the changelog. Describe
user-visible changes and flag any changes to defaults. Refresh both locks.

```sh
pixi lock
pixi run --locked build
pixi run --locked version-show
pixi lock --check
pixi run --locked lint
pixi run --locked test
git diff --text -- pixi.lock src/rust_core/Cargo.lock
```

Confirm that `pixi.lock` records `bm3dornl-gui==X.Y.Z` and that all five
workspace entries in `Cargo.lock` have version X.Y.Z. Investigate unrelated
dependency changes. Stop on any failed check.

```sh
git add CHANGELOG.md CITATION.cff pyproject.toml pixi.lock \
        src/rust_core/Cargo.toml src/rust_core/Cargo.lock \
        src/rust_core/crates/bm3d_core/README.md \
        src/rust_core/crates/bm3d_gui_egui/pyproject.toml
git diff --cached --check
git diff --cached --text
git commit -m "Bump version to X.Y.Z"
```

## Promote and publish

Landing on `next` requires a pull request with one approval unless an
administrator has explicit authorization to fast-forward directly.
Record the exact release SHA on `next`. Move `qa` and `main` only by
authorized fast-forward to that recorded commit.
Repeat validation on that SHA if it differs from the tested commit.

Before **any** tag, including a candidate, require passing release-time
checks on the exact release SHA. Record the full results for
`scripts/verify_bm4d_suite.py`, `scripts/verify_bm4d_estimator.py` and
`scripts/verify_bm4d_columns.py`. Compare against approved baselines collected
on the same machine. The identity and estimator checks hash the installed
extension, so build and install the commit under test first and confirm that
the imported extension comes from that build. The short determinism and
smooth-signal checks cover only a subset.

When the release contains an approved change to filter output, the identity
hashes differ from the previous release by design. With the merge commit of
that change installed, save one baseline for each check:
`verify_bm4d_suite.py SUITE.json --identity` and
`verify_bm4d_estimator.py --save-baseline ESTIMATOR.json`. Then install the
release SHA again and compare each check with its own baseline, using
`--identity --baseline SUITE.json` for the suite and
`--baseline ESTIMATOR.json` for the estimator. Record which hashes differ from
the previous release and confirm that no other hash moved.

Confirm that ORNL's Anaqua approval through DOE covers public distribution
on every target channel. Stop for missing evidence or authorization.

On the normal path, fast-forward `qa` to that SHA and obtain stakeholder
acceptance before moving `main`. Use only lightweight tags. A candidate tag
also starts public publication here. Do not push one unless both Python
package versions and the publishing workflows support the candidate and
preserve the final version for stable publication. Otherwise arrange QA on
the untagged commit. For a direct scientist request, an explicitly approved
express release may skip candidate QA and stakeholder acceptance. Both
paths require the full checks and public distribution approval.

Verify Test on promoted branches, Windows GUI where triggered and Build
Wheels on main. Stop on divergence or failure. Confirm main and next point
to the verified SHA, and QA too on the normal path. After explicit publish
authorization, use the recorded commit for the stable tag.

```sh
git ls-remote origin refs/heads/next refs/heads/qa refs/heads/main
git tag vX.Y.Z "${RELEASE_SHA:?set the verified release SHA}"
git push origin refs/tags/vX.Y.Z
```

## Watch tag builds

Inspect the push runs for this tag and commit. Watch each matching run ID
with `gh run watch RUN_ID --exit-status`. Check for missing runs.

```sh
gh run list --commit "${RELEASE_SHA:?set the verified release SHA}" --event push \
  --json databaseId,headBranch,workflowName,status,conclusion \
  --jq '.[] | select(.headBranch == "vX.Y.Z")'
```

- Build Wheels (`build.yml`) builds the library wheels and source archive.
- Release (`release.yml`) calls Build Wheels and publishes the Python library,
  the stable core crate and the GitHub release, whose notes are the
  `CHANGELOG.md` section for the tag. It also builds four Conan archives with
  `conan.yml`, checks all four and attaches them.
- GUI Build (`gui.yml`) publishes GUI wheels to PyPI, attaches desktop assets
  to GitHub and updates the Homebrew tap for stable releases.

## Verify publication

Report each destination separately. Inspect the files and versions, including
both Windows architectures. For stable releases check the cask version and
SHA-256 against the downloaded disk image, and confirm that the stable
Read the Docs build and rendered documentation identify this release.

```sh
gh release view vX.Y.Z --json tagName,assets,isDraft,isPrerelease
for package in bm3dornl bm3dornl-gui; do
  curl -fsSL "https://pypi.org/pypi/$package/X.Y.Z/json" | jq '.info.version, .urls[].filename'
done
curl -fsSL -A bm3dornl-release-check https://crates.io/api/v1/crates/bm3d_core/X.Y.Z | jq '.version.num'
gh api repos/ornlneutronimaging/homebrew-bm3dornl/contents/Casks/bm3dornl.rb -H 'Accept: application/vnd.github.raw+json'
scratch=$(mktemp -d) || exit 1
gh release download vX.Y.Z --dir "$scratch" --pattern bm3dornl-X.Y.Z-macos-arm64.dmg
shasum -a 256 "$scratch/bm3dornl-X.Y.Z-macos-arm64.dmg"
curl -fsSL https://bm3dornl.readthedocs.io/en/stable/ | grep -F 'X.Y.Z'
```

A failed Conan build turns the Release run red but blocks no other destination.
List the jobs that did not pass. If they are only `Build Conan packages / ...` and
`Attach Conan packages`, rerun them.

```sh
gh run view RUN_ID --json jobs --jq '.jobs[] | select(.conclusion != "success") | .name'
gh run rerun RUN_ID --failed
```

The attach job checks all four archives, then uploads the ones the release lacks. It
never replaces or deletes a release file. After a failed upload its log lists the
archives on the release and the missing ones, and the rerun completes the set. Each
archive works on its own, so a partial set does no harm in the meantime.

If the job reports other content under an archive's name, stop for a decision. Only
an asset whose `state` is not `uploaded` in the `gh release view` output is a broken
upload. Delete that one after authorization and rerun.

A defect in the recipe or workflow cannot be fixed under the same tag. Ship the
archives with the next release.

If publication is partial in any other way, record exactly which artifacts landed and stop
for a recovery decision. Never move a published tag or assume a package
version can be overwritten.
