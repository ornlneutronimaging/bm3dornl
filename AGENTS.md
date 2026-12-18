# AGENTS.md — bm3dornl

Shared instructions for AI coding agents working in this repo. **OpenAI Codex** and
other AGENTS.md-aware tools read this file directly (from the repo root); **Claude
Code** reads it via `.claude/CLAUDE.md`, which imports this file with `@../AGENTS.md`.
Keep this the single source of truth — edit instructions here, not in two places.

bm3dornl is BM3D streak/ring-artifact removal for neutron imaging: a Python API over a
Rust backend (PyO3 + maturin), plus a standalone egui GUI.

## Environment & commands (Pixi)

Use Pixi 0.84 or newer (CI pins 0.86.0). This is a **Pixi** project — run everything through `pixi run`. Do NOT use bare
`pip install` / `maturin` / `cargo` for the Python package outside the pixi env, and do
NOT add `sys.path` hacks (`bm3dornl` is installed editable).

| Task | Command |
|------|---------|
| Build the Rust extension (editable) | `pixi run build` (`maturin develop --release`) |
| All tests | `pixi run test` (→ `test-rust` + `test-python`) |
| Rust tests only | `pixi run test-rust` (`cargo test --workspace`) |
| Python tests only | `pixi run test-python` (`pytest`) |
| Lint | `pixi run lint` (→ `lint-fmt` + `lint-clippy` + `lint-docs` + `lint-core-deps`) |
| Run / debug the GUI | `pixi run gui` / `pixi run gui-debug` |
| Benchmarks | `pixi run bench` / `pixi run bench-rust` |
| Version | `pixi run version-show` / `version-{patch,minor,major}` |

## Pre-commit checklist (run before every commit)

```
pixi run lint     # fmt, clippy -D warnings, doc wording, core dependency allowlist
pixi run test     # cargo test --workspace + pytest
pixi run build    # confirm the extension still compiles
```

Fix all output before committing. Do not silence clippy with `#[allow(...)]`, and do not
skip tests.

## Project layout

- `src/bm3dornl/` — Python API. `bm3d.py` is the entry (`bm3d_ring_artifact_removal`);
  also `fourier_svd.py`, `phantom.py`, `utils.py`. Thin orchestration over Rust.
- `src/rust_core/crates/`
  - `bm3d_core` — the algorithm (block matching, transforms, pipeline, multiscale, streak,
    fourier_svd, noise_estimation). Generic over f32/f64 via the `Bm3dFloat` trait.
    **Published to crates.io.**
  - `bm3d_python` — PyO3 bindings (the `bm3d_rust` module). Exposes **both** f32 and f64
    variants of every kernel.
  - `bm3d_gui_egui` — standalone egui desktop application.
- `tests/` — Python unit + integration tests.

2D inputs run entirely in Rust; 3D stacks are batch-orchestrated in Python over the Rust kernels.

## Conventions

- **f32/f64 parity**: `bm3d_core` is generic over `Bm3dFloat` and `bm3d_python` exposes both
  precisions. When you change a kernel or a binding, keep both paths in sync.
- **Core stays pure computation**: `bm3d_core` may depend only on the crates listed in
  `scripts/check_core_deps.py` (no IO, UI or Python). CI and `pixi run lint` enforce it.
- **Defaults are shared**: the canonical BM3D defaults live in the Rust
  `Bm3dConfig`/`MultiscaleConfig` `Default` impls; the Python wrapper and GUI derive from /
  mirror them. Guard tests (`tests/test_defaults.py` and
  `orchestration::tests::test_default_config_matches_spec`) catch drift — update them when
  defaults change.
- Omit attribution trailers and footers from commits, pull requests, tags and release notes.
- **Don't touch `.claude/worktrees/`** — managed by Claude Code for isolated sessions.

## Branches & review

- Landing on `next` requires a PR with one approval except for an explicitly
  authorized admin fast-forward. Record the release SHA on `next`. Only authorized
  fast-forwards to that commit may move `qa` and `main`.
- Review workflow: changes are often implemented by **Codex** and **gated by Claude**.
  Gating = review the full diff against the surrounding code, verify correctness + f32/f64
  parity + the Python↔Rust boundary, run `pixi run lint`/`test`/`build`, and give a clear
  verdict (sound / needs changes / blocked) before merge — not a rubber stamp.

## Releases

Claude Code users: see the `release` skill (`.claude/skills/release/`). In short:
`pixi run version-{minor,patch}` → `pixi lock` → `pixi run build` → `pixi lock --check`.
Check and stage both `pixi.lock` and `src/rust_core/Cargo.lock` with the metadata
and changelog. Normally fast-forward `qa` to the recorded commit and obtain
stakeholder acceptance before fast-forwarding `main`. An approved express release
for a direct scientist request may skip QA and stakeholder acceptance. Both paths
require full release checks and DOE public distribution approval before any
lightweight tag. The stable tag triggers the library and GUI
workflows, including PyPI, crates.io, GitHub and Homebrew.
Versioning is pre-1.0 semver: behavior/feature changes → **minor**, backward-compatible
fixes → **patch**.
