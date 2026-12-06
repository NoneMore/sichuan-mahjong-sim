# Development and verification

Code is the primary evidence of implemented behavior; tests express executable
expectations and verify invariants. The [fixed gameplay rules](baseline-rules.md)
define intended game semantics. Resolve discrepancies with focused tests.

Keep useful knowledge near its context. Prefer clear code, tests and local
comments for non-obvious semantics, constraints and rationale. Maintain only
documentation that materially helps understanding, development or verification;
remove repetition, unnecessary defensive caveats and stale details. Keep shared
conventions discoverable from the [project README](../README.md).

Working materials serve the work at hand. Preserve useful findings in their
natural context, including necessary research evidence; do not require past
work to understand or use the current development baseline.

## Running

The workspace contains the dependency-free simulator core and a
[neural adapter crate](../crates/neural/README.md) that consumes the public core
API and owns its serialization, hashing, and filesystem dependencies.
Both declare Rust 1.75 as their minimum; use a recent stable toolchain locally
and leave minimum-version verification to CI:

```text
cargo build --workspace --release
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

## Neural and Python workflows

The [BC pipeline](bc-pipeline.md) provides the runnable
collection → preparation → training → evaluation sequence. Each stage links to
its module README for flags, format contracts, and recovery procedures.

### Python environment

Use the Git-ignored `.venv/` at the repository root for Python tooling. Reuse it
when present; otherwise create an isolated environment with `python -m venv .venv`.
In Git Bash on Windows, activate it with `source .venv/Scripts/activate`, or invoke
`.venv/Scripts/python.exe` directly. On POSIX, use
`source .venv/bin/activate`. Install dependencies into this environment, not the
global Python or user site-packages.

## Continuous integration

Markdown links, anchors, and fenced-code balance are checked by the
[docs CI workflow](../.github/workflows/docs-ci.yml) using
`python3 scripts/check_docs.py` from the repository root. This check is
independent of Rust/Python dependencies and does not probe external URLs.

[The Python CI workflow](../.github/workflows/python-ci.yml) runs offline BC
tests and builds the native wheel for [online verification](../online/README.md#build-and-verify)
and [RL tests](../rl/README.md#recovery-and-diagnostics).

[The Rust CI workflow](../.github/workflows/rust-ci.yml) runs on pull requests
targeting `main`, pushes to `main`, and manual dispatch. Its stable job checks
formatting, warning-denied Clippy, Debug and Release tests across all workspace
targets (including executable examples and their tests), doctests, and
warning-denied rustdoc. The separate MSRV job checks all workspace targets with
Rust 1.75.0, the minimum declared by both packages. Builds and tests use the
committed root lockfile.

[The Linux prebuilt workflow](../.github/workflows/linux-prebuilt.yml) builds
and smoke-tests Linux x86_64 `bc-collect`/`bc-prepare` binaries and
`mahjong_bc`/`mahjong_eval` (`cp312-abi3`) wheels using a read-only token.
A separate publish job obtains write permission only after the verified bundle
is uploaded. Pushes to `main` and manual dispatch from `main` create
**commit-specific**, non-overwritten `prebuilt-<12-character-commit-SHA>`
prereleases. Pushing a `vMAJOR.MINOR.PATCH` tag creates a versioned Release
without replacing an existing Release or tag. The old `prebuilt-latest`
release is legacy and is not updated by this workflow. Each bundle includes
a commit manifest and SHA-256 checksum.

Run the relevant checks locally before submitting changes. A successful CI run
verifies that specific source revision; it does not establish a performance
guarantee or replay equivalence to earlier revisions. For game changes, verify legality, information isolation, tile conservation,
zero-sum settlement and replay as applicable. For Rust/Python protocol changes,
update producer/consumer tests, validate real handoffs and revise compatibility
versions when semantics require it.

For strategy or performance conclusions, fix revisions, seeds, workloads,
measurement conditions, statistical units and acceptance criteria before
collecting results. Use controlled paired measurements outside shared CI
runners for performance claims. Preserve the evidence and provenance needed
to support consequential conclusions; verify retention and recovery needs
before discarding experiment outputs.
