# Development and verification

Code is the primary evidence of implemented behavior; tests express executable
expectations and verify invariants. The [fixed gameplay rules](baseline-rules.md)
define intended game semantics. Resolve discrepancies with focused tests.

Keep useful knowledge near its context. Prefer clear code, tests and local
comments for non-obvious semantics, constraints and rationale. Maintain only
documentation that materially helps understanding, development or verification;
remove repetition, unnecessary defensive caveats and stale details. Keep shared
conventions discoverable from the [project README](../README.md).

Keep maintained documentation focused on the current system. Use issues,
pull requests and immutable source references for working materials and
historical findings; remove superseded explanations when their supporting
work is complete.

## Running

Use recent stable Rust locally; CI checks the minimum version.

```sh
cargo build --workspace --release
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
python scripts/check_docs.py
```

### Python environment

Use the Git-ignored `.venv/` at the repository root for Python tooling. Reuse it
when present; otherwise create an isolated environment with `python -m venv .venv`.
In Git Bash on Windows, activate it with `source .venv/Scripts/activate`, or invoke
`.venv/Scripts/python.exe` directly. On POSIX, use
`source .venv/bin/activate`. Install dependencies into this environment, not the
global Python or user site-packages.

## Continuous integration

[Docs CI](../.github/workflows/docs-ci.yml) checks local links, anchors and
fences, not external URLs. See [Rust CI](../.github/workflows/rust-ci.yml)
and [Python CI](../.github/workflows/python-ci.yml) for full checks, including
the [separate native binding](../online/README.md#build-and-verify).

[Linux prebuilts](../.github/workflows/linux-prebuilt.yml) bundle the three
tested x86-64 wheels without overwriting releases. Use a version tag or
`prebuilt-<12-character-commit-SHA>` for [Colab](../colab/README.md).

Run the relevant checks locally before submitting changes. For game changes,
verify legality, information isolation, tile conservation, zero-sum settlement
and replay as applicable. For Rust/Python protocol changes, update
producer/consumer tests, validate real handoffs and revise compatibility
versions when semantics require it.

For strategy or performance conclusions, fix revisions, seeds, workloads,
measurement conditions, statistical units and acceptance criteria before
collecting results. Use controlled paired measurements outside shared CI
runners for performance claims. Preserve evidence and provenance needed for
current research claims and applicable retention or recovery requirements.
