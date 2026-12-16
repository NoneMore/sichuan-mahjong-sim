# Sichuan Mahjong Neural

Versioned decision encodings (frozen v1 flat `f32` and structured v2
integer-ID) and shared seed-split/wire-action helpers for
`sichuan-mahjong-sim`. This workspace crate consumes the simulator core through
its public interfaces and feeds the Python environment binding in
[`crates/python`](../python/Cargo.toml).

## Decision encoding v1 (frozen)

V1 produces **1013** state values and **39** values per candidate, all `f32`.
Candidates are canonical semantic actions; their positions are local indices,
not durable action identities. `target_index` normalizes a label and returns its
candidate index or `TargetNotCandidate`.

Persist `ENCODING_VERSION` with models or encoded data, and reject incompatible
versions even if their tensor shapes match. The
[`encoding` rustdoc](src/encoding/mod.rs) includes a checked example and defines
the layout, scales, categories and ownership semantics.

## Structured encoding v2

[`encoding_v2`](src/encoding_v2/mod.rs) consumes player-visible observations.
See the [v2 contract](../../docs/encoding-v2.md) for frozen IDs, sentinel
semantics, seat order, history boundaries and tensor regeneration.
Run `cargo test -p sichuan-mahjong-neural --locked` from the repository root.
