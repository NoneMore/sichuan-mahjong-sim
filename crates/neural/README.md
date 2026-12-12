# Sichuan Mahjong Neural

Versioned decision encodings (frozen v1 flat `f32` and structured v2
integer-ID) and shared seed-split/wire-action helpers for
`sichuan-mahjong-sim`. This workspace crate consumes the simulator core through
its public interfaces and feeds the Python environment binding in
[`crates/python`](../python/Cargo.toml).

## Decision encoding v1 (frozen)

```rust
use sichuan_mahjong_neural::encoding::{encode, ENCODING_VERSION};
use sichuan_mahjong_sim::{Game, HeuristicPolicy, Policy};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut game = Game::new(7);
    let decision = game.next_decision().expect("opening exchange");
    let encoded = encode(&decision);
    let state = encoded.state.flatten();
    let actions: Vec<_> = encoded.candidates.iter()
        .map(|candidate| candidate.features.flatten())
        .collect();

    // Obtain the label from Game's original offered order.
    let target = HeuristicPolicy::new().choose(&decision);
    let target_index = encoded.target_index(&target)?;
    println!("v{ENCODING_VERSION}: {} state values, {} candidates, target {target_index}",
        state.len(), actions.len());
    Ok(())
}
```

V1 produces **1013** state values and **39** values per candidate, all `f32`.
Candidates are canonical semantic actions; their positions are local indices,
not durable action identities. `target_index` normalizes a label and returns its
candidate index or `TargetNotCandidate`.

Persist `ENCODING_VERSION` with models or encoded data, and reject incompatible
versions even if their tensor shapes match. The
[`encoding` rustdoc](src/encoding/mod.rs) defines the exact layout, scales,
categories and ownership semantics.

## Structured encoding v2

[`encoding_v2`](src/encoding_v2/mod.rs) encodes any `PlayerObservation` or
`DecisionObservation` into five separated groups (`tiles`, `players`, `global`,
`history`, `candidates`) using compact `u8` discrete IDs, exact numeric types
(`u8`, `u16`, `i32`), explicit `KnownFalse` / `NotApplicable` / `Unknown` /
`Padding` sentinels, and an untruncated unified player-visible history
sequence. See the [Encoding v2 contract](../../docs/encoding-v2.md) for the
frozen vocabulary tables, seat relativization, and completeness audit.

## Development

Run these commands from the repository root:

```text
cargo test -p sichuan-mahjong-neural --locked
cargo clippy -p sichuan-mahjong-neural --all-targets --locked -- -D warnings
cargo doc -p sichuan-mahjong-neural --no-deps --locked
```

`cargo test -p sichuan-mahjong-sim` tests the core independently. See the
[development guide](../../docs/development.md) for workspace checks and CI, and
the [architecture guide](../../docs/architecture.md) for subsystem boundaries.
