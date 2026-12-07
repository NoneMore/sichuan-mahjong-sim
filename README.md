# Sichuan Mahjong Simulator

A Rust research simulator for four-player Sichuan mahjong (血战到底),
with seeded self-play, policy comparisons, behavior cloning and PPO.
The [fixed gameplay rules](docs/baseline-rules.md) define the intended variant.

## Use

Requires Rust 1.75 or later.

```sh
cargo run --release -- --games 1000 --seed 7 --policy first
cargo run --release -- --games 1000 --seed 7 --policy random
````

The root CLI runs single-threaded batches. Its seed controls both the game
sequence and random policy streams; the library lets callers seed them
independently. Run with `--help` for arguments. Heuristic and missing-only
policies are available through the Rust library and [comparison examples](examples/README.md).

For the library API and checked examples, run `cargo doc --open`.

## Development and workflows

- [Development and verification](docs/development.md)
- [Architecture](docs/architecture.md)
- [BC collection-to-evaluation pipeline](docs/bc-pipeline.md)
- [Rust neural tooling](crates/neural/README.md)
- [Offline BC training](python/README.md)
- [Online evaluation](online/README.md)
- [RL self-play and PPO](rl/README.md)
- [Colab deployment](colab/README.md)

## License

Licensed under the [MIT License](LICENSE).
