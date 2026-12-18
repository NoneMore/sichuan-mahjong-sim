# mahjong-eval

Run synchronous plans of Sichuan mahjong games with caller-assigned policies.
Rust owns game rules, legal candidates, encoding, and settlement. Python
coordinates fast-forward game execution, multi-policy Arena evaluation,
crash-safe persistence, and cross-run deal-paired/panel analysis. Frozen
inference uses [`mahjong-bc`](../python/README.md).

## Install and run

Use the repository `.venv` with Python 3.12 or later:

```text
python -m pip install -e ./python
python -m pip install -e "./online[evaluation]"
python -m mahjong_eval version
```

A native-only installation can omit the `evaluation` extra; checkpoint
inference requires `mahjong-bc`, while `native_teacher`-only Arena runs do not.
Importing `mahjong_eval` loads native symbols lazily.

## Arena evaluation and cross-run analysis

`mahjong-eval arena` runs multiple frozen checkpoints (`ID=checkpoint:PATH`,
or `ID=checkpoint+tta3:PATH` / `ID=checkpoint+tta6:PATH` for Encoding v2
suit-permutation TTA) and the native heuristic (`ID=native_teacher`) under
balanced seating templates (`1v3`, `2v2`, `3v1`, `4way`, `4way_full`,
`round_robin`) or `custom` placements/games via `--config`:

```text
mahjong-eval arena \
  --policy rl=checkpoint:checkpoints/rl.pt \
  --policy teacher=native_teacher \
  --matchup 2v2 --split validation --seeds 2,10 \
  --out runs/rl-vs-teacher

mahjong-eval finalize runs/rl-vs-teacher

mahjong-eval analyze \
  --baseline bc=runs/bc-test \
  --run seed-7=runs/seed-7-test \
  --run seed-17=runs/seed-17-test \
  --run seed-29=runs/seed-29-test \
  --panel rl=seed-7,seed-17,seed-29 \
  --export-blocks blocks.csv
```

The first policy takes the solo seat in `1v3` and the three-seat side in `3v1`.
`4way` rotates seats; `4way_full` plays all permutations; `round_robin` runs
`2v2` for each pair. In JSON config, `policies` maps IDs to policy spec strings
without `ID=` (or objects with `kind`, `checkpoint`, and optional `suit_tta` in
`{1, 3, 6}` for Encoding v2). Checkpoint and
`seeds_file` paths in config are relative to the config file.

`finalize DIR` republishes `summary.json` from the saved plan and records of a
cleanly closed run. `analyze` loads Arena runs as `LABEL=DIR[@POLICY]` (and
`analysis.load_blocks_csv` loads exported tables such as the
[RL Test blocks](../rl/README.md#reference-policies-and-evidence)). Older `lockstep` Arena runs
remain readable but cannot be executed. Paired analysis always requires matching
deal seeds and checks seating design, scheduler, and runtime provenance unless
`--allow-runtime-mismatch` is supplied. Use the original evaluator to read
legacy `compare` directories, or load their exported block CSVs.

## Environment and execution API

```python
from mahjong_eval import Env, TeacherCache, Terminal

env = Env(decision_limit=10000)
cache = TeacherCache(budget_bytes=0)
pending = env.reset(7)
while not isinstance(pending, Terminal):
    index = env.teacher_index(cache=cache)
    pending = env.step(pending.decision_id, index)
print(pending.scores)
```

`execute_games` uses fast-forward scheduling: forced and native Teacher turns
advance inside Rust when neither `on_decision` nor `trace=True` is enabled.
Ordinary selectors implement `select(requests)` and return one local candidate
index or `Choice(index, metadata)` per request. Native games default to Encoding
v1. Selectors declaring `encoding_version = 2` receive [structured snapshots](../docs/encoding-v2.md)
with player-visible history, even when other seats use v1. Checkpoint selectors
choose the encoding automatically.

For training-only asymmetric Critics, `Env.training_hidden_view()` returns a
separate `TrainingHidden` snapshot (actor-relative concealed hands, passed-Hu
locks, and completed exchanges; no wall order or future draws). For training-only
Actor auxiliary belief supervision, `Env.training_belief_targets()` returns a
separate `TrainingBeliefTargets` snapshot (actor-relative opponent concealed
counts, shape vs. rule-legal Hu tenpai/waits, legal deal-in danger/count, and
validity masks; see [Phase 2B-1 belief targets](../docs/phase2b1-belief-targets.md)).
Neither snapshot is ever attached to decisions or selector requests. Training
callers can register `execute_games(training_observers={policy_id: callback})`
and/or `belief_observers={policy_id: callback}` to receive pre-action snapshots
after acceptance for non-forced selector actions only.

`inference.FrozenPolicy` loads a compatible `best` or `policy` checkpoint and
runs greedy selection in eval mode without gradients.
`inference.SamplingSelector(policy, generator=generator)` samples the legal
softmax at temperature 1.

## Records and provenance

Each Arena run directory contains:

- `state.json`: starts as `incomplete`, marked `complete` only on clean close.
- `plan.json`: fixed seeds, placements, policy identities, and runtime metadata.
- `games.jsonl`: one terminal record flushed and fsynced as each game finishes.
- `costs.json`: measured timing and decision counts.
- `summary.json`: recomputed from persisted plan and records after clean close.

## Build and verify

[`crates/python`](../crates/python/Cargo.toml) is a standalone workspace
excluded from the root workspace:

```text
python -m pip install "maturin>=1.16,<2"
cd online
python -m maturin develop --release --locked
cd ..

cargo fmt --manifest-path crates/python/Cargo.toml -- --check
cargo clippy --manifest-path crates/python/Cargo.toml --all-targets --locked -- -D warnings
cargo test --manifest-path crates/python/Cargo.toml --all-targets --locked
python -m pytest online/tests
```
