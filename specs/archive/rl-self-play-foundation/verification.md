# RL self-play verification

The final Windows run with Python 3.12.10 and PyTorch 2.14.1 passed 46 RL,
224 online and 520 BC tests. The online suite used the native seed-0 corpus
handoff. The deterministic CPU smoke test completed one Critic warmup and
two PPO iterations, including an exhausted-budget extension. It committed
nine games across the three modes and used the exported v3 policy in all
six compare placements on a validation seed.

CPU failure injection after optimizer mutation and snapshot publication
verified replay of logical opponents, accepted actions, RNG, model and
optimizer state, and numerical diagnostics. Budget extension matched an
uninterrupted run with the longer budget. Active snapshot hashes and the
original BC checkpoint identity were checked against their artifact bytes.

On an RTX 2070, warmup, resume, PPO, exhausted-budget extension and export
completed with all three collection modes. Replay equivalence was checked
on deterministic CPU. The initial handoff also passed the Rust workspace
debug, release and doctests, standalone binding tests, formatting and
warning-denied Clippy.
