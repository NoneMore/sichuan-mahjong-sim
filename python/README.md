# mahjong-bc

Shared candidate-scoring policy models (Encoding v1 `mlp` and
`suit-rank-resnet`, and the unified Encoding v2 `mahjong-transformer` with
reusable state encoder and value head), masked log-softmax/selection
primitives, decision input padding, and versioned v3 checkpoint I/O.
[Online evaluation](../online/README.md) accepts both encodings, including
mixed tables. [PPO](../rl/README.md) still requires a v1 checkpoint.

For [structured decisions](../docs/encoding-v2.md), use
`batch = pad_decision_inputs_v2(decisions)` and `policy(batch)`. Pass
`batch.candidate_mask` to selection or masked log-softmax; padded logits are
not legal actions. The optional `max_history_len` keeps the most recent events
without changing the original event count.

## Setup and verification

Use the repository `.venv/` (see [development setup](../docs/development.md)):

```text
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e "./python[dev]"
python -m pytest python/tests
```
