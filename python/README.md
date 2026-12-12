# mahjong-bc

Shared candidate-scoring policy models (Encoding v1 `mlp` and
`suit-rank-resnet`, and the unified Encoding v2 `mahjong-transformer` with
reusable state encoder and value head), masked log-softmax/selection
primitives, decision input padding, and versioned v3 checkpoint I/O consumed by
[`mahjong-eval`](../online/README.md) and [`mahjong-rl`](../rl/README.md).

## Setup and verification

Use the repository `.venv/` (see [development setup](../docs/development.md)):

```text
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e "./python[dev]"
python -m pytest python/tests
```
