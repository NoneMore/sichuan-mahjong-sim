# mahjong-infer

Shared batched policy inference runtime for Sichuan mahjong. Consumes
[`mahjong-bc`](../python/README.md) models and decision contracts and serves
both [online Arena evaluation](../online/README.md) and
[PPO self-play / distillation](../rl/README.md) without depending on either
package.

## Capabilities

- **Fast native batching** (`mahjong_infer.batching`): zero-validation NumPy
  stacking for native Encoding v1/v2 decisions with automatic fallback to
  strict `mahjong-bc` validation for arbitrary decision objects, plus shared
  packed-varlen history/candidate layout builders.
- **Bucketed CUDA Graph execution** (`mahjong_infer.cuda_graph`): pinned host
  staging, packed variable-length and padded buckets, FP32/FP16 graph capture,
  multi-snapshot parameter reuse, and asynchronous `cuda.Event` readback for
  both greedy (lowest-index tie-break) and T=1 sampled selection.
- **Unified inference engine** (`mahjong_infer.engine`): `PolicyInferenceEngine`
  provides synchronous (`select`) and pipelined (`submit` / `finish`) selection
  over CPU and CUDA with finiteness checks before RNG advancement, optional
  chosen or full-row log probabilities, and profiling hooks.

## Setup and verification

Use the repository `.venv/` (see [development setup](../docs/development.md)):

```text
python -m pip install -e "./python"
python -m pip install -e "./infer[dev]"
python -m pytest infer/tests
```
