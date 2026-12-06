# CUDA Optimize: design rationale

The [baseline recheck](verification.md) records the profiling and isolated
probes on `251b8e6` (PR #53). [Implementation verification](implementation.md)
records the combined modes, acceptance results and reproduction commands.

## Workload and bottleneck

The timing workload uses Baseline v1 with 64 games per iteration, mode weights
`[50, 25, 25]`, 64 concurrent games, a rollout batch of 64, history capacity
4, a 27,787,264-byte Teacher cache, and two Optimize epochs of 128-row
minibatches. The recheck specifies the device, deterministic settings and seeds.

Optimize dominated iteration time after the Rollout work in PR #52. Host
launches and synchronous finite-value reads limited throughput. With
deterministic cuDNN on the RTX 2070, channels-last convolution weight
gradients were particularly costly; contiguous convolution reduced that cost
without changing the checkpoint layout. The frozen reference and the raw
state-to-feature transformation also repeated across epochs. Moving state
validation to the iteration boundary removes per-minibatch reads without
relaxing the checks on a step's inputs or on committed state.

## Rejected alternatives

These are prototype results; the original prototype inputs were unavailable
for the baseline recheck.

- **Packed valid-candidate scoring.** Despite roughly 78% padding, host
  indexing, transfers and scatter/gather overhead made packed variants
  48–77 ms slower than padded split-linear scoring on the fixed rollout.
- **FP16 AMP.** After switching the convolution layout, mixed precision saved
  only 5–9 ms per graph iteration, increased parameter drift to `4e-3`, and
  required additional scaling semantics.
- **cuDNN autotuning.** The roughly 6 ms gain in the prototype did not justify
  giving up deterministic algorithm selection in the measured workload.
