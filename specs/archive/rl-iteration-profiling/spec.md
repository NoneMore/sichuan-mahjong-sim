# RL iteration profiling

Add opt-in host timing and optional PyTorch traces to `mahjong-rl train` and
`resume`. Profile a bounded window counted from the current invocation, not
run initialization or recovery, and keep the profile outside the recovery
commit. Use the existing execution diagnostics for native environment and
per-policy timings rather than a second rollout implementation.

Each measured iteration follows the ordinary commit path. Publish the timing
record only after the commit and optional trace export. A sidecar failure
must not roll back an already committed iteration. Verify on CPU that resume
from the same checkpoint produces identical recovery payloads with and
without profiling, including when the Torch trace is enabled.
