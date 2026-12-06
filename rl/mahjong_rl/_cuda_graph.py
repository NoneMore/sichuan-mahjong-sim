"""Capture on a side stream without retrying on an invalid CUDA context."""

from collections.abc import Callable

import torch


def capture_graph(
    stream: torch.cuda.Stream,
    pool,
    warmup: Callable[[], object],
    record: Callable[[], None],
) -> torch.cuda.CUDAGraph:
    caller = torch.cuda.current_stream()
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        try:
            warmup()
            # Explicit capture preserves the warmed allocator caches.
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool)
            try:
                record()
            finally:
                graph.capture_end()
        except RuntimeError as exc:
            # An invalidated capture can also leave PyTorch's allocator unusable.
            # Never run eager updates or inference on that context as a retry.
            raise RuntimeError(
                "CUDA Graph setup or capture failed; restart the process and use "
                f"resume --no-cuda-graphs to continue from the last commit. {exc}"
            ) from exc
    caller.wait_stream(stream)
    return graph
