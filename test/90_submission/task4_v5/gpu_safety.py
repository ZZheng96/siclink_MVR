"""Strict GPU session wrapper: holds OS gpu_session mutex, empties CUDA cache on exit, returns CPU-only results."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(r"D:\WORK\siclink")
if str(REPO / "test" / "90_submission") not in sys.path:
    sys.path.insert(0, str(REPO / "test" / "90_submission"))


def wait_free_vram(min_free_gb: float = 6.0, timeout_s: float = 90.0):
    """Wait inside gpu_session until at least min_free_gb GiB of GPU memory is free (caller holds lock)."""
    import time
    import torch

    t0 = time.time()
    while True:
        free_b, _ = torch.cuda.mem_get_info()
        free_gb = free_b / (1024 ** 3)
        if free_gb >= min_free_gb:
            return free_gb
        if time.time() - t0 > timeout_s:
            print(f"[wait_free_vram] warning: free VRAM {free_gb:.2f} GB < {min_free_gb:.2f} GB after {timeout_s}s; proceeding", flush=True)
            return free_gb
        time.sleep(2.0)


def run_gpu(fn, *args, min_free_gb: float = 5.0, yield_before_s: float = 0.0, **kwargs):
    """Run fn inside OS-level fair FIFO gpu_session; guarantee empty_cache before releasing mutex.

    gpu_session uses a strict FIFO ticket queue so no cross-process cut-ins happen.
    fn must return only CPU/numpy data (no CUDA tensors referencing our allocator cache).
    """
    import time
    from gpu_lock import gpu_session
    import torch

    if yield_before_s > 0:
        time.sleep(yield_before_s)
    with gpu_session(poll_s=0.1):
        try:
            torch.cuda.empty_cache()
            wait_free_vram(min_free_gb=min_free_gb)
            out = fn(*args, **kwargs)
            return out
        finally:
            torch.cuda.empty_cache()
