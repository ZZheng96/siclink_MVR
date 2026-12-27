from __future__ import annotations
import sys
import time
from pathlib import Path
import numpy as np

REPO = Path(r"D:\WORK\siclink")
for p in (str(REPO), str(REPO / "test" / "90_submission")):
    if p not in sys.path:
        sys.path.insert(0, p)

import src
assert str(src.__file__).startswith(str(REPO / "src"))
from src.ocf.score import score
from gpu_lock import gpu_session


def main():
    with np.load(REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset" / "train" / "pictures.npz") as z:
        bank = (z["images"] >= 128).astype(np.float32)
    rng = np.random.default_rng(0)
    ri = rng.integers(0, 2748, 4096)
    rj = rng.integers(0, 2748, 4096)
    for bs in (256, 1024, 2048):
        with gpu_session(poll_s=0.15):
            import torch
            torch.cuda.empty_cache()
            t0 = time.time()
            sc = score(bank[ri], bank[rj], device="cuda:0", batch_size=bs)
            dt = time.time() - t0
            torch.cuda.empty_cache()
        print(f"batch_size={bs}: {dt:.2f}s -> {len(ri)/dt:.0f} pairs/s; mean={sc.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
