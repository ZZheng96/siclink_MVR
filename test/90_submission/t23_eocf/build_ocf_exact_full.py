"""Build full exact official OCF matrix O_exact[i, j] = OCF(pred=bank[i], target=bank[j]) for the 2748 train glyphs.

100% public prior glyph-glyph similarity (no labels beyond public templates, no test data).
All GPU work inside gpu_session() in small time-bounded chunks; resumable via memmap + state file.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(r"D:\WORK\siclink")
for p in (str(REPO), str(REPO / "test" / "90_submission")):
    if p not in sys.path:
        sys.path.insert(0, p)

import src
assert str(src.__file__).startswith(str(REPO / "src")), src.__file__
from src.ocf.score import score
from gpu_lock import gpu_session

DATA = REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset"
OUT_NPY = Path(r"E:\siclink_work\ocf_exact_full_2748.npy")
STATE_JSON = Path(r"E:\siclink_work\ocf_exact_full_state.json")


def main():
    t0 = time.time()
    with np.load(DATA / "train" / "pictures.npz", allow_pickle=False) as z:
        bank = (z["images"] >= 128).astype(np.float32)
    G = bank.shape[0]
    assert G == 2748

    done = 0
    if OUT_NPY.exists() and STATE_JSON.exists():
        done = int(json.loads(STATE_JSON.read_text())["done_rows"])
        O = np.lib.format.open_memmap(OUT_NPY, mode="r+")
        assert O.shape == (G, G) and O.dtype == np.float32
    else:
        O = np.lib.format.open_memmap(OUT_NPY, mode="w+", dtype=np.float32, shape=(G, G))
        O[:] = 0.0
        O.flush()

    print(f"Resuming from row {done}/{G}", flush=True)
    # Each gpu_session block handles up to 64 rows, further split into 8-row sub-blocks
    while done < G:
        b_end = min(done + 64, G)
        with gpu_session(poll_s=0.2):
            import torch
            torch.cuda.empty_cache()
            ts = time.time()
            for r0 in range(done, b_end, 8):
                r1 = min(r0 + 8, b_end)
                acc = np.empty((r1 - r0, G), dtype=np.float32)
                for j0 in range(0, G, 256):
                    j1 = min(j0 + 256, G)
                    jj = np.arange(j0, j1, dtype=np.int64)
                    ii = np.arange(r0, r1, dtype=np.int64)
                    p_idx = np.repeat(ii, len(jj))
                    t_idx = np.tile(jj, len(ii))
                    sc = score(bank[p_idx], bank[t_idx], device="cuda:0", batch_size=1024)
                    acc[:, j0:j1] = sc.reshape(r1 - r0, len(jj))
                O[r0:r1] = acc
                O.flush()
            torch.cuda.empty_cache()
        done = b_end
        STATE_JSON.write_text(json.dumps({"done_rows": done}), encoding="utf-8")
        el = time.time() - ts
        print(f"rows {done}/{G} block_sec={el:.1f} total_elapsed={time.time()-t0:.0f}s", flush=True)

    O = np.load(OUT_NPY, mmap_mode="r")
    diag = np.diag(O)
    sample_diff = float(np.abs(O[:300, :300] - O[:300, :300].T).mean())
    print(f"DONE in {time.time()-t0:.0f}s; diag mean={diag.mean():.4f} min={diag.min():.4f}; sym_mean_abs_diff_300={sample_diff:.4f}", flush=True)
    # Verify direct score consistency on random entries
    rng = np.random.default_rng(7)
    ri = rng.integers(0, G, 64)
    rj = rng.integers(0, G, 64)
    with gpu_session(poll_s=0.2):
        direct = score(bank[ri], bank[rj], device="cuda:0", batch_size=64)
    err = float(np.max(np.abs(direct - O[ri, rj])))
    print(f"Max abs diff vs direct score on 64 random pairs: {err:.6f}", flush=True)
    assert err < 1e-3


if __name__ == "__main__":
    main()
