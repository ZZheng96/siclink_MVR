"""Persistent SQLite cache for exact official OCF scores of (pred_char_idx, target_char_idx) pairs.

All cached predictions and targets are binary glyphs (bin_pics in {0, 1} float32), matching the binary
prediction format recommended by the competition organizers (correct glyph = 100 OCF).

Provides score_many() which gathers ALL missing unique pairs across many rules first and computes them
in ONE clean subprocess (avoiding repeated CUDA cold-start overhead of 8-15s per subprocess).
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

DB_PATH = Path(r"D:\data\siclink\work\cache\ocf_pair_cache.db")
PICS_PATH = Path(r"D:\WORK\siclink\data\siclink-mouse-visual-reconstruction-bci-challenge\siclink_chinese_character_decoding_dataset\train\pictures.npz")

_CLI_CODE = r"""
import sys
import numpy as np
from src.ocf.score import score
d = np.load(sys.argv[1])
p, t = d["p"], d["t"]
bs = int(sys.argv[3])
out = np.empty(len(p), dtype=np.float32)
step = 32768
for st in range(0, len(p), step):
    out[st:st+step] = score(p[st:st+step], t[st:st+step], device="cuda", batch_size=bs).astype(np.float32)
np.save(sys.argv[2], out)
"""


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB_PATH), timeout=120.0)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("CREATE TABLE IF NOT EXISTS ocf (k INTEGER PRIMARY KEY, v REAL NOT NULL)")
    con.commit()
    return con


def _bin_pics() -> np.ndarray:
    with np.load(PICS_PATH, allow_pickle=False) as z:
        pics = z["images"]
    return (pics >= 128).astype(np.float32)


def _lookup_missing(con: sqlite3.Connection, uniq_keys: np.ndarray) -> dict:
    vals = {}
    ulist = uniq_keys.tolist()
    for st in range(0, len(ulist), 5000):
        sub = ulist[st:st + 5000]
        qmarks = ",".join("?" for _ in sub)
        for k, v in con.execute(f"SELECT k, v FROM ocf WHERE k IN ({qmarks})", sub).fetchall():
            vals[int(k)] = float(v)
    return vals


def _compute_missing(con: sqlite3.Connection, missing_keys: list[int], batch_size: int = 2048, chunk_pairs: int = 25000) -> dict:
    if not missing_keys:
        return {}
    binp = _bin_pics()
    t0 = time.time()
    out_vals = {}
    env = os.environ.copy()
    env["PYTHONPATH"] = r"D:\WORK\siclink"
    env.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
    for c0 in range(0, len(missing_keys), chunk_pairs):
        sub_keys = missing_keys[c0:c0 + chunk_pairs]
        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            fin = f.name
        fout = fin.replace(".npz", "_out.npy")
        try:
            arr_k = np.array(sub_keys, dtype=np.int64)
            pi, gi = (arr_k // 2748).astype(np.int64), (arr_k % 2748).astype(np.int64)
            np.savez(fin, p=binp[pi], t=binp[gi])
            del pi, gi
            proc = subprocess.run(
                [sys.executable, "-B", "-c", _CLI_CODE, fin, fout, str(batch_size)],
                env=env, capture_output=True, text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"exact OCF subprocess failed: {proc.stderr[-1500:]}")
            sc = np.load(fout)
            chunk_vals = {int(k): float(v) for k, v in zip(sub_keys, sc.tolist())}
            out_vals.update(chunk_vals)
            for st in range(0, len(sub_keys), 10000):
                subk = sub_keys[st:st + 10000]
                con.executemany(
                    "INSERT OR REPLACE INTO ocf (k, v) VALUES (?, ?)",
                    [(int(k), chunk_vals[k]) for k in subk],
                )
                con.commit()
            print(f"  [pair_ocf] computed chunk {c0 + len(sub_keys)}/{len(missing_keys)} (elapsed {time.time() - t0:.1f}s)", flush=True)
        finally:
            for pth in (fin, fout):
                if os.path.exists(pth):
                    os.remove(pth)
    print(f"  [pair_ocf] computed total {len(missing_keys)} new exact OCF pairs in {time.time() - t0:.1f}s", flush=True)
    return out_vals


def score_many(pair_arrays: list[tuple[np.ndarray, np.ndarray]], batch_size: int = 2048) -> list[np.ndarray]:
    """Batch-score many (pred_idx, gt_idx) arrays with at most ONE subprocess cold start."""
    keys_list = [np.asarray(p, dtype=np.int64).ravel() * 2748 + np.asarray(g, dtype=np.int64).ravel() for p, g in pair_arrays]
    uniq_all = np.unique(np.concatenate(keys_list, 0)) if keys_list else np.array([], dtype=np.int64)
    con = _connect()
    try:
        vals = _lookup_missing(con, uniq_all)
        missing = [k for k in uniq_all.tolist() if k not in vals]
        if missing:
            vals.update(_compute_missing(con, missing, batch_size=batch_size))
    finally:
        con.close()
    results = []
    for keys in keys_list:
        results.append(np.array([vals[int(k)] for k in keys.tolist()], dtype=np.float64))
    return results


def score_pairs_exact(pred_idx: np.ndarray, gt_idx: np.ndarray, batch_size: int = 512) -> np.ndarray:
    return score_many([(pred_idx, gt_idx)], batch_size=batch_size)[0]
