"""Disk-cached exact official OCF lookup for (pred_idx, target_idx) pairs over train glyphs.

Reads existing pair_ocf SQLite cache read-only; computes missing pairs ONLY inside gpu_session()
in small time-bounded blocks, storing results in our own extra SQLite cache.
"""
from __future__ import annotations

import sqlite3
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

PICS_PATH = REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset" / "train" / "pictures.npz"
RO_DB = Path(r"D:\data\siclink\work\cache\ocf_pair_cache.db")
EXTRA_DB = Path(r"E:\siclink_work\ocf_extra_exact_cache.db")

_BANK = None


def _bank() -> np.ndarray:
    global _BANK
    if _BANK is None:
        with np.load(PICS_PATH, allow_pickle=False) as z:
            _BANK = (z["images"] >= 128).astype(np.float32)
    return _BANK


def _connect_extra() -> sqlite3.Connection:
    con = sqlite3.connect(str(EXTRA_DB), timeout=120.0)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("CREATE TABLE IF NOT EXISTS ocf (k INTEGER PRIMARY KEY, v REAL NOT NULL)")
    con.commit()
    return con


def _lookup_db(con: sqlite3.Connection, keys: list[int]) -> dict[int, float]:
    vals = {}
    for st in range(0, len(keys), 5000):
        sub = keys[st:st + 5000]
        qm = ",".join("?" for _ in sub)
        for k, v in con.execute(f"SELECT k, v FROM ocf WHERE k IN ({qm})", sub).fetchall():
            vals[int(k)] = float(v)
    return vals


def get_scores(p_idx: np.ndarray, t_idx: np.ndarray, block_pairs: int = 4096, batch_size: int = 512) -> np.ndarray:
    p = np.asarray(p_idx, dtype=np.int64).ravel()
    t = np.asarray(t_idx, dtype=np.int64).ravel()
    assert p.shape == t.shape
    G = 2748
    keys = (p * G + t).tolist()
    uniq = sorted(set(keys))
    vals = _lookup_db(_connect_extra(), uniq)
    missing1 = [k for k in uniq if k not in vals]
    if missing1 and RO_DB.exists():
        ro = sqlite3.connect(f"file:{RO_DB}?mode=ro", uri=True, timeout=60.0)
        try:
            vals.update(_lookup_db(ro, missing1))
        finally:
            ro.close()
    missing = [k for k in uniq if k not in vals]
    if missing:
        bank = _bank()
        con = _connect_extra()
        t0 = time.time()
        try:
            for st in range(0, len(missing), block_pairs):
                sub = missing[st:st + block_pairs]
                arr_k = np.array(sub, dtype=np.int64)
                pi, ti = arr_k // G, arr_k % G
                out = np.empty(len(sub), dtype=np.float64)
                with gpu_session(poll_s=0.15, verbose=False):
                    import torch
                    torch.cuda.empty_cache()
                    ts = time.time()
                    for b0 in range(0, len(sub), batch_size):
                        b1 = min(b0 + batch_size, len(sub))
                        out[b0:b1] = score(bank[pi[b0:b1]], bank[ti[b0:b1]], device="cuda:0", batch_size=b1 - b0)
                    torch.cuda.empty_cache()
                for k, v in zip(sub, out.tolist()):
                    vals[int(k)] = float(v)
                con.executemany("INSERT OR REPLACE INTO ocf (k, v) VALUES (?, ?)", [(int(k), float(v)) for k, v in zip(sub, out.tolist())])
                con.commit()
                if st % (block_pairs * 4) == 0 or st + block_pairs >= len(missing):
                    print(f"  [exact_cache] {min(st + block_pairs, len(missing))}/{len(missing)} new pairs; last block {time.time()-ts:.1f}s; total {time.time()-t0:.0f}s", flush=True)
        finally:
            con.close()
    arr_v = np.array([vals[k] for k in keys], dtype=np.float64)
    return arr_v.reshape(np.asarray(p_idx).shape)
