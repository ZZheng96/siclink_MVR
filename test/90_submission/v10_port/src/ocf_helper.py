"""Isolated exact official OCF scoring helper (avoids src package collision)."""
import os
import subprocess
import sys
import tempfile
import numpy as np


def exact_ocf(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float32)
    target = (np.asarray(target) >= 0.5).astype(np.float32)
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        fin = f.name
    fout = fin.replace(".npz", "_out.npy")
    try:
        np.savez(fin, pred=pred, target=target)
        env = os.environ.copy()
        env["PYTHONPATH"] = r"D:\WORK\siclink"
        proc = subprocess.run(
            [sys.executable, "-B", r"D:\WORK\siclink\test\90_submission\exact_ocf_cli.py", fin, fout],
            env=env, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"exact_ocf_cli failed ({proc.returncode}): STDOUT={proc.stdout[-800:]} STDERR={proc.stderr[-1500:]}")
        return np.load(fout)
    finally:
        for p in (fin, fout):
            if os.path.exists(p):
                os.remove(p)
