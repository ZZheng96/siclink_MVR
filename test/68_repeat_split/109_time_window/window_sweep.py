"""实验109：诚实的留一块时间窗扫描。

与实验107 的 diagnose.py 不同：mean/scale 只由 3 个拟合块估计，留出块
不参与任何拟合。特征为窗内按 unit 求和的 sqrt 计数。
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "108_m2_session_aligned_codebook"))

import common as exp108_common

WINDOWS = {
    "0-250": (0, 50),
    "50-250": (10, 50),
    "100-250": (20, 50),
    "150-250": (30, 50),
    "100-200": (20, 40),
    "50-150": (10, 30),
    "125-250": (25, 50),
    "75-250": (15, 50),
}
K = 2748
SESSIONS = 4
BLOCKS_PER_SESSION = 4
BASE_BINS = 50


def window_counts(counts, block, start, stop):
    x = np.asarray(counts[block], dtype=np.float32)
    units = x.shape[-1] // BASE_BINS
    x = x.reshape(K, units, BASE_BINS)[:, :, start:stop].sum(axis=-1)
    return np.sqrt(x)


def stats(items):
    n = len(items) * items[0].shape[0]
    center = sum(x.sum(axis=0, dtype=np.float64) for x in items) / n
    mean = center.astype(np.float32)
    variance = sum(np.square(x - center).sum(axis=0) for x in items) / n
    scale = np.maximum(np.sqrt(variance).astype(np.float32), 1e-6)
    return mean, scale


def normalize(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)


def evaluate_window(counts, mouse, name, start, stop, sessions):
    report = {"mouse": mouse, "window_ms": name, "sessions": {}}
    for session in sessions:
        blocks = list(range(session * BLOCKS_PER_SESSION, (session + 1) * BLOCKS_PER_SESSION))
        raw = [window_counts(counts, b, start, stop) for b in blocks]
        top1 = []
        for held in range(len(blocks)):
            fit = [raw[i] for i in range(len(blocks)) if i != held]
            mean, scale = stats(fit)
            fit_norm = [normalize((x - mean) / scale) for x in fit]
            centroid = normalize(np.mean(np.stack(fit_norm), axis=0).astype(np.float32))
            query = normalize((raw[held] - mean) / scale)
            scores = query @ centroid.T
            top1.append(float((scores.argmax(axis=1) == np.arange(K)).mean()))
        report["sessions"][f"s{session + 1}"] = {
            "top1": [round(v, 6) for v in top1],
            "mean": round(float(np.mean(top1)), 6),
        }
        del raw
    report["mean"] = round(float(np.mean([v["mean"] for v in report["sessions"].values()])), 6)
    return report


def main():
    selected = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    results = {}
    for mouse in ("mice1", "mice2"):
        counts, _ = exp108_common.load_mouse(mouse)
        sessions = list(range(SESSIONS)) if selected is None else [int(s) for s in selected]
        results[mouse] = {}
        for name, (start, stop) in WINDOWS.items():
            entry = evaluate_window(counts, mouse, name, start, stop, sessions)
            results[mouse][name] = entry
            print(mouse, name, entry["mean"],
                  {k: v["mean"] for k, v in entry["sessions"].items()}, flush=True)
        del counts
    out = {"protocol_sha256": __import__("hashlib").sha256(
        (HERE / "preregistration.json").read_bytes()).hexdigest(), "results": results}
    (HERE / "RESULTS.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    print("wrote", HERE / "RESULTS.json")


if __name__ == "__main__":
    main()
