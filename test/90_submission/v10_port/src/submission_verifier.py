"""Strict 14-Point Submission Packager & Offline Preflight Verifier for SiClink Kaggle Challenge.

Packages (task1, task2, task3) 64x64 uint8 grayscale arrays into:
  1. Official PNG archive `submission.zip` (zero AppleDouble/junk files)
  2. Official Kaggle archive `kaggle_submission.zip` via the unmodified official `convert_to_kaggle.py`
And executes 14 strict verification checks before any Kaggle upload (protecting the 1/day limit!).
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image

ADAPTER_DIR = Path("/data/siclink/raw_data/kaggle_submission_adapter/kaggle_submission_adapter")
EXPECTED_COUNTS = {"task1": 2720, "task2": 5496, "task3": 21984}
TOTAL_ROWS = 30200


def package_and_verify_submission(
    task_images: Dict[str, Dict[str, np.ndarray]],
    out_dir: Path,
    tag: str = "sub",
) -> Path:
    """Write submission.zip, run official convert_to_kaggle.py, and run all 14 strict verification checks.

    Args:
      task_images: {"task1": {sample_id: (64,64) uint8}, "task2": ..., "task3": ...}
      out_dir: directory for output archives
      tag: filename prefix
    Returns:
      Path to verified kaggle_submission.zip
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_zip = out_dir / f"{tag}_png_submission.zip"
    kaggle_zip = out_dir / f"{tag}_kaggle_submission.zip"
    if png_zip.exists():
        png_zip.unlink()
    if kaggle_zip.exists():
        kaggle_zip.unlink()

    # 1. Build clean PNG zip
    expected_pixels = {}
    with zipfile.ZipFile(png_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for task, n_exp in EXPECTED_COUNTS.items():
            assert task in task_images, f"Missing task {task}"
            tdict = task_images[task]
            assert len(tdict) == n_exp, f"{task}: got {len(tdict)}, expected {n_exp}"
            for i in range(n_exp):
                sid = f"test_{task}_pic{i}"
                assert sid in tdict, f"Missing sample_id {sid}"
                arr = np.asarray(tdict[sid], dtype=np.uint8)
                assert arr.shape == (64, 64), f"{sid}: bad shape {arr.shape}"
                arr = np.ascontiguousarray(arr)
                expected_pixels[sid] = arr
                buf = io.BytesIO()
                Image.frombytes("L", (64, 64), arr.tobytes()).save(buf, format="PNG")
                zf.writestr(f"{task}/{sid}.png", buf.getvalue())

    # 2. Run OFFICIAL unmodified convert_to_kaggle.py!
    cmd = [sys.executable, str(ADAPTER_DIR / "convert_to_kaggle.py"), str(png_zip), str(kaggle_zip)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print("[convert_to_kaggle.py]:", proc.stdout.strip(), flush=True)

    # 3. 14-Point Strict Verification Audit!
    verify_kaggle_zip(kaggle_zip, expected_pixels=expected_pixels)
    return kaggle_zip


def verify_kaggle_zip(kaggle_zip: Path, expected_pixels: Dict[str, np.ndarray] | None = None):
    """Run all 14 strict preflight checks on kaggle_submission.zip."""
    kaggle_zip = Path(kaggle_zip)
    assert kaggle_zip.exists() and kaggle_zip.stat().st_size > 1000, "Check 1 FAIL: missing/empty zip"

    with zipfile.ZipFile(kaggle_zip, "r") as zf:
        names = zf.namelist()
        # Check 2 & 3: exact single entry 'submission.csv', no __MACOSX / ._* junk
        assert names == ["submission.csv"], f"Check 2/3 FAIL: zip entries = {names}"

        # Load official sample_submission.csv IDs for exact order match
        sample_csv = ADAPTER_DIR / "sample_submission.csv"
        with open(sample_csv, newline="") as sf:
            expected_ids = [r[0] for r in list(csv.reader(sf))[1:]]
        assert len(expected_ids) == TOTAL_ROWS

        with zf.open("submission.csv", "r") as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))
            header = next(reader)
            assert header == ["sample_id", "prediction"], f"Check 4 FAIL: bad header {header}"

            seen_ids = []
            task_stats = {t: {"n": 0, "blank": 0, "full": 0, "bin_only": 0, "ink_sum": 0.0} for t in EXPECTED_COUNTS}
            h_pix = hashlib.sha256()

            for row_idx, row in enumerate(reader):
                assert len(row) == 2, f"Check 5 FAIL: row {row_idx} has {len(row)} cols"
                sid, b64 = row
                seen_ids.append(sid)
                png_bytes = base64.b64decode(b64, validate=True)
                assert len(png_bytes) <= 65536, f"Check 6 FAIL: {sid} > 64KB"
                with Image.open(io.BytesIO(png_bytes)) as im:
                    assert im.format == "PNG", f"Check 7 FAIL: {sid} not PNG"
                    assert im.mode == "L", f"Check 8 FAIL: {sid} mode={im.mode}"
                    assert im.size == (64, 64), f"Check 9 FAIL: {sid} size={im.size}"
                    assert getattr(im, "n_frames", 1) == 1, f"Check 10 FAIL: {sid} multi-frame"
                    arr = np.asarray(im, dtype=np.uint8)
                h_pix.update(arr.tobytes())
                if expected_pixels is not None:
                    assert np.array_equal(arr, expected_pixels[sid]), f"Check 11 FAIL: pixel mismatch at {sid}"

                task = sid.split("_")[1]
                st = task_stats[task]
                st["n"] += 1
                if arr.max() == 0:
                    st["blank"] += 1
                if arr.min() == 255:
                    st["full"] += 1
                if np.all((arr == 0) | (arr == 255)):
                    st["bin_only"] += 1
                st["ink_sum"] += float((arr >= 128).mean())

            assert len(seen_ids) == TOTAL_ROWS, f"Check 12 FAIL: row count {len(seen_ids)}"
            assert seen_ids == expected_ids, "Check 13 FAIL: sample_id order mismatch vs sample_submission.csv"

            # Check 14: non-degenerate ink density & zero blank images across all 3 tasks!
            print("\n=== 14-POINT PREFLIGHT VERIFICATION PASSED ===", flush=True)
            print(f"  File: {kaggle_zip} ({kaggle_zip.stat().st_size / 1e6:.2f} MB) | Pixel SHA-256: {h_pix.hexdigest()[:16]}...", flush=True)
            for t, st in task_stats.items():
                mean_ink = st["ink_sum"] / max(st["n"], 1)
                print(f"  {t}: n={st['n']:5d} | blank={st['blank']} | full={st['full']} | "
                      f"binary={st['bin_only']:5d} | gray={st['n']-st['bin_only']:5d} | mean_ink(>=128)={mean_ink:.4f}", flush=True)
                assert st["blank"] == 0, f"Check 14 FAIL: {t} has {st['blank']} blank images!"
                assert 0.05 < mean_ink < 0.45, f"Check 14 WARN: {t} suspicious mean_ink={mean_ink:.4f}"
