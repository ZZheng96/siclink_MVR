"""Merge v3 Tasks 1-3 predictions with newly generated Task 4 PNGs into a 30,800-row Kaggle zip.

Uses the OFFICIAL new converter from kaggle_submission_adapter/convert_to_kaggle.py, then runs an
independent strict verification (row count, exact ID order matching template, byte-identical T1-T3
with v3, PNG format/size/mode/byte-size, sample_id alignment with session6 test npz files, and
pixel equality with source PNG files on disk).

Usage:
  python pack_and_verify_v4.py --task4-dir <dir_with_600_pngs> --out-dir <output_dir> --report <report.json> [--force]
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(r"D:\WORK\siclink")
COMP_FILES = REPO_ROOT / "data" / "siclink_competition_files"
DATA_ROOT = COMP_FILES / "siclink_chinese_character_decoding_dataset"
ADAPTER = COMP_FILES / "kaggle_submission_adapter" / "convert_to_kaggle.py"
TEMPLATE_CSV = COMP_FILES / "kaggle_submission_adapter" / "sample_submission.csv"
DEFAULT_V3_ZIP = REPO_ROOT / "test" / "90_submission" / "artifacts" / "independent_full_v3" / "kaggle_submission.zip"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task4-dir", type=Path, required=True, help="Directory containing test_task4_pic0.png..test_task4_pic599.png (flat or under task4/).")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "test" / "90_submission" / "artifacts" / "independent_full_v4_t4")
    ap.add_argument("--prev-zip", type=Path, default=DEFAULT_V3_ZIP)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    task4_dir = args.task4_dir.resolve()
    png_root = task4_dir / "task4" if (task4_dir / "task4").is_dir() else task4_dir
    assert png_root.is_dir(), f"Task4 PNG dir not found: {png_root}"
    png_files = sorted(png_root.glob("test_task4_pic*.png"), key=lambda p: int(p.stem.replace("test_task4_pic", "")))
    assert len(png_files) == 600, f"Expected 600 task4 PNGs, found {len(png_files)}"
    assert [p.stem for p in png_files] == [f"test_task4_pic{i}" for i in range(600)]

    # Verify raw session6 sample_ids -> index mapping (m1 pic0..299, m2 pic300..599)
    for mouse, lo, hi in [("mice1", 0, 300), ("mice2", 300, 600)]:
        with np.load(DATA_ROOT / "test" / "task4" / mouse / "session6.npz", allow_pickle=False) as z:
            sids = [str(s) for s in z["sample_ids"]]
        assert sids == [f"test_task4_pic{i}" for i in range(lo, hi)], f"{mouse} sample_ids mismatch!"

    # Source PNG independent checks + sha256 manifest
    src_sha = {}
    for p in png_files:
        b = p.read_bytes()
        assert len(b) <= 65536, f"PNG too large: {p} ({len(b)})"
        with Image.open(io.BytesIO(b)) as im:
            assert im.format == "PNG" and im.mode == "L" and im.size == (64, 64), f"Bad PNG format: {p}"
            arr = np.asarray(im)
        assert arr.shape == (64, 64) and arr.dtype == np.uint8
        assert arr.min() < arr.max(), f"Constant (all-black or all-white) prediction: {p}"
        src_sha[p.stem] = sha256_bytes(b)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = args.out_dir / "kaggle_submission.zip"
    if out_zip.exists():
        if not args.force:
            raise FileExistsError(f"{out_zip} already exists (pass --force to overwrite).")
        out_zip.unlink()

    # 1) Official converter pre-check on prev zip
    r1 = subprocess.run(
        [sys.executable, "-B", str(ADAPTER), "--check", str(args.prev_zip), "--allow-legacy-30200"],
        capture_output=True, text=True,
    )
    assert r1.returncode == 0, f"prev --check failed: {r1.stdout}\n{r1.stderr}"
    print("[official] prev check OK:", (r1.stdout + r1.stderr).strip()[:300], flush=True)

    # 2) Official merge
    r2 = subprocess.run(
        [sys.executable, "-B", str(ADAPTER), "--merge-prev", str(args.prev_zip), "--task4", str(task4_dir), str(out_zip)] + (["--force"] if args.force else []),
        capture_output=True, text=True,
    )
    assert r2.returncode == 0, f"merge failed: {r2.stdout}\n{r2.stderr}"
    print("[official] merge OK:", (r2.stdout + r2.stderr).strip()[:300], flush=True)

    # 3) Official final --check (30,800 rows strict, NO legacy flag)
    r3 = subprocess.run(
        [sys.executable, "-B", str(ADAPTER), "--check", str(out_zip)],
        capture_output=True, text=True,
    )
    assert r3.returncode == 0, f"final --check failed: {r3.stdout}\n{r3.stderr}"
    print("[official] final --check OK:", (r3.stdout + r3.stderr).strip()[:300], flush=True)

    # 4) Independent strict verification
    with zipfile.ZipFile(out_zip) as z:
        assert z.namelist() == ["submission.csv"], f"Unexpected zip entries: {z.namelist()}"
        raw_csv = z.read("submission.csv")

    template_rows = list(csv.DictReader(io.StringIO(TEMPLATE_CSV.read_text(encoding="utf-8-sig"))))
    template_ids = [r["sample_id"] for r in template_rows]
    assert len(template_ids) == 30800 and len(set(template_ids)) == 30800

    text = raw_csv.decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    assert reader.fieldnames == ["sample_id", "prediction"], f"Bad header: {reader.fieldnames}"
    rows = list(reader)
    assert len(rows) == 30800, f"Row count {len(rows)} != 30800"
    out_ids = [r["sample_id"] for r in rows]
    assert out_ids == template_ids, "Output sample_id sequence does not match template exactly!"
    assert set(out_ids) == set(template_ids)

    # Compare T1-T3 base64 strings with prev zip
    with zipfile.ZipFile(args.prev_zip) as zp:
        prev_rows = list(csv.DictReader(io.StringIO(zp.read("submission.csv").decode("utf-8"))))
    prev_by_id = {r["sample_id"]: r["prediction"] for r in prev_rows}
    t13_count = 0
    t4_checked = 0
    for r in rows[:30200]:
        sid = r["sample_id"]
        assert r["prediction"] == prev_by_id[sid], f"T1-T3 base64 differs from v3 at {sid}"
        t13_count += 1
    assert t13_count == 30200

    for i in range(30200, 30800):
        r = rows[i]
        sid = r["sample_id"]
        b = base64.b64decode(r["prediction"])
        assert len(b) <= 65536
        assert b == Path(png_root / f"{sid}.png").read_bytes(), f"Zip PNG bytes != source PNG for {sid}"
        with Image.open(io.BytesIO(b)) as im:
            assert im.format == "PNG" and im.mode == "L" and im.size == (64, 64)
            arr = np.asarray(im)
        assert arr.min() < arr.max()
        t4_checked += 1
    assert t4_checked == 600

    zip_sha = sha256_file(out_zip)
    report_path = args.report or (args.out_dir / "report.json")
    existing = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    existing.update({
        "independent": True,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(DATA_ROOT),
        "converter": str(ADAPTER),
        "template_csv_sha256": sha256_file(TEMPLATE_CSV),
        "prev_zip": str(args.prev_zip),
        "prev_zip_sha256": sha256_file(args.prev_zip),
        "t13_source": "independent_full_v3 byte-identical base64 (30,200 rows)",
        "t4_png_dir": str(png_root),
        "t4_count": 600,
        "output_zip": str(out_zip),
        "output_zip_sha256": zip_sha,
        "output_zip_bytes": out_zip.stat().st_size,
        "total_rows": 30800,
        "independent_checks_passed": True,
        "t4_source_png_sha256_first10": [src_sha[f"test_task4_pic{i}"] for i in range(10)],
    })
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL INDEPENDENT CHECKS PASSED! {out_zip} ({out_zip.stat().st_size} bytes), sha256={zip_sha}", flush=True)


if __name__ == "__main__":
    main()
