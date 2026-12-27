"""Package Kaggle submission zip for Tasks 1-4 with strict sample_id alignment and official verification.

CPU-only. Defaults to reusing independent_full_v4_open predictions for any task not overridden.
Overrides are provided as .npz files containing:
  sample_ids: array of strings (any order; mapped strictly by string to template sample_id)
  images: uint8 array (N, 64, 64) or binary 0/1 -> threshold >=128 for binary glyphs (or pass raw uint8 if --no-bin-tX).

Writes <out-dir>/kaggle_submission.zip with single entry submission.csv in exact template order, runs official
convert_to_kaggle.py --check, and performs independent byte-level verification.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(r"D:\WORK\siclink")
COMP_FILES = REPO / "data" / "siclink_competition_files"
ADAPTER = COMP_FILES / "kaggle_submission_adapter" / "convert_to_kaggle.py"
TEMPLATE = COMP_FILES / "kaggle_submission_adapter" / "sample_submission.csv"
DEFAULT_PREV = REPO / "test" / "90_submission" / "artifacts" / "independent_full_v4_open" / "kaggle_submission.zip"


def png_b64_of_glyph(arr: np.ndarray, binary: bool = True) -> str:
    a = np.asarray(arr)
    assert a.shape == (64, 64), f"Bad glyph shape {a.shape}"
    if binary:
        b = ((a >= 128).astype(np.uint8)) * 255
    else:
        b = np.clip(np.round(a), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(b, mode="L").save(buf, format="PNG")
    raw = buf.getvalue()
    assert len(raw) <= 65536, f"PNG too large: {len(raw)}"
    return base64.b64encode(raw).decode("ascii")


def load_override(npz_path: Path, binary: bool = True) -> dict:
    z = np.load(npz_path, allow_pickle=False)
    sids = [str(s) for s in z["sample_ids"]]
    imgs = z["images"]
    assert len(sids) == len(imgs), f"Length mismatch in {npz_path}"
    out = {}
    for sid, im in zip(sids, imgs):
        assert sid not in out, f"Duplicate sample_id {sid} in {npz_path}"
        out[sid] = png_b64_of_glyph(im, binary=binary)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prev-zip", type=Path, default=DEFAULT_PREV)
    ap.add_argument("--t1-npz", type=Path, default=None)
    ap.add_argument("--t2-npz", type=Path, default=None)
    ap.add_argument("--t3-npz", type=Path, default=None)
    ap.add_argument("--t4-npz", type=Path, default=None)
    ap.add_argument("--t4-png-dir", type=Path, default=None, help="Optional dir with test_task4_pic0..599.png files")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    template_ids = [r["sample_id"] for r in csv.DictReader(io.StringIO(TEMPLATE.read_text(encoding="utf-8-sig")))]
    assert len(template_ids) == 30800 and len(set(template_ids)) == 30800

    with zipfile.ZipFile(args.prev_zip) as z:
        prev_rows = list(csv.DictReader(io.StringIO(z.read("submission.csv").decode("utf-8"))))
    prev_by_id = {r["sample_id"]: r["prediction"] for r in prev_rows}
    assert set(prev_by_id.keys()) == set(template_ids)

    overrides = {}
    if args.t1_npz:
        overrides.update(load_override(args.t1_npz, binary=True))
    if args.t2_npz:
        overrides.update(load_override(args.t2_npz, binary=True))
    if args.t3_npz:
        overrides.update(load_override(args.t3_npz, binary=True))
    if args.t4_npz:
        overrides.update(load_override(args.t4_npz, binary=False))
    if args.t4_png_dir:
        for p in args.t4_png_dir.glob("test_task4_pic*.png"):
            overrides[p.stem] = base64.b64encode(p.read_bytes()).decode("ascii")

    # Validate every override key is a valid template sample_id and task-appropriate
    tset = set(template_ids)
    for k in overrides:
        assert k in tset, f"Override sample_id {k} not in template!"
    if args.t2_npz:
        z2 = np.load(args.t2_npz)
        for sid in z2["sample_ids"]:
            assert str(sid).startswith("test_task2_pic"), f"Non-T2 id in T2 override: {sid}"
    if args.t3_npz:
        z3 = np.load(args.t3_npz)
        assert len(z3["sample_ids"]) == 21984, f"T3 override must have all 21,984 sample_ids, got {len(z3['sample_ids'])}"

    out_rows = []
    for sid in template_ids:
        pred = overrides.get(sid, prev_by_id[sid])
        out_rows.append((sid, pred))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = args.out_dir / "kaggle_submission.zip"
    if out_zip.exists():
        if not args.force:
            raise FileExistsError(f"{out_zip} exists (pass --force)")
        out_zip.unlink()

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        csv_text = "sample_id,prediction\n" + "".join(f"{sid},{b64}\n" for sid, b64 in out_rows)
        z.writestr("submission.csv", csv_text.encode("utf-8"))

    # Official --check
    env = os.environ.copy()
    r = subprocess.run([sys.executable, "-B", str(ADAPTER), "--check", str(out_zip)], capture_output=True, text=True, env=env)
    print("[official --check] rc=", r.returncode, (r.stdout + r.stderr).strip()[:500], flush=True)
    assert r.returncode == 0, f"Official check failed:\n{r.stdout}\n{r.stderr}"

    # Independent byte-level verification
    with zipfile.ZipFile(out_zip) as z:
        assert z.namelist() == ["submission.csv"]
        raw = z.read("submission.csv")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    assert reader.fieldnames == ["sample_id", "prediction"]
    rows = list(reader)
    assert len(rows) == 30800 and [r["sample_id"] for r in rows] == template_ids

    # Check T4 unchanged byte-identical with prev when not overridden
    for i in range(30200, 30800):
        sid = rows[i]["sample_id"]
        assert sid.startswith("test_task4_pic")
        if sid not in overrides:
            assert rows[i]["prediction"] == prev_by_id[sid], f"T4 changed unexpectedly at {sid}"

    # Check PNG validity on a sample across all tasks
    checked = 0
    for r in (rows[:100] + rows[2720:2800] + rows[8200:8300] + rows[30200:30250]):
        b = base64.b64decode(r["prediction"])
        with Image.open(io.BytesIO(b)) as im:
            assert im.format == "PNG" and im.size == (64, 64)
            arr = np.asarray(im)
        assert arr.min() < arr.max()
        checked += 1

    sha = hashlib.sha256(out_zip.read_bytes()).hexdigest()
    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "out_zip": str(out_zip),
        "sha256": sha,
        "bytes": out_zip.stat().st_size,
        "prev_zip": str(args.prev_zip),
        "overrides": {
            "t1_npz": str(args.t1_npz) if args.t1_npz else None,
            "t2_npz": str(args.t2_npz) if args.t2_npz else None,
            "t3_npz": str(args.t3_npz) if args.t3_npz else None,
            "t4_npz": str(args.t4_npz) if args.t4_npz else None,
            "t4_png_dir": str(args.t4_png_dir) if args.t4_png_dir else None,
            "n_override_ids": len(overrides),
        },
        "official_check_passed": True,
        "independent_checks_passed": True,
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PACKED & VERIFIED OK: {out_zip} ({out_zip.stat().st_size} bytes) sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
