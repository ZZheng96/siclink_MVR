"""Monotonic Single-Task Archive Initializer & Staggered Submission Packager (`prod_package_staggered.py`).

Protocol (No Private LB + Additive `(S1 + S2 + S3) / 3`):
  - Maintains `/data/siclink/work/best_tasks/` with verbatim best live predictions
    `best_preds_task{1,2,3}.npz` and `manifest.json` (SHA-256 hashes, live LB, Kaggle ref).
  - Swaps ONLY explicitly requested task(s) (`--task1`, `--task2`, `--task3`), asserts 100.00% exact
    pixel identity (`np.array_equal`) on ALL untouched tasks against `best_preds_task{k}.npz`,
    logs exact PNG agreement vs `best_tasks` (and v4 if present), packages via unmodified official
    `convert_to_kaggle.py`, and executes all 14 strict preflight checks.
  - Supports `--init-from-v5` to initialize `best_tasks/` verbatim from live v5 (`60.51165`, `ref=60000596`)
    and `--promote-task {1,2,3}` to monotonically promote a task after confirmed positive LB!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from prod_common import PROD_DIR
from stn_v5 import PROD_V5_DIR
from submission_verifier import EXPECTED_COUNTS, package_and_verify_submission

WORK_DIR = Path("/data/siclink/work")
BEST_TASKS_DIR = WORK_DIR / "best_tasks"
SUB_DIR = Path("/data/siclink/submissions")

TASKS = ("task1", "task2", "task3")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_images(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).hexdigest()


def load_task_npz(path: Path, task: str) -> np.ndarray:
    arr = np.load(path, allow_pickle=False)["images"]
    n_exp = EXPECTED_COUNTS[task]
    assert arr.shape == (n_exp, 64, 64), f"{task} ({path}): bad shape {arr.shape}, expected {(n_exp, 64, 64)}"
    assert arr.dtype == np.uint8, f"{task} ({path}): bad dtype {arr.dtype}, expected uint8"
    return np.ascontiguousarray(arr)


def init_best_tasks_from_v5(force: bool = False) -> None:
    BEST_TASKS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_p = BEST_TASKS_DIR / "manifest.json"
    if manifest_p.exists() and not force:
        print(f"[SKIP] {manifest_p} already exists (use --force to overwrite).", flush=True)
        return

    h_combined = hashlib.sha256()
    tasks_meta: Dict[str, dict] = {}
    for t in TASKS:
        src = PROD_V5_DIR / f"preds_{t}.npz"
        dst = BEST_TASKS_DIR / f"best_preds_{t}.npz"
        assert src.exists(), f"Missing v5 baseline file: {src}"
        shutil.copy2(src, dst)
        arr = load_task_npz(dst, t)
        h_combined.update(arr.tobytes())
        tasks_meta[t] = {
            "source": str(src),
            "file": dst.name,
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "file_sha256": sha256_file(dst),
            "pixel_sha256": sha256_images(arr),
            "live_lb_ref": "60000596",
            "version": "v5",
        }

    comb_sha = h_combined.hexdigest()
    assert comb_sha.startswith("e389e077f1a5dd75"), f"Unexpected v5 combined pixel SHA-256: {comb_sha}"

    manifest = {
        "initialized_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "live_lb": 60.51165,
        "live_lb_ref": "60000596",
        "combined_pixel_sha256": comb_sha,
        "tasks": tasks_meta,
        "history": [
            {
                "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "action": "init_from_v5",
                "live_lb": 60.51165,
                "ref": "60000596",
                "combined_pixel_sha256": comb_sha,
            }
        ],
    }
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[INIT] Initialized {BEST_TASKS_DIR} verbatim from live v5 (LB=60.51165, ref=60000596).", flush=True)
    print(f"       Combined Pixel SHA-256: {comb_sha}", flush=True)


def promote_task(task: str, src_path: Path, new_lb: float, ref: str, note: str = "") -> None:
    manifest_p = BEST_TASKS_DIR / "manifest.json"
    assert manifest_p.exists(), f"Missing {manifest_p}; run --init-from-v5 first."
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    old_lb = float(manifest["live_lb"])
    assert new_lb > old_lb, f"Refusing non-monotonic promotion: new_lb={new_lb:.5f} <= old_lb={old_lb:.5f}"

    arr_new = load_task_npz(src_path, task)
    dst = BEST_TASKS_DIR / f"best_preds_{task}.npz"
    if src_path.resolve() == dst.resolve():
        raise ValueError(f"Refusing in-place promotion: --from-npz resolves to {dst} itself.")
    new_pix_sha = sha256_images(arr_new)
    if new_pix_sha == manifest["tasks"][task]["pixel_sha256"]:
        raise ValueError(f"Refusing no-op promotion: {src_path} is already pixel-identical to best_preds_{task}.npz.")
    backup = BEST_TASKS_DIR / f"prev_{task}_lb{old_lb:.5f}.npz"
    if dst.exists():
        shutil.copy2(dst, backup)
    shutil.copy2(src_path, dst)

    h_combined = hashlib.sha256()
    for t in TASKS:
        h_combined.update(load_task_npz(BEST_TASKS_DIR / f"best_preds_{t}.npz", t).tobytes())
    comb_sha = h_combined.hexdigest()

    delta_lb = new_lb - old_lb
    delta_task = 3.0 * delta_lb
    manifest["live_lb"] = new_lb
    manifest["live_lb_ref"] = ref
    manifest["combined_pixel_sha256"] = comb_sha
    manifest["tasks"][task] = {
        "source": str(src_path),
        "file": dst.name,
        "shape": list(arr_new.shape),
        "dtype": str(arr_new.dtype),
        "file_sha256": sha256_file(dst),
        "pixel_sha256": sha256_images(arr_new),
        "live_lb_ref": ref,
        "version": note or f"promoted_{ref}",
    }
    manifest["history"].append({
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "action": f"promote_{task}",
        "source": str(src_path),
        "old_lb": old_lb,
        "new_lb": new_lb,
        "delta_lb": round(delta_lb, 5),
        "implied_delta_task": round(delta_task, 5),
        "ref": ref,
        "note": note,
        "combined_pixel_sha256": comb_sha,
    })
    manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[PROMOTED] {task} <- {src_path} | LB {old_lb:.5f} -> {new_lb:.5f} (dLB={delta_lb:+.5f}, dS_{task[-1]}={delta_task:+.5f})", flush=True)


def verify_best_tasks_integrity() -> dict:
    manifest_p = BEST_TASKS_DIR / "manifest.json"
    assert manifest_p.exists(), f"Missing {manifest_p}; run --init-from-v5 first."
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    h_comb = hashlib.sha256()
    for t in TASKS:
        p = BEST_TASKS_DIR / f"best_preds_{t}.npz"
        assert p.exists(), f"Missing {p}"
        arr = load_task_npz(p, t)
        assert sha256_images(arr) == manifest["tasks"][t]["pixel_sha256"], f"Pixel SHA mismatch on {p}!"
        assert sha256_file(p) == manifest["tasks"][t]["file_sha256"], f"File SHA mismatch on {p}!"
        h_comb.update(arr.tobytes())
    assert h_comb.hexdigest() == manifest["combined_pixel_sha256"], "Combined pixel SHA mismatch in manifest!"
    return manifest


def package_staggered(
    tag: str,
    task1_path: Optional[Path] = None,
    task2_path: Optional[Path] = None,
    task3_path: Optional[Path] = None,
    out_dir: Path = SUB_DIR,
    allow_gray: bool = True,
) -> Path:
    manifest = verify_best_tasks_integrity()
    overrides = {"task1": task1_path, "task2": task2_path, "task3": task3_path}
    swapped = [t for t, p in overrides.items() if p is not None]
    untouched = [t for t, p in overrides.items() if p is None]

    print("=" * 100, flush=True)
    print(f"STAGGERED PACKAGER | tag={tag}", flush=True)
    print(f"  Base archive : {BEST_TASKS_DIR} (live LB={manifest['live_lb']:.5f}, ref={manifest['live_lb_ref']})", flush=True)
    print(f"  Swapped tasks: {swapped if swapped else ['NONE (verbatim baseline)']}", flush=True)
    print(f"  Locked tasks : {untouched}", flush=True)
    print("=" * 100, flush=True)

    loaded: Dict[str, np.ndarray] = {}
    for t in TASKS:
        base_arr = load_task_npz(BEST_TASKS_DIR / f"best_preds_{t}.npz", t)
        if overrides[t] is None:
            arr = base_arr
            # Strict 100.00% exact pixel-identity assertion on every untouched task against manifest
            assert sha256_images(arr) == manifest["tasks"][t]["pixel_sha256"], f"FATAL: untouched {t} SHA mismatch!"
            print(f"  [LOCKED 100.00% EXACT] {t}: pixel_sha={sha256_images(arr)[:16]}... == best_tasks/{t}", flush=True)
        else:
            arr = load_task_npz(overrides[t], t)
            agree_base = float(np.all(arr == base_arr, axis=(1, 2)).mean() * 100.0)
            n_match = int(np.all(arr == base_arr, axis=(1, 2)).sum())
            n_gray = int((~np.all((arr == 0) | (arr == 255), axis=(1, 2))).sum())
            if not allow_gray:
                assert n_gray == 0, f"Grayscale images disallowed but {t} has {n_gray} grayscale rows!"
            print(
                f"  [SWAPPED] {t} <- {overrides[t]} | exact match vs best_tasks={agree_base:.2f}% "
                f"({n_match}/{len(arr)}) | gray_rows={n_gray} | pixel_sha={sha256_images(arr)[:16]}...",
                flush=True,
            )
        # Optional reference diff vs v4 (prod_v1)
        v4_p = PROD_DIR / f"preds_{t}.npz"
        if v4_p.exists():
            v4 = np.load(v4_p, allow_pickle=False)["images"]
            agree_v4 = float(np.all(arr == v4, axis=(1, 2)).mean() * 100.0)
            print(f"            (ref diff vs v4: exact PNG match = {agree_v4:.2f}%)", flush=True)
        loaded[t] = arr

    task_images = {
        t: {f"test_{t}_pic{i}": loaded[t][i] for i in range(EXPECTED_COUNTS[t])}
        for t in TASKS
    }
    kaggle_zip = package_and_verify_submission(task_images, out_dir, tag=tag)

    # Post-package double check: verify exact row order AND 100% pixel hashes for ALL tasks inside kaggle_submission.zip!
    import base64, csv, io, zipfile
    from PIL import Image

    with zipfile.ZipFile(kaggle_zip, "r") as zf:
        with zf.open("submission.csv", "r") as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))
            next(reader)
            recheck_hash = {t: hashlib.sha256() for t in TASKS}
            seen_idx = {t: 0 for t in TASKS}
            for sid, b64 in reader:
                t = sid.split("_")[1]
                exp_sid = f"test_{t}_pic{seen_idx[t]}"
                assert sid == exp_sid, f"FATAL POST-ZIP ORDER CHECK: got {sid}, expected {exp_sid}!"
                seen_idx[t] += 1
                with Image.open(io.BytesIO(base64.b64decode(b64, validate=True))) as im:
                    recheck_hash[t].update(np.ascontiguousarray(np.asarray(im, dtype=np.uint8)).tobytes())
    for t in TASKS:
        assert seen_idx[t] == EXPECTED_COUNTS[t], f"FATAL POST-ZIP COUNT: {t} got {seen_idx[t]} != {EXPECTED_COUNTS[t]}"
        got = recheck_hash[t].hexdigest()
        exp = manifest["tasks"][t]["pixel_sha256"] if t in untouched else sha256_images(loaded[t])
        assert got == exp, f"FATAL POST-ZIP CHECK: {t} SHA {got} != {exp}!"
        tag_lbl = "LOCKED VERIFIED 100.00%" if t in untouched else "SWAPPED ROUNDTRIP VERIFIED"
        print(f"  [POST-ZIP {tag_lbl}] {t}: {got[:16]}...", flush=True)

    file_sha = sha256_file(kaggle_zip)
    print(f"  File SHA-256: {file_sha[:16]}... ({file_sha})", flush=True)
    print(f"\n>>> STAGGERED SUBMISSION READY: {kaggle_zip} <<<", flush=True)
    return kaggle_zip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from-v5", action="store_true", help="Initialize best_tasks/ verbatim from live v5")
    ap.add_argument("--force", action="store_true", help="Allow overwriting manifest on --init-from-v5")
    ap.add_argument("--promote-task", choices=TASKS, default=None, help="Promote a verified task into best_tasks/")
    ap.add_argument("--from-npz", type=str, default=None, help="Source npz for --promote-task")
    ap.add_argument("--new-lb", type=float, default=None, help="Confirmed new live LB for --promote-task")
    ap.add_argument("--ref", type=str, default="", help="Kaggle submission ref for --promote-task")
    ap.add_argument("--note", type=str, default="", help="Version note for --promote-task")
    ap.add_argument("--tag", type=str, default=None, help="Output zip tag for packaging")
    ap.add_argument("--task1", type=str, default=None, help="Optional override npz for task1")
    ap.add_argument("--task2", type=str, default=None, help="Optional override npz for task2")
    ap.add_argument("--task3", type=str, default=None, help="Optional override npz for task3")
    ap.add_argument("--out-dir", type=str, default=str(SUB_DIR), help="Output directory for zip archives")
    ap.add_argument("--disallow-gray", action="store_true", help="Fail if any swapped task contains non-binary grayscale pixels")
    args = ap.parse_args()

    if args.init_from_v5:
        init_best_tasks_from_v5(force=args.force)
        if args.tag is None:
            return

    if args.promote_task is not None:
        assert args.from_npz and args.new_lb is not None and args.ref, "--promote-task requires --from-npz, --new-lb, --ref"
        promote_task(args.promote_task, Path(args.from_npz), args.new_lb, args.ref, note=args.note)
        return

    assert args.tag, "Specify --tag when packaging a staggered submission."
    package_staggered(
        tag=args.tag,
        task1_path=Path(args.task1) if args.task1 else None,
        task2_path=Path(args.task2) if args.task2 else None,
        task3_path=Path(args.task3) if args.task3 else None,
        out_dir=Path(args.out_dir),
        allow_gray=not args.disallow_gray,
    )


if __name__ == "__main__":
    main()
