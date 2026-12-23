"""Fast loading of external open predictions (indices + own_pixels) and packaging into Kaggle zips."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from verify import verify_archive

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "siclink-mouse-visual-reconstruction-bci-challenge"
SAMPLE_CSV = DATA / "kaggle_submission_adapter" / "kaggle_submission_adapter" / "sample_submission.csv"
PICS_NPZ = DATA / "siclink_chinese_character_decoding_dataset" / "train" / "pictures.npz"

ALEX_ZIP = Path(r"D:\data\siclink\releases\alexbingo_v10_dataset.zip")
BOWEN_ZIP = Path(r"D:\data\siclink\releases\bowen1314_5931402_release.zip")


def load_templates():
    pics = np.load(PICS_NPZ, allow_pickle=False)["images"]
    gray = pics.astype(np.uint8)
    binary = ((pics >= 128).astype(np.uint8)) * 255
    return gray, binary


def load_alex():
    pics = np.load(PICS_NPZ, allow_pickle=False)["images"].astype(np.uint8)
    binary = ((pics >= 128).astype(np.uint8)) * 255
    with ZipFile(ALEX_ZIP) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("predictions_index.csv").decode("utf-8-sig"))))
        with np.load(io.BytesIO(z.read("own_pixels.npz")), allow_pickle=False) as d:
            own = dict(zip(d["sample_ids"].astype(str), d["images"]))
    out_px, out_idx, out_kind = {}, {}, {}
    for r in rows:
        sid = r["sample_id"]
        kind = r["kind"]
        out_kind[sid] = kind
        if kind == "index":
            ti = int(r["char_idx"])
            out_idx[sid] = ti
            out_px[sid] = binary[ti] if r["form"] == "bin" else pics[ti]
        else:
            out_idx[sid] = -1
            out_px[sid] = own[sid]
    return out_px, out_idx, out_kind


def load_bowen():
    pics = np.load(PICS_NPZ, allow_pickle=False)["images"].astype(np.uint8)
    binary = ((pics >= 128).astype(np.uint8)) * 255
    with ZipFile(BOWEN_ZIP) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("predictions_index.csv").decode("utf-8-sig"))))
        with np.load(io.BytesIO(z.read("own_pixels.npz")), allow_pickle=False) as d:
            own = dict(zip(d["sample_ids"].astype(str), d["images"]))
    out_px, out_idx, out_kind = {}, {}, {}
    for r in rows:
        sid = r["sample_id"]
        kind = r["kind"]
        out_kind[sid] = kind
        if kind == "index":
            ti = int(r["train_index"])
            out_idx[sid] = ti
            out_px[sid] = binary[ti] if r["form"] == "bin" else pics[ti]
        else:
            out_idx[sid] = -1
            out_px[sid] = own[sid]
    return out_px, out_idx, out_kind


def sample_ids_order():
    with SAMPLE_CSV.open(encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        next(r)
        return [row[0] for row in r]


def write_submission(pred_by_sid: dict, out_zip: Path, allow_gray: bool = True) -> dict:
    order = sample_ids_order()
    assert len(pred_by_sid) == len(order) == 30200
    out_zip.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO(newline="")
    w = csv.writer(buf)
    w.writerow(["sample_id", "prediction"])
    for sid in order:
        arr = np.asarray(pred_by_sid[sid], dtype=np.uint8)
        assert arr.shape == (64, 64)
        im = Image.fromarray(arr, mode="L")
        bio = io.BytesIO()
        im.save(bio, format="PNG")
        w.writerow([sid, base64.b64encode(bio.getvalue()).decode("ascii")])
    csv_bytes = buf.getvalue().encode("utf-8")
    csv_path = out_zip.with_suffix(".csv")
    csv_path.write_bytes(csv_bytes)
    zip_path = out_zip / "kaggle_submission.zip"
    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("submission.csv", csv_bytes)
    csv_path.unlink()

    # verify pixel hash + format
    h = hashlib.sha256()
    with ZipFile(zip_path) as z:
        with z.open("submission.csv") as raw:
            rd = csv.reader(io.TextIOWrapper(raw, encoding="utf-8"))
            assert next(rd) == ["sample_id", "prediction"]
            for exp_sid, (key, b64) in zip(order, rd, strict=True):
                assert key == exp_sid
                im = Image.open(io.BytesIO(base64.b64decode(b64, validate=True)))
                assert im.mode == "L" and im.size == (64, 64)
                h.update(im.tobytes())
    verify_archive(zip_path, allow_gray=allow_gray)
    return {"zip": str(zip_path), "pixel_sha256": h.hexdigest(), "n_rows": len(order)}


if __name__ == "__main__":
    # unit test: pure AlexBingo must reproduce exact known 63.03739 pixel SHA256
    px, _, _ = load_alex()
    res = write_submission(px, ROOT / "test/90_submission/artifacts" / "openv10_6303739_replay_test", allow_gray=True)
    print(json.dumps(res, indent=2))
    assert res["pixel_sha256"] == "b41c259ab337671394ea604a7e72ce3508b89a1e2da490625effceb06524ed61"
    print("UNIT TEST PASSED: exact reproduction of 63.03739 pixel SHA256 and verify_archive OK")
