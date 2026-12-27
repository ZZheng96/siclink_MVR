"""Verify exact reproduction of online v4/r3b T2 and T3 blind predictions and exact OOF baselines."""
from __future__ import annotations

import base64
import csv
import io
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\WORK\siclink")
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(HERE), r"D:\data\siclink\work"):
    if p not in sys.path:
        sys.path.insert(0, p)

import src
assert str(src.__file__).startswith(str(REPO / "src")), src.__file__

# Import v10_port helpers WITHOUT letting its `src` shadow repo `src`
V10_SRC = REPO / "test" / "90_submission" / "v10_port" / "src"
if str(V10_SRC) not in sys.path:
    sys.path.append(str(V10_SRC))

import t3_boost_lib as L
from fusion_pipeline import load_t2_sources, calibrate_sources_ll, blend_ll, decode_t2
from siclink_core import load_mouse_test_blocks
from exact_cache import get_scores

V4_ZIP = REPO / "test" / "90_submission" / "artifacts" / "independent_full_v4_open" / "kaggle_submission.zip"
O_HYB = np.load(r"D:\data\siclink\work\cache\ocf_t3boost_hybrid_2748.npy")
O_NEAR = np.load(r"D:\data\siclink\work\cache\ocf_near_exact_2748.npy")
DATA = REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset"
PICS_BIN = (np.load(DATA / "train" / "pictures.npz")["images"] >= 128).astype(np.uint8) * 255


def u8_to_bin_idx(arr_u8: np.ndarray) -> np.ndarray:
    # map binary u8 image to index in PICS_BIN via dict on bytes
    return arr_u8


def load_v4_png_map():
    out = {}
    with zipfile.ZipFile(V4_ZIP) as z:
        for r in csv.DictReader(io.StringIO(z.read("submission.csv").decode("utf-8"))):
            sid = r["sample_id"]
            if sid.startswith("test_task2_") or sid.startswith("test_task3_"):
                im = Image.open(io.BytesIO(base64.b64decode(r["prediction"])))
                out[sid] = np.asarray(im, dtype=np.uint8)
    return out


def main():
    t0 = time.time()
    v4map = load_v4_png_map()

    # ---------------- T3 ----------------
    print("=== T3 baseline check (independent_full_v3: mbrsk_t0.65, util=hyb) ===", flush=True)
    oof_scores = []
    blind_match = 0
    blind_total = 0
    mbr_preds_oof = {}
    for m in ("mice1", "mice2"):
        for s in (1, 2, 3, 4):
            ll_oof = np.load(rf"E:\siclink_work\order_recon\ll_oof_char_{m}_s{s}.npy")
            ll_b = np.load(rf"E:\siclink_work\order_recon\ll_blind_t3_{m}_s{s}.npy")
            dec_oof = L.Decoder(o_mat_path=r"D:\data\siclink\work\cache\ocf_t3boost_hybrid_2748.npy")
            p_oof = dec_oof.decode_list([ll_oof], "mbrsk_t0.65")[0]
            mbr_preds_oof[(m, s)] = p_oof
            sc = get_scores(p_oof, np.arange(2748))
            oof_scores.append(sc.mean())
            print(f"  T3 OOF {m}_s{s}: exact OCF={sc.mean():.4f}", flush=True)

            p_b = dec_oof.decode_list([ll_b], "mbrsk_t0.65")[0]
            te = load_mouse_test_blocks(m, "task3", rep_name="rc12", transform="anscombe")
            sids = [str(x) for x in te[s - 1]["sample_ids"]]
            for sid, ci in zip(sids, p_b):
                blind_total += 1
                if np.array_equal(v4map[sid], PICS_BIN[ci]):
                    blind_match += 1
    print(f"T3 OOF mean exact = {np.mean(oof_scores):.4f} (expected 23.6408)", flush=True)
    print(f"T3 blind byte-exact match vs v4 zip: {blind_match}/{blind_total}", flush=True)

    # ---------------- T2 ----------------
    print("=== T2 baseline check (independent_full_v2 global_best: v6*0.6+ans_t10*0.2+pow_t10*0.2, sk_t0.5) ===", flush=True)
    raw = load_t2_sources()
    raw.pop("bowen", None)  # strict independent-only
    added_keys = []
    sys.path.append(str(V10_SRC))
    from pack_v6_fusion import add_v6_milestone_sources
    added = add_v6_milestone_sources(raw, None)
    print("Added v6 sources:", list(added.keys()), flush=True)
    cal = calibrate_sources_ll(raw, folds=(3, 4))
    for m in ("mice1", "mice2"):
        canonical = np.asarray(load_mouse_test_blocks(m, "task2", rep_name="rc12", transform="anscombe")[0]["sample_ids"]).astype(str)
        for nm in cal:
            bll, bsids = cal[nm][m]["blind"]
            cal[nm][m]["blind"] = (np.asarray(bll, dtype=np.float32)[np.array([list(bsids).index(s) for s in canonical])], canonical)

    w_pair = [("v6_full8_noa2_mg49", 0.6), ("nc_ans_t10", 0.2), ("nc_pow_t10", 0.2)]
    oof_t2 = []
    bmatch, btot = 0, 0
    for m in ("mice1", "mice2"):
        for s in (3, 4):
            ll_o = blend_ll(cal, w_pair, m, "oof", s)
            p_o = decode_t2(ll_o, "sk_t0.5")
            sc = get_scores(p_o, np.arange(2748))
            oof_t2.append(sc.mean())
            print(f"  T2 OOF {m}_s{s}: exact OCF={sc.mean():.4f}", flush=True)
        ll_b = blend_ll(cal, w_pair, m, "blind")
        p_b = decode_t2(ll_b, "sk_t0.5")
        te_sids = cal["nc_ans_t10"][m]["blind"][1].tolist()
        for sid, ci in zip(te_sids, p_b):
            btot += 1
            if np.array_equal(v4map[sid], PICS_BIN[ci]):
                bmatch += 1
    print(f"T2 OOF (s3,s4) mean exact = {np.mean(oof_t2):.4f} (expected 50.2747)", flush=True)
    print(f"T2 blind byte-exact match vs v4 zip: {bmatch}/{btot}", flush=True)
    print(f"Elapsed {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
