"""Run character-disjoint CV confirmation (folds 1/2, untouched by fold0 tuning) and/or final test prediction.

Usage:
  python run_cv_and_test.py --mode cv   --config <cfg.json> --out <cv_out.json> [--folds 1]
  python run_cv_and_test.py --mode test --config <cfg.json> --png-dir <dir_of_600_pngs>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_t4 import WORK_DIR, gpu_clock_lock, load_pictures, load_session6_arrays, ocf_per_image
from t4_pipeline import (
    load_bank,
    get_raw_vis_features,
    predict_from_raw,
    prep_evoked_fold,
)


def get_cv_folds():
    rng = np.random.default_rng(2026)
    perm = rng.permutation(2748)
    return perm[0:550], perm[550:1100], perm[1100:1650], perm


def run_cv(cfg: dict, out_json: Path, fold_ids=(1,)):
    t0 = time.time()
    pics, bin_pics = load_pictures()
    bank_bin = load_bank()
    fold0, fold1, fold2, _ = get_cv_folds()
    fmap = {1: fold1, 2: fold2}
    fold_list = [fid for fid in fold_ids if fid in fmap]

    results = {
        "config": cfg,
        "protocol": (
            "Character-disjoint CV; hyperparameter tuning used ONLY fold0 labels. Confirmation fold(s) "
            f"{fold_list} have labels NEVER used for any tuning; for each fold model trains on the other 4 folds "
            "(2,198 characters). Each held-out character has only 5 session6 training repeats (vs 20 in real T4 test), "
            "so CV inputs are 5-trial means. Candidate bank = 18,860 public SourceHanSans glyphs with 0 overlap with all "
            "2,748 training glyphs (byte-verified), so ground-truth glyphs are never in the candidate bank. Metric = "
            "100% official src.ocf.score on uint8 PNG values (x/255)."
        ),
        "independent": True,
        "folds": {},
    }

    with gpu_clock_lock():
        raw_vis = get_raw_vis_features(bin_pics, bank_bin)
        bank_u8 = (bank_bin * 255).round().astype(np.uint8)
        for fid in fold_list:
            fold_chars = fmap[fid]
            tr_idx = np.setdiff1d(np.arange(2748), fold_chars)
            assert len(np.intersect1d(tr_idx, fold_chars)) == 0
            results["folds"][f"fold{fid}"] = {}
            for mouse in ("mice1", "mice2"):
                arr = load_session6_arrays(mouse)
                ev_te_raw = {k: arr[k][fold_chars] for k in ("tr_rc12", "tr_aux", "tr_b10")}
                pre_te = arr["tr_pre"][fold_chars]
                gt_bin = bin_pics[fold_chars]
                gt_bytes = {gt_bin[i].astype(np.uint8).tobytes() for i in range(len(gt_bin))}
                overlap = sum(1 for j in range(0, len(bank_u8), 7) if bank_u8[j].tobytes() in gt_bytes)
                assert overlap == 0, f"Bank overlap with fold ground truths: {overlap}"

                u8, diag = predict_from_raw(arr, raw_vis, tr_idx, ev_te_raw, pre_te, bin_pics, bank_bin, cfg)
                p01 = u8.astype(np.float32) / 255.0
                sc_ocf = float(ocf_per_image(p01, gt_bin, batch_size=512).mean())

                # Trial-count curve on ridge component (cheap linear closed form) + Spearman-Brown k=20 estimate
                ev_ra_te = np.concatenate([ev_te_raw["tr_rc12"], ev_te_raw["tr_aux"]], axis=-1)
                tr_ra, te_ra = prep_evoked_fold(arr, ["tr_rc12", "tr_aux"], tr_idx, ev_ra_te, pre_te, use_pc=True)
                tr_v1_raw = raw_vis[0]
                mu_v = tr_v1_raw[tr_idx].mean(axis=0, keepdims=True)
                sd_v = tr_v1_raw[tr_idx].std(axis=0, keepdims=True) + 1e-4
                Phi_tr_t = F.normalize(torch.as_tensor((tr_v1_raw[tr_idx] - mu_v) / sd_v, dtype=torch.float32, device="cuda"), dim=1)
                Phi_gt_t = F.normalize(torch.as_tensor((tr_v1_raw[fold_chars] - mu_v) / sd_v, dtype=torch.float32, device="cuda"), dim=1)

                D = tr_ra.shape[-2] * tr_ra.shape[-1]
                N_tr = len(tr_idx)
                Xtr = torch.as_tensor(tr_ra.mean(axis=1).reshape(N_tr, D), dtype=torch.float32, device="cuda")
                xm = Xtr.mean(0, keepdim=True)
                Xtr_c = Xtr - xm
                C = (Xtr_c.T @ Xtr_c) / N_tr
                sc = float(torch.diagonal(C).mean().item())
                Cn = C / sc
                ym = Phi_tr_t.mean(0, keepdim=True)
                B_cross = (Xtr_c.T @ (Phi_tr_t - ym)) / (N_tr * sc)
                W = torch.cholesky_solve(B_cross, torch.linalg.cholesky(Cn + 3.0 * torch.eye(D, device="cuda")))

                cos_k = []
                for k in (1, 2, 3, 4, 5):
                    cs = []
                    rng_k = np.random.default_rng(700 + k)
                    for _ in range(3 if k < 5 else 1):
                        sub = rng_k.choice(5, size=k, replace=False) if k < 5 else np.arange(5)
                        Xk = torch.as_tensor(te_ra[:, sub].mean(axis=1).reshape(len(fold_chars), D), dtype=torch.float32, device="cuda") - xm
                        Ph = F.normalize(Xk @ W + ym, dim=1)
                        cs.append(float((Ph * Phi_gt_t).sum(1).mean().item()))
                    cos_k.append((k, round(float(np.mean(cs)), 4)))
                xs = np.array([1.0 / x[0] for x in cos_k])
                ys = np.array([1.0 / max(x[1], 1e-3) ** 2 for x in cos_k])
                slope, intercept = np.polyfit(xs, ys, 1)
                cos20_est = float(1.0 / np.sqrt(max(intercept + slope / 20.0, 1e-6)))

                results["folds"][f"fold{fid}"][mouse] = {
                    "n_chars": len(fold_chars),
                    "k_trials_cv": 5,
                    "ocf_u8_official_5trial": round(sc_ocf, 4),
                    "ridge_cos_k_curve": cos_k,
                    "ridge_cos20_sb_extrap": round(cos20_est, 4),
                    "predict_diag": diag,
                }
                print(f"[CV fold{fid} {mouse}] 5-trial official OCF = {sc_ocf:.3f} | cos_k={cos_k} -> est cos20={cos20_est:.3f} (total {time.time()-t0:.0f}s)", flush=True)
                out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
                torch.cuda.empty_cache()

    keys = [f"fold{fid}" for fid in fold_list]
    per_mouse = {m: round(float(np.mean([results["folds"][k][m]["ocf_u8_official_5trial"] for k in keys])), 4) for m in ("mice1", "mice2")}
    all_vals = [results["folds"][k][m]["ocf_u8_official_5trial"] for k in keys for m in ("mice1", "mice2")]
    results["summary"] = {
        "evaluated_folds": keys,
        "mice1_5trial_ocf": per_mouse["mice1"],
        "mice2_5trial_ocf": per_mouse["mice2"],
        "combined_mean_5trial_ocf": round(float(np.mean(all_vals)), 4),
        "total_untouched_eval_chars": len(keys) * 2 * 550,
        "expected_note": "Real T4 test has 20 trials per glyph (vs 5 in local CV); higher trial-average SNR (20-trial feature reliability ~0.61 vs 5-trial ~0.28) implies higher test S4 than 5-trial CV.",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("CV SUMMARY:", results["summary"], flush=True)


def run_test(cfg: dict, png_dir: Path):
    t0 = time.time()
    if png_dir.exists():
        raise FileExistsError(f"png_dir already exists (use a fresh dir): {png_dir}")
    png_dir.mkdir(parents=True, exist_ok=False)
    pics, bin_pics = load_pictures()
    bank_bin = load_bank()
    tr_idx = np.arange(2748)

    out_paths = {}
    with gpu_clock_lock():
        raw_vis = get_raw_vis_features(bin_pics, bank_bin)
        for mouse in ("mice1", "mice2"):
            arr = load_session6_arrays(mouse)
            sids = [str(s) for s in arr["te_sample_ids"]]
            expected_sids = [f"test_task4_pic{i}" for i in range(0, 300)] if mouse == "mice1" else [f"test_task4_pic{i}" for i in range(300, 600)]
            assert sids == expected_sids, f"{mouse} test sample_ids mismatch: {sids[:3]}"

            ev_te_raw = {k: arr[k.replace("tr_", "te_")] for k in ("tr_rc12", "tr_aux", "tr_b10")}
            pre_te = arr["te_pre"]
            assert ev_te_raw["tr_rc12"].shape[1] == 20

            u8, diag = predict_from_raw(arr, raw_vis, tr_idx, ev_te_raw, pre_te, bin_pics, bank_bin, cfg)
            assert u8.shape == (300, 64, 64) and u8.dtype == np.uint8
            assert int((u8.max(axis=(1, 2)) == 0).sum()) == 0
            assert int((u8.min(axis=(1, 2)) == 255).sum()) == 0

            for i, sid in enumerate(sids):
                assert sid == expected_sids[i]
                fp = png_dir / f"{sid}.png"
                Image.fromarray(u8[i], mode="L").save(fp)
                with Image.open(fp) as im:
                    assert im.format == "PNG" and im.mode == "L" and im.size == (64, 64)
                    arr_back = np.asarray(im)
                assert np.array_equal(arr_back, u8[i])
                assert fp.stat().st_size <= 65536
                out_paths[sid] = str(fp)
            print(f"[test {mouse}] saved 300 PNGs ({time.time()-t0:.1f}s), diag={diag}", flush=True)

    all_expected = {f"test_task4_pic{i}" for i in range(600)}
    assert set(out_paths.keys()) == all_expected and len(list(png_dir.glob("*.png"))) == 600
    meta = {
        "independent": True,
        "created_unix": time.time(),
        "elapsed_sec": round(time.time() - t0, 1),
        "config": cfg,
        "png_dir": str(png_dir),
        "n_pngs": 600,
        "id_mapping_verified": "mice1 session6 sample_ids -> test_task4_pic0..299; mice2 -> test_task4_pic300..599; matched by exact sample_id strings.",
    }
    (png_dir.parent / "t4_test_generation_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"All 600 task4 PNGs generated and verified in {png_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cv", "test"), required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--png-dir", type=Path, default=None)
    ap.add_argument("--folds", type=str, default="1")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.mode == "cv":
        assert args.out is not None
        fold_ids = tuple(int(x) for x in args.folds.split(",") if x.strip())
        run_cv(cfg, args.out, fold_ids=fold_ids)
    else:
        assert args.png_dir is not None
        run_test(cfg, args.png_dir)


if __name__ == "__main__":
    main()
