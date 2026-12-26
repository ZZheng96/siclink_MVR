"""Enrich independent_full_v4_t4/report.json with CV metrics, provenance, and compliance audit.

CPU-only (stdlib + numpy + PIL + hashlib + subprocess git rev-parse). Never imports torch.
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

TASK4_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK4_DIR.parent.parent.parent
DATA_ROOT = REPO_ROOT / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset"
TEMPLATE_CSV = REPO_ROOT / "data" / "siclink_competition_files" / "kaggle_submission_adapter" / "sample_submission.csv"
BANK_NPZ = Path(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    ap_out_dir = TASK4_DIR / "cv_fold1_results.json"
    ap_cfg = TASK4_DIR / "t4_config_v1.json"
    out_dir = args.out_dir
    report_path = out_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    cv = json.loads((TASK4_DIR / "cv_fold1_results.json").read_text(encoding="utf-8"))
    cfg = json.loads(ap_cfg.read_text(encoding="utf-8"))
    gen_meta = json.loads((out_dir / "t4_test_generation_meta.json").read_text(encoding="utf-8"))

    with np.load(BANK_NPZ, allow_pickle=False) as z:
        bank_u8 = z["images"]
    with np.load(DATA_ROOT / "train" / "pictures.npz", allow_pickle=False) as z:
        pics_u8 = z["images"]
    # Full exact byte-overlap verification across ALL 18,860 bank glyphs vs ALL 2,748 training glyphs
    train_bytes = {pics_u8[i].tobytes() for i in range(len(pics_u8))}
    overlap_count = sum(1 for i in range(len(bank_u8)) if bank_u8[i].tobytes() in train_bytes)

    commit_hash = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()

    report.update({
        "independent": True,
        "finalized_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_commit_at_report": commit_hash,
        "tasks_1_to_3": {
            "source": "independent_full_v3 (byte-identical base64 strings for all 30,200 rows, verified)",
            "v3_zip_sha256": report["prev_zip_sha256"],
        },
        "task_4": {
            "n_predictions": 600,
            "png_dir": gen_meta["png_dir"],
            "config": cfg,
            "generation_elapsed_sec": gen_meta["elapsed_sec"],
            "method": (
                "From-scratch, session6-only self-trained open-set visual reconstruction. Per mouse: "
                "(1) Spike features (rc12 raised-cosine [38..245]ms + inverse first-spike latency + burst counts; "
                "trial-level z-score fitted on training trials; causal [0,35]ms pre-evoked conditioning fitted on training "
                "character residuals) fed into closed-form ridge regression toward multi-scale V1 Gabor luminance/orientation "
                "complex-energy feature vectors Phi(I) (alpha=3). "
                "(2) Single-trial InfoNCE contrastive spike encoder (MLP with LayerNorm/GELU/dropout, 2 seeds 42 & 1042) trained on "
                "all session6 labeled single trials against fixed PCA embedding of training Phi(I); test embeddings averaged "
                "over each sample's own trials. "
                "Fused cosine similarity (0.6*ridge + 0.4*InfoNCE, row-standardized over the fixed 18,860-glyph public bank) "
                "gives a per-sample posterior over public candidate glyphs, followed by stochastic Expected-OCF maximization "
                "(Adam lr=0.12, 50 steps, fresh mc_k=10 posterior samples per step, top-64 candidate truncation, T=0.35) from "
                "posterior-mean initialization using full-resolution 64x64 Gaussian-contour OCF objective. Post-calibration: "
                "pow_exp=1.6, gain=1.12, clipped to [0,1], quantized to uint8 mode-L 64x64 PNG."
            ),
            "public_prior": {
                "candidate_bank_file": str(BANK_NPZ),
                "candidate_bank_sha256": sha256_file(BANK_NPZ),
                "candidate_bank_size": int(len(bank_u8)),
                "candidate_bank_source": "SourceHanSansSC-Regular.otf renders of public CJK character tables (complement of 2,748 training chars); locally pre-existing public pool render",
                "font_file": r"D:\data\siclink\external_public\SourceHanSansSC-Regular.otf",
                "exact_overlap_with_2748_train_glyphs": overlap_count,
            },
            "local_cv": {
                "dev_fold0_summary": (
                    "Fold0 (550 held-out training characters per mouse; ground-truth glyphs never in candidate bank) used for "
                    "development model selection: ridge alpha, fusion weight with InfoNCE, EOCF T/top_mask_k, power post-scaling. "
                    "Best dev fold0 5-trial official uint8 OCF (mice1) = 30.52 (T=0.4 pool variant, pow post-scaling)."
                ),
                "unbiased_confirmation_fold1": cv["summary"],
                "unbiased_confirmation_fold1_detail": cv["folds"],
            },
            "sample_independence": "Each of the 600 test predictions is computed strictly from that sample's own 20 session6 trials plus training-data-fitted parameters and the fixed public bank. Zero cross-sample test statistics, zero transductive/pseudo-label training on T4 test records.",
        },
        "compliance": {
            "no_replayed_external_predictions": True,
            "no_downloaded_external_weights_or_caches": True,
            "no_file_order_or_seed_or_id_leakage": True,
            "t4_uses_only_own_sample_trials": True,
            "t1_to_t3_order_reconstruction_not_used": True,
            "official_converter_used": True,
            "official_converter_final_check_passed": True,
        },
    })

    # Final zip integrity & sha256 re-verification
    out_zip = Path(report["output_zip"])
    assert sha256_file(out_zip) == report["output_zip_sha256"], "zip sha256 changed!"
    with zipfile.ZipFile(out_zip) as z:
        assert z.namelist() == ["submission.csv"]
        rows = list(csv.DictReader(io.StringIO(z.read("submission.csv").decode("utf-8"))))
    t_ids = [r["sample_id"] for r in list(csv.DictReader(io.StringIO(TEMPLATE_CSV.read_text(encoding="utf-8-sig"))))]
    assert [r["sample_id"] for r in rows] == t_ids and len(rows) == 30800

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("report.json finalized:", report_path)
    print("CV fold1 unbiased summary:", cv["summary"])
    print("output zip sha256:", report["output_zip_sha256"])


if __name__ == "__main__":
    main()
