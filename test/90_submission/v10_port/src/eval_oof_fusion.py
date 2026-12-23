"""Strict Out-of-Fold 3-Paradigm Ensemble Fusion & Global Temperature Calibration Audit.

CRITICAL INFORMATION-THEORETIC RULE:
- NEVER divide each row by its own row-std (destroys heteroscedastic per-trial SNR weighting in Sinkhorn!).
- Instead, subtract row mean (exact softmax/Sinkhorn invariance) and scale each model family by ONE
  global scalar (either global RMS or strictly out-of-fold NLL-calibrated temperature T_m* fitted on the other fold!).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch

from siclink_core import (
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_ocf_matrix,
    load_train_pictures,
)

OOF_DIR = Path("/data/siclink/work/oof_ll")


def fit_global_temp_nll(ll: np.ndarray, gt_idx: np.ndarray, device: str = "cuda:0") -> float:
    """Fit single global scalar temperature T > 0 minimizing cross-entropy NLL on calibration fold."""
    with torch.inference_mode():
        Lt = torch.as_tensor(ll, dtype=torch.float32, device=device)
        Lt = Lt - Lt.mean(dim=1, keepdim=True)
        gt_t = torch.as_tensor(gt_idx, dtype=torch.long, device=device)
        rows = torch.arange(len(gt_idx), device=device)
        gt_v = Lt[rows, gt_t]
        best_nll, best_t = 1e18, 1.0
        for t in np.geomspace(0.3, 8.0, 40):
            s = Lt / float(t)
            nll = float((torch.logsumexp(s, dim=1) - gt_v / float(t)).mean().item())
            if nll < best_nll:
                best_nll, best_t = nll, float(t)
        return best_t


def fuse_global_calibrated(
    ll_dict: Dict[str, np.ndarray],
    weights: Dict[str, float],
    temps: Dict[str, float],
) -> np.ndarray:
    """Linear combination of globally calibrated log-likelihoods sum_m w_m * (LL_m - row_mean) / T_m.

    Preserves exact per-trial heteroscedastic SNR weighting across rows for Sinkhorn!
    """
    out = None
    w_sum = 0.0
    for k, w in weights.items():
        if w <= 0 or k not in ll_dict:
            continue
        x = ll_dict[k].astype(np.float64)
        x = (x - x.mean(axis=1, keepdims=True)) / max(temps[k], 1e-4)
        out = w * x if out is None else out + w * x
        w_sum += w
    return (out / max(w_sum, 1e-8)).astype(np.float32)


def main():
    device = "cuda:0"
    tags = [
        "W1_E0_bin5_ansc_r3",
        "W1_E1_rc12_ansc_r6_put",
        "W1_E2_rc12_raw_r6_put",
        "W1_E4_rc12_pre_anom",
        "W1_E5_rc12_gabor_in",
        "F2_gabor_krr_rc12_loo",
        "F3_contrastive_fine24",
    ]
    avail = [t for t in tags if (OOF_DIR / t).exists()]
    print(f"Loaded {len(avail)} OOF families: {avail}", flush=True)

    _, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    _, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]
    all_chars = np.arange(N_CHARS_TRAIN)
    gt_340 = np.arange(len(unseen_idx))

    cells = [
        ("T1_mice1", "ll_T1_mice1.npy", "T1_mice2", gt_340, bin_unseen, O_unseen),
        ("T1_mice2", "ll_T1_mice2.npy", "T1_mice1", gt_340, bin_unseen, O_unseen),
        ("T2_mice1_s3", "ll_T2_mice1_s3.npy", "T2_mice1_s4", all_chars, bin_pics, O_mat),
        ("T2_mice1_s4", "ll_T2_mice1_s4.npy", "T2_mice1_s3", all_chars, bin_pics, O_mat),
        ("T2_mice2_s3", "ll_T2_mice2_s3.npy", "T2_mice2_s4", all_chars, bin_pics, O_mat),
        ("T2_mice2_s4", "ll_T2_mice2_s4.npy", "T2_mice2_s3", all_chars, bin_pics, O_mat),
        ("T3_mice1_s3", "ll_T3_mice1_s3.npy", "T3_mice1_s4", all_chars, bin_pics, O_mat),
        ("T3_mice1_s4", "ll_T3_mice1_s4.npy", "T3_mice1_s3", all_chars, bin_pics, O_mat),
        ("T3_mice2_s3", "ll_T3_mice2_s3.npy", "T3_mice2_s4", all_chars, bin_pics, O_mat),
        ("T3_mice2_s4", "ll_T3_mice2_s4.npy", "T3_mice2_s3", all_chars, bin_pics, O_mat),
    ]

    data = {}
    t_self = {}
    for cname, fn, _, gt, _, _ in cells:
        data[cname] = {}
        t_self[cname] = {}
        for t in avail:
            ll = np.load(OOF_DIR / t / fn)
            data[cname][t] = ll
            t_self[cname][t] = fit_global_temp_nll(ll, gt, device=device)

    cnn_tags = [t for t in avail if t.startswith("W1_")]
    # Notice: T_m for evaluating `cname` comes STRICTLY from `cal_cname` (ZERO leakage!)
    configs = [
        ("CNN-5 Equal (T_oof=1.0)",    {t: 1.0 for t in cnn_tags}, 1.0),
        ("CNN-5 Equal (T_oof=0.8)",    {t: 1.0 for t in cnn_tags}, 0.8),
        ("CNN-5+KRR(0.08) (T=0.8)",    {**{t: 0.92 / 5 for t in cnn_tags}, "F2_gabor_krr_rc12_loo": 0.08}, 0.8),
        ("CNN-5+CONTR(0.10) (T=0.8)",  {**{t: 0.90 / 5 for t in cnn_tags}, "F3_contrastive_fine24": 0.10}, 0.8),
        ("CNN-5+CONTR(0.18) (T=0.8)",  {**{t: 0.82 / 5 for t in cnn_tags}, "F3_contrastive_fine24": 0.18}, 0.8),
        ("3-FAM(k=0.06,c=0.12) T=0.8", {**{t: 0.82 / 5 for t in cnn_tags}, "F2_gabor_krr_rc12_loo": 0.06, "F3_contrastive_fine24": 0.12}, 0.8),
        ("3-FAM(k=0.06,c=0.12) T=1.0", {**{t: 0.82 / 5 for t in cnn_tags}, "F2_gabor_krr_rc12_loo": 0.06, "F3_contrastive_fine24": 0.12}, 1.0),
    ]

    for cfg_name, weights, sink_mult in configs:
        res = {}
        for cname, _, cal_cname, gt, bp, om in cells:
            # Strict OOF global temp from cal_cname!
            ll_f = fuse_global_calibrated(data[cname], weights, t_self[cal_cname])
            # Also fit post-fusion scalar temp strictly on cal_cname!
            ll_cal_f = fuse_global_calibrated(data[cal_cname], weights, t_self[cal_cname])
            gt_cal = gt_340 if cal_cname.startswith("T1_") else all_chars
            t_post = fit_global_temp_nll(ll_cal_f, gt_cal, device=device)
            res[cname] = eval_ll_with_swapguard(ll_f, gt, bp, om, sink_temp=t_post * sink_mult, device=device, eval_ocf=True)
        s1 = 0.5 * (res["T1_mice1"]["OCF_mbr"] + res["T1_mice2"]["OCF_mbr"])
        s2_m1 = 0.5 * (res["T2_mice1_s3"]["OCF_mbr"] + res["T2_mice1_s4"]["OCF_mbr"])
        s2_m2 = 0.5 * (res["T2_mice2_s3"]["OCF_mbr"] + res["T2_mice2_s4"]["OCF_mbr"])
        s2 = 0.5 * (s2_m1 + s2_m2)
        s3_m1 = 0.5 * (res["T3_mice1_s3"]["OCF_mbr"] + res["T3_mice1_s4"]["OCF_mbr"])
        s3_m2 = 0.5 * (res["T3_mice2_s3"]["OCF_mbr"] + res["T3_mice2_s4"]["OCF_mbr"])
        s3 = 0.5 * (s3_m1 + s3_m2)
        dsg = np.mean([
            0.5 * (res["T1_mice1"]["Delta_SwapGuard"] + res["T1_mice2"]["Delta_SwapGuard"]),
            0.25 * (res["T2_mice1_s3"]["Delta_SwapGuard"] + res["T2_mice1_s4"]["Delta_SwapGuard"] + res["T2_mice2_s3"]["Delta_SwapGuard"] + res["T2_mice2_s4"]["Delta_SwapGuard"]),
            0.25 * (res["T3_mice1_s3"]["Delta_SwapGuard"] + res["T3_mice1_s4"]["Delta_SwapGuard"] + res["T3_mice2_s3"]["Delta_SwapGuard"] + res["T3_mice2_s4"]["Delta_SwapGuard"]),
        ])
        mi_m = np.mean([r["MI_bits"] for r in res.values()])
        print(f"  {cfg_name:28s}: S1={s1:5.2f} | S2={s2:5.2f} (m1={s2_m1:.2f},m2={s2_m2:.2f}) | "
              f"S3={s3:5.2f} (m1={s3_m1:.2f},m2={s3_m2:.2f}) | 6-CELL={(s1+s2+s3)/3:6.3f} | dSG={dsg:+6.3f} | MI={mi_m:.3f}b", flush=True)
        if cfg_name.startswith("3-FAM") and sink_mult == 0.8:
            for k in ["T1_mice1", "T1_mice2", "T2_mice1_s3", "T2_mice1_s4", "T2_mice2_s3", "T2_mice2_s4", "T3_mice1_s3", "T3_mice1_s4", "T3_mice2_s3", "T3_mice2_s4"]:
                r = res[k]
                print(f"      {k:12s}: MI={r['MI_bits']:.3f}b Top1={r['Top1_raw']:.1f}%->{r['Top1_sink']:.1f}% OCF={r['OCF_mbr']:.2f} (dSG={r['Delta_SwapGuard']:+.2f})", flush=True)


if __name__ == "__main__":
    main()
