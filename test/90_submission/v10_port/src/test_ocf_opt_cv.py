"""Strict Zero-Leakage Validation of Stochastic Expected-OCF Optimization + SwapGuard!"""
from __future__ import annotations

from pathlib import Path
import numpy as np

from siclink_core import (
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    official_ocf_score,
    sinkhorn_log,
)
from ocf_optimizer import optimize_expected_ocf_stochastic

OOF = Path("/data/siclink/work/oof_ll")


def run_eval_slice(name: str, ll: np.ndarray, bin_pics: np.ndarray, O_mat: np.ndarray, sink_temp: float = 1.75, n_eval: int = 256):
    N = len(ll)
    gt_idx = np.arange(N)
    P = sinkhorn_log(ll, temp=sink_temp, device="cuda:0")
    mbr_idx = mbr_select(P, O_mat, device="cuda:0")

    rng = np.random.default_rng(77)
    sl = np.sort(rng.choice(N, size=n_eval, replace=False))
    gt_imgs = bin_pics[gt_idx[sl]]
    P_sl = P[sl]
    mbr_sl = mbr_idx[sl]
    ocf_mbr = float(official_ocf_score(bin_pics[mbr_sl], gt_imgs, device="cuda:0", batch_size=256).mean())

    perm = rng.permutation(N)[sl]
    P_swap = P[perm]
    mbr_swap = mbr_idx[perm]
    ocf_mbr_swap = float(official_ocf_score(bin_pics[mbr_swap], gt_imgs, device="cuda:0", batch_size=256).mean())

    print(f"\n=== [{name}] (N_slice={n_eval}, T={sink_temp}, mean_maxP={P_sl.max(1).mean():.3f}) ===", flush=True)
    print(f"  Binary MBR:                  OCF_real={ocf_mbr:.2f} | OCF_swap={ocf_mbr_swap:.2f} | dSwapGuard={ocf_mbr - ocf_mbr_swap:+.2f}", flush=True)

    for lbl, use_al, init_m, st, lr_v in [
        ("ProjClamp(mbr,30st,lr=0.10)", False, "mbr",   30, 0.10),
        ("ProjClamp(mbr,50st,lr=0.08)", False, "mbr",   50, 0.08),
        ("ProjClamp(pmean,40st,lr=0.10)", False, "pmean", 40, 0.10),
    ]:
        out_r, st_r = optimize_expected_ocf_stochastic(
            P_sl, mbr_sl, bin_pics, maxp_thresh=0.85, mc_k=16, n_steps=st, lr=lr_v,
            eval_k=96, batch_rows=16, use_rigid_align=use_al, init_mode=init_m, device="cuda:0", seed=42,
        )
        ocf_r = float(official_ocf_score(out_r.astype(np.float32) / 255.0, gt_imgs, device="cuda:0", batch_size=256).mean())
        out_s, _ = optimize_expected_ocf_stochastic(
            P_swap, mbr_swap, bin_pics, maxp_thresh=0.85, mc_k=16, n_steps=st, lr=lr_v,
            eval_k=96, batch_rows=16, use_rigid_align=use_al, init_mode=init_m, device="cuda:0", seed=43,
        )
        ocf_s = float(official_ocf_score(out_s.astype(np.float32) / 255.0, gt_imgs, device="cuda:0", batch_size=256).mean())
        print(f"  {lbl:28s}: OCF_real={ocf_r:.2f} ({ocf_r-ocf_mbr:+.2f}) | OCF_swap={ocf_s:.2f} | "
              f"dSG={ocf_r-ocf_s:+.2f} ({(ocf_r-ocf_s)-(ocf_mbr-ocf_mbr_swap):+.2f}) | "
              f"acc={st_r['accept_rate']*100:.0f}% estG={st_r['mean_est_gain_all']:+.2f} [{st_r['elapsed_s']:.1f}s]", flush=True)


if __name__ == "__main__":
    _, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    tags = ["W1_E0_bin5_ansc_r3", "W1_E1_rc12_ansc_r6_put", "W1_E2_rc12_raw_r6_put", "W1_E4_rc12_pre_anom", "W1_E5_rc12_gabor_in"]
    w_t2 = [0.15, 0.15, 0.15, 0.25, 0.30]
    w_t3 = [0.15, 0.15, 0.15, 0.30, 0.25]

    for name, fn, temp, ws in [
        ("T3 mice1 s4 (1-trial)", "ll_T3_mice1_s4.npy", 1.75, w_t3),
        ("T3 mice2 s3 (1-trial)", "ll_T3_mice2_s3.npy", 1.75, w_t3),
        ("T2 mice2 s3 (cross-day)", "ll_T2_mice2_s3.npy", 2.00, w_t2),
    ]:
        ll = sum(w * np.load(OOF / t / fn) for w, t in zip(ws, tags))
        run_eval_slice(name, ll, bin_pics, O_mat, sink_temp=temp, n_eval=256)
