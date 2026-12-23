"""Verify speed, OCF gain, and SwapGuard dSG of Two-Phase Projected-Clamp Expected-OCF on N=256 slices."""
import time
from pathlib import Path
import numpy as np

from siclink_core import load_ocf_matrix, load_train_pictures, mbr_select, official_ocf_score, sinkhorn_log
from ocf_optimizer import optimize_expected_ocf_twophase

OOF = Path("/data/siclink/work/oof_ll")
_, bin_pics = load_train_pictures()
O_mat = load_ocf_matrix()
tags = ["W1_E0_bin5_ansc_r3", "W1_E1_rc12_ansc_r6_put", "W1_E2_rc12_raw_r6_put", "W1_E4_rc12_pre_anom", "W1_E5_rc12_gabor_in"]
device = "cuda:0"


def eval_slice(name, fn, sink_t=1.2, n_sl=128):
    ll = sum((np.load(OOF / t / fn) - np.load(OOF / t / fn).mean(axis=1, keepdims=True)) for t in tags) / len(tags)
    P = sinkhorn_log(ll, temp=sink_t, device=device)
    mbr = mbr_select(P, O_mat, device=device)
    rng = np.random.default_rng(77)
    sl = np.sort(rng.choice(len(ll), size=n_sl, replace=False))
    gt = bin_pics[sl]
    perm = rng.permutation(len(ll))[sl]
    o_mbr = float(official_ocf_score(bin_pics[mbr[sl]], gt, device=device, batch_size=64).mean())
    o_mbr_sw = float(official_ocf_score(bin_pics[mbr[perm]], gt, device=device, batch_size=64).mean())
    print(f"\n=== [{name}] (N={n_sl}, T={sink_t}, mean_maxP={P[sl].max(1).mean():.3f}) Binary MBR: real={o_mbr:.2f} | swap={o_mbr_sw:.2f} | dSG={o_mbr-o_mbr_sw:+.2f} ===", flush=True)

    for lbl, nf, na, lr_v, evk, br in [
        ("FastUnalign(32f+0a,ev32)", 32, 0, 0.12, 32, 32),
        ("FastUnalign(40f+0a,ev32)", 40, 0, 0.15, 32, 32),
        ("FastHybrid(28f+2a,ev32)",  28, 2, 0.12, 32, 16),
    ]:
        out_r, st_r = optimize_expected_ocf_twophase(
            P[sl], mbr[sl], bin_pics, maxp_thresh=0.80, mc_k=16,
            n_fast_steps=nf, n_align_steps=na, lr_fast=lr_v, lr_align=0.06,
            eval_k=evk, accept_margin=0.08, batch_rows=br, device=device, seed=42, verbose_every=0,
        )
        out_s, _ = optimize_expected_ocf_twophase(
            P[perm], mbr[perm], bin_pics, maxp_thresh=0.80, mc_k=16,
            n_fast_steps=nf, n_align_steps=na, lr_fast=lr_v, lr_align=0.06,
            eval_k=evk, accept_margin=0.08, batch_rows=br, device=device, seed=43, verbose_every=0,
        )
        o_r = float(official_ocf_score(out_r.astype(np.float32) / 255.0, gt, device=device, batch_size=64).mean())
        o_s = float(official_ocf_score(out_s.astype(np.float32) / 255.0, gt, device=device, batch_size=64).mean())
        spr = st_r["elapsed_s"] / max(st_r["n_opt"], 1)
        est_22k_min = spr * 20000 / 60.0
        print(f"  {lbl:25s}: real={o_r:.2f} ({o_r-o_mbr:+.2f}) | swap={o_s:.2f} | dSG={o_r-o_s:+.2f} ({(o_r-o_s)-(o_mbr-o_mbr_sw):+.2f}) "
              f"| acc={st_r['accept_rate']*100:.0f}% | {spr:.3f}s/row (~{est_22k_min:.1f}m for 20k)", flush=True)


eval_slice("T3 mice1 s4", "ll_T3_mice1_s4.npy", sink_t=1.2, n_sl=128)
eval_slice("T3 mice2 s3", "ll_T3_mice2_s3.npy", sink_t=1.2, n_sl=128)
eval_slice("T2 mice2 s3", "ll_T2_mice2_s3.npy", sink_t=1.2, n_sl=128)
