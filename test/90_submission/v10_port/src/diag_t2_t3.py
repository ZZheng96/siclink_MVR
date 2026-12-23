"""Surgical 30-second diagnostic of Task 2 (LOSO) and Task 3 (1-trial) bottleneck on mice1.

Checks:
1. Shared readout vs mean(session readouts) & sess_gain magnitude -> exposes reg_loss.mean() bug!
2. Encoder-only vs Empirical-Bayes blend vs Calibrated (a, b, H) likelihood!
3. Optimal Sinkhorn temperature vs hardcoded temp=2.0!
4. Global pixel shift (dy, dx) on held-out session s4!
"""
import time
import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    zscore_session,
)
from v1_encoder import (
    build_image_inputs,
    compute_whitener,
    optimal_eb_templates,
    predict_encoder_tta,
    train_v1_encoder,
)

pics_u8, bin_pics = load_train_pictures()
O_mat = load_ocf_matrix()
img_inputs = build_image_inputs(pics_u8, use_gabor=False)
ev_raw, _, U = load_mouse_train_tensors("mice1", rep_name="bin5", transform="anscombe")
B = ev_raw.shape[-1]
D = U * B
ev_z = np.stack([zscore_session(ev_raw[s])[0] for s in range(4)], axis=0)

# ---- 1. TASK 2 LOSO (train s0,s1,s2 -> test s3=session4) ----
tr_ss = [0, 1, 2]
val_s = 3
Y_tr = [ev_z[s] for s in tr_ss]
Y_val = ev_z[val_s]  # (2748, 4, U, B)
res_tr = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
W_tr = compute_whitener(res_tr, alpha=0.60)
all_chars = np.arange(N_CHARS_TRAIN)

# Compare OLD weak reg (l2_delta=3.0 on .mean()) vs PROPER reg (l2_delta=300.0 on .mean(), i.e. proper per-param pull!)
for label, l2_d, l1_s in [("OLD_weak_reg(3.0)", 3.0, 1e-3), ("FIXED_strong_reg(500.0)", 500.0, 0.05)]:
    t0 = time.time()
    m = train_v1_encoder(
        img_inputs, Y_tr, all_chars, W_tr, U, B,
        epochs=90, batch_size=64, temp_rank=3, per_unit_temp=False,
        l1_spatial=l1_s, l2_delta=l2_d, seed=42, device="cuda:0",
    )
    print(f"\n=== {label} (trained in {time.time()-t0:.1f}s) ===")
    with torch.no_grad():
        print(f"  ||spatial||={m.spatial.norm().item():.3f}, ||d_spatial||={m.sess_d_spatial.flatten(1).norm(dim=1).cpu().numpy().round(3)}, "
              f"||feat_w||={m.feat_w.norm().item():.3f}, ||d_feat||={m.sess_d_feat.flatten(1).norm(dim=1).cpu().numpy().round(3)}, "
              f"sess_gain range=[{m.sess_gain.min().item():.3f}, {m.sess_gain.max().item():.3f}], mean={m.sess_gain.mean().item():.3f}")

    p_shared = predict_encoder_tta(m, img_inputs, sess_idx=None, tta_shifts=True)
    p_smean = np.mean([predict_encoder_tta(m, img_inputs, sess_idx=i, tta_shifts=True) for i in range(3)], axis=0)
    Y_val_m = Y_val.mean(axis=1).reshape(N_CHARS_TRAIN, D)
    Y_val_tr = Y_val.reshape(N_CHARS_TRAIN, 4, D)
    Y_emp_tr = np.mean([Y.mean(axis=1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr], axis=0)

    # Check raw correlation with Y_val_m!
    print(f"  Corr with val s4 mean: shared={np.corrcoef(p_shared.ravel(), Y_val_m.ravel())[0,1]:.4f}, "
          f"mean(sess0..2)={np.corrcoef(p_smean.ravel(), Y_val_m.ravel())[0,1]:.4f}, "
          f"emp_tr={np.corrcoef(Y_emp_tr.ravel(), Y_val_m.ravel())[0,1]:.4f}")

    # Test scoring variants!
    for name, Mu in [("shared_only", p_shared), ("smean_only", p_smean), ("smean+0.25emp", 0.75*p_smean + 0.25*Y_emp_tr)]:
        sc = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_tr, Mu)
        V_blk = sc.estimate_trial_var_from_block(Y_val_tr)
        # 1) Uncalibrated (b=1, H=0)
        ll_u = sc.score_ll(Y_val_m, Mu, V_query=V_blk, n_trials=4.0, use_calibration=False)
        # Check optimal temperature & Sinkhorn at T=opt_t vs T=2.0!
        r_u = eval_ll_with_swapguard(ll_u, all_chars, bin_pics, O_mat, sink_temp=2.0, eval_ocf=True)
        r_u_opt = eval_ll_with_swapguard(ll_u, all_chars, bin_pics, O_mat, sink_temp=r_u["opt_temp"], eval_ocf=True)
        print(f"    [{name:14s} uncal] MI={r_u['MI_bits']:.3f}b (optT={r_u['opt_temp']:.2f}) | "
              f"Top1={r_u['Top1_raw']:.1f}%->T2:{r_u['Top1_sink']:.1f}%/Topt:{r_u_opt['Top1_sink']:.1f}% | "
              f"OCF_mbr(T2)={r_u['OCF_mbr']:.2f}, OCF_mbr(Topt)={r_u_opt['OCF_mbr']:.2f}")

        # 2) Properly calibrated using held-out inner session! (Quick oracle check: fit cal on first 500 chars of val_s ->
        #    ONLY FOR DIAGNOSTIC upper-bound check of how much calibration itself buys!)
        sc_cal = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_tr, Mu)
        sc_cal.fit_calibration(Y_val_m[:500], Mu[:500], V_cal=V_blk, n_trials=4.0)
        ll_c = sc_cal.score_ll(Y_val_m, Mu, V_query=V_blk, n_trials=4.0, kappa=0.5, use_calibration=True)
        r_c = eval_ll_with_swapguard(ll_c, all_chars, bin_pics, O_mat, sink_temp=2.0, eval_ocf=True)
        print(f"    [{name:14s} CALIB] MI={r_c['MI_bits']:.3f}b (optT={r_c['opt_temp']:.2f}) | "
              f"Top1={r_c['Top1_raw']:.1f}%->T2:{r_c['Top1_sink']:.1f}% | OCF_mbr(T2)={r_c['OCF_mbr']:.2f} (dSG={r_c['Delta_SwapGuard']:+.2f})")

    # Check global spatial shift on s4 (dy, dx in -3..3) using smean_only!
    best_sh = (0, 0, -1e9)
    sc_sh = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_tr, p_smean)
    V_blk = sc_sh.estimate_trial_var_from_block(Y_val_tr)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            p_sh = np.mean([predict_encoder_tta(m, img_inputs, sess_idx=i, tta_shifts=False, global_shift=(dy, dx)) for i in range(3)], axis=0)
            ll_sh = sc_sh.score_ll(Y_val_m, p_sh, V_query=V_blk, n_trials=4.0, use_calibration=False)
            # Label-free shift criterion: mean logsumexp (marginal log-likelihood of test block under candidate set!)
            lse = np.log(np.exp((ll_sh - ll_sh.max(axis=1, keepdims=True)) / 2.0).sum(axis=1)).mean() + ll_sh.max(axis=1).mean() / 2.0
            if lse > best_sh[2]:
                best_sh = (dy, dx, float(lse))
    print(f"  Label-free best global shift on s4: dy={best_sh[0]}, dx={best_sh[1]}")
    del m
    torch.cuda.empty_cache()

# ---- 2. TASK 3 DIAGNOSTIC (single trial rep=3 on s4, trained strictly on reps 0..2) ----
print("\n=== TASK 3 DIAGNOSTIC (mice1 s4, 1 trial rep=3) ===")
Y_tr3 = [zscore_session(ev_raw[s, :, :3])[0] for s in range(4)]
_, mu_z, sd_z = zscore_session(ev_raw[3, :, :3])
Y_te3 = ((ev_raw[3, :, 3] - mu_z[0, 0]) / sd_z[0, 0]).reshape(N_CHARS_TRAIN, D)
res_t3 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr3], axis=0) * np.sqrt(3.0 / 2.0)
W_t3 = compute_whitener(res_t3, alpha=0.60)

m3 = train_v1_encoder(
    img_inputs, Y_tr3, all_chars, W_t3, U, B,
    epochs=90, batch_size=64, temp_rank=3, per_unit_temp=False,
    l1_spatial=0.05, l2_delta=500.0, seed=42, device="cuda:0",
)
p_t3 = predict_encoder_tta(m3, img_inputs, sess_idx=3, tta_shifts=True)
same3 = Y_tr3[3].mean(axis=1).reshape(N_CHARS_TRAIN, D)
other3 = np.mean([Y_tr3[s].mean(axis=1).reshape(N_CHARS_TRAIN, D) for s in range(3)], axis=0)

for name, Mu in [
    ("enc_only", p_t3),
    ("enc+0.2same+0.2oth", 0.6*p_t3 + 0.2*same3 + 0.2*other3),
    ("enc+0.1same+0.1oth", 0.8*p_t3 + 0.1*same3 + 0.1*other3),
]:
    sc = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t3, Mu)
    ll_u = sc.score_ll(Y_te3, Mu, n_trials=1.0, use_calibration=False)
    r_u = eval_ll_with_swapguard(ll_u, all_chars, bin_pics, O_mat, sink_temp=2.0, eval_ocf=True)
    # Diagnostic calibrated check
    sc.fit_calibration(Y_te3[:500], Mu[:500], n_trials=1.0)
    ll_c = sc.score_ll(Y_te3, Mu, n_trials=1.0, kappa=0.5, use_calibration=True)
    r_c = eval_ll_with_swapguard(ll_c, all_chars, bin_pics, O_mat, sink_temp=2.0, eval_ocf=True)
    print(f"  [{name:20s}] uncal: MI={r_u['MI_bits']:.3f}b Top1={r_u['Top1_raw']:.1f}%->{r_u['Top1_sink']:.1f}% OCF={r_u['OCF_mbr']:.2f} | "
          f"CALIB: MI={r_c['MI_bits']:.3f}b Top1={r_c['Top1_raw']:.1f}%->{r_c['Top1_sink']:.1f}% OCF={r_c['OCF_mbr']:.2f} (dSG={r_c['Delta_SwapGuard']:+.2f})")
