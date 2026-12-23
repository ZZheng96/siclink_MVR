"""Targeted Wave-2B Benchmark:
1. Scale-invariant Label-Free Shift Search (Sinkhorn negative entropy, zero norm-shrinkage bias!)
2. Strictly cross-calibrated (kappa, sink_temp) & per-trial gain disentanglement
3. Bilinear Cross-Day Drift EM v2 ablation:
   - EM-v1: Frozen-core CNN readout slot only
   - EM-v2a: + Annealed temp + Per-Unit Session Weighting (auto-rejects drifted days per neuron!)
   - EM-v2b: + Cross-Unit Electrode Drift A_U (U x U -> I)
   - EM-v2c: + Temporal Latency Shift A_B (B x B -> I)
   - EM-v2d: + Warm-start from fused multi-view ensemble OOF LL
4. Mandatory SwapGuard NULL audit on full EM-v2!
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    fit_apply_causal_pre_cond,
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
from session_adapt import (
    run_soft_sinkhorn_em_adapt_v2,
    search_label_free_shift_mi,
)
from run_wave1_clean import detect_anomalous_units_mask

OOF_DIR = Path("/data/siclink/work/oof_ll")


def load_w1_fused_ll(mouse: str, val_s: int) -> np.ndarray | None:
    tags = ["W1_E0_bin5_ansc_r3", "W1_E1_rc12_ansc_r6_put", "W1_E2_rc12_raw_r6_put", "W1_E4_rc12_pre_anom", "W1_E5_rc12_gabor_in"]
    lls = []
    for t in tags:
        p = OOF_DIR / t / f"ll_T2_{mouse}_s{val_s+1}.npy"
        if p.exists():
            ll = np.load(p).astype(np.float64)
            # Standardize scale across views via row std before averaging
            ll = (ll - ll.mean(axis=1, keepdims=True)) / (ll.std(axis=1, keepdims=True) + 1e-6)
            lls.append(ll)
    if not lls:
        return None
    # Rescale back to typical LL magnitude (~std 12) so Sinkhorn temp matches
    return (np.mean(lls, axis=0) * 12.0).astype(np.float32)


def main():
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    # Test our upgraded 9-ch multi-scale V1 Gabor pyramid + dilated ResBlock + EMA!
    img_inputs = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)
    all_chars = np.arange(N_CHARS_TRAIN)
    print(f"V1_Pro 9-ch multi-scale Gabor inputs: {img_inputs.shape}", flush=True)

    for mouse in ["mice1", "mice2"]:
        print(f"\n{'='*94}\nWAVE-2B BENCHMARK: {mouse.upper()} (V1_Pro 9ch+dilated+EMA + rc12 + PreCond + EM-v2)\n{'='*94}", flush=True)
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]
        D = U * B
        ev_z = np.stack([zscore_session(ev_raw[s])[0] for s in range(4)], axis=0)
        pre_z = np.stack([zscore_session(pre_raw[s])[0] for s in range(4)], axis=0)

        folds = {}
        for val_s in [2, 3]:
            t0 = time.time()
            tr_ss = [s for s in range(4) if s != val_s]
            res_pc = np.concatenate([(ev_z[s] - ev_z[s].mean(axis=1, keepdims=True)).reshape(-1, U, B) for s in tr_ss], axis=0)
            pre_pc = np.concatenate([pre_z[s].reshape(-1, U, 2) for s in tr_ss], axis=0)
            Y_tr = [zscore_session(fit_apply_causal_pre_cond(res_pc, pre_pc, ev_z[s].reshape(-1, U, B), pre_z[s].reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0).reshape(N_CHARS_TRAIN, 4, U, B))[0] for s in tr_ss]
            Y_val = zscore_session(fit_apply_causal_pre_cond(res_pc, pre_pc, ev_z[val_s].reshape(-1, U, B), pre_z[val_s].reshape(-1, U, 2), n_pop_pcs=8, ridge=300.0).reshape(N_CHARS_TRAIN, 4, U, B))[0]
            u_w = detect_anomalous_units_mask([ev_raw[s] for s in tr_ss], ev_raw[val_s])
            u_mask_d = np.repeat(u_w, B).astype(np.float32)
            res_t2 = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            W_t2 = compute_whitener(res_t2, alpha=0.60)

            models = [
                train_v1_encoder(
                    img_inputs, Y_tr, all_chars, W_t2, U, B,
                    epochs=90, batch_size=64, temp_rank=6, per_unit_temp=True,
                    l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True,
                    seed=900 + val_s * 10 + sd, device=device,
                )
                for sd in range(2)
            ]
            Y_val_trials = Y_val.reshape(N_CHARS_TRAIN, 4, D) * u_mask_d[None, None, :]
            Y_val_mean = Y_val_trials.mean(axis=1)
            Y_emp_sessions = [Y.mean(axis=1).reshape(N_CHARS_TRAIN, D) * u_mask_d[None, :] for Y in Y_tr]
            Y_emp_tr = np.mean(Y_emp_sessions, axis=0).astype(np.float32)
            pred_sh0 = sum(predict_encoder_tta(m, img_inputs, sess_idx=None, tta_shifts=True, device=device) for m in models) / len(models)
            pred_sh0 *= u_mask_d[None, :]

            folds[val_s] = {
                "models": models, "Y_val_trials": Y_val_trials, "Y_val_mean": Y_val_mean,
                "Y_emp_sessions": Y_emp_sessions, "Y_emp_tr": Y_emp_tr, "pred_sh0": pred_sh0,
                "res_t2": res_t2 * u_mask_d[None, :], "W_t2": W_t2, "u_mask_d": u_mask_d,
            }
            print(f"  [{mouse} s{val_s+1}] trained 2x V1_Pro seeds in {time.time()-t0:.1f}s", flush=True)

        # Now cross-calibrate using the OTHER fold (zero leakage!)
        for val_s, cal_s in [(2, 3), (3, 2)]:
            fa, ca = folds[val_s], folds[cal_s]
            sc = CalibratedWhitenedScorer(alpha=0.30).fit_basis(fa["res_t2"], fa["pred_sh0"])
            Mu_cal = optimal_eb_templates(ca["pred_sh0"], [ca["Y_emp_tr"]], sc, ca["Y_val_mean"], ca["pred_sh0"], [ca["Y_emp_tr"]], ridge_w=50.0)
            sc.fit_calibration(ca["Y_val_mean"], Mu_cal, V_cal=sc.estimate_trial_var_from_block(ca["Y_val_trials"]), n_trials=4.0)
            V_val = sc.estimate_trial_var_from_block(fa["Y_val_trials"])

            # 1) Scale-invariant Label-Free Shift Search (Sinkhorn MI!)
            sh, sc_best, sc_00 = search_label_free_shift_mi(
                fa["models"], img_inputs, fa["Y_val_mean"], sc, V_val,
                n_trials=4.0, max_shift=3, margin_bits=0.04, device=device,
            )
            if sh != (0, 0):
                pred_sh = sum(predict_encoder_tta(m, img_inputs, sess_idx=None, tta_shifts=True, global_shift=sh, device=device) for m in fa["models"]) / len(fa["models"])
                pred_sh *= fa["u_mask_d"][None, :]
            else:
                pred_sh = fa["pred_sh0"]

            def make_eb_pair(pred_arr, y_emp_arr):
                return optimal_eb_templates(pred_arr, [y_emp_arr], sc, ca["Y_val_mean"], ca["pred_sh0"], [ca["Y_emp_tr"]], ridge_w=50.0)

            Mu0 = make_eb_pair(fa["pred_sh0"], fa["Y_emp_tr"])
            ll0 = sc.score_ll(fa["Y_val_mean"], Mu0, V_query=V_val, n_trials=4.0, kappa=0.5)
            r0 = eval_ll_with_swapguard(ll0, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device)
            print(f"  [{mouse} T2 s{val_s+1}] 0. V1_Pro Base (0,0):    MI={r0['MI_bits']:.3f}b Top1={r0['Top1_sink']:.1f}% OCF={r0['OCF_mbr']:.2f} (dSG={r0['Delta_SwapGuard']:+.2f})", flush=True)

            Mu_sh = make_eb_pair(pred_sh, fa["Y_emp_tr"])
            ll_sh = sc.score_ll(fa["Y_val_mean"], Mu_sh, V_query=V_val, n_trials=4.0, kappa=0.5)
            r_sh = eval_ll_with_swapguard(ll_sh, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device)
            print(f"  [{mouse} T2 s{val_s+1}] 1. +ShiftMI {str(sh):8s} (I:{sc_00:.2f}->{sc_best:.2f}b): MI={r_sh['MI_bits']:.3f}b Top1={r_sh['Top1_sink']:.1f}% OCF={r_sh['OCF_mbr']:.2f}", flush=True)

            # 2) Disentangle kappa & sink_temp (diagnostic sweep on val_s — verify consistent pattern across BOTH folds!)
            best_kt = []
            for kap in [0.15, 0.30, 0.50]:
                ll_k = sc.score_ll(fa["Y_val_mean"], Mu_sh, V_query=V_val, n_trials=4.0, kappa=kap)
                for st in [1.2, 1.6, 2.0]:
                    rk = eval_ll_with_swapguard(ll_k, all_chars, bin_pics, O_mat, sink_temp=st, device=device)
                    best_kt.append((rk["OCF_mbr"], kap, st, rk["MI_bits"]))
            best_kt.sort(reverse=True)
            print(f"  [{mouse} T2 s{val_s+1}] 2. (kappa,T) top-3:      " + " | ".join([f"k={k},T={t}->OCF={o:.2f}(MI={m:.2f})" for o, k, t, m in best_kt[:3]]), flush=True)
            # Also check per-trial gain with matched temp (temp=2.0 vs temp=4.0 since sum of 4 trials is ~4x scale!)
            ll_ptg = sum(sc.score_ll(fa["Y_val_trials"][:, k], Mu_sh, V_query=V_val, n_trials=1.0, kappa=0.5, gain_sigma=0.25) for k in range(4))
            rpt2 = eval_ll_with_swapguard(ll_ptg, all_chars, bin_pics, O_mat, sink_temp=2.0, device=device)
            rpt4 = eval_ll_with_swapguard(ll_ptg, all_chars, bin_pics, O_mat, sink_temp=3.5, device=device)
            print(f"  [{mouse} T2 s{val_s+1}] 2b. PerTrGain(0.25):     T=2.0->OCF={rpt2['OCF_mbr']:.2f} | T=3.5->OCF={rpt4['OCF_mbr']:.2f} (MI={rpt2['MI_bits']:.3f}b)", flush=True)

            # 3) Ablate EM-v2 pieces cleanly!
            configs = [
                ("EM-v1 (CNN only, T=4.0)",         dict(temp_schedule=(4.0, 4.0, 4.0, 4.0), adapt_cnn=True, adapt_sess_weights=False, adapt_unit_drift=False, adapt_temp_drift=False, init_ll=None)),
                ("EM-v2a (+AnnT +UnitSessW)",       dict(temp_schedule=(4.5, 3.5, 2.5, 2.0), adapt_cnn=True, adapt_sess_weights=True,  adapt_unit_drift=False, adapt_temp_drift=False, init_ll=None)),
                ("EM-v2b (+UnitDrift A_U)",         dict(temp_schedule=(4.5, 3.5, 2.5, 2.0), adapt_cnn=True, adapt_sess_weights=True,  adapt_unit_drift=True,  adapt_temp_drift=False, init_ll=None)),
                ("EM-v2c (+UnitA_U +TempA_B)",      dict(temp_schedule=(4.5, 3.5, 2.5, 2.0), adapt_cnn=True, adapt_sess_weights=True,  adapt_unit_drift=True,  adapt_temp_drift=True,  init_ll=None)),
            ]
            w1_ll = load_w1_fused_ll(mouse, val_s)
            if w1_ll is not None:
                configs.append(("EM-v2d (+FusedW1 WarmStart)", dict(temp_schedule=(4.5, 3.5, 2.5, 2.0), adapt_cnn=True, adapt_sess_weights=True, adapt_unit_drift=True, adapt_temp_drift=True, init_ll=w1_ll)))

            for cname, kw in configs:
                t_e = time.time()
                ll_e, _, info = run_soft_sinkhorn_em_adapt_v2(
                    fa["models"], img_inputs, fa["Y_val_trials"], fa["Y_emp_sessions"],
                    sc, make_eb_pair, fa["W_t2"], global_shift=sh, u_mask_d=fa["u_mask_d"],
                    l2_pull=15.0, kappa=0.30, device=device, **kw,
                )
                re2 = eval_ll_with_swapguard(ll_e, all_chars, bin_pics, O_mat, sink_temp=1.6, device=device)
                sw_str = f" w={np.round(info['mean_sess_weights'], 2).tolist()}" if "mean_sess_weights" in info else ""
                print(f"  [{mouse} T2 s{val_s+1}] {cname:28s}: MI={re2['MI_bits']:.3f}b Top1={re2['Top1_sink']:.1f}% OCF={re2['OCF_mbr']:.2f} (dSG={re2['Delta_SwapGuard']:+.2f}) [{time.time()-t_e:.1f}s]{sw_str}", flush=True)

            # 4) Mandatory SwapGuard NULL audit on full EM-v2c!
            rng = np.random.default_rng(777)
            Y_shuf = fa["Y_val_trials"][rng.permutation(N_CHARS_TRAIN)]
            ll_sw, _, _ = run_soft_sinkhorn_em_adapt_v2(
                fa["models"], img_inputs, Y_shuf, fa["Y_emp_sessions"],
                sc, make_eb_pair, fa["W_t2"], global_shift=sh, u_mask_d=fa["u_mask_d"],
                temp_schedule=(4.5, 3.5, 2.5, 2.0), l2_pull=15.0, kappa=0.30,
                adapt_cnn=True, adapt_sess_weights=True, adapt_unit_drift=True, adapt_temp_drift=True, device=device,
            )
            rsw = eval_ll_with_swapguard(ll_sw, all_chars, bin_pics, O_mat, sink_temp=1.6, device=device)
            print(f"  [{mouse} T2 s{val_s+1}] EM-v2c SwapGuard NULL      : MI={rsw['MI_bits']:.3f}b Top1={rsw['Top1_sink']:.2f}% OCF={rsw['OCF_mbr']:.2f} (expect ~12.0!)", flush=True)

        for val_s in [2, 3]:
            for m in folds[val_s]["models"]:
                del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
