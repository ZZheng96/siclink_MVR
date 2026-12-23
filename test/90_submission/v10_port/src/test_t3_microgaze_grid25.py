"""Fast (~6 min) Zero-Leakage ALL-8 Task 3 Audit of MicroGaze Spatial Grid & Temperature:
  - 9-shift +-1px integer (control: mg9_1px, t=1.0, p=0.25 -> 24.473 base / 25.027 +Spec435)
  - 25-shift +-1px half-pixel resolution ({-1.0, -0.5, 0.0, 0.5, 1.0}^2)
  - 25-shift +-2px wider micro-saccade grid ({-2, -1, 0, 1, 2}^2)
  - temp_gaze in {0.75, 1.00}, prior_gaze in {0.15, 0.25, 0.40}, gain_sigma in {0.20, 0.25}
  - Uses 100% exact O_dir & O_exp(Spec435) table lookup -> <10s eval for all configs!
"""
from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from phase1c_kronecker_and_nullspace import fast_eval_ll_exact_omat
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import load_spec_cluster_bank, score_grid_microgaze_gpu
from prod_train_v5 import V5_CNN_VIEWS
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
)
from stn_v5 import (
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_v1_pyramid_features_warped,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_shift_aligned_krr_loo,
    predict_stn_tta,
    wait_for_free_vram,
)

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]
VIEWS7 = ALL_CNN + ["KRR_v5", "C_contrastive_fine24_v5"]
W_CLEAN_7 = np.array([0.20, 0.00, 0.14, 0.10, 0.28, 0.06, 0.22], dtype=np.float64)

GRID_9_1PX = [(float(oy), float(ox)) for oy in (-1, 0, 1) for ox in (-1, 0, 1)]
GRID_25_HALF = [(oy * 0.5, ox * 0.5) for oy in (-2, -1, 0, 1, 2) for ox in (-2, -1, 0, 1, 2)]
GRID_25_2PX = [(float(oy), float(ox)) for oy in (-2, -1, 0, 1, 2) for ox in (-2, -1, 0, 1, 2)]
UNION_SHIFTS = sorted(set(GRID_9_1PX) | set(GRID_25_HALF) | set(GRID_25_2PX))  # 41 unique shifts!


# Uses exact W-space `score_grid_microgaze_gpu` imported from `prod_task3_v5_p1` (subtracts `sc.a` from `Yw`!)


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    _, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    cfgs = [
        ("mg9_1px_gs20_t10_p25",   GRID_9_1PX,   0.20, 1.00, 0.25),
        ("mg9_1px_gs20_t08_p25",   GRID_9_1PX,   0.20, 0.80, 0.25),
        ("mg9_1px_gs25_t10_p25",   GRID_9_1PX,   0.25, 1.00, 0.25),
        ("mg25_half_gs20_t10_p25", GRID_25_HALF, 0.20, 1.00, 0.25),
        ("mg25_half_gs20_t10_p50", GRID_25_HALF, 0.20, 1.00, 0.50),
        ("mg25_half_gs20_t08_p25", GRID_25_HALF, 0.20, 0.80, 0.25),
        ("mg25_2px_gs20_t10_p25",  GRID_25_2PX,  0.20, 1.00, 0.25),
        ("mg25_2px_gs20_t10_p40",  GRID_25_2PX,  0.20, 1.00, 0.40),
        ("mg25_2px_gs20_t08_p25",  GRID_25_2PX,  0.20, 0.80, 0.25),
        ("mg25_2px_gs25_t10_p25",  GRID_25_2PX,  0.25, 1.00, 0.25),
    ]

    oof_cfg: Dict[str, Dict[Tuple[str, str, int], np.ndarray]] = {c[0]: {} for c in cfgs}
    active_cnns = [v for v in V5_CNN_VIEWS if v["name"] != "A2_v1pro_rc12_raw"]
    u_map = {sh: i for i, sh in enumerate(UNION_SHIFTS)}
    idx_9 = [u_map[sh] for sh in GRID_9_1PX]

    for mouse in ("mice1", "mice2"):
        print(f"\n>>> Computing 41-shift union predictions for {mouse} <<<", flush=True)
        for vcfg in active_cnns:
            t_v = time.time()
            vn = vcfg["name"]
            is_pyr = vcfg["is_pyramid"]
            gmod = g_map[vcfg["gabor_scales"]]
            vd = PROD_V5_DIR / mouse / vn
            ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            B = ev_raw.shape[-1]; D = U * B

            Y_tr_3, Y_val_3 = [], []
            for s in range(4):
                tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
                Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
            res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)

            wait_for_free_vram(1.8)
            models, sh_list = [], []
            for sd in range(vcfg["n_t3"]):
                m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(vd / f"t3_cal_seed_{sd}.pt", device=device)
                models.append(m); sh_list.append(sh)
            sh3 = np.mean(sh_list, axis=0).astype(np.float32)

            preds_u = np.zeros((4, len(UNION_SHIFTS), N_CHARS_TRAIN, D), dtype=np.float32)
            for s in range(4):
                pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                for ui, (oy, ox) in enumerate(UNION_SHIFTS):
                    preds_u[s, ui] = predict_stn_tta(models, raw_1ch, gmod, oy, ox, sess_idx=s, per_model_shifts=pms, tta=False, is_pyramid=is_pyr, batch_size=256, device=device)
            for m in models:
                del m
            torch.cuda.empty_cache()

            preds_tta = preds_u[:, idx_9].mean(axis=1)
            same_l = [Y_tr_3[s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
            oth_l = []
            for s in range(4):
                oths = [os for os in range(4) if os != s]
                ds = np.sqrt((sh3[oths, 0] - sh3[s, 0]) ** 2 + (sh3[oths, 1] - sh3[s, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
                oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

            sc3_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_tta.mean(0))
            W_inv3 = np.linalg.inv(sc3_b.W)
            V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3_b.W.copy(); sc_cv.V_base = sc3_b.V_base.copy()
                srcs_c = [
                    np.concatenate([preds_tta[cs] for cs in cal_ss], axis=0),
                    np.concatenate([same_l[cs] for cs in cal_ss], axis=0),
                    np.concatenate([oth_l[cs] for cs in cal_ss], axis=0),
                ]
                Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
                W_eb = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, W_eb, srcs_c, W_inv=W_inv3), n_trials=1.0)

                same_w = same_l[val_s].astype(np.float64) @ sc_cv.W
                oth_w = oth_l[val_s].astype(np.float64) @ sc_cv.W
                w0, w1, w2 = W_eb[:, 0].astype(np.float64), W_eb[:, 1].astype(np.float64), W_eb[:, 2].astype(np.float64)
                base_w = same_w * w1[None, :] + oth_w * w2[None, :]
                mu_u_w = [
                    (sc_cv.b[None, :] * ((preds_u[val_s, ui].astype(np.float64) @ sc_cv.W) * w0[None, :] + base_w)).astype(np.float32)
                    for ui in range(len(UNION_SHIFTS))
                ]

                for cname, grid, gs, tg, pg in cfgs:
                    m_list = [mu_u_w[u_map[sh]] for sh in grid]
                    oof_cfg[cname][(mouse, vn, val_s)] = score_grid_microgaze_gpu(
                        Y_val_3[val_s], m_list, grid, sc_cv, V_s3[val_s],
                        kappa=0.5, gain_sigma=gs, temp_gaze=tg, prior_gaze=pg,
                        device=device, templates_in_w_space=True,
                    )
            print(f"  [{mouse}/{vn:26s}] done in {time.time()-t_v:4.1f}s", flush=True)

        # KRR with gs=0.20 and 0.25
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        sh3 = np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / "t3_shifts.npy")
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        Y_s3_m = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]
        preds_k3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            ds = np.sqrt((sh3[:, 0] - sh3[s, 0]) ** 2 + (sh3[:, 1] - sh3[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
            w_u = np.repeat(wp[None, :], U, axis=0).astype(np.float32)
            preds_k3[s] = predict_shift_aligned_krr_loo(raw_1ch, Y_s3_m, sh3, (float(sh3[s, 0]), float(sh3[s, 1])), w_u, U, B, ref_stats, lam=0.35, device=device)
        oth_k = []
        for si in range(4):
            oths = [os for os in range(4) if os != si]
            ds = np.sqrt((sh3[oths, 0] - sh3[si, 0]) ** 2 + (sh3[oths, 1] - sh3[si, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
            oth_k.append(sum(wp[k] * Y_s3_m[os] for k, os in enumerate(oths)))
        sc3_k = CalibratedWhitenedScorer(alpha=0.60).fit_basis(res_3, preds_k3.mean(0))
        W_inv3_k = np.linalg.inv(sc3_k.W)
        V_s3_k = [sc3_k.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
        krr_gs = {0.20: {}, 0.25: {}}
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_k = CalibratedWhitenedScorer(alpha=0.60); sc_k.W = sc3_k.W.copy(); sc_k.V_base = sc3_k.V_base.copy()
            srcs_c = [np.concatenate([preds_k3[cs] for cs in cal_ss], axis=0), np.concatenate([Y_s3_m[cs] for cs in cal_ss], axis=0), np.concatenate([oth_k[cs] for cs in cal_ss], axis=0)]
            Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
            Web = fit_eb_weights(sc_k.W, Yc, srcs_c, ridge_w=100.0)
            sc_k.fit_calibration(Yc, apply_eb_weights(sc_k.W, Web, srcs_c, W_inv=W_inv3_k), n_trials=1.0)
            mu_kv = apply_eb_weights(sc_k.W, Web, [preds_k3[val_s], Y_s3_m[val_s], oth_k[val_s]], W_inv=W_inv3_k)
            for gs in (0.20, 0.25):
                krr_gs[gs][val_s] = sc_k.score_ll(Y_val_3[val_s], mu_kv, V_query=V_s3_k[val_s], n_trials=1.0, kappa=0.5, gain_sigma=gs)
        for s in range(4):
            ll_c = np.load(PROD_V5_DIR / mouse / "C_contrastive_fine24_v5" / f"oof_T3_s{s+1}.npy")
            ll_a2 = np.load(PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw" / f"oof_T3_s{s+1}.npy")
            for cname, _, gs, _, _ in cfgs:
                oof_cfg[cname][(mouse, "KRR_v5", s)] = krr_gs[gs][s]
                oof_cfg[cname][(mouse, "C_contrastive_fine24_v5", s)] = ll_c
                oof_cfg[cname][(mouse, "A2_v1pro_rc12_raw", s)] = ll_a2

    print("\n" + "=" * 124)
    print("TASK 3 ALL-8 MICROGAZE 25-SHIFT GRID AUDIT (Base_2748 O_dir & +Spec435 c0=0.85/0.95) + SWAPGUARD")
    print("=" * 124, flush=True)
    for cname, _, _, _, _ in cfgs:
        oof = oof_cfg[cname]
        t_sv = {(m, vn, s): fit_global_temp_nll(oof[(m, vn, s)], all_chars, device=device) for m in ("mice1", "mice2") for vn in VIEWS7 for s in range(4)}
        b_ocf, b_dsg, b_mi, b_t1 = [], [], [], []
        s_ocf, s_dsg = [], []
        for m in ("mice1", "mice2"):
            c0_m = 0.85 if m == "mice1" else 0.95
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                t_c = [float(np.mean([t_sv[(m, vn, cs)] for cs in cs_l])) for vn in VIEWS7]
                cal_fused = [fuse_calibrated_lls([oof[(m, vn, cs)] for vn in VIEWS7], W_CLEAN_7.tolist(), t_c) for cs in cs_l]
                t_post = float(np.mean([fit_sinkhorn_temp_nll(cf, all_chars, n_iters=40, device=device) for cf in cal_fused]))
                ll_v = fuse_calibrated_lls([oof[(m, vn, vs)] for vn in VIEWS7], W_CLEAN_7.tolist(), t_c)
                rb = fast_eval_ll_exact_omat(ll_v, all_chars, O_dir, sink_temp=t_post * 0.90, device=device)
                b_ocf.append(rb["OCF_mbr"]); b_dsg.append(rb["Delta_SwapGuard"]); b_mi.append(rb["MI_bits"]); b_t1.append(rb["Top1_sink"])
                # Spec435 + OOF c0_m (exact analytical E[OCF_null] over all 2748! perms)
                Ps = sinkhorn_log(ll_v, temp=t_post * c0_m, n_iters=50, device=device)
                act = mbr_select(Ps, O_exp, device=device)
                sr = float(O_exp[act, all_chars].mean())
                sn = float(O_exp.mean(axis=1)[act].mean())
                s_ocf.append(sr); s_dsg.append(sr - sn)
        print(
            f"  [{cname:24s}] Bin2748: {np.mean(b_ocf):6.3f} (dSG {np.mean(b_dsg):+6.3f}, MI {np.mean(b_mi):.3f}b, T1 {np.mean(b_t1):4.2f}%) | "
            f"+Spec435: {np.mean(s_ocf):6.3f} (dSG {np.mean(s_dsg):+6.3f}, m1={np.mean(s_ocf[:4]):5.2f} m2={np.mean(s_ocf[4:]):5.2f})",
            flush=True,
        )
    print(f"\nDONE in {(time.time()-t0)/60.0:.2f}m!", flush=True)


if __name__ == "__main__":
    main()
