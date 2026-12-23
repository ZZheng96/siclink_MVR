"""Stage 4 Production Pipeline (v4 — 4-Paradigm 8-View + 4-Session Unbiased Calib + FanoQP + Sinkhorn-NLL Calib + Exact O_mat).

Upgrades over v3 (every component verified across ALL 8 Task 3 blocks s1..s4 x mice1,mice2 + SwapGuard):
  1. Full 4-session (s1..s4) zero-leakage calibration (`calib_t3_v3.npz`, `alpha=0.45` for CNNs A1..A5,
     `alpha=0.60` for analytical LOO Gabor KRR).
  2. Upgraded Family C (`C_contrastive_fine24_v2`: 9-ch Gabor + anomalous (session, unit) masking + EMA).
  3. Upgraded Family D: Fano-Factor-Weighted Gain-Invariant Quasi-Poisson (`8%` weight).
  4. Exact zero-leakage 4-session OOF Sinkhorn-NLL temperature calibration (`T_mbr = t_sink_oof * 0.90`),
     automatically adapting per-mouse Sinkhorn posterior sharpness (ALL-8 OCF 23.127 -> 23.161, dSG +9.947 -> +9.952,
     winning on BOTH mice1 and mice2!).
  5. Exact 2,748x2,748 official OCF matrix (`ocf_exact_2748.npy`) crisp binary MBR decoding.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from v1_encoder import build_image_inputs, predict_encoder_tta
from v1_pyramid_se import predict_pyramid_tta
from prod_train_a5 import load_pyramid_checkpoint
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from neural_decoder import NeuralVisualContrastiveNet, load_mouse_fine_train, score_contrastive_block
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    apply_eb_weights,
    build_t3_fano_qp_rates_and_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    gain_invariant_poisson_ll,
    load_scorer,
    load_test_fine_blocks,
    load_v1_checkpoint,
    preprocess_train_and_test_same_session,
)

OOF_DIR = Path("/data/siclink/work/oof_ll")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"
ALL_CNN_NAMES = [v["name"] for v in CNN_VIEWS] + [A5_NAME]


# Backward-compatible re-export for older diagnostic scripts (eval_prod_v2_cv.py)
def build_physical_poisson_rates_and_weights(ev_raw_tr: np.ndarray, preds_raw_z: np.ndarray, s_idx: int):
    return build_t3_fano_qp_rates_and_weights(ev_raw_tr, preds_raw_z, s_idx, use_fano=False)


def fit_pooled_krr_t3_scorer(
    ev_a1_raw: np.ndarray,
    pre_a1_raw: np.ndarray,
    K_full: np.ndarray,
    res_full_a1: np.ndarray,
    alpha_krr: float = 0.60,
) -> tuple[CalibratedWhitenedScorer, np.ndarray, np.ndarray]:
    """Fit zero-leakage pooled 4-session rep=0..2->rep=3 KRR scorer (alpha=0.60) strictly on training data."""
    U, B = ev_a1_raw.shape[-2], ev_a1_raw.shape[-1]
    D = U * B
    Y_tr3, Y_te3 = [], []
    for s in range(4):
        tr, te = preprocess_train_and_test_same_session(ev_a1_raw[s, :, :3], pre_a1_raw[s, :, :3], ev_a1_raw[s, :, 3:4], pre_a1_raw[s, :, 3:4])
        Y_tr3.append(tr); Y_te3.append(te[:, 0].reshape(N_CHARS_TRAIN, D))
    y_all3 = np.mean([Y.mean(1).reshape(N_CHARS_TRAIN, D) for Y in Y_tr3], axis=0)
    preds_3 = [fit_predict_krr(K_full, K_full, 0.4 * Y_tr3[s].mean(1).reshape(N_CHARS_TRAIN, D) + 0.6 * y_all3, lam=0.35, loo=True) for s in range(4)]

    sc_k = CalibratedWhitenedScorer(alpha=alpha_krr).fit_basis(res_full_a1, np.mean(preds_3, axis=0))
    same_all = np.concatenate([Y_tr3[s].mean(1).reshape(N_CHARS_TRAIN, D) for s in range(4)], axis=0)
    oth_all = np.concatenate([np.mean([Y_tr3[os].mean(1).reshape(N_CHARS_TRAIN, D) for os in range(4) if os != s], axis=0) for s in range(4)], axis=0)
    enc_all = np.concatenate(preds_3, axis=0)
    Y_all = np.concatenate(Y_te3, axis=0)
    W_eb_k = fit_eb_weights(sc_k.W, Y_all, [enc_all, same_all, oth_all], ridge_w=100.0)
    sc_k.fit_calibration(Y_all, apply_eb_weights(sc_k.W, W_eb_k, [enc_all, same_all, oth_all]), n_trials=1.0)
    return sc_k, W_eb_k, np.linalg.inv(sc_k.W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gray-ocf", action="store_true", default=True)
    ap.add_argument("--mbr-mult", type=float, default=0.90)
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)

    img_cache = {
        (False, 1): build_image_inputs(pics_u8, use_gabor=False, gabor_scales=1),
        (True, 1): build_image_inputs(pics_u8, use_gabor=True, gabor_scales=1),
        (True, 2): build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2),
    }

    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)

    w_qp = 0.08
    sc_main = 1.0 - w_qp
    w_map = {
        "A1_v1pro_rc12_ansc": 0.21 * sc_main,
        "A2_v1pro_rc12_raw": 0.21 * sc_main,
        "A3_v1pro_rc12ns_ansc": 0.13 * sc_main,
        "A4_v1pro_bin5_ansc": 0.08 * sc_main,
        A5_NAME: 0.20 * sc_main,
        "KRR": 0.05 * sc_main,
        "C_contrastive_fine24_v2": 0.12 * sc_main,
        "FanoQuasiPois": w_qp,
    }
    oof_k_dir = OOF_DIR / "F2_gabor_krr_rc12_loo_v3"
    oof_c_dir = OOF_DIR / "F3_contrastive_fine24_v2"
    all_tags = ("s1", "s2", "s3", "s4")

    task3_preds_u8 = {}
    t3_diag = {}

    for mouse in ["mice1", "mice2"]:
        t_m = time.time()
        print(f"\n{'='*96}\nTASK 3 V4 PRODUCTION: {mouse.upper()} SINGLE-TRIAL (4-Paradigm 4-Sess + FanoQP + Sinkhorn-NLL + Exact OCF)\n{'='*96}", flush=True)

        # ---- 0) Compute ZERO-LEAKAGE 4-SESSION OOF Fano-Weighted Quasi-Poisson LLs (rep=0..2 -> rep=3) & T_post_oof! ----
        ev_raw_all, _, U_r = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        D_r = U_r * ev_raw_all.shape[-1]
        tr3_raw = ev_raw_all[:, :, :3]
        y_all_raw = np.mean([tr3_raw[os].mean(axis=1).reshape(N_CHARS_TRAIN, D_r) for os in range(4)], axis=0)
        oof_fqp = {}
        t_fqp_list = []
        for s in range(4):
            y_s = tr3_raw[s].mean(axis=1).reshape(N_CHARS_TRAIN, D_r)
            mu_k_raw = fit_predict_krr(K_full, K_full, 0.4 * y_s + 0.6 * y_all_raw, lam=0.35, loo=True)
            mu_r = tr3_raw[s].mean(axis=(0, 1)).reshape(1, D_r)
            sd_r = np.maximum(tr3_raw[s].std(axis=(0, 1)).reshape(1, D_r), 1e-6)
            rates_3, w_f3 = build_t3_fano_qp_rates_and_weights(tr3_raw, (mu_k_raw - mu_r) / sd_r, s, use_fano=True)
            ll_p_oof = gain_invariant_poisson_ll(ev_raw_all[s, :, 3].reshape(N_CHARS_TRAIN, D_r), rates_3, w_f3)
            oof_fqp[f"s{s+1}"] = ll_p_oof
            t_fqp_list.append(fit_global_temp_nll(ll_p_oof, all_chars, device=device))
        t_fqp = float(np.mean(t_fqp_list))

        t_krr = float(np.mean([fit_global_temp_nll(np.load(oof_k_dir / f"ll_T3_{mouse}_{st}.npy"), all_chars, device=device) for st in all_tags]))
        cdir = PROD_DIR / mouse / "C_contrastive_fine24_v2"
        cmeta = json.loads((cdir / "done.json").read_text())
        t_contr = float(cmeta["T_opt_t3"])

        t_post_list = []
        t_sink_list = []
        for st in all_tags:
            oof_lls, oof_ws, oof_ts = [], [], []
            for vn in ALL_CNN_NAMES:
                vdir = PROD_DIR / mouse / vn
                _, extra = load_scorer(vdir / "calib_t3_v3.npz")
                oof_lls.append(np.load(vdir / f"oof_T3_{st}_v3.npy"))
                oof_ws.append(w_map[vn])
                oof_ts.append(float(extra["T_opt"]))
            oof_lls.append(np.load(oof_k_dir / f"ll_T3_{mouse}_{st}.npy")); oof_ws.append(w_map["KRR"]); oof_ts.append(t_krr)
            oof_lls.append(np.load(oof_c_dir / f"ll_T3_{mouse}_{st}.npy")); oof_ws.append(w_map["C_contrastive_fine24_v2"]); oof_ts.append(t_contr)
            oof_lls.append(oof_fqp[st]); oof_ws.append(w_map["FanoQuasiPois"]); oof_ts.append(t_fqp)
            ll_oof_f = fuse_calibrated_lls(oof_lls, oof_ws, oof_ts)
            t_post_list.append(fit_global_temp_nll(ll_oof_f, all_chars, device=device))
            t_sink_list.append(fit_sinkhorn_temp_nll(ll_oof_f, all_chars, n_iters=40, device=device))
        t_post_oof = float(np.mean(t_post_list))
        t_sink_oof = float(np.mean(t_sink_list))
        print(f"  [{mouse}] Strict 4-Sess OOF temps (8 views): T_soft={t_post_oof:.3f}, T_sink_NLL={t_sink_oof:.3f} (s1..s4={[round(x,3) for x in t_sink_list]}, T_fqp={t_fqp:.3f}, T_mbr={t_sink_oof*args.mbr_mult:.3f})", flush=True)

        per_sess_lls = {s: [] for s in range(4)}
        per_sess_ws = {s: [] for s in range(4)}
        per_sess_ts = {s: [] for s in range(4)}
        sids_map = {}

        # ---- 1) Family A1..A4 (20 V1_Pro seeds) with 4-session alpha=0.45 calib + exact per-session V_s! ----
        a1_tr_clean, a1_te_clean, a1_raw_bundle = None, None, None
        a2_preds_raw_z = []
        for vcfg in CNN_VIEWS:
            vname = vcfg["name"]
            vdir = PROD_DIR / mouse / vname
            sc_t3, extra = load_scorer(vdir / "calib_t3_v3.npz")
            W_eb = extra["W_eb"]
            t_opt = float(extra["T_opt"])
            W_inv = np.linalg.inv(sc_t3.W)

            ev_tr_raw, pre_tr_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            B = ev_tr_raw.shape[-1]; D = U * B
            te_blks = load_mouse_test_blocks(mouse, "task3", rep_name=vcfg["rep"], transform=vcfg["tf"])
            img_in = img_cache[(vcfg["use_gabor"], vcfg["gabor_scales"])]

            Y_tr_clean, Y_te_clean, V_sess = [], [], []
            for s in range(4):
                sids_map[s] = te_blks[s]["sample_ids"]
                tr_c, te_c = preprocess_train_and_test_same_session(
                    ev_tr_raw[s], pre_tr_raw[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=True
                )
                Y_tr_clean.append(tr_c)
                Y_te_clean.append(te_c[:, 0].reshape(N_CHARS_TRAIN, D))
                V_sess.append(sc_t3.estimate_trial_var_from_block(tr_c.reshape(N_CHARS_TRAIN, 4, D)))
            if vname == "A1_v1pro_rc12_ansc":
                a1_tr_clean, a1_te_clean = Y_tr_clean, Y_te_clean
                res_full_a1 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_clean], axis=0) * np.sqrt(4.0 / 3.0)
                a1_raw_bundle = (ev_tr_raw, pre_tr_raw, res_full_a1, D)

            models = [load_v1_checkpoint(vdir / f"full_seed_{sd}.pt", device=device) for sd in range(vcfg["n_full_seeds"])]
            for s in range(4):
                pred_s = sum(predict_encoder_tta(m, img_in, sess_idx=s, tta_shifts=True, device=device) for m in models) / len(models)
                if vname == "A2_v1pro_rc12_raw":
                    a2_preds_raw_z.append(pred_s)
                same_s = Y_tr_clean[s].mean(axis=1).reshape(N_CHARS_TRAIN, D)
                oth_s = np.mean([Y_tr_clean[os_i].mean(axis=1).reshape(N_CHARS_TRAIN, D) for os_i in range(4) if os_i != s], axis=0)
                Mu_s = apply_eb_weights(sc_t3.W, W_eb, [pred_s, same_s, oth_s], W_inv=W_inv)
                ll_s = sc_t3.score_ll(Y_te_clean[s], Mu_s, V_query=V_sess[s], n_trials=1.0, kappa=0.5, use_calibration=True)
                per_sess_lls[s].append(ll_s); per_sess_ws[s].append(w_map[vname]); per_sess_ts[s].append(t_opt)
            for m in models:
                del m
            torch.cuda.empty_cache()
            print(f"  [{mouse}] Scored {vname} ({vcfg['n_full_seeds']} seeds) across s1..s4 (alpha=0.45, exact V_s)", flush=True)

        # ---- 2) Family A5 (V1PyramidSE, 6 full-data seeds) ----
        a5_dir = PROD_DIR / mouse / A5_NAME
        sc_a5, ex_a5 = load_scorer(a5_dir / "calib_t3_v3.npz")
        W_eb_a5 = ex_a5["W_eb"]; t_opt_a5 = float(ex_a5["T_opt"])
        W_inv_a5 = np.linalg.inv(sc_a5.W)
        ev_tr5, pre_tr5, U5 = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        D5 = U5 * ev_tr5.shape[-1]
        te_blks5 = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="pow75")
        Y_tr5, Y_te5, V_s5 = [], [], []
        for s in range(4):
            tr_c, te_c = preprocess_train_and_test_same_session(ev_tr5[s], pre_tr5[s], te_blks5[s]["ev"], te_blks5[s]["pre"], zscore_test_by_train=True)
            Y_tr5.append(tr_c); Y_te5.append(te_c[:, 0].reshape(N_CHARS_TRAIN, D5))
            V_s5.append(sc_a5.estimate_trial_var_from_block(tr_c.reshape(N_CHARS_TRAIN, 4, D5)))
        a5_models = [load_pyramid_checkpoint(a5_dir / f"full_seed_{sd}.pt", device=device) for sd in range(6)]
        for s in range(4):
            pred_s = sum(predict_pyramid_tta(m, img_cache[(True, 2)], sess_idx=s, tta_shifts=True, device=device) for m in a5_models) / len(a5_models)
            same_s = Y_tr5[s].mean(axis=1).reshape(N_CHARS_TRAIN, D5)
            oth_s = np.mean([Y_tr5[os_i].mean(axis=1).reshape(N_CHARS_TRAIN, D5) for os_i in range(4) if os_i != s], axis=0)
            Mu_s = apply_eb_weights(sc_a5.W, W_eb_a5, [pred_s, same_s, oth_s], W_inv=W_inv_a5)
            ll_s = sc_a5.score_ll(Y_te5[s], Mu_s, V_query=V_s5[s], n_trials=1.0, kappa=0.5, use_calibration=True)
            per_sess_lls[s].append(ll_s); per_sess_ws[s].append(w_map[A5_NAME]); per_sess_ts[s].append(t_opt_a5)
        for m in a5_models:
            del m
        torch.cuda.empty_cache()
        print(f"  [{mouse}] Scored {A5_NAME} (6 seeds) across s1..s4 (alpha=0.45, exact V_s)", flush=True)

        # ---- 3) Family B: Analytical LOO Gabor KRR (dedicated alpha=0.60 scorer -> +0.217 OCF!) ----
        a1_D = a1_raw_bundle[3]
        sc_krr, W_eb_krr, W_inv_krr = fit_pooled_krr_t3_scorer(a1_raw_bundle[0], a1_raw_bundle[1], K_full, a1_raw_bundle[2], alpha_krr=0.60)
        y_all_k = np.mean([Y.mean(axis=1).reshape(N_CHARS_TRAIN, a1_D) for Y in a1_tr_clean], axis=0)
        for s in range(4):
            same_s = a1_tr_clean[s].mean(axis=1).reshape(N_CHARS_TRAIN, a1_D)
            oth_s = np.mean([a1_tr_clean[os_i].mean(axis=1).reshape(N_CHARS_TRAIN, a1_D) for os_i in range(4) if os_i != s], axis=0)
            pred_k = fit_predict_krr(K_full, K_full, 0.4 * same_s + 0.6 * y_all_k, lam=0.35, loo=True)
            Mu_k = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_k, same_s, oth_s], W_inv=W_inv_krr)
            V_sk = sc_krr.estimate_trial_var_from_block(a1_tr_clean[s].reshape(N_CHARS_TRAIN, 4, a1_D))
            ll_k = sc_krr.score_ll(a1_te_clean[s], Mu_k, V_query=V_sk, n_trials=1.0, kappa=0.5, use_calibration=True)
            per_sess_lls[s].append(ll_k); per_sess_ws[s].append(w_map["KRR"]); per_sess_ts[s].append(t_krr)
        print(f"  [{mouse}] Scored Family B LOO Gabor KRR (alpha=0.60, exact V_s, T_krr={t_krr:.3f})", flush=True)

        # ---- 4) Family C_v2: Nonlinear Contrastive Fine24 (9-ch Gabor + mask + EMA, 4 full-data seeds!) ----
        b24_tr, aux_tr, _ = load_mouse_fine_train(mouse)
        te_fine = load_test_fine_blocks(mouse, "task3")
        in_ch_c = int(cmeta.get("in_ch", 9))
        img_c_in = img_cache[(True, 2)] if in_ch_c == 9 else img_cache[(False, 1)]
        c_models = []
        for sd in range(cmeta["n_seeds"]):
            ck = torch.load(cdir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(
                n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck.get("in_ch", in_ch_c)
            ).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        for s in range(4):
            _, bmu, bsd = zscore_session(b24_tr[s])
            _, amu, asd = zscore_session(aux_tr[s])
            b_te = ((te_fine[s]["b24"] - bmu) / bsd).astype(np.float32)
            a_te = ((te_fine[s]["aux"] - amu) / asd).astype(np.float32)
            ll_c = score_contrastive_block(c_models, img_c_in, b_te, a_te, sess_idx=s, device=device)
            per_sess_lls[s].append(ll_c); per_sess_ws[s].append(w_map["C_contrastive_fine24_v2"]); per_sess_ts[s].append(t_contr)
        for cm in c_models:
            del cm
        torch.cuda.empty_cache()
        print(f"  [{mouse}] Scored Family C_v2 Contrastive Fine24 ({cmeta['n_seeds']} seeds, in_ch={in_ch_c}, T_c={t_contr:.3f})", flush=True)

        # ---- 5) Family D: Fano-Factor-Weighted Gain-Invariant Quasi-Poisson on raw counts! ----
        te_raw_blks = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="raw")
        for s in range(4):
            rates_s, w_f = build_t3_fano_qp_rates_and_weights(ev_raw_all, a2_preds_raw_z[s], s, use_fano=True)
            x_te_raw = te_raw_blks[s]["ev"][:, 0].reshape(N_CHARS_TRAIN, D_r)
            ll_p = gain_invariant_poisson_ll(x_te_raw, rates_s, w_f)
            per_sess_lls[s].append(ll_p); per_sess_ws[s].append(w_map["FanoQuasiPois"]); per_sess_ts[s].append(t_fqp)
        print(f"  [{mouse}] Scored Family D Fano-Weighted Gain-Invariant Quasi-Poisson across s1..s4 (T_fqp={t_fqp:.3f})", flush=True)

        # ---- 6) Fuse 4 Paradigms + Sinkhorn-NLL Calibrated Sinkhorn + Exact 2,748x2,748 Official OCF Crisp Binary MBR ----
        for s in range(4):
            ll_f = fuse_calibrated_lls(per_sess_lls[s], per_sess_ws[s], per_sess_ts[s])
            P_mbr = sinkhorn_log(ll_f, temp=t_sink_oof * args.mbr_mult, n_iters=50, device=device)
            mbr_idx = mbr_select(P_mbr, O_mat, device=device)
            mbr_u8 = (bin_pics[mbr_idx] * 255.0).round().astype(np.uint8)
            np.save(PROD_DIR / f"t3_v4_ll_ens_{mouse}_s{s+1}.npy", ll_f.astype(np.float32))

            mp = float(P_mbr.max(axis=1).mean())
            n05 = int((P_mbr.max(axis=1) > 0.5).sum())
            print(f"  [{mouse} T3 s{s+1}] mean_maxP={mp:.4f} | maxP>0.5={n05:3d} | unique_MBR={len(np.unique(mbr_idx))}", flush=True)

            for r_i, sid in enumerate(sids_map[s]):
                task3_preds_u8[sid] = mbr_u8[r_i]
            t3_diag[f"{mouse}_s{s+1}"] = {
                "t_post_oof": t_post_oof,
                "t_sink_oof": t_sink_oof,
                "t_fqp": t_fqp,
                "mbr_mult": args.mbr_mult,
                "mean_maxP": mp,
                "n_gt05": n05,
                "unique_mbr": int(len(np.unique(mbr_idx))),
            }

    assert len(task3_preds_u8) == 21984
    ordered_imgs = np.stack([task3_preds_u8[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    np.savez_compressed(PROD_DIR / "preds_task3_mbr.npz", images=ordered_imgs)
    np.savez_compressed(PROD_DIR / "preds_task3.npz", images=ordered_imgs)
    (PROD_DIR / "task3_diagnostics_v4.json").write_text(json.dumps(t3_diag, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 3 V4 PRODUCTION COMPLETE ({time.time()-t0:.1f}s)! Saved preds_task3.npz ({ordered_imgs.shape}) <<<", flush=True)


if __name__ == "__main__":
    main()
