"""Phase 1B:
  Part 1B-1: Task 3 Single-Trial Mixture MicroGaze (9 sharp shifted templates, exact log-sum-exp)
             + Closed-Form Multiplicative Trial Gain (`ptGain`, `gain_sigma in {0.0, 0.15, 0.20, 0.25}`)
             across ALL 8 Task 3 OOF blocks (`W_CLEAN`, zero leakage from rep=3) + SwapGuard!
  Part 1B-2: Fast ~3-Min v5 Blind Cross-Mouse Audit on Expanded Task 1 Pool
             `T0 + T1 + T2 + T3 + T6` (including `u300 x train_2748` mixed 2-part IDS) vs `T0 + T3`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from gabor_krr import build_mixed_kernel, fit_predict_krr
from neural_decoder import NeuralVisualContrastiveNet
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    preprocess_train_and_test_same_session,
)
from prod_task1 import run_subset_prior_em
from prod_train_v5 import V5_CNN_VIEWS
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
    zscore_session,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_v1_pyramid_features_warped,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_shift_aligned_krr_loo,
    predict_stn_tta,
    score_contrastive_block_warped,
    wait_for_free_vram,
)

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]
VIEWS7 = ALL_CNN + ["KRR_v5", "C_contrastive_fine24_v5"]
W_CLEAN_7 = np.array([0.20, 0.00, 0.14, 0.10, 0.28, 0.06, 0.22], dtype=np.float64)
SHIFTS9 = [(oy, ox) for oy in (-1, 0, 1) for ox in (-1, 0, 1)]


# =============================================================================
# PART 1B-1: TASK 3 SINGLE-TRIAL 9-SHIFT MIXTURE MICROGAZE + PTGAIN (ALL-8 CV)
# =============================================================================
@torch.no_grad()
def predict_stn_9shifts(
    models: list,
    per_model_shifts: List[Tuple[float, float]],
    raw_1ch: np.ndarray,
    gabor_mod: DifferentiableGabor,
    sess_idx: int,
    is_pyramid: bool = False,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Return all 9 individual sharp shift predictions (9, N, D) at per_model_shifts + (oy, ox)."""
    N = len(raw_1ch)
    D = models[0].n_units * models[0].n_bins
    out = np.zeros((9, N, D), dtype=np.float32)
    for si, (oy, ox) in enumerate(SHIFTS9):
        out[si] = predict_stn_tta(
            models,
            raw_1ch,
            gabor_mod,
            float(oy),
            float(ox),
            sess_idx=sess_idx,
            per_model_shifts=per_model_shifts,
            tta=False,
            is_pyramid=is_pyramid,
            batch_size=batch_size,
            device=device,
        )
    return out


@torch.no_grad()
def score_t3_microgaze_gpu(
    Y_query: np.ndarray,
    mu9_w: List[np.ndarray],
    sc: CalibratedWhitenedScorer,
    V_blk: np.ndarray,
    kappa: float = 0.5,
    gain_sigma: float = 0.20,
    temp_gaze: float = 1.5,
    prior_gaze: float = 0.25,
    device: str = "cuda:0",
    templates_in_w_space: bool = True,
) -> np.ndarray:
    """Exact single-trial (K_tr=1) log-sum-exp mixture over 9 sharp calibrated templates + closed-form ptGain.

    Exact match to `CalibratedWhitenedScorer.score_ll`: subtracts `sc.a` from `Y_query @ sc.W` so
    multiplicative trial gain scales only `sc.b * (mu_eb @ sc.W)` (not the intercept `sc.a`).
    """
    wait_for_free_vram(1.5)
    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    a_t = torch.as_tensor(sc.a, dtype=torch.float32, device=device)
    b_t = torch.as_tensor(sc.b, dtype=torch.float32, device=device)
    var_1 = np.maximum(V_blk + float(kappa) * sc.H, 1e-5)
    isd_1 = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)
    lp9_t = torch.tensor(
        [-float(prior_gaze) * (oy * oy + ox * ox) for oy, ox in SHIFTS9],
        dtype=torch.float32,
        device=device,
    )[:, None, None]

    Yw = ((torch.as_tensor(Y_query, dtype=torch.float32, device=device) @ W_t) - a_t[None, :]) * isd_1[None, :]
    yn2 = Yw.square().sum(dim=1)[:, None]
    sg2 = float(gain_sigma) ** 2

    s_list = []
    for si in range(9):
        if templates_in_w_space:
            Pw = torch.as_tensor(mu9_w[si], dtype=torch.float32, device=device) * isd_1[None, :]
        else:
            Pw = ((torch.as_tensor(mu9_w[si], dtype=torch.float32, device=device) @ W_t) * b_t[None, :]) * isd_1[None, :]
        pn2 = Pw.square().sum(dim=1)[None, :]
        yp = Yw @ Pw.T
        d2 = (yn2 + pn2 - 2.0 * yp).clamp_min(0.0)
        if sg2 > 0.0:
            proj = yp - pn2
            denom = 1.0 + sg2 * pn2
            d2_m = (d2 - (sg2 * proj.square()) / denom).clamp_min(0.0)
            s_list.append(-0.5 * (d2_m + torch.log(denom)))
        else:
            s_list.append(-0.5 * d2)
        del Pw, pn2, yp, d2

    ll_out = torch.logsumexp(torch.stack(s_list, dim=0) / float(temp_gaze) + lp9_t, dim=0) * float(temp_gaze)
    out_np = ll_out.cpu().numpy().astype(np.float32)
    del W_t, a_t, b_t, isd_1, Yw, yn2, s_list, ll_out
    torch.cuda.empty_cache()
    return out_np


def run_part_1b1_t3_microgaze(device: str = "cuda:0") -> dict:
    print("=" * 120)
    print("PHASE 1B-1: TASK 3 SINGLE-TRIAL 9-SHIFT MIXTURE MICROGAZE + PTGAIN (ALL-8 ZERO-LEAKAGE CV + SWAPGUARD)")
    print("=" * 120, flush=True)
    t0 = time.time()
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    # Configurations to benchmark cleanly across ALL 8 blocks
    # mode: 'tta' (baseline TTA avg), 'mg_sharp' (direct 9 sharp templates), 'mg_center' (TTA + delta from center)
    cfgs = [
        ("base_tta_gs00", "tta", 0.00, 1.5, 0.25),
        ("tta_gs15", "tta", 0.15, 1.5, 0.25),
        ("tta_gs20", "tta", 0.20, 1.5, 0.25),
        ("tta_gs25", "tta", 0.25, 1.5, 0.25),
        ("mg_sharp_gs00_t15_p25", "mg_sharp", 0.00, 1.5, 0.25),
        ("mg_sharp_gs15_t15_p25", "mg_sharp", 0.15, 1.5, 0.25),
        ("mg_sharp_gs20_t15_p25", "mg_sharp", 0.20, 1.5, 0.25),
        ("mg_sharp_gs25_t15_p25", "mg_sharp", 0.25, 1.5, 0.25),
        ("mg_sharp_gs20_t10_p25", "mg_sharp", 0.20, 1.0, 0.25),
        ("mg_sharp_gs20_t20_p25", "mg_sharp", 0.20, 2.0, 0.25),
        ("mg_sharp_gs20_t15_p15", "mg_sharp", 0.20, 1.5, 0.15),
        ("mg_sharp_gs20_t15_p40", "mg_sharp", 0.20, 1.5, 0.40),
        ("mg_ctr_gs00_t15_p25", "mg_center", 0.00, 1.5, 0.25),
        ("mg_ctr_gs20_t15_p25", "mg_center", 0.20, 1.5, 0.25),
        ("mg_ctr_gs25_t15_p25", "mg_center", 0.25, 1.5, 0.25),
    ]

    # Store per-(cfg, mouse, vn, s) LLs so we can run exact leak-free cross-session fusion & temp cal!
    oof_cfg: Dict[str, Dict[Tuple[str, str, int], np.ndarray]] = {c[0]: {} for c in cfgs}
    active_cnns = [v for v in V5_CNN_VIEWS if v["name"] != "A2_v1pro_rc12_raw"]

    for mouse in ("mice1", "mice2"):
        print(f"\n  >>> Computing ALL-4 T3 OOF LLs for {mouse} (active W_CLEAN views) <<<", flush=True)

        # 1) Active CNN views: A1, A3, A4, A5
        for vcfg in active_cnns:
            t_v = time.time()
            vname = vcfg["name"]
            is_pyr = vcfg["is_pyramid"]
            gmod = g_map[vcfg["gabor_scales"]]
            vdir = PROD_V5_DIR / mouse / vname
            ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            B = ev_raw.shape[-1]
            D = U * B

            Y_tr_3, Y_val_3 = [], []
            for s in range(4):
                tr3, te1 = preprocess_train_and_test_same_session(
                    ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4]
                )
                Y_tr_3.append(tr3)
                Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
            res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)

            wait_for_free_vram(1.8)
            models, sh_list = [], []
            for sd in range(vcfg["n_t3"]):
                m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(
                    vdir / f"t3_cal_seed_{sd}.pt", device=device
                )
                models.append(m)
                sh_list.append(sh)
            sh3 = np.mean(sh_list, axis=0).astype(np.float32)

            # Predict all 9 individual sharp shifts per session ONCE!
            preds9 = np.zeros((4, 9, N_CHARS_TRAIN, D), dtype=np.float32)
            for s in range(4):
                pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                preds9[s] = predict_stn_9shifts(models, pms, raw_1ch, gmod, sess_idx=s, is_pyramid=is_pyr, batch_size=256, device=device)
            for m in models:
                del m
            torch.cuda.empty_cache()

            preds_tta = preds9.mean(axis=1)  # exact TTA=True mean template!
            same_list = [Y_tr_3[s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
            oth_list = []
            for s in range(4):
                oths = [os for os in range(4) if os != s]
                ds = np.sqrt((sh3[oths, 0] - sh3[s, 0]) ** 2 + (sh3[oths, 1] - sh3[s, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2)
                wp /= np.maximum(wp.sum(), 1e-8)
                oth_list.append(sum(wp[k] * same_list[os] for k, os in enumerate(oths)))

            sc3_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_tta.mean(0))
            W_inv3 = np.linalg.inv(sc3_b.W)
            V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

            # Exact 4-fold leak-free calibration matching prod_train_v5.py!
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                sc_cv3 = CalibratedWhitenedScorer(alpha=0.45)
                sc_cv3.W = sc3_b.W.copy()
                sc_cv3.V_base = sc3_b.V_base.copy()
                srcs_c = [
                    np.concatenate([preds_tta[cs] for cs in cal_ss], axis=0),
                    np.concatenate([same_list[cs] for cs in cal_ss], axis=0),
                    np.concatenate([oth_list[cs] for cs in cal_ss], axis=0),
                ]
                Y_c = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
                W_eb3 = fit_eb_weights(sc_cv3.W, Y_c, srcs_c, ridge_w=100.0)
                sc_cv3.fit_calibration(Y_c, apply_eb_weights(sc_cv3.W, W_eb3, srcs_c, W_inv=W_inv3), n_trials=1.0)

                # Precompute calibrated TTA template & 9 sharp calibrated templates directly in W-space (`sc.b * mw`)!
                mu_eb_tta = apply_eb_weights(sc_cv3.W, W_eb3, [preds_tta[val_s], same_list[val_s], oth_list[val_s]], W_inv=W_inv3)
                same_w = same_list[val_s].astype(np.float64) @ sc_cv3.W
                oth_w = oth_list[val_s].astype(np.float64) @ sc_cv3.W
                w0, w1, w2 = W_eb3[:, 0].astype(np.float64), W_eb3[:, 1].astype(np.float64), W_eb3[:, 2].astype(np.float64)
                base_w = same_w * w1[None, :] + oth_w * w2[None, :]
                mu_w_tta = (sc_cv3.b[None, :] * ((preds_tta[val_s].astype(np.float64) @ sc_cv3.W) * w0[None, :] + base_w)).astype(np.float32)

                mu9_sharp_w = [
                    (sc_cv3.b[None, :] * ((preds9[val_s, si].astype(np.float64) @ sc_cv3.W) * w0[None, :] + base_w)).astype(np.float32)
                    for si in range(9)
                ]
                mu_c0 = mu9_sharp_w[4]  # center (0, 0)
                mu9_ctr_w = [mu_w_tta + (m_s - mu_c0) for m_s in mu9_sharp_w]

                for cname, mode, gs, tg, pg in cfgs:
                    if mode == "tta":
                        ll_s = sc_cv3.score_ll(
                            Y_val_3[val_s], mu_eb_tta, V_query=V_s3[val_s], n_trials=1.0, kappa=0.5, gain_sigma=gs,
                        )
                    elif mode == "mg_sharp":
                        ll_s = score_t3_microgaze_gpu(
                            Y_val_3[val_s], mu9_sharp_w, sc_cv3, V_s3[val_s],
                            kappa=0.5, gain_sigma=gs, temp_gaze=tg, prior_gaze=pg,
                            device=device, templates_in_w_space=True,
                        )
                    else:
                        ll_s = score_t3_microgaze_gpu(
                            Y_val_3[val_s], mu9_ctr_w, sc_cv3, V_s3[val_s],
                            kappa=0.5, gain_sigma=gs, temp_gaze=tg, prior_gaze=pg,
                            device=device, templates_in_w_space=True,
                        )
                    oof_cfg[cname][(mouse, vname, val_s)] = ll_s

            # Single-view parity & quick check against saved prod_v5 oof_T3_s1..4
            saved_ll = np.load(vdir / "oof_T3_s1.npy")
            diff_max = float(np.abs(oof_cfg["base_tta_gs00"][(mouse, vname, 0)] - saved_ll).max())
            print(f"    [{mouse}/{vname:26s}] done in {time.time()-t_v:4.1f}s | parity vs saved oof_T3_s1 max_diff={diff_max:.2e}", flush=True)

        # 2) KRR_v5 with gain_sigma in {0.0, 0.15, 0.20, 0.25}
        t_k = time.time()
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]
        D = U * B
        sh3 = np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / "t3_shifts.npy")
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(
                ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4]
            )
            Y_tr_3.append(tr3)
            Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        Y_s3_m = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]
        preds_k3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            ds = np.sqrt((sh3[:, 0] - sh3[s, 0]) ** 2 + (sh3[:, 1] - sh3[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2)
            wp[s] *= 1.5
            wp /= wp.sum()
            w_u = np.repeat(wp[None, :], U, axis=0).astype(np.float32)
            preds_k3[s] = predict_shift_aligned_krr_loo(
                raw_1ch, Y_s3_m, sh3, (float(sh3[s, 0]), float(sh3[s, 1])), w_u, U, B, ref_stats, lam=0.35, device=device
            )

        def get_k3_srcs(si):
            oths = [os for os in range(4) if os != si]
            ds = np.sqrt((sh3[oths, 0] - sh3[si, 0]) ** 2 + (sh3[oths, 1] - sh3[si, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2)
            wp /= wp.sum()
            oth_s = sum(wp[k] * Y_s3_m[os] for k, os in enumerate(oths))
            return [preds_k3[si], Y_s3_m[si], oth_s]

        sc3_k = CalibratedWhitenedScorer(alpha=0.60).fit_basis(res_3, preds_k3.mean(0))
        W_inv3_k = np.linalg.inv(sc3_k.W)
        V_s3_k = [sc3_k.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

        krr_by_gs: Dict[float, Dict[int, np.ndarray]] = {gs: {} for gs in (0.00, 0.15, 0.20, 0.25)}
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_k = CalibratedWhitenedScorer(alpha=0.60)
            sc_k.W = sc3_k.W.copy()
            sc_k.V_base = sc3_k.V_base.copy()
            srcs_c = [np.concatenate([get_k3_srcs(cs)[k] for cs in cal_ss], axis=0) for k in range(3)]
            Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
            Web = fit_eb_weights(sc_k.W, Yc, srcs_c, ridge_w=100.0)
            sc_k.fit_calibration(Yc, apply_eb_weights(sc_k.W, Web, srcs_c, W_inv=W_inv3_k), n_trials=1.0)
            mu_k_val = apply_eb_weights(sc_k.W, Web, get_k3_srcs(val_s), W_inv=W_inv3_k)
            for gs in (0.00, 0.15, 0.20, 0.25):
                krr_by_gs[gs][val_s] = sc_k.score_ll(
                    Y_val_3[val_s], mu_k_val, V_query=V_s3_k[val_s], n_trials=1.0, kappa=0.5, gain_sigma=gs,
                )
        for cname, _, gs, _, _ in cfgs:
            for s in range(4):
                oof_cfg[cname][(mouse, "KRR_v5", s)] = krr_by_gs[gs][s]
        print(f"    [{mouse}/KRR_v5                    ] done in {time.time()-t_k:4.1f}s (4 gain_sigma levels)", flush=True)

        # 3) Load saved C_v5 & placeholder zeros for inactive A2
        for s in range(4):
            ll_c = np.load(PROD_V5_DIR / mouse / "C_contrastive_fine24_v5" / f"oof_T3_s{s+1}.npy")
            ll_a2 = np.load(PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw" / f"oof_T3_s{s+1}.npy")
            for cname, _, _, _, _ in cfgs:
                oof_cfg[cname][(mouse, "C_contrastive_fine24_v5", s)] = ll_c
                oof_cfg[cname][(mouse, "A2_v1pro_rc12_raw", s)] = ll_a2

    # Evaluate ALL configurations strictly leak-free across ALL 8 blocks + SwapGuard!
    print("\n" + "=" * 124)
    print("PHASE 1B-1 SUMMARY: ALL-8 TASK 3 OOF (`W_CLEAN`, `O_dir`, `T_sink_oof * 0.90`) + SWAPGUARD")
    print("=" * 124, flush=True)
    results = {}
    base_ocf = None
    best_cfg_name = None
    best_cfg_ocf = -1e9
    best_cfg_fused = None

    for cname, mode, gs, tg, pg in cfgs:
        oof = oof_cfg[cname]
        t_sv = {}
        for m in ("mice1", "mice2"):
            for vn in VIEWS7:
                for s in range(4):
                    t_sv[(m, vn, s)] = fit_global_temp_nll(oof[(m, vn, s)], all_chars, device=device)

        ocfs, dsgs, mis, t1s = [], [], [], []
        fused_blocks = {}
        for m in ("mice1", "mice2"):
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                t_c = [float(np.mean([t_sv[(m, vn, cs)] for cs in cs_l])) for vn in VIEWS7]
                cal_fused = [fuse_calibrated_lls([oof[(m, vn, cs)] for vn in VIEWS7], W_CLEAN_7.tolist(), t_c) for cs in cs_l]
                t_post = float(np.mean([fit_sinkhorn_temp_nll(cf, all_chars, n_iters=40, device=device) for cf in cal_fused]))
                ll_v = fuse_calibrated_lls([oof[(m, vn, vs)] for vn in VIEWS7], W_CLEAN_7.tolist(), t_c)
                r = eval_ll_with_swapguard(ll_v, all_chars, bin_pics, O_dir, sink_temp=t_post * 0.90, device=device)
                ocfs.append(r["OCF_mbr"])
                dsgs.append(r["Delta_SwapGuard"])
                mis.append(r["MI_bits"])
                t1s.append(r["Top1_sink"])
                fused_blocks[f"{m}_s{vs+1}"] = (ll_v, t_post)

        m_ocf = float(np.mean(ocfs))
        m_dsg = float(np.mean(dsgs))
        m_mi = float(np.mean(mis))
        m_t1 = float(np.mean(t1s))
        if base_ocf is None:
            base_ocf = m_ocf
            base_dsg = m_dsg
        print(
            f"  [{cname:24s}] ALL-8={m_ocf:6.3f} ({m_ocf-base_ocf:+6.3f}) | "
            f"dSG={m_dsg:+6.3f} ({m_dsg-base_dsg:+6.3f}) | MI={m_mi:.3f}b | Top1={m_t1:5.2f}% | "
            f"m1={np.mean(ocfs[:4]):5.2f} {[round(x,2) for x in ocfs[:4]]} | "
            f"m2={np.mean(ocfs[4:]):5.2f} {[round(x,2) for x in ocfs[4:]]}",
            flush=True,
        )
        results[cname] = {
            "all8_ocf": m_ocf, "dSG": m_dsg, "MI_bits": m_mi, "Top1": m_t1,
            "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])),
            "per_fold": [round(x, 3) for x in ocfs],
        }
        if m_ocf > best_cfg_ocf and m_dsg >= base_dsg - 0.01:
            best_cfg_ocf = m_ocf
            best_cfg_name = cname
            best_cfg_fused = fused_blocks

    # Save best fused OOF blocks for downstream stacking with Phase 1A / Phase 1C!
    if best_cfg_name is not None and best_cfg_fused is not None:
        out_dir = PROD_V5_DIR / "t3_phase1b_oof"
        out_dir.mkdir(parents=True, exist_ok=True)
        meta_ts = {}
        for k, (ll_v, t_p) in best_cfg_fused.items():
            np.save(out_dir / f"{k}.npy", ll_v.astype(np.float32))
            meta_ts[k] = float(t_p)
        (out_dir / "best_cfg.json").write_text(
            json.dumps({"best_cfg": best_cfg_name, "all8_ocf": best_cfg_ocf, "t_sink_oof": meta_ts, "results": results}, indent=2),
            encoding="utf-8",
        )
        print(f"\n  Saved best T3 Phase 1B OOF ({best_cfg_name}, ALL-8={best_cfg_ocf:.3f}) -> {out_dir}", flush=True)
    print(f"  Part 1B-1 elapsed: {(time.time()-t0)/60.0:.2f}m", flush=True)
    return results


# =============================================================================
# PART 1B-2: FAST ~3-MIN v5 BLIND CROSS-MOUSE CHECK ON T0+T1+T2+T3+T6 POOL
# =============================================================================
def run_part_1b2_t1_expanded_pool(device: str = "cuda:0") -> dict:
    print("\n" + "=" * 120)
    print("PHASE 1B-2: FAST v5 BLIND CROSS-MOUSE AUDIT ON EXPANDED TASK 1 POOL `T0 + T1 + T2 + T3 + T6` (~7,866 CHARS)")
    print("=" * 120, flush=True)
    t0 = time.time()
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}

    fc = np.load(CACHE_DIR / "cjk_full_cmap_unseen_pool.npz", allow_pickle=False)
    fc_chars = [str(c) for c in fc["chars"]]
    fc_tiers = fc["tiers"]
    fc_imgs = fc["images"]

    keep_tiers = (0, 1, 2, 3, 6)
    sel_idx = np.concatenate([np.where(fc_tiers == t)[0] for t in keep_tiers])
    sub_chars = [fc_chars[i] for i in sel_idx]
    sub_tiers = fc_tiers[sel_idx]
    sub_imgs = fc_imgs[sel_idx]
    M_exp = len(sub_chars)
    tier_counts = {int(t): int((sub_tiers == t).sum()) for t in keep_tiers}
    print(f"  Loaded Expanded Pool: M={M_exp} | tier_counts={tier_counts}", flush=True)
    assert int((sub_tiers[:300] == 0).sum()) == 300, "First 300 must be T0!"

    raw_sub_1ch = (sub_imgs.astype(np.float32) / 255.0)[:, None, :, :]
    pics_tr_u8, _ = load_train_pictures()
    raw_tr_1ch = (pics_tr_u8.astype(np.float32) / 255.0)[:, None, :, :]
    _, ref_stats = extract_v1_pyramid_features_warped(raw_tr_1ch, raw_tr_1ch, 0.0, 0.0, ref_stats=None, device=device)

    # Load exact verified block shifts from v5.1 diagnostics (zero re-search overhead!)
    t1_diag = json.loads((PROD_V5_DIR / "v5_1" / "task1_diagnostics_v5.json").read_text())
    block_shifts = {}
    for m in ("mice1", "mice2"):
        for s in range(4):
            sh = t1_diag["blocks"][f"{m}_s{s+1}"]["block_shift"]
            block_shifts[(m, s)] = (int(sh[0]), int(sh[1]))
    print(f"  Loaded verified v5.1 block shifts: {block_shifts}", flush=True)

    w_disc = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C_contrastive_fine24_v5": 0.12,
    }

    fused_ll_exp = {}
    for mouse in ("mice1", "mice2"):
        t_m = time.time()
        sh_f = np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / "full_shifts.npy")
        s_lls = {s: [] for s in range(4)}
        s_vns = {s: [] for s in range(4)}
        s_ts = {s: [] for s in range(4)}
        a1_tr_clean, a1_te_clean = [], []

        # 1) All 5 CNN views (A1..A5)
        for vcfg in V5_CNN_VIEWS:
            vname = vcfg["name"]
            vdir = PROD_V5_DIR / mouse / vname
            is_pyr = vcfg["is_pyramid"]
            gmod = g_map[vcfg["gabor_scales"]]
            sc_t1, extra = load_scorer(vdir / "calib_t1.npz")
            t_sess = float(extra["T_opt_sess"])
            ev_tr, pre_tr, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            D = U * ev_tr.shape[-1]
            te_blks = load_mouse_test_blocks(mouse, "task1", rep_name=vcfg["rep"], transform=vcfg["tf"])

            wait_for_free_vram(1.8)
            models, sh_list = [], []
            for sd in range(vcfg["n_full"]):
                m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(
                    vdir / f"full_seed_{sd}.pt", device=device
                )
                models.append(m)
                sh_list.append(sh)

            for s in range(4):
                bsh = block_shifts[(mouse, s)]
                Y_tr_s, Y_te = preprocess_train_and_test_same_session(
                    ev_tr[s], pre_tr[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=False
                )
                Y_te_r = Y_te.reshape(340, 20, D)
                Ym = Y_te_r.mean(1)
                Ym_c = Ym - Ym.mean(0, keepdims=True)
                V_blk = sc_t1.estimate_trial_var_from_block(Y_te_r)
                if vname == "A1_v1pro_rc12_ansc":
                    a1_tr_clean.append(Y_tr_s)
                    a1_te_clean.append((Ym_c, V_blk, D, Y_te_r))
                pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                mu = predict_stn_tta(
                    models, raw_sub_1ch, gmod, float(bsh[0]), float(bsh[1]),
                    sess_idx=s, per_model_shifts=pms, tta=True, is_pyramid=is_pyr, batch_size=256, device=device,
                )
                mu_c = mu - mu[:300].mean(0, keepdims=True)
                ll = sc_t1.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=20.0, kappa=0.30, use_calibration=True)
                s_lls[s].append(ll)
                s_vns[s].append(vname)
                s_ts[s].append(t_sess)
            for m in models:
                del m
            torch.cuda.empty_cache()

        # 2) KRR_v5
        kdir = PROD_V5_DIR / mouse / "KRR_v5"
        sc_krr, ex_krr = load_scorer(kdir / "calib_t1.npz")
        t_krr_t1 = float(ex_krr["T_opt_sess"])
        D_k = a1_te_clean[0][2]
        X_tr_s = [extract_v1_pyramid_features_warped(raw_tr_1ch, raw_tr_1ch, float(sh_f[os, 0]), float(sh_f[os, 1]), ref_stats=ref_stats, device=device)[0] for os in range(4)]
        K_tr_ss = [build_mixed_kernel(X_tr_s[os], X_tr_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0] for os in range(4)]
        Y_tr_m_k = [a1_tr_clean[os].mean(1).reshape(N_CHARS_TRAIN, D_k) for os in range(4)]
        for s in range(4):
            bsh = block_shifts[(mouse, s)]
            ty, tx = float(sh_f[s, 0] + bsh[0]), float(sh_f[s, 1] + bsh[1])
            X_sub_s, _ = extract_v1_pyramid_features_warped(raw_tr_1ch, raw_sub_1ch, ty, tx, ref_stats=ref_stats, device=device)
            ds = np.sqrt((sh_f[:, 0] - ty) ** 2 + (sh_f[:, 1] - tx) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2)
            wp[s] *= 1.5
            wp /= wp.sum()
            mu_k = np.zeros((M_exp, D_k), dtype=np.float32)
            for os in range(4):
                K_sub_os, _, _ = build_mixed_kernel(X_sub_s, X_tr_s[os], sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)
                mu_k += float(wp[os]) * fit_predict_krr(K_tr_ss[os], K_sub_os, Y_tr_m_k[os], lam=0.35, loo=False)
            mu_kc = mu_k - mu_k[:300].mean(0, keepdims=True)
            Ym_c, _, _, Y_te_r = a1_te_clean[s]
            V_blk_k = sc_krr.estimate_trial_var_from_block(Y_te_r)
            ll_k = sc_krr.score_ll(Ym_c, mu_kc, V_query=V_blk_k, n_trials=20.0, kappa=0.30, use_calibration=True)
            s_lls[s].append(ll_k)
            s_vns[s].append("KRR")
            s_ts[s].append(t_krr_t1)

        # 3) C_v5
        cdir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        cmeta = json.loads((cdir / "done_v5.json").read_text())
        t_c = float(cmeta["T_opt_t1_sess"])
        te_fine = load_test_fine_blocks(mouse, "task1")
        wait_for_free_vram(1.8)
        c_models = []
        for sd in range(cmeta["n_full"]):
            ck = torch.load(cdir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
            cm.load_state_dict(ck["state_dict"])
            cm.eval()
            c_models.append(cm)
        for s in range(4):
            bsh = block_shifts[(mouse, s)]
            ty, tx = float(sh_f[s, 0] + bsh[0]), float(sh_f[s, 1] + bsh[1])
            b_te, _, _ = zscore_session(te_fine[s]["b24"])
            a_te, _, _ = zscore_session(te_fine[s]["aux"])
            ll_c = score_contrastive_block_warped(c_models, raw_sub_1ch, g_map[2], b_te, a_te, dy=ty, dx=tx, sess_idx=s, device=device)
            s_lls[s].append(ll_c)
            s_vns[s].append("C_contrastive_fine24_v5")
            s_ts[s].append(t_c)
        for cm in c_models:
            del cm
        torch.cuda.empty_cache()

        for s in range(4):
            fused_ll_exp[(mouse, s)] = fuse_calibrated_lls(s_lls[s], [w_disc[vn] for vn in s_vns[s]], s_ts[s])
        print(f"  [{mouse}] Scored ALL 7 v5 views on M={M_exp} in {time.time()-t_m:.1f}s", flush=True)

    # Compare Subset-Prior EM on T0+T3 (control) vs T0+T1+T2+T3+T6 (expanded) vs T0+T3+T6 (mixed IDS only)!
    t03_idx = np.where((sub_tiers == 0) | (sub_tiers == 3))[0]
    t036_idx = np.where((sub_tiers == 0) | (sub_tiers == 3) | (sub_tiers == 6))[0]
    all_idx = np.arange(M_exp)

    audit_out = {}
    for pname, pidx in [
        ("Control_T0+T3 (M=1621)", t03_idx),
        ("T0+T3+T6 (M=3212)", t036_idx),
        ("Expanded_T0+T1+T2+T3+T6 (M=7866)", all_idx),
    ]:
        p_chars = [sub_chars[i] for i in pidx]
        p_tiers = sub_tiers[pidx]
        m1_b = [fused_ll_exp[("mice1", s)][:, pidx] for s in range(4)]
        m2_b = [fused_ll_exp[("mice2", s)][:, pidx] for s in range(4)]

        m1_r0, _ = run_subset_prior_em(m1_b, n_t0=300, temp=0.80, n_rounds=1, eta=0.0, n_iters=500, device=device)
        m2_r0, _ = run_subset_prior_em(m2_b, n_t0=300, temp=0.80, n_rounds=1, eta=0.0, n_iters=500, device=device)
        ov0 = len(set((300 + np.argsort(-m1_r0[300:])[:40]).tolist()) & set((300 + np.argsort(-m2_r0[300:])[:40]).tolist()))

        m1_r4, _ = run_subset_prior_em(m1_b, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
        m2_r4, _ = run_subset_prior_em(m2_b, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
        t40_1 = 300 + np.argsort(-m1_r4[300:])[:40]
        t40_2 = 300 + np.argsort(-m2_r4[300:])[:40]
        ov4 = len(set(t40_1.tolist()) & set(t40_2.tolist()))

        j_r4, _ = run_subset_prior_em(m1_b + m2_b, n_t0=300, temp=0.80, n_rounds=4, eta=0.75, n_iters=500, device=device)
        ord_j = 300 + np.argsort(-j_r4[300:])
        top40_j = ord_j[:40]
        cliff = float(j_r4[ord_j[39]] - j_r4[ord_j[40]])
        top40_tiers = {int(t): int((p_tiers[top40_j] == t).sum()) for t in sorted(set(p_tiers[top40_j].tolist()))}
        non_t3 = [
            (p_chars[i], int(p_tiers[i]), round(float(j_r4[i]), 3), round(float(m1_r4[i]), 3), round(float(m2_r4[i]), 3))
            for i in top40_j if p_tiers[i] != 3
        ]
        # Shared blind hits by tier
        shared_idx = sorted(set(t40_1.tolist()) & set(t40_2.tolist()))
        shared_tiers = {int(t): int((p_tiers[shared_idx] == t).sum()) for t in sorted(set(p_tiers[shared_idx].tolist()))}

        print(
            f"\n  [{pname}]\n"
            f"    Blind M1<->M2 overlap: Rd0={ov0}/40 | Rd4={ov4}/40 (shared tiers={shared_tiers})\n"
            f"    Joint Rd4 top-40 tiers={top40_tiers} | #40={j_r4[ord_j[39]]:.3f} vs #41={j_r4[ord_j[40]]:.3f} (cliff={cliff:+.3f})\n"
            f"    Non-T3 chars in joint top-40: {non_t3}",
            flush=True,
        )
        audit_out[pname] = {
            "M": int(len(pidx)), "ov_rd0": ov0, "ov_rd4": ov4, "shared_tiers": shared_tiers,
            "joint_top40_tiers": top40_tiers, "score_40": float(j_r4[ord_j[39]]), "score_41": float(j_r4[ord_j[40]]),
            "cliff": cliff, "non_t3": non_t3,
        }

    out_p = PROD_V5_DIR / "phase1b_t1_pool_audit.json"
    out_p.write_text(json.dumps(audit_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  Part 1B-2 elapsed: {(time.time()-t0)/60.0:.2f}m | saved {out_p}", flush=True)
    return audit_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "1b1", "1b2"], default="all")
    args = ap.parse_args()
    device = "cuda:0"
    if args.part in ("all", "1b1"):
        run_part_1b1_t3_microgaze(device=device)
    if args.part in ("all", "1b2"):
        run_part_1b2_t1_expanded_pool(device=device)


if __name__ == "__main__":
    main()
