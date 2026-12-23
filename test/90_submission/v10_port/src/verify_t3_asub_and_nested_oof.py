"""Zero-Leakage ALL-8 Task 3 Audit:
  1. Head-to-head comparison of Bug-Fixed `a`-subtracted W-space `score_grid_microgaze_gpu`
     vs prior `a`-baked version on `mg25_2px (t=0.80, p=0.25, gs=0.20)` and `mg9_1px (t=1.00, p=0.25, gs=0.20)`.
  2. Exact analytical SwapGuard `E[OCF_null] = mean_i mean_j O_mat[act[i], j]` (zero MC permutation noise!).
  3. Strictly nested leave-one-session-out OOF selection of `(u_cap, c0)` on `mg25_2px` across ALL 8 blocks.
"""
from __future__ import annotations

import json
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from phase1a_cluster_protos import PROTO_DIR
from phase1c_kronecker_and_nullspace import fast_eval_ll_exact_omat
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import GRID_9_1PX, GRID_25_2PX, load_spec_cluster_bank, score_grid_microgaze_gpu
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


@torch.no_grad()
def _score_legacy_abaked_gpu(
    Y_query: np.ndarray,
    mu_cal_list: List[np.ndarray],
    shift_coords: List[Tuple[float, float]],
    sc: CalibratedWhitenedScorer,
    V_blk: np.ndarray,
    kappa: float = 0.5,
    gain_sigma: float = 0.20,
    temp_gaze: float = 0.80,
    prior_gaze: float = 0.25,
    device: str = "cuda:0",
) -> np.ndarray:
    """Legacy (pre-fix) `a`-baked scorer for exact paired A/B comparison."""
    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    var_1 = np.maximum(V_blk + float(kappa) * sc.H, 1e-5)
    isd_1 = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)
    lp_t = torch.tensor([-float(prior_gaze) * (oy * oy + ox * ox) for oy, ox in shift_coords], dtype=torch.float32, device=device)[:, None, None]
    Yw = (torch.as_tensor(Y_query, dtype=torch.float32, device=device) @ W_t) * isd_1[None, :]
    yn2 = Yw.square().sum(dim=1)[:, None]
    sg2 = float(gain_sigma) ** 2
    m_max, sum_exp = None, None
    for si in range(len(shift_coords)):
        Pw = (torch.as_tensor(mu_cal_list[si], dtype=torch.float32, device=device) @ W_t) * isd_1[None, :]
        pn2 = Pw.square().sum(dim=1)[None, :]
        yp = Yw @ Pw.T
        d2 = (yn2 + pn2 - 2.0 * yp).clamp_min(0.0)
        if sg2 > 0.0:
            proj = yp - pn2
            denom = 1.0 + sg2 * pn2
            d2_m = (d2 - (sg2 * proj.square()) / denom).clamp_min(0.0)
            s_i = -0.5 * (d2_m + torch.log(denom))
        else:
            s_i = -0.5 * d2
        term = s_i / float(temp_gaze) + lp_t[si]
        if m_max is None:
            m_max = term; sum_exp = torch.ones_like(term)
        else:
            new_max = torch.maximum(m_max, term)
            sum_exp = sum_exp * torch.exp(m_max - new_max) + torch.exp(term - new_max)
            m_max = new_max
        del Pw, pn2, yp, d2, s_i, term
    out_np = ((m_max + torch.log(sum_exp)) * float(temp_gaze)).cpu().numpy().astype(np.float32)
    del W_t, isd_1, Yw, yn2, m_max, sum_exp
    torch.cuda.empty_cache()
    return out_np


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    _, O_spec435, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    idx_9 = [GRID_25_2PX.index(sh) for sh in GRID_9_1PX]
    cfgs = [
        ("legacy_abaked_mg25_t08", True,  GRID_25_2PX, 0.20, 0.80, 0.25),
        ("fixed_asub_mg25_t08",    False, GRID_25_2PX, 0.20, 0.80, 0.25),
        ("fixed_asub_mg25_t07",    False, GRID_25_2PX, 0.20, 0.70, 0.25),
        ("fixed_asub_mg25_t10",    False, GRID_25_2PX, 0.20, 1.00, 0.25),
        ("fixed_asub_mg9_t10",     False, GRID_9_1PX,  0.20, 1.00, 0.25),
    ]
    oof_cfg: Dict[str, Dict[Tuple[str, str, int], np.ndarray]] = {c[0]: {} for c in cfgs}
    active_cnns = [v for v in V5_CNN_VIEWS if v["name"] != "A2_v1pro_rc12_raw"]

    for mouse in ("mice1", "mice2"):
        print(f"\n>>> Computing 25-shift +-2px predictions for {mouse} <<<", flush=True)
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

            preds25 = np.zeros((4, 25, N_CHARS_TRAIN, D), dtype=np.float32)
            for s in range(4):
                pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                for si, (oy, ox) in enumerate(GRID_25_2PX):
                    preds25[s, si] = predict_stn_tta(models, raw_1ch, gmod, oy, ox, sess_idx=s, per_model_shifts=pms, tta=False, is_pyramid=is_pyr, batch_size=256, device=device)
            for m in models:
                del m
            torch.cuda.empty_cache()

            preds_tta = preds25[:, idx_9].mean(axis=1)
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
                mw25 = [(preds25[val_s, si].astype(np.float64) @ sc_cv.W) * w0[None, :] + base_w for si in range(25)]
                mu25_w = [(sc_cv.b[None, :] * mw).astype(np.float32) for mw in mw25]
                mu25_legacy = [((sc_cv.a[None, :] + sc_cv.b[None, :] * mw) @ W_inv3).astype(np.float32) for mw in mw25]

                for cname, is_leg, grid, gs, tg, pg in cfgs:
                    g_idx = list(range(25)) if len(grid) == 25 else idx_9
                    if is_leg:
                        ll = _score_legacy_abaked_gpu(Y_val_3[val_s], [mu25_legacy[i] for i in g_idx], grid, sc_cv, V_s3[val_s], 0.5, gs, tg, pg, device)
                    else:
                        ll = score_grid_microgaze_gpu(Y_val_3[val_s], [mu25_w[i] for i in g_idx], grid, sc_cv, V_s3[val_s], 0.5, gs, tg, pg, device, templates_in_w_space=True)
                    oof_cfg[cname][(mouse, vn, val_s)] = ll
            print(f"  [{mouse}/{vn:26s}] done in {time.time()-t_v:4.1f}s", flush=True)

        # KRR with gs=0.20 (already uses CalibratedWhitenedScorer.score_ll with exact a-subtraction)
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
            preds_k3[s] = predict_shift_aligned_krr_loo(raw_1ch, Y_s3_m, sh3, (float(sh3[s, 0]), float(sh3[s, 1])), np.repeat(wp[None, :], U, axis=0).astype(np.float32), U, B, ref_stats, lam=0.35, device=device)
        oth_k = []
        for si in range(4):
            oths = [os for os in range(4) if os != si]
            ds = np.sqrt((sh3[oths, 0] - sh3[si, 0]) ** 2 + (sh3[oths, 1] - sh3[si, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
            oth_k.append(sum(wp[k] * Y_s3_m[os] for k, os in enumerate(oths)))
        sc3_k = CalibratedWhitenedScorer(alpha=0.60).fit_basis(res_3, preds_k3.mean(0))
        W_inv3_k = np.linalg.inv(sc3_k.W)
        V_s3_k = [sc3_k.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
        krr_ll = {}
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_k = CalibratedWhitenedScorer(alpha=0.60); sc_k.W = sc3_k.W.copy(); sc_k.V_base = sc3_k.V_base.copy()
            srcs_c = [np.concatenate([preds_k3[cs] for cs in cal_ss], 0), np.concatenate([Y_s3_m[cs] for cs in cal_ss], 0), np.concatenate([oth_k[cs] for cs in cal_ss], 0)]
            Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], 0)
            Web = fit_eb_weights(sc_k.W, Yc, srcs_c, ridge_w=100.0)
            sc_k.fit_calibration(Yc, apply_eb_weights(sc_k.W, Web, srcs_c, W_inv=W_inv3_k), n_trials=1.0)
            mu_kv = apply_eb_weights(sc_k.W, Web, [preds_k3[val_s], Y_s3_m[val_s], oth_k[val_s]], W_inv=W_inv3_k)
            krr_ll[val_s] = sc_k.score_ll(Y_val_3[val_s], mu_kv, V_query=V_s3_k[val_s], n_trials=1.0, kappa=0.5, gain_sigma=0.20)
        for s in range(4):
            ll_c = np.load(PROD_V5_DIR / mouse / "C_contrastive_fine24_v5" / f"oof_T3_s{s+1}.npy")
            ll_a2 = np.load(PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw" / f"oof_T3_s{s+1}.npy")
            for c in cfgs:
                oof_cfg[c[0]][(mouse, "KRR_v5", s)] = krr_ll[s]
                oof_cfg[c[0]][(mouse, "C_contrastive_fine24_v5", s)] = ll_c
                oof_cfg[c[0]][(mouse, "A2_v1pro_rc12_raw", s)] = ll_a2

    print("\n" + "=" * 124)
    print("PART 1: PAIRED A/B AUDIT — LEGACY `a`-BAKED vs FIXED `a`-SUBTRACTED W-SPACE (ALL-8 T3, EXACT ANALYTICAL E[OCF_null])")
    print("=" * 124, flush=True)
    u_dir = O_dir.mean(1)
    u_spec = O_spec435.mean(1)
    fused_by_cfg = {}
    out_json = {"ab_audit": {}}

    for cname, _, _, _, _, _ in cfgs:
        oof = oof_cfg[cname]
        t_sv = {(m, vn, s): fit_global_temp_nll(oof[(m, vn, s)], all_chars, device=device) for m in ("mice1", "mice2") for vn in VIEWS7 for s in range(4)}
        b_ocf, b_dsg, b_mi, b_t1 = [], [], [], []
        s_ocf, s_dsg = [], []
        folds_fused = []
        for m in ("mice1", "mice2"):
            c0_m = 0.85 if m == "mice1" else 0.95
            for vs in range(4):
                cs_l = [s for s in range(4) if s != vs]
                t_c = [float(np.mean([t_sv[(m, vn, cs)] for cs in cs_l])) for vn in VIEWS7]
                cal_fused = [fuse_calibrated_lls([oof[(m, vn, cs)] for vn in VIEWS7], W_CLEAN_7.tolist(), t_c) for cs in cs_l]
                t_post = float(np.mean([fit_sinkhorn_temp_nll(cf, all_chars, n_iters=40, device=device) for cf in cal_fused]))
                ll_v = fuse_calibrated_lls([oof[(m, vn, vs)] for vn in VIEWS7], W_CLEAN_7.tolist(), t_c)
                folds_fused.append((f"{m}_s{vs+1}", ll_v, t_post))

                rb = fast_eval_ll_exact_omat(ll_v, all_chars, O_dir, sink_temp=t_post * 0.90, device=device)
                Pb = sinkhorn_log(ll_v, temp=t_post * 0.90, n_iters=50, device=device)
                ab = mbr_select(Pb, O_dir, device=device)
                sr_b = float(O_dir[ab, all_chars].mean()); sn_b = float(u_dir[ab].mean())
                b_ocf.append(sr_b); b_dsg.append(sr_b - sn_b); b_mi.append(rb["MI_bits"]); b_t1.append(rb["Top1_sink"])

                Ps = sinkhorn_log(ll_v, temp=t_post * c0_m, n_iters=50, device=device)
                act = mbr_select(Ps, O_spec435, device=device)
                sr = float(O_spec435[act, all_chars].mean()); sn = float(u_spec[act].mean())
                s_ocf.append(sr); s_dsg.append(sr - sn)
        fused_by_cfg[cname] = folds_fused
        print(
            f"  [{cname:24s}] Bin2748: {np.mean(b_ocf):6.3f} (ex_dSG {np.mean(b_dsg):+6.3f}, MI {np.mean(b_mi):.3f}b, T1 {np.mean(b_t1):4.2f}%) | "
            f"+Spec435: {np.mean(s_ocf):6.3f} (ex_dSG {np.mean(s_dsg):+6.3f}, m1={np.mean(s_ocf[:4]):5.2f} m2={np.mean(s_ocf[4:]):5.2f})",
            flush=True,
        )
        out_json["ab_audit"][cname] = {
            "bin_ocf": float(np.mean(b_ocf)), "bin_ex_dSG": float(np.mean(b_dsg)), "mi": float(np.mean(b_mi)), "top1": float(np.mean(b_t1)),
            "spec_ocf": float(np.mean(s_ocf)), "spec_ex_dSG": float(np.mean(s_dsg)),
            "m1": float(np.mean(s_ocf[:4])), "m2": float(np.mean(s_ocf[4:])),
        }

    # PART 2: Strictly Nested Leave-One-Session-Out OOF Selection of (u_cap, c0) on `fixed_asub_mg25_t08`!
    print("\n" + "=" * 124)
    print("PART 2: STRICTLY NESTED OOF SELECTION OF (u_cap, c0) ON `fixed_asub_mg25_t08` (EXACT ANALYTICAL E[OCF_null])")
    print("=" * 124, flush=True)
    stages = {st: np.load(PROTO_DIR / f"stage_{st}.npz", allow_pickle=False) for st in ("64", "128", "256")}
    all_p = np.vstack([stages[k]["O_proto"] for k in ("64", "128", "256")])
    u_all = all_p.mean(1)
    ucap_vals = [14.5, 15.0, 15.5, 15.8, 16.0]
    c0_vals = [0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
    O_banks = {u: np.vstack([O_dir, all_p[u_all <= u]]) for u in ucap_vals}
    U_rows = {u: O_banks[u].mean(1) for u in ucap_vals}

    folds_f = fused_by_cfg["fixed_asub_mg25_t08"]
    # Precompute grid scores (8, len(ucap), len(c0))
    sc_grid = np.zeros((8, len(ucap_vals), len(c0_vals)), dtype=np.float64)
    dsg_grid = np.zeros((8, len(ucap_vals), len(c0_vals)), dtype=np.float64)
    base_c0_dsg = np.zeros((8, len(c0_vals)), dtype=np.float64)
    for fi, (_, ll_v, t_post) in enumerate(folds_f):
        for ci, c0 in enumerate(c0_vals):
            P = sinkhorn_log(ll_v, temp=t_post * c0, n_iters=50, device=device)
            ab = mbr_select(P, O_dir, device=device)
            base_c0_dsg[fi, ci] = float(O_dir[ab, all_chars].mean() - u_dir[ab].mean())
            for ui, u in enumerate(ucap_vals):
                act = mbr_select(P, O_banks[u], device=device)
                sr = float(O_banks[u][act, all_chars].mean())
                sn = float(U_rows[u][act].mean())
                sc_grid[fi, ui, ci] = sr
                dsg_grid[fi, ui, ci] = sr - sn

    # Strictly nested OOF: for each fold fi, pick (u_cap, c0) maximizing OCF on cal_idx subject to ex_dSG >= Base_ex_dSG on cal_idx!
    nest_ocfs, nest_dsgs, chosen = [], [], []
    for fi in range(8):
        bm = 0 if fi < 4 else 4
        cal_idx = [j for j in range(bm, bm + 4) if j != fi]
        cal_ocf = sc_grid[cal_idx].mean(axis=0)
        cal_dsg = dsg_grid[cal_idx].mean(axis=0)
        cal_base_dsg = base_c0_dsg[cal_idx].mean(axis=0)[None, :]
        feas = np.where(cal_dsg >= cal_base_dsg, cal_ocf, -1e9)
        ui_b, ci_b = np.unravel_index(int(feas.argmax()), feas.shape)
        chosen.append((ucap_vals[ui_b], c0_vals[ci_b]))
        nest_ocfs.append(float(sc_grid[fi, ui_b, ci_b]))
        nest_dsgs.append(float(dsg_grid[fi, ui_b, ci_b]))

    print(f"  [Nested-OOF (u_cap, c0) on fixed_asub_mg25_t08] ALL-8={np.mean(nest_ocfs):.3f} | ex_dSG={np.mean(nest_dsgs):+.3f} | m1={np.mean(nest_ocfs[:4]):.2f} m2={np.mean(nest_ocfs[4:]):.2f}")
    print(f"  Chosen per fold: {chosen}", flush=True)
    # Also print fixed (u_cap=15.8, c0) table per mouse
    for ci, c0 in enumerate(c0_vals):
        ui158 = ucap_vals.index(15.8)
        print(f"    c0={c0:.2f} (u=15.8): ALL-8={sc_grid[:, ui158, ci].mean():.3f} (ex_dSG={dsg_grid[:, ui158, ci].mean():+.3f}) | m1={sc_grid[:4, ui158, ci].mean():.3f} m2={sc_grid[4:, ui158, ci].mean():.3f}")

    out_json["nested_oof"] = {
        "all8_ocf": float(np.mean(nest_ocfs)), "ex_dSG": float(np.mean(nest_dsgs)),
        "m1": float(np.mean(nest_ocfs[:4])), "m2": float(np.mean(nest_ocfs[4:])),
        "chosen": chosen,
    }
    p_out = PROD_V5_DIR / "verify_t3_asub_nested_oof.json"
    p_out.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nDONE in {(time.time()-t0)/60.0:.2f}m | saved {p_out}", flush=True)


if __name__ == "__main__":
    main()
