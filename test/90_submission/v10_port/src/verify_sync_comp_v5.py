"""Complementarity Audit: Fold-Clean <5ms Cross-Neuron Synchrony LL on top of FULL SessionSTN_v2 Ensemble!

Tests strictly fold-clean <5ms cross-neuron synchrony (top-200 pairs selected ONLY on training reps/sessions)
blended at w_sync = 0%, 3%, 5%, 8%, 12% on top of the FULL v5 SessionSTN_v2 8-view ensemble across:
  - ALL 8 Task 3 blocks (s1..s4 x mice1, mice2) + SwapGuard
  - ALL 8 Task 2 LOSO folds (s1..s4 x mice1, mice2) + SwapGuard
Include sync LL in production v5 ONLY if it strictly improves ALL-8 OCF AND dSG on top of the v5 ensemble!
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F

from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    zscore_session,
)
from probe2b_drift_em_encoding import compute_sync_pair_counts, extract_synchrony_features
from prod_common import (
    apply_eb_weights,
    build_t3_fano_qp_rates_and_weights,
    compute_t2_fano_qp_ll,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    gain_invariant_poisson_ll,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    extract_v1_pyramid_features_warped,
    predict_shift_aligned_krr_loo,
)
from prod_train_v5 import V5_CNN_VIEWS

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]


def select_top_sync_pairs(bin_sub: np.ndarray, iu: np.ndarray, iv: np.ndarray, k_pairs: int = 200, device: str = "cuda:0"):
    S_tr, Nc, R_tr, U_, _ = bin_sub.shape
    with torch.inference_mode():
        cA = torch.zeros((Nc, U_, U_), dtype=torch.float32, device=device)
        cB = torch.zeros((Nc, U_, U_), dtype=torch.float32, device=device)
        for s_i in range(S_tr):
            for ch_s in range(0, Nc, 512):
                ch_e = min(Nc, ch_s + 512)
                xA = torch.as_tensor(bin_sub[s_i, ch_s:ch_e, 0], dtype=torch.float32, device=device)
                xA_s = F.avg_pool1d(F.pad(xA, (1, 1)), 3, stride=1) * 3.0
                cA[ch_s:ch_e] += torch.bmm(xA, xA_s.transpose(1, 2)) / S_tr
                for r_i in range(1, R_tr):
                    xB = torch.as_tensor(bin_sub[s_i, ch_s:ch_e, r_i], dtype=torch.float32, device=device)
                    xB_s = F.avg_pool1d(F.pad(xB, (1, 1)), 3, stride=1) * 3.0
                    cB[ch_s:ch_e] += torch.bmm(xB, xB_s.transpose(1, 2)) / (S_tr * (R_tr - 1))
        cA -= cA.mean(0, keepdim=True)
        cB -= cB.mean(0, keepdim=True)
        r_mat = (cA * cB).sum(0) / torch.sqrt((cA ** 2).sum(0) * (cB ** 2).sum(0) + 1e-8)
        r_up = r_mat[iu, iv].cpu().numpy()
        top_k = np.argsort(r_up)[-k_pairs:][::-1]
        return iu[top_k], iv[top_k]


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy") if (CACHE_DIR / "ocf_exact_dir_2748.npy").exists() else load_ocf_matrix(prefer_exact=True)
    O_sym = load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    w_base = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C": 0.12,
    }

    sync_t3_lls, sync_t2_lls = {}, {}
    fqp_t3_lls, fqp_t2_lls = {}, {}

    for mouse in ("mice1", "mice2"):
        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        ev_raw_a2, _, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        D_r = U * ev_raw_a2.shape[-1]

        # Build v5 aligned FanoQP OOFs for T3 & T2
        preds_a2_t3 = np.load(a2_dir / "t3_oof_preds_a2.npy")
        sh3 = np.load(a1_dir / "t3_shifts.npy")
        tr3_raw = ev_raw_a2[:, :, :3]
        fqp_t3_lls[mouse], fqp_t2_lls[mouse] = {}, {}
        for s in range(4):
            rates_s, w_f = build_t3_fano_qp_rates_and_weights(tr3_raw, preds_a2_t3[s], s, use_fano=True)
            fqp_t3_lls[mouse][s] = gain_invariant_poisson_ll(ev_raw_a2[s, :, 3].reshape(N_CHARS_TRAIN, D_r), rates_s, w_f)
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                w0_p = z["w0_prox"].astype(np.float32)
                p_a2 = z["pred_al"].astype(np.float32)
            fqp_t2_lls[mouse][s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], w0_p, pred_a2_raw_z=p_a2)

        # Build fold-clean <5ms cross-neuron synchrony LLs (aligned KRR + EB!)
        bin_5ms = extract_synchrony_features(mouse, dt_ms=5.0)
        iu, iv = np.triu_indices(U, k=1)

        # T3 sync (select top-200 pairs ONLY on rep 0..2!)
        pu3, pv3 = select_top_sync_pairs(bin_5ms[:, :, :3], iu, iv, k_pairs=200, device=device)
        sy3 = np.zeros((4, N_CHARS_TRAIN, 4, 200), dtype=np.float32)
        for s in range(4):
            for r in range(4):
                sy3[s, :, r] = compute_sync_pair_counts(bin_5ms[s, :, r], pu3, pv3)
        Y_tr_sy3, Y_te_sy3 = [], []
        for s in range(4):
            tr_s, mu_s, sd_s = zscore_session(sy3[s, :, :3, None, :])
            te_s = ((sy3[s, :, 3:4, None, :] - mu_s) / sd_s).astype(np.float32)
            Y_tr_sy3.append(tr_s.reshape(N_CHARS_TRAIN, 3, 200))
            Y_te_sy3.append(te_s[:, 0].reshape(N_CHARS_TRAIN, 200))
        res_sy3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, 200) for Y in Y_tr_sy3], axis=0) * np.sqrt(3.0 / 2.0)
        Y_sy3_m = [Y.mean(1) for Y in Y_tr_sy3]
        p_sy3 = []
        for s in range(4):
            ds = np.sqrt((sh3[:, 0] - sh3[s, 0]) ** 2 + (sh3[:, 1] - sh3[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
            w_u = np.repeat(wp[None, :], 200, axis=0).astype(np.float32)
            p_sy3.append(predict_shift_aligned_krr_loo(raw_1ch, Y_sy3_m, sh3, (float(sh3[s, 0]), float(sh3[s, 1])), w_u, 200, 1, ref_stats, lam=0.35, device=device))
        sc_sy3_b = CalibratedWhitenedScorer(alpha=0.60).fit_basis(res_sy3, np.mean(p_sy3, axis=0))
        W_inv_sy3 = np.linalg.inv(sc_sy3_b.W)
        V_sy3 = [sc_sy3_b.estimate_trial_var_from_block(Y_tr_sy3[s]) for s in range(4)]
        sync_t3_lls[mouse] = {}
        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            def s3_fn(si):
                oths = [os for os in range(4) if os != si]
                ds = np.sqrt((sh3[oths, 0] - sh3[si, 0]) ** 2 + (sh3[oths, 1] - sh3[si, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
                return [p_sy3[si], Y_sy3_m[si], sum(wp[k] * Y_sy3_m[os] for k, os in enumerate(oths))]
            sc = CalibratedWhitenedScorer(alpha=0.60); sc.W = sc_sy3_b.W; sc.V_base = sc_sy3_b.V_base
            sc_c = [np.concatenate([s3_fn(cs)[k] for cs in cs_l], axis=0) for k in range(3)]
            Yc = np.concatenate([Y_te_sy3[cs] for cs in cs_l], axis=0)
            Web = fit_eb_weights(sc.W, Yc, sc_c, ridge_w=100.0)
            sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, sc_c, W_inv=W_inv_sy3), n_trials=1.0)
            sync_t3_lls[mouse][vs] = sc.score_ll(Y_te_sy3[vs], apply_eb_weights(sc.W, Web, s3_fn(vs), W_inv=W_inv_sy3), V_query=V_sy3[vs], n_trials=1.0, kappa=0.5)

        # T2 sync (strictly fold-clean: select top-200 pairs ONLY on tr_ss 3 sessions!)
        f_sy2 = {}
        for vs in range(4):
            tr_ss = [s for s in range(4) if s != vs]
            pu2, pv2 = select_top_sync_pairs(bin_5ms[tr_ss], iu, iv, k_pairs=200, device=device)
            with np.load(a1_dir / f"loso_t2_meta_s{vs+1}.npz", allow_pickle=False) as z:
                tr_sh = z["tr_shifts"].astype(np.float32); val_sh = tuple(float(x) for x in z["val_shift"])
            ds = np.sqrt((tr_sh[:, 0] - val_sh[0]) ** 2 + (tr_sh[:, 1] - val_sh[1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
            w_u = np.repeat(wp[None, :], 200, axis=0).astype(np.float32)
            Y_tr_s = []
            for s in tr_ss:
                arr = np.stack([compute_sync_pair_counts(bin_5ms[s, :, r], pu2, pv2) for r in range(4)], axis=1)
                Y_tr_s.append(zscore_session(arr[:, :, None, :])[0].reshape(N_CHARS_TRAIN, 4, 200))
            val_arr = np.stack([compute_sync_pair_counts(bin_5ms[vs, :, r], pu2, pv2) for r in range(4)], axis=1)
            Y_val_s = zscore_session(val_arr[:, :, None, :])[0].reshape(N_CHARS_TRAIN, 4, 200)
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, 200) for Y in Y_tr_s], axis=0) * np.sqrt(4.0 / 3.0)
            Y_ms = [Y.mean(1) for Y in Y_tr_s]
            Y_emp = sum(wp[k] * Y_ms[k] for k in range(3)).astype(np.float32)
            p_k = predict_shift_aligned_krr_loo(raw_1ch, Y_ms, tr_sh, val_sh, w_u, 200, 1, ref_stats, lam=0.35, device=device)
            f_sy2[vs] = {"Y_tr": Y_val_s, "Y_m": Y_val_s.mean(1), "Y_emp": Y_emp, "pred": p_k, "res": res_2}
        sync_t2_lls[mouse] = {}
        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            fa = f_sy2[vs]
            sc = CalibratedWhitenedScorer(alpha=0.75).fit_basis(fa["res"], fa["pred"])
            W_inv2 = np.linalg.inv(sc.W)
            Yc = np.concatenate([f_sy2[cs]["Y_m"] for cs in cs_l], axis=0)
            Pc = np.concatenate([f_sy2[cs]["pred"] for cs in cs_l], axis=0)
            Ec = np.concatenate([f_sy2[cs]["Y_emp"] for cs in cs_l], axis=0)
            Vc = np.mean([sc.estimate_trial_var_from_block(f_sy2[cs]["Y_tr"]) for cs in cs_l], axis=0)
            Web = fit_eb_weights(sc.W, Yc, [Pc, Ec], ridge_w=50.0)
            sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, [Pc, Ec], W_inv=W_inv2), V_cal=Vc, n_trials=4.0)
            sync_t2_lls[mouse][vs] = sc.score_ll(fa["Y_m"], apply_eb_weights(sc.W, Web, [fa["pred"], fa["Y_emp"]], W_inv=W_inv2), V_query=sc.estimate_trial_var_from_block(fa["Y_tr"]), n_trials=4.0, kappa=0.30)

    print("=" * 108)
    print("COMPLEMENTARITY AUDIT: FOLD-CLEAN <5ms SYNCHRONY LL ON TOP OF FULL v5 SessionSTN_v2 8-VIEW ENSEMBLE")
    print("=" * 108, flush=True)
    for task_id, usn, mult, O_use, src_fqp, src_sync in [
        ("T3", True, 0.90, O_dir, fqp_t3_lls, sync_t3_lls),
        ("T2", False, 0.75, O_sym, fqp_t2_lls, sync_t2_lls),
    ]:
        for w_sync in (0.00, 0.03, 0.05, 0.08, 0.12):
            ocfs, dsgs, mis = [], [], []
            for mouse in ("mice1", "mice2"):
                for vs in range(4):
                    cs_l = [s for s in range(4) if s != vs]
                    cal_by_s = {cs: ([], [], []) for cs in cs_l}
                    vl, vw, vt = [], [], []
                    sc_tot = 1.0 - w_sync
                    w_qp = 0.08 * sc_tot
                    sc_main = sc_tot - w_qp

                    for vn in ALL_CNN:
                        vd = PROD_V5_DIR / mouse / vn
                        lcs = [np.load(vd / f"oof_{task_id}_s{cs+1}.npy") for cs in cs_l]
                        lv = np.load(vd / f"oof_{task_id}_s{vs+1}.npy")
                        tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                        for cs, lc in zip(cs_l, lcs):
                            cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_base[vn] * sc_main); cal_by_s[cs][2].append(tc)
                        vl.append(lv); vw.append(w_base[vn] * sc_main); vt.append(tc)
                    for nm, dname in [("KRR", "KRR_v5"), ("C", "C_contrastive_fine24_v5")]:
                        vd = PROD_V5_DIR / mouse / dname
                        lcs = [np.load(vd / f"oof_{task_id}_s{cs+1}.npy") for cs in cs_l]
                        lv = np.load(vd / f"oof_{task_id}_s{vs+1}.npy")
                        tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                        for cs, lc in zip(cs_l, lcs):
                            cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_base[nm] * sc_main); cal_by_s[cs][2].append(tc)
                        vl.append(lv); vw.append(w_base[nm] * sc_main); vt.append(tc)
                    # FanoQP
                    lcs = [src_fqp[mouse][cs] for cs in cs_l]; lv = src_fqp[mouse][vs]
                    tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                    for cs, lc in zip(cs_l, lcs):
                        cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_qp); cal_by_s[cs][2].append(tc)
                    vl.append(lv); vw.append(w_qp); vt.append(tc)
                    # Sync
                    if w_sync > 0:
                        lcs = [src_sync[mouse][cs] for cs in cs_l]; lv = src_sync[mouse][vs]
                        tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                        for cs, lc in zip(cs_l, lcs):
                            cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_sync); cal_by_s[cs][2].append(tc)
                        vl.append(lv); vw.append(w_sync); vt.append(tc)

                    if usn:
                        t_post = float(np.mean([fit_sinkhorn_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, n_iters=40, device=device) for cs in cs_l]))
                    else:
                        t_post = float(np.mean([fit_global_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, device=device) for cs in cs_l]))
                    r = eval_ll_with_swapguard(fuse_calibrated_lls(vl, vw, vt), all_chars, bin_pics, O_use, sink_temp=t_post * mult, device=device)
                    ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mis.append(r["MI_bits"])
            print(f"  [{task_id} w_sync={w_sync:4.2f}] ALL-8 OCF={np.mean(ocfs):6.3f} | dSG={np.mean(dsgs):+6.3f} | MI={np.mean(mis):.3f}b | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
