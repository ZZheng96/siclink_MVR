"""Stage 4 Production v5 Task 3 Pipeline (8-View SessionSTN_v2 + Shift-Proximity oth_s + Aligned KRR_v5/C_v5/FanoQP_v5 + T_sink_NLL + Exact Directed O_dir).

Writes strictly to `/data/siclink/work/prod_v5/` (leaving `prod_v1/` & v4 untouched!).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import (
    CACHE_DIR,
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
from neural_decoder import NeuralVisualContrastiveNet, load_mouse_fine_train
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    gain_invariant_poisson_ll,
    load_scorer,
    load_test_fine_blocks,
    preprocess_train_and_test_same_session,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    build_t3_fano_qp_rates_and_weights_v5,
    extract_v1_pyramid_features_warped,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_shift_aligned_krr_loo,
    predict_stn_tta,
    score_contrastive_block_warped,
    wait_for_free_vram,
)
from prod_train_v5 import V5_CNN_VIEWS

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]


def fit_pooled_krr_v5_t3_scorer(mouse: str, ev_a1_raw: np.ndarray, pre_a1_raw: np.ndarray, res_full_a1: np.ndarray, raw_1ch: np.ndarray, ref_stats: dict, device: str = "cuda:0"):
    U, B = ev_a1_raw.shape[-2], ev_a1_raw.shape[-1]
    D = U * B
    sh3 = np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / "t3_shifts.npy")
    Y_tr3, Y_te3 = [], []
    for s in range(4):
        tr, te = preprocess_train_and_test_same_session(ev_a1_raw[s, :, :3], pre_a1_raw[s, :, :3], ev_a1_raw[s, :, 3:4], pre_a1_raw[s, :, 3:4])
        Y_tr3.append(tr); Y_te3.append(te[:, 0].reshape(N_CHARS_TRAIN, D))
    Y_s3_m = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr3]
    preds_3 = []
    oth_list = []
    for s in range(4):
        ds = np.sqrt((sh3[:, 0] - sh3[s, 0]) ** 2 + (sh3[:, 1] - sh3[s, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
        w_u = np.repeat(wp[None, :], U, axis=0).astype(np.float32)
        preds_3.append(predict_shift_aligned_krr_loo(raw_1ch, Y_s3_m, sh3, (float(sh3[s, 0]), float(sh3[s, 1])), w_u, U, B, ref_stats, lam=0.35, device=device))
        oths = [os for os in range(4) if os != s]
        ds_o = np.sqrt((sh3[oths, 0] - sh3[s, 0]) ** 2 + (sh3[oths, 1] - sh3[s, 1]) ** 2)
        wp_o = np.exp(-0.5 * (ds_o / 2.5) ** 2); wp_o /= wp_o.sum()
        oth_list.append(sum(wp_o[k] * Y_s3_m[os] for k, os in enumerate(oths)))

    sc_k = CalibratedWhitenedScorer(alpha=0.60).fit_basis(res_full_a1, np.mean(preds_3, axis=0))
    W_inv_k = np.linalg.inv(sc_k.W)
    srcs_all = [np.concatenate(preds_3, axis=0), np.concatenate(Y_s3_m, axis=0), np.concatenate(oth_list, axis=0)]
    Y_all = np.concatenate(Y_te3, axis=0)
    W_eb_k = fit_eb_weights(sc_k.W, Y_all, srcs_all, ridge_w=100.0)
    sc_k.fit_calibration(Y_all, apply_eb_weights(sc_k.W, W_eb_k, srcs_all, W_inv=W_inv_k), n_trials=1.0)
    return sc_k, W_eb_k, W_inv_k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--o-mat", choices=["sym", "dir"], default="dir")
    ap.add_argument("--mbr-mult", type=float, default=0.90)
    ap.add_argument("--w-qp", type=float, default=0.00)
    ap.add_argument("--out-dir", type=str, default=str(PROD_V5_DIR))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_mat = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy") if args.o_mat == "dir" else load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    wait_for_free_vram(1.8)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    w_qp = args.w_qp
    sc_main = 1.0 - w_qp
    # CV-verified W_CLEAN weights (audit_shift_v6_and_weights.py: drops noisy raw A2, lifts A5 & C_v5 -> +0.106 OCF / +0.114 dSG ALL-8 T3!)
    w_map = {
        "A1_v1pro_rc12_ansc": 0.20 * sc_main, "A2_v1pro_rc12_raw": 0.00 * sc_main,
        "A3_v1pro_rc12ns_ansc": 0.14 * sc_main, "A4_v1pro_bin5_ansc": 0.10 * sc_main,
        A5_NAME: 0.28 * sc_main, "KRR": 0.06 * sc_main, "C_contrastive_fine24_v5": 0.22 * sc_main,
        "FanoQuasiPois": w_qp,
    }

    task3_preds_u8 = {}
    t3_diag = {}

    for mouse in ["mice1", "mice2"]:
        t_m = time.time()
        print(f"\n{'='*100}\nTASK 3 V5 PRODUCTION: {mouse.upper()} SINGLE-TRIAL (8-View SessionSTN_v2 + O_{args.o_mat} + mult={args.mbr_mult})\n{'='*100}", flush=True)

        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        kmeta = json.loads((krr_dir / "done_v5.json").read_text())
        cmeta = json.loads((c_dir / "done_v5.json").read_text())
        t_krr, t_contr = float(kmeta["T_opt_t3"]), float(cmeta["T_opt_t3"])

        oof_fqp, t_fqp = {}, 1.0
        ev_raw_all, D_r = None, 0
        if w_qp > 0:
            ev_raw_all, _, U_r = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
            D_r = U_r * ev_raw_all.shape[-1]
            sh3_a1 = np.load(a1_dir / "t3_shifts.npy")
            preds_a2_oof = np.load(a2_dir / "t3_oof_preds_a2.npy")
            t_fqp_list = []
            for s in range(4):
                rates_3, w_f3 = build_t3_fano_qp_rates_and_weights_v5(ev_raw_all[:, :, :3], preds_a2_oof[s], s, sh3_a1, use_fano=True)
                ll_p = gain_invariant_poisson_ll(ev_raw_all[s, :, 3].reshape(N_CHARS_TRAIN, D_r), rates_3, w_f3)
                oof_fqp[s] = ll_p
                t_fqp_list.append(fit_global_temp_nll(ll_p, all_chars, device=device))
            t_fqp = float(np.mean(t_fqp_list))

        t_sink_list = []
        for s in range(4):
            lls, ws, ts = [], [], []
            for vn in ALL_CNN:
                if w_map[vn] <= 0.0:
                    continue
                vd = PROD_V5_DIR / mouse / vn
                _, ex = load_scorer(vd / "calib_t3.npz")
                lls.append(np.load(vd / f"oof_T3_s{s+1}.npy")); ws.append(w_map[vn]); ts.append(float(ex["T_opt"]))
            lls.append(np.load(krr_dir / f"oof_T3_s{s+1}.npy")); ws.append(w_map["KRR"]); ts.append(t_krr)
            lls.append(np.load(c_dir / f"oof_T3_s{s+1}.npy")); ws.append(w_map["C_contrastive_fine24_v5"]); ts.append(t_contr)
            if w_qp > 0:
                lls.append(oof_fqp[s]); ws.append(w_map["FanoQuasiPois"]); ts.append(t_fqp)
            t_sink_list.append(fit_sinkhorn_temp_nll(fuse_calibrated_lls(lls, ws, ts), all_chars, n_iters=40, device=device))
        t_sink_oof = float(np.mean(t_sink_list))
        print(f"  [{mouse}] Strict 4-Sess OOF T_sink_NLL={t_sink_oof:.3f} (s1..s4={[round(x,3) for x in t_sink_list]}, T_mbr={t_sink_oof*args.mbr_mult:.3f})", flush=True)

        per_sess_lls = {s: [] for s in range(4)}
        per_sess_ws = {s: [] for s in range(4)}
        per_sess_ts = {s: [] for s in range(4)}
        sids_map = {}

        # 1) All 5 CNN views (SessionSTN_v2 + shift-proximity oth_s!)
        a1_tr_clean, a1_te_clean, a1_raw_bundle = None, None, None
        a2_preds_raw_z = []
        a1_full_sh = np.load(a1_dir / "full_shifts.npy")

        for vcfg in V5_CNN_VIEWS:
            vn = vcfg["name"]
            if w_map[vn] <= 0.0 and not (vn == "A2_v1pro_rc12_raw" and w_qp > 0.0):
                print(f"  [{mouse}] Skipping {vn} (weight=0.00)", flush=True)
                continue
            vd = PROD_V5_DIR / mouse / vn
            is_pyr = vcfg["is_pyramid"]
            gmod = g_map[vcfg["gabor_scales"]]
            sc_t3, ex_t3 = load_scorer(vd / "calib_t3.npz")
            W_eb, t_opt, W_inv = ex_t3["W_eb"], float(ex_t3["T_opt"]), np.linalg.inv(sc_t3.W)
            full_sh = np.load(vd / "full_shifts.npy")

            ev_tr_raw, pre_tr_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            B = ev_tr_raw.shape[-1]; D = U * B
            te_blks = load_mouse_test_blocks(mouse, "task3", rep_name=vcfg["rep"], transform=vcfg["tf"])

            Y_tr_c, Y_te_c, V_sess = [], [], []
            for s in range(4):
                sids_map[s] = te_blks[s]["sample_ids"]
                tr_c, te_c = preprocess_train_and_test_same_session(ev_tr_raw[s], pre_tr_raw[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=True)
                Y_tr_c.append(tr_c); Y_te_c.append(te_c[:, 0].reshape(N_CHARS_TRAIN, D))
                V_sess.append(sc_t3.estimate_trial_var_from_block(tr_c.reshape(N_CHARS_TRAIN, 4, D)))
            if vn == "A1_v1pro_rc12_ansc":
                a1_tr_clean, a1_te_clean = Y_tr_c, Y_te_c
                res_f1 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_c], axis=0) * np.sqrt(4.0 / 3.0)
                a1_raw_bundle = (ev_tr_raw, pre_tr_raw, res_f1, U, B, D)

            wait_for_free_vram(2.0)
            models, sh_list = [], []
            for sd in range(vcfg["n_full"]):
                m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(vd / f"full_seed_{sd}.pt", device=device)
                models.append(m); sh_list.append(sh)

            for s in range(4):
                wait_for_free_vram(2.0)
                per_m_sh = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                pred_s = predict_stn_tta(models, raw_1ch, gmod, 0.0, 0.0, sess_idx=s, per_model_shifts=per_m_sh, tta=True, is_pyramid=is_pyr, device=device)
                if vn == "A2_v1pro_rc12_raw":
                    a2_preds_raw_z.append(pred_s)
                same_s = Y_tr_c[s].mean(1).reshape(N_CHARS_TRAIN, D)
                oths = [os for os in range(4) if os != s]
                ds = np.sqrt((full_sh[oths, 0] - full_sh[s, 0]) ** 2 + (full_sh[oths, 1] - full_sh[s, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
                oth_s = sum(wp[k] * Y_tr_c[os].mean(1).reshape(N_CHARS_TRAIN, D) for k, os in enumerate(oths))
                Mu_s = apply_eb_weights(sc_t3.W, W_eb, [pred_s, same_s, oth_s], W_inv=W_inv)
                if w_map[vn] > 0.0:
                    ll_s = sc_t3.score_ll(Y_te_c[s], Mu_s, V_query=V_sess[s], n_trials=1.0, kappa=0.5, use_calibration=True)
                    per_sess_lls[s].append(ll_s); per_sess_ws[s].append(w_map[vn]); per_sess_ts[s].append(t_opt)
            for m in models:
                del m
            torch.cuda.empty_cache()
            print(f"  [{mouse}] Scored {vn} ({vcfg['n_full']} SessionSTN_v2 seeds)", flush=True)

        # 2) Family B Shift-Aligned Woodbury-LOO Gabor KRR_v5
        ev1, pre1, res1, U1, B1, D1 = a1_raw_bundle
        wait_for_free_vram(2.0)
        sc_krr, W_eb_krr, W_inv_krr = fit_pooled_krr_v5_t3_scorer(mouse, ev1, pre1, res1, raw_1ch, ref_stats, device=device)
        Y_s_m1 = [Y.mean(1).reshape(N_CHARS_TRAIN, D1).astype(np.float32) for Y in a1_tr_clean]
        for s in range(4):
            wait_for_free_vram(2.0)
            ds_all = np.sqrt((a1_full_sh[:, 0] - a1_full_sh[s, 0]) ** 2 + (a1_full_sh[:, 1] - a1_full_sh[s, 1]) ** 2)
            wp_all = np.exp(-0.5 * (ds_all / 2.5) ** 2); wp_all[s] *= 1.5; wp_all /= wp_all.sum()
            w_u = np.repeat(wp_all[None, :], U1, axis=0).astype(np.float32)
            pred_k = predict_shift_aligned_krr_loo(raw_1ch, Y_s_m1, a1_full_sh, (float(a1_full_sh[s, 0]), float(a1_full_sh[s, 1])), w_u, U1, B1, ref_stats, lam=0.35, device=device)
            oths = [os for os in range(4) if os != s]
            ds_o = np.sqrt((a1_full_sh[oths, 0] - a1_full_sh[s, 0]) ** 2 + (a1_full_sh[oths, 1] - a1_full_sh[s, 1]) ** 2)
            wp_o = np.exp(-0.5 * (ds_o / 2.5) ** 2); wp_o /= wp_o.sum()
            oth_s = sum(wp_o[k] * Y_s_m1[os] for k, os in enumerate(oths))
            Mu_k = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_k, Y_s_m1[s], oth_s], W_inv=W_inv_krr)
            V_sk = sc_krr.estimate_trial_var_from_block(a1_tr_clean[s].reshape(N_CHARS_TRAIN, 4, D1))
            ll_k = sc_krr.score_ll(a1_te_clean[s], Mu_k, V_query=V_sk, n_trials=1.0, kappa=0.5, use_calibration=True)
            per_sess_lls[s].append(ll_k); per_sess_ws[s].append(w_map["KRR"]); per_sess_ts[s].append(t_krr)
        print(f"  [{mouse}] Scored Family B Shift-Aligned KRR_v5 (T_krr={t_krr:.3f})", flush=True)

        # 3) Family C Shift-Aligned C_v5 Contrastive Fine24
        b24_tr, aux_tr, _ = load_mouse_fine_train(mouse)
        te_fine = load_test_fine_blocks(mouse, "task3")
        wait_for_free_vram(2.0)
        c_models = []
        for sd in range(cmeta["n_full"]):
            ck = torch.load(c_dir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        for s in range(4):
            _, bmu, bsd = zscore_session(b24_tr[s])
            _, amu, asd = zscore_session(aux_tr[s])
            b_te = ((te_fine[s]["b24"] - bmu) / bsd).astype(np.float32)
            a_te = ((te_fine[s]["aux"] - amu) / asd).astype(np.float32)
            ll_c = score_contrastive_block_warped(c_models, raw_1ch, g_map[2], b_te, a_te, dy=float(a1_full_sh[s, 0]), dx=float(a1_full_sh[s, 1]), sess_idx=s, device=device)
            per_sess_lls[s].append(ll_c); per_sess_ws[s].append(w_map["C_contrastive_fine24_v5"]); per_sess_ts[s].append(t_contr)
        for cm in c_models:
            del cm
        torch.cuda.empty_cache()
        print(f"  [{mouse}] Scored Family C_v5 Shift-Aligned Contrastive Fine24 ({cmeta['n_full']} seeds)", flush=True)

        # 4) Family D Shift-Aligned FanoQP_v5
        if w_qp > 0:
            te_raw_blks = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="raw")
            for s in range(4):
                rates_s, w_f = build_t3_fano_qp_rates_and_weights_v5(ev_raw_all, a2_preds_raw_z[s], s, a1_full_sh, use_fano=True)
                ll_p = gain_invariant_poisson_ll(te_raw_blks[s]["ev"][:, 0].reshape(N_CHARS_TRAIN, D_r), rates_s, w_f)
                per_sess_lls[s].append(ll_p); per_sess_ws[s].append(w_map["FanoQuasiPois"]); per_sess_ts[s].append(t_fqp)
            print(f"  [{mouse}] Scored Family D Shift-Aligned FanoQP_v5 (T_fqp={t_fqp:.3f})", flush=True)

        # 5) Fuse + Sinkhorn-NLL + Exact Directed OCF Crisp Binary MBR!
        for s in range(4):
            wait_for_free_vram(1.5)
            ll_f = fuse_calibrated_lls(per_sess_lls[s], per_sess_ws[s], per_sess_ts[s])
            P_mbr = sinkhorn_log(ll_f, temp=t_sink_oof * args.mbr_mult, n_iters=50, device=device)
            mbr_idx = mbr_select(P_mbr, O_mat, device=device)
            mbr_u8 = (bin_pics[mbr_idx] * 255.0).round().astype(np.uint8)
            np.save(out_dir / f"t3_v5_ll_ens_{mouse}_s{s+1}.npy", ll_f.astype(np.float32))
            mp, n05 = float(P_mbr.max(1).mean()), int((P_mbr.max(1) > 0.5).sum())
            print(f"  [{mouse} T3 s{s+1}] mean_maxP={mp:.4f} | maxP>0.5={n05:3d} | uniq={len(np.unique(mbr_idx))}", flush=True)
            for r_i, sid in enumerate(sids_map[s]):
                task3_preds_u8[sid] = mbr_u8[r_i]
            t3_diag[f"{mouse}_s{s+1}"] = {"t_sink_oof": t_sink_oof, "mbr_mult": args.mbr_mult, "o_mat": args.o_mat, "w_qp": w_qp, "w_map": w_map, "mean_maxP": mp, "n_gt05": n05, "unique_mbr": int(len(np.unique(mbr_idx)))}

    assert len(task3_preds_u8) == 21984
    ordered_imgs = np.stack([task3_preds_u8[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    np.savez_compressed(out_dir / "preds_task3.npz", images=ordered_imgs)
    (out_dir / "task3_diagnostics_v5.json").write_text(json.dumps(t3_diag, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 3 V5.1 PRODUCTION COMPLETE ({time.time()-t0:.1f}s)! Saved {out_dir / 'preds_task3.npz'} <<<", flush=True)


if __name__ == "__main__":
    main()
