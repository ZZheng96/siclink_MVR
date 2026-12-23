"""Round 8 — Track 8.3 + Track 8.2 Stacked Task 3 `v8` Verifier (`exp_r8_t3_v8_bank_check.py`):
Tests adding scaled 2-seed `V7_CrossMouse_HiRes4` (`K=4` subunits on `64x64+32x32`, `prod_v8/V7_CrossMouse_HiRes4/`)
with `MG49 (+-3px, t=0.65, p=0.15)` into Task 3 11-view (`W_V8_T3`), AND immediately evaluates stacking our
verified `UNet25Rot` (`269k` Multi-Scale Residual UNet, `prod_v8/t3_unet/unet25_rot_loso_s{1..4}_sd0.pt`) on top
of the upgraded 11-view posteriors via **exact official `src.ocf.score` + 4-perm SG + strict Nested-LOFO**!

All outputs saved strictly under `/data/siclink/work/prod_v8/t3_v8_eval/`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import PROD_V6_DIR
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r7_fk1a_t3_mg49_and_rankr import FK1_DIR, score_grid_microgaze_multi_t3_gpu
from exp_r7_fk2_spatial_ocf_synth import eval_official_ocf_and_swapguard
from exp_r7_fk3_encoder_poc import predict_v7_grid
from exp_r8_t3_unet_spatial_synth import (
    UNET_DIR,
    RotationAwareSpatialBasis,
    SpatialOCFUNet,
    synthesize_crisp_best_of_k,
)
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import GRID_9_1PX, load_spec_cluster_bank
from prod_task3_v6 import CNN_T3_V6_SPECS, W_V6_T3, compute_krr_t3_ptgain_oof, eval_t3_exact
from prod_train_v8 import PROD_V8_DIR, V7CM_DIR, load_v7cm_ckpt
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
)
from stn_v5 import PROD_V5_DIR, extract_v1_pyramid_features_warped, wait_for_free_vram
from v6_cross_mouse import DifferentiableGaborDoG

OUT_DIR = PROD_V8_DIR / "t3_v8_eval"

# Clean 11-view Task 3 `W_V8_T3` (+V7_CrossMouse_HiRes4 = 0.12, exact sum 1.00)
W_V8_T3 = {
    "A1_v6_eocf": 0.08,
    "A1_v5": 0.06,
    "A3_v5": 0.08,
    "A4_v5": 0.06,
    "A5_v6_eocf": 0.11,
    "A5_v5": 0.08,
    "V7_CrossMouse_HiRes4": 0.12,
    "V6_CrossMouse": 0.09,
    "KRR_v5": 0.05,
    "C_v5": 0.17,
    "D_white_gated_v6": 0.10,
}


@torch.no_grad()
def predict_v7cm_grid_multi(models, mouse, per_model_shifts, shift_coords, raw_1ch, fe_dog, sess_idx, batch_size=256, device="cuda:0"):
    N = len(raw_1ch)
    ro0 = models[0].readouts[mouse]
    D = ro0.n_units * ro0.n_bins
    out = np.zeros((len(shift_coords), N, D), dtype=np.float32)
    for m, bsh in zip(models, per_model_shifts):
        out += predict_v7_grid(m, mouse, raw_1ch, fe_dog, bsh, shift_coords, sess_idx=sess_idx, batch_size=batch_size, device=device) / float(len(models))
    return out


def compute_v7cm_t3_mg49_oof(raw_1ch: np.ndarray, fe_dog: DifferentiableGaborDoG, device: str = "cuda:0") -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx_9 = [GRID_49_3PX.index(c) for c in GRID_9_1PX]
    idx_49 = list(range(len(GRID_49_3PX)))
    mg_cfgs = [("mg49_t065_p15", idx_49, 0.65, 0.15)]
    out = {}

    need_any = any(not (OUT_DIR / f"V7CM_mg49_{m}.npz").exists() for m in ("mice1", "mice2"))
    models, sh_list = [], []
    if need_any:
        wait_for_free_vram(1.8)
        for sd in range(2):
            mj, shm = load_v7cm_ckpt(V7CM_DIR / f"t3_joint_seed_{sd}.pt", in_ch=fe_dog.out_ch, device=device)
            models.append(mj); sh_list.append(shm)

    for mouse in ("mice1", "mice2"):
        cp = OUT_DIR / f"V7CM_mg49_{mouse}.npz"
        if cp.exists():
            with np.load(cp, allow_pickle=False) as z:
                out[mouse] = [z[f"mg49_t065_p15_s{s+1}"].astype(np.float32) for s in range(4)]
            continue
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        sh3 = np.mean([sm[mouse] for sm in sh_list], axis=0).astype(np.float32)

        preds_tta = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        preds_g_by_s = []
        for s in range(4):
            pms = [(float(sm[mouse][s, 0]), float(sm[mouse][s, 1])) for sm in sh_list]
            pg_s = predict_v7cm_grid_multi(models, mouse, pms, GRID_49_3PX, raw_1ch, fe_dog, sess_idx=s, batch_size=256, device=device)
            preds_tta[s] = pg_s[idx_9].mean(axis=0)
            preds_g_by_s.append(pg_s)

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
        save_dict = {}
        out[mouse] = []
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
            mu_g_w = [
                (sc_cv.b[None, :] * ((preds_g_by_s[val_s][si].astype(np.float64) @ sc_cv.W) * w0[None, :] + base_w)).astype(np.float32)
                for si in range(len(GRID_49_3PX))
            ]
            mres = score_grid_microgaze_multi_t3_gpu(
                Y_val_3[val_s], mu_g_w, GRID_49_3PX, sc_cv, V_s3[val_s],
                configs=mg_cfgs, kappa=0.5, gain_sigma=0.20, device=device,
            )
            out[mouse].append(mres["mg49_t065_p15"])
            save_dict[f"mg49_t065_p15_s{val_s+1}"] = mres["mg49_t065_p15"]
        np.savez(cp, **save_dict)
    for m in models:
        del m
    torch.cuda.empty_cache()
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    all_chars = np.arange(N_CHARS_TRAIN)
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    action_u8, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)

    print("=" * 124)
    print("ROUND 8 TASK 3 V8 STACKED CHECK: 11-VIEW (+V7_CrossMouse_HiRes4 MG49) + UNet25Rot (ALL-8 OFFICIAL `src.ocf.score` + 4-PERM SG)")
    print("=" * 124, flush=True)

    v7cm_lls = compute_v7cm_t3_mg49_oof(raw_1ch, fe_dog, device=device)

    post_10v, post_11v = {}, {}
    oof_temps_11v = {}
    bank_summary = {"v7_10v": [], "v8_11v": []}
    for mouse in ("mice1", "mice2"):
        mult = 0.85 if mouse == "mice1" else 0.95
        cdir_mg49 = FK1_DIR / "t3_mg49_oof_cache" / mouse
        oof_lls, oof_ts = {}, {}
        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            with np.load(cdir_mg49 / f"{vk}_mg49_multi.npz", allow_pickle=False) as z:
                oof_lls[vk] = [z[f"mg49_t065_p15_s{s+1}"].astype(np.float32) for s in range(4)]
            oof_ts[vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls[vk]]
        oof_lls["V7_CrossMouse_HiRes4"] = v7cm_lls[mouse]
        oof_ts["V7_CrossMouse_HiRes4"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in v7cm_lls[mouse]]
        oof_lls["KRR_v5"] = compute_krr_t3_ptgain_oof(mouse, raw_1ch, ref_stats, device=device)
        oof_ts["KRR_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["KRR_v5"]]
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        oof_lls["C_v5"] = [np.load(c_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["C_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["C_v5"]]
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        oof_lls["D_white_gated_v6"] = [np.load(dw_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["D_white_gated_v6"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["D_white_gated_v6"]]

        # Standalone V7CM vs V6CM T3 MG49 check!
        for k_chk in ("V6_CrossMouse", "V7_CrossMouse_HiRes4"):
            oc_k, mi_k = [], []
            for s in range(4):
                tc = float(np.mean([oof_ts[k_chk][cs] for cs in range(4) if cs != s]))
                r = eval_t3_exact(oof_lls[k_chk][s], all_chars, O_exp, sink_temp=tc * mult, device=device)
                oc_k.append(r["OCF"]); mi_k.append(r["MI"])
            print(f"  [Standalone {mouse} {k_chk:20s}] Spec435={np.mean(oc_k):6.3f} MI={np.mean(mi_k):.3f}b {[round(x,2) for x in oc_k]}", flush=True)

        for tag, wmap, pstore in (("v7_10v", W_V6_T3, post_10v), ("v8_11v", W_V8_T3, post_11v)):
            ks = [k for k, w in wmap.items() if w > 0]
            ws = [wmap[k] for k in ks]
            fused_s, ts_s = [], []
            for s in range(4):
                cal_ss = [cs for cs in range(4) if cs != s]
                t_cal_v = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in ks]
                ll_f = fuse_calibrated_lls([oof_lls[k][s] for k in ks], ws, t_cal_v)
                fused_s.append(ll_f)
                ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))
            oc_l, dsg_l, mi_l, t1_l = [], [], [], []
            for val_s in range(4):
                cal_ss = [cs for cs in range(4) if cs != val_s]
                t_sink_cv = float(np.mean([ts_s[cs] for cs in cal_ss]))
                P_ms = sinkhorn_log(fused_s[val_s], temp=t_sink_cv * mult, n_iters=50, device=device).astype(np.float32)
                pstore[(mouse, val_s)] = P_ms
                r = eval_t3_exact(fused_s[val_s], all_chars, O_exp, sink_temp=t_sink_cv * mult, device=device)
                oc_l.append(r["OCF"]); dsg_l.append(r["ex_dSG"]); mi_l.append(r["MI"]); t1_l.append(r["Top1"])
            bank_summary[tag].extend(oc_l)
            print(f"  [{mouse} {tag:8s} Bank] Spec435={np.mean(oc_l):6.3f} ex_dSG={np.mean(dsg_l):+6.3f} MI={np.mean(mi_l):.3f}b T1={np.mean(t1_l):5.2f}% {[round(x,2) for x in oc_l]}", flush=True)
            if tag == "v8_11v":
                oof_temps_11v[mouse] = {
                    "per_view_t": {k: float(np.mean(oof_ts[k])) for k in ks},
                    "t_sink_oof": float(np.mean(ts_s)),
                    "t_sink_per_s": [float(x) for x in ts_s],
                }

    b10 = float(np.mean(bank_summary["v7_10v"]))
    b11 = float(np.mean(bank_summary["v8_11v"]))
    print(f"\n  >>> BANK ALL-8: v7_10v={b10:.3f} -> v8_11v={b11:.3f} ({b11-b10:+.3f}) <<<", flush=True)

    # Evaluate ALREADY-TRAINED UNet25Rot directly on 11-view posteriors via exact official src.ocf.score!
    basis = RotationAwareSpatialBasis(bin_pics, pad_total=24, max_shift=2, angles=(0, -6, 6, -10, 10), device=device)
    bank_u8_map, bank_eval_map = {}, {}
    s_u8_map, e_s_map, e_b_map, off_map = {}, {}, {}, {}
    for val_s in range(4):
        ck = torch.load(UNET_DIR / f"unet25_rot_loso_s{val_s+1}_sd0.pt", map_location="cpu", weights_only=False)
        um = SpatialOCFUNet(**ck["cfg"]).to(device)
        um.load_state_dict(ck["state_dict"]); um.eval()
        for mouse in ("mice1", "mice2"):
            P_ms = post_11v[(mouse, val_s)]
            act_exp = mbr_select(P_ms, O_exp, device=device)
            b_u8 = action_u8[act_exp]
            bank_u8_map[(mouse, val_s)] = b_u8
            ocf_row = O_exp[act_exp, all_chars].astype(np.float32)
            ex_null = float(O_exp[act_exp].mean())
            bank_eval_map[(mouse, val_s)] = {"OCF": float(ocf_row.mean()), "ex_null": ex_null, "ex_dSG": float(ocf_row.mean()) - ex_null, "per_row_ocf": ocf_row}
            s_u8, e_s, e_b = synthesize_crisp_best_of_k([um], [], basis, P_ms, b_u8, use_rot_gate=True, gate_k=64, batch_size=8, device=device)
            ev_s = eval_official_ocf_and_swapguard(s_u8, bin_pics, n_sg_perms=4, seed=9400 + val_s + (0 if mouse == "mice1" else 50), device=device)
            s_u8_map[(mouse, val_s)] = s_u8
            e_s_map[(mouse, val_s)] = e_s
            e_b_map[(mouse, val_s)] = e_b
            off_map[(mouse, val_s)] = ev_s
            print(f"    [11v+UNet25Rot s{val_s+1} {mouse}] Pure={ev_s['OCF']:6.2f} (dSG={ev_s['dSG']:+6.2f}) | Bank={ocf_row.mean():6.2f}", flush=True)
        del um
        torch.cuda.empty_cache()

    # Strict Nested-LOFO Gate Evaluation (exact parity with Track 8.3!)
    margins = (0.0, 0.25, 0.50, 0.75, 1.00)
    fold_ocfs, fold_nulls, fold_dsgs, fold_spct, chosen_m = [], [], [], [], []
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        bm, bsc = 0.0, -1e9
        for mg in margins:
            sc_l = []
            for m in ("mice1", "mice2"):
                for cs in cal_ss:
                    use_s = (e_s_map[(m, cs)] > (e_b_map[(m, cs)] + mg)) & (post_11v[(m, cs)].max(axis=1) < 0.85)
                    sc_l.append(float(np.where(use_s, off_map[(m, cs)]["per_row_ocf"], bank_eval_map[(m, cs)]["per_row_ocf"]).mean()))
            if float(np.mean(sc_l)) > bsc:
                bsc, bm = float(np.mean(sc_l)), mg
        chosen_m.append(bm)
        for m in ("mice1", "mice2"):
            use_s = (e_s_map[(m, val_s)] > (e_b_map[(m, val_s)] + bm)) & (post_11v[(m, val_s)].max(axis=1) < 0.85)
            mix_u8 = np.where(use_s[:, None, None], s_u8_map[(m, val_s)], bank_u8_map[(m, val_s)])
            ev = eval_official_ocf_and_swapguard(mix_u8, bin_pics, n_sg_perms=4, seed=9600 + val_s + (0 if m == "mice1" else 50), device=device)
            fold_ocfs.append(ev["OCF"]); fold_nulls.append(ev["OCF_null"]); fold_dsgs.append(ev["dSG"]); fold_spct.append(float(use_s.mean() * 100.0))

    m1_f = [fold_ocfs[2 * s] for s in range(4)]
    m2_f = [fold_ocfs[2 * s + 1] for s in range(4)]
    all8_o = float(np.mean(fold_ocfs))
    all8_d = float(np.mean(fold_dsgs))
    res_u = {
        "ALL8": all8_o, "d_vs_bank11": all8_o - b11, "d_vs_10v_unet": all8_o - 25.842, "d_vs_v7_fcn": all8_o - 25.643,
        "null": float(np.mean(fold_nulls)), "dSG": all8_d, "m1": float(np.mean(m1_f)), "m2": float(np.mean(m2_f)),
        "folds_m1": [round(x, 3) for x in m1_f], "folds_m2": [round(x, 3) for x in m2_f],
        "synth_pct": float(np.mean(fold_spct)), "lofo_margins": chosen_m,
    }
    print(
        f"  [NESTED-LOFO v8_11v_unet25_crisp1] ALL-8={all8_o:6.3f} (vs bank11 {all8_o-b11:+6.3f}, vs 10v_UNet {all8_o-25.842:+6.3f}, vs v7_FCN {all8_o-25.643:+6.3f}) "
        f"| null={np.mean(fold_nulls):5.2f} dSG={all8_d:+6.3f} | m1={np.mean(m1_f):5.2f} {[round(x,2) for x in m1_f]} | m2={np.mean(m2_f):5.2f} {[round(x,2) for x in m2_f]}",
        flush=True,
    )
    summary = {
        "bank_10v_all8": b10, "bank_11v_all8": b11, "bank_delta": b11 - b10,
        "v8_11v_unet25_crisp1": res_u, "oof_temps_11v": oof_temps_11v,
        "runtime_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "t3_v8_11v_unet_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 3 V8 11-VIEW + UNET25ROT CHECK COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


if __name__ == "__main__":
    main()
