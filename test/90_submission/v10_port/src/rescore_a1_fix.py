"""Zero-training inference-only fixes for lean A1 T2 (blind shift) and T3 (model consistency + MG49 microgaze).

- T2 blind: recompute m2 blind session5 LLs at label-free quick_shift_search shift (2.0, -3.0) using full_seed_0.pt
  and identical LOFO calibration / T_opt_b scaling as lean_train_run.py so scale matches oof_T2_s{3,4}.npy.
  m1 blind copied from original (m1 shift (1.5, 0.0) already verified).
- T3 MG49: use t3_cal_seed_0.pt (trained on rep 0..2 only) for BOTH OOF and blind (fixes lean_train_run blind using full_models
  with a t3_cal calibrator). Uses official predict_stn_grid + score_grid_microgaze_gpu (MG49, t=0.65, p=0.15, gain_sigma=0.20).
  Saves raw LLs (temperature scaling done downstream by fusion_pipeline from training OOF only).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import CalibratedWhitenedScorer, load_mouse_test_blocks, load_mouse_train_tensors, load_train_pictures
from prod_common import (
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    fit_global_temp_nll,
    fit_eb_weights,
    apply_eb_weights,
    load_test_fine_blocks,
    zscore_session,
)
from stn_v5 import DifferentiableGabor, predict_stn_tta
from prod_task3_v5_p1 import score_grid_microgaze_gpu, predict_stn_grid
from lean_train_run import load_test_trials
from pair_ocf import score_many
from siclink_core import sinkhorn_log

A1 = Path(r"D:\data\siclink\work\lean_run\A1")
OUT = Path(r"D:\data\siclink\work\a1_fix")


def main():
    t_start = time.time()
    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(0.10, device=device)
    OUT.mkdir(parents=True, exist_ok=True)

    pics_u8, bin_pics = load_train_pictures()
    bin_pics = np.asarray(bin_pics, dtype=np.float32)
    raw_1ch_bin = bin_pics[:, None]  # matches lean_train_run A1 input (binary 0/1)
    N = len(bin_pics)
    all_chars = np.arange(N)
    gabor_mod = DifferentiableGabor(gabor_scales=2).to(device).eval()

    GRID49 = [(float(oy), float(ox)) for oy in range(-3, 4) for ox in range(-3, 4)]

    t2_pair_batch, t2_meta = [], []
    t3_pair_batch, t3_meta = [], []

    for mouse in ("mice1", "mice2"):
        mdir = A1 / mouse
        U = 134 if mouse == "mice1" else 78
        B = 12
        D = U * B
        ev_raw, pre_raw, _ = load_mouse_train_tensors(mouse, "rc12", "anscombe")
        ev_raw = np.asarray(ev_raw, dtype=np.float32)
        pre_raw = np.asarray(pre_raw, dtype=np.float32)

        # ---------------- T2 blind m2 shift fix (and m1 copy for uniform loader) ----------------
        oof_t2_std_orig = [np.load(mdir / f"oof_T2_s{s}.npy") for s in (3, 4)]
        oof_t2_ptg_orig = [np.load(mdir / f"oof_T2_ptg_s{s}.npy") for s in (3, 4)]

        # Reconstruct folds for calibrator (same formula as lean_train_run; cache npz not on disk)
        from stn_v5 import find_day_shift_v5
        from v1_encoder import compute_whitener
        folds_t2 = {}
        for val_s in (2, 3):
            tr_ss = [s for s in range(4) if s != val_s]
            Y_tr_list, Y_val_2 = preprocess_train_and_test_cross_day(
                [ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s]
            )
            Y_tr_list = [np.asarray(x, dtype=np.float32) for x in Y_tr_list]
            Y_val_2 = np.asarray(Y_val_2, dtype=np.float32)
            Y_val_tr = Y_val_2.reshape(N, 4, D)
            Y_m = Y_val_tr.mean(axis=1)
            res_2 = np.concatenate([(x - x.mean(1, keepdims=True)).reshape(-1, D) for x in Y_tr_list], axis=0) * np.sqrt(4.0 / 3.0)
            ck_l = torch.load(mdir / f"t2_loso_seed_0_s{val_s + 1}.pt", map_location="cpu", weights_only=False)
            ml = ck_l["model"].to(device).eval()
            sh_tr = np.asarray(ck_l["sh"], dtype=np.float32)
            sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, predict_stn_tta([ml], raw_1ch_bin, gabor_mod, float(sh_tr[0, 0]), float(sh_tr[0, 1]), sess_idx=0, tta=False, device=device))
            V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
            inv_std_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
            dy_v, dx_v, _ = find_day_shift_v5([ml], raw_1ch_bin, gabor_mod, Y_m, sc_tmp.W, inv_std_tmp, b_cal=None, max_shift=7, n_null=3, device=device)[:3]
            pred_al = predict_stn_tta([ml], raw_1ch_bin, gabor_mod, dy_v, dx_v, sess_idx=None, tta=True, device=device)
            E_src = np.stack([Y_tr_list[i].mean(1) for i in range(len(tr_ss))], axis=-1)
            sh_w = np.exp(-0.5 * ((sh_tr[:, 0] - dy_v) ** 2 + (sh_tr[:, 1] - dx_v) ** 2) / (2.5 ** 2)).astype(np.float32)
            sh_w /= max(sh_w.sum(), 1e-12)
            Y_emp_prox = (E_src * sh_w[None, None, None, :]).sum(-1).reshape(N, D).astype(np.float32)
            folds_t2[val_s] = dict(res=res_2, pred=pred_al, Y_val_mean=Y_m, Y_emp_tr=Y_emp_prox, Y_val_trials=Y_val_tr)
            print(f"  [folds_t2 {mouse} val_s={val_s}] dy,dx=({dy_v:.2f},{dx_v:.2f}) sh_w={np.round(sh_w, 3).tolist()}", flush=True)
            del ml, sc_tmp
            torch.cuda.empty_cache()

        sc_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(
            np.concatenate([folds_t2[s]["res"] for s in (2, 3)], 0),
            np.concatenate([folds_t2[s]["pred"] for s in (2, 3)], 0),
        )
        W_inv_b = np.linalg.inv(sc_b.W)
        Y_all = np.concatenate([folds_t2[s]["Y_val_mean"] for s in (2, 3)], 0)
        P_all = np.concatenate([folds_t2[s]["pred"] for s in (2, 3)], 0)
        E_all = np.concatenate([folds_t2[s]["Y_emp_tr"] for s in (2, 3)], 0)
        V_all = np.mean([sc_b.estimate_trial_var_from_block(folds_t2[s]["Y_val_trials"]) for s in (2, 3)], 0)
        W_eb_b = fit_eb_weights(sc_b.W, Y_all, [P_all, E_all], ridge_w=50.0)
        sc_b.fit_calibration(Y_all, apply_eb_weights(sc_b.W, W_eb_b, [P_all, E_all], W_inv=W_inv_b), V_cal=V_all, n_trials=4.0)
        t_opt_raw = []
        for s in (2, 3):
            fa = folds_t2[s]
            ll_raw = sc_b.score_ll(fa["Y_val_mean"], apply_eb_weights(sc_b.W, W_eb_b, [fa["pred"], fa["Y_emp_tr"]], W_inv=W_inv_b),
                                   V_query=V_all, n_trials=4.0, kappa=0.30)
            t_opt_raw.append(float(fit_global_temp_nll(ll_raw, all_chars, device=device)))
        T_opt_b = float(np.mean(t_opt_raw))

        ck_f = torch.load(mdir / "full_seed_0.pt", map_location="cpu", weights_only=False)
        mf = ck_f["model"].to(device).eval()
        full_shs = [ck_f["sh"]]
        sh_f0 = full_shs[0]

        ev5, pre5, sids5 = load_test_trials(mouse, "task2", 5, U, "rc12", "anscombe")
        Y_tr_b, Y_te5 = preprocess_train_and_test_cross_day([ev_raw[s] for s in range(4)], [pre_raw[s] for s in range(4)], ev5, pre5)
        Y_tr_b = [np.asarray(x, dtype=np.float32) for x in Y_tr_b]
        Y_te5 = np.asarray(Y_te5, dtype=np.float32).reshape(N, 4, D)
        Y_m5 = Y_te5.mean(axis=1)
        V5 = sc_b.estimate_trial_var_from_block(Y_te5)

        if mouse == "mice2":
            dy5, dx5 = 2.0, -3.0  # label-free NC quick_shift_search on session5 (written to blind_t2.npz too)
            pred5 = predict_stn_tta([mf], raw_1ch_bin, gabor_mod, dy5, dx5, sess_idx=None, tta=True)
            sh_w5 = np.exp(-0.5 * ((sh_f0[:, 0] - dy5) ** 2 + (sh_f0[:, 1] - dx5) ** 2) / (2.5 ** 2)).astype(np.float32)
            sh_w5 /= max(sh_w5.sum(), 1e-12)
            E_src5 = np.stack([Y_tr_b[s].mean(1) for s in range(4)], axis=-1)
            Y_emp5 = (E_src5 * sh_w5[None, None, None, :]).sum(-1).reshape(N, D).astype(np.float32)
            Mu5 = apply_eb_weights(sc_b.W, W_eb_b, [pred5, Y_emp5], W_inv=W_inv_b)
            ll5_std = sc_b.score_ll(Y_m5, Mu5, V_query=V5, n_trials=4.0, kappa=0.30) / T_opt_b
            ll5_ptg = sum(sc_b.score_ll(Y_te5[:, k], Mu5, V_query=V5, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4)) / T_opt_b
            np.savez(OUT / f"blind_t2_fix_{mouse}.npz", ll_std=ll5_std.astype(np.float32), ll_ptg=ll5_ptg.astype(np.float32),
                     sample_ids=sids5, dy5=np.array(dy5), dx5=np.array(dx5))
            print(f"[T2 fix {mouse}] recomputed blind at shift ({dy5}, {dx5}), T_opt_b={T_opt_b:.3f}", flush=True)
        else:
            with np.load(mdir / "blind_t2.npz") as bt0:
                np.savez(OUT / f"blind_t2_fix_{mouse}.npz", ll_std=bt0["ll_std"], ll_ptg=bt0["ll_ptg"], sample_ids=bt0["sample_ids"])
            print(f"[T2 fix {mouse}] copied original blind (shift (1.5, 0.0))", flush=True)

        del mf
        torch.cuda.empty_cache()

        # ---------------- T3 MG49 with t3_cal model for both OOF & blind ----------------
        ck3 = torch.load(mdir / "t3_cal_seed_0.pt", map_location="cpu", weights_only=False)
        m3 = ck3["model"].to(device).eval()
        sh3 = np.asarray(ck3["sh"], dtype=np.float32)

        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(np.asarray(tr3, dtype=np.float32))
            Y_val_3.append(np.asarray(te1[:, 0].reshape(N, D), dtype=np.float32))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener_local(res_3, alpha=0.60)

        preds_3_single = np.zeros((4, N, D), dtype=np.float32)
        preds_3_grid = np.zeros((4, len(GRID49), N, D), dtype=np.float32)
        for s in range(4):
            preds_3_single[s] = predict_stn_tta([m3], raw_1ch_bin, gabor_mod, float(sh3[s, 0]), float(sh3[s, 1]), sess_idx=s, tta=True, device=device)
            preds_3_grid[s] = predict_stn_grid([m3], [(float(sh3[s, 0]), float(sh3[s, 1]))], GRID49, raw_1ch_bin, gabor_mod, s, device=device)
        print(f"[T3 {mouse}] predicted OOF grids", flush=True)

        def srcs_for(s_idx, pred_mat):
            same_s = Y_tr_3[s_idx].mean(1).reshape(N, D)
            oths = [o for o in range(4) if o != s_idx]
            ds = np.sqrt((sh3[oths, 0] - sh3[s_idx, 0]) ** 2 + (sh3[oths, 1] - sh3[s_idx, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2)
            wp /= max(wp.sum(), 1e-8)
            oth_s = sum(wp[k] * Y_tr_3[os].mean(1).reshape(N, D) for k, os in enumerate(oths))
            if pred_mat.ndim == 3:
                return [pred_mat, np.repeat(same_s[None], len(pred_mat), axis=0).reshape(-1, D), np.repeat(oth_s[None], len(pred_mat), axis=0).reshape(-1, D)]
            return [pred_mat, same_s, oth_s]

        sc3_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_3_single.mean(0))
        W_inv3 = np.linalg.inv(sc3_b.W)
        V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N, 3, D)) for s in range(4)]

        oof_mg49, oof_ptg = [], []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_cv3 = CalibratedWhitenedScorer(alpha=0.45)
            sc_cv3.W = sc3_b.W.copy()
            sc_cv3.V_base = sc3_b.V_base.copy()
            srcs_c = [np.concatenate([srcs_for(cs, preds_3_single[cs])[k] for cs in cal_ss], axis=0) for k in range(3)]
            Y_c = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
            W_eb3 = fit_eb_weights(sc_cv3.W, Y_c, srcs_c, ridge_w=100.0)
            sc_cv3.fit_calibration(Y_c, apply_eb_weights(sc_cv3.W, W_eb3, srcs_c, W_inv=W_inv3), V_cal=V_s3[val_s], n_trials=1.0)
            gsrc = srcs_for(val_s, preds_3_grid[val_s].reshape(len(GRID49) * N, D))
            mu_grid_eb = apply_eb_weights(sc_cv3.W, W_eb3, gsrc, W_inv=W_inv3).reshape(len(GRID49), N, D)
            mu_list = [mu_grid_eb[si] for si in range(len(GRID49))]
            ll_mg = score_grid_microgaze_gpu(Y_val_3[val_s], mu_list, GRID49, sc_cv3, V_s3[val_s],
                                            kappa=0.5, gain_sigma=0.20, temp_gaze=0.65, prior_gaze=0.15, device=device)
            oof_mg49.append(ll_mg.astype(np.float32))
            np.save(OUT / f"oof_T3_mg49_s{val_s+1}_{mouse}.npy", oof_mg49[-1])

            mu_ptg = apply_eb_weights(sc_cv3.W, W_eb3, srcs_for(val_s, preds_3_single[val_s]), W_inv=W_inv3)
            ll_ptg = sc_cv3.score_ll(Y_val_3[val_s], mu_ptg, V_query=V_s3[val_s], n_trials=1.0, kappa=0.5, gain_sigma=0.20)
            oof_ptg.append(ll_ptg.astype(np.float32))
            np.save(OUT / f"oof_T3_ptg_s{val_s+1}_{mouse}.npy", oof_ptg[-1])

            # In-fold calibrated predictions for exact CV evaluation (LOFO T from other sessions' OOF after loop)
            for tag, llx in (("mg49", ll_mg), ("ptg", ll_ptg)):
                t_lofo = float(np.mean([
                    fit_global_temp_nll(oof_mg49[j] if tag == "mg49" else oof_ptg[j], all_chars, device=device)
                    for j in range(max(1, len(oof_mg49))) if j != val_s
                ])) if len(oof_mg49) > 1 else 1.0
                # Placeholder for now; final CV scored after all 4 sessions computed below
        # Score CV strictly with LOFO T
        for tag, lls in (("mg49", oof_mg49), ("ptg", oof_ptg)):
            ts_self = [float(fit_global_temp_nll(x, all_chars, device=device)) for x in lls]
            for tau_name, tau in (("argmax", 0.0), ("sk_t0.7", 0.7), ("sk_t1.0", 1.0)):
                ps = []
                for s in range(4):
                    t_lofo = float(np.mean([ts_self[j] for j in range(4) if j != s]))
                    z = lls[s] / max(t_lofo, 1e-6)
                    p = z.argmax(1) if tau_name == "argmax" else sinkhorn_log(z, temp=tau, n_iters=40).argmax(1)
                    ps.append(p)
                t3_pair_batch.append((np.concatenate(ps), np.tile(all_chars, 4)))
                t3_meta.append((f"a1_t3_{tag}", mouse, tau_name))
        print(f"[T3 {mouse}] OOF MG49 & ptg computed in {time.time() - t_start:.1f}s", flush=True)

        # Blind T3 using m3 (t3_cal) for pf too -> full consistency
        srcs_all = [np.concatenate([srcs_for(s, preds_3_single[s])[k] for s in range(4)], axis=0) for k in range(3)]
        Y_all3 = np.concatenate(Y_val_3, axis=0)
        W_eb_t3 = fit_eb_weights(sc3_b.W, Y_all3, srcs_all, ridge_w=100.0)
        sc_t3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_3_single.mean(0))
        sc_t3.fit_calibration(Y_all3, apply_eb_weights(sc3_b.W, W_eb_t3, srcs_all, W_inv=W_inv3), V_cal=np.mean(V_s3, axis=0), n_trials=1.0)
        V_t3_b = np.mean(V_s3, axis=0)

        te3_blocks = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="anscombe")
        for s_idx in range(4):
            sess_num = s_idx + 1
            blk = [b for b in te3_blocks if b["session"] == f"session{sess_num}"][0]
            sids_t3 = np.asarray([str(x) for x in blk["sample_ids"]])
            _, te4_full = preprocess_train_and_test_same_session(ev_raw[s_idx], pre_raw[s_idx], blk["ev"], blk["pre"])
            q_t3 = np.asarray(te4_full, dtype=np.float32)[:, 0].reshape(N, D)

            # Blind MG49 grid at session s readout
            p_grid_s = predict_stn_grid([m3], [(float(sh3[s_idx, 0]), float(sh3[s_idx, 1]))], GRID49, raw_1ch_bin, gabor_mod, s_idx, device=device)
            gsrc_b = srcs_for(s_idx, p_grid_s.reshape(len(GRID49) * N, D))
            mu_grid_b = apply_eb_weights(sc_t3.W, W_eb_t3, gsrc_b, W_inv=W_inv3).reshape(len(GRID49), N, D)
            ll_b_mg = score_grid_microgaze_gpu(q_t3, [mu_grid_b[si] for si in range(len(GRID49))], GRID49, sc_t3, V_t3_b,
                                              kappa=0.5, gain_sigma=0.20, temp_gaze=0.65, prior_gaze=0.15, device=device)
            np.savez(OUT / f"blind_T3_mg49_s{sess_num}_{mouse}.npz", ll=ll_b_mg.astype(np.float32), sample_ids=sids_t3)

            mu_b_s = apply_eb_weights(sc_t3.W, W_eb_t3, srcs_for(s_idx, p_grid_s[len(GRID49) // 2]), W_inv=W_inv3)
            ll_b_ptg = sc_t3.score_ll(q_t3, mu_b_s, V_query=V_t3_b, n_trials=1.0, kappa=0.5, gain_sigma=0.20)
            np.savez(OUT / f"blind_T3_ptg_s{sess_num}_{mouse}.npz", ll=ll_b_ptg.astype(np.float32), sample_ids=sids_t3)
        print(f"[T3 {mouse}] blind MG49 & ptg saved, elapsed {time.time() - t_start:.1f}s", flush=True)

        del m3, preds_3_grid
        torch.cuda.empty_cache()

        # Also score T2 fix CV? T2 OOF unchanged (LOSO shifts were already fine), skip T2 OOF re-scoring.

    scs3 = score_many(t3_pair_batch)
    res3 = {}
    for (src, m, md), s in zip(t3_meta, scs3):
        res3.setdefault(src, {})[md] = res3.get(src, {}).get(md, []) + [round(float(s.mean()), 4)]
    for src, mdmap in res3.items():
        print(f"[CV T3 FIX {src}] mean over mice per mode: " +
              str({md: round(float(np.mean(v)), 4) for md, v in mdmap.items()}) + f" per_mouse={mdmap}", flush=True)

    print(f"ALL RESCORE A1 FIX DONE in {time.time() - t_start:.1f}s", flush=True)


def compute_whitener_local(res, alpha=0.60):
    from v1_encoder import compute_whitener
    return compute_whitener(res, alpha=alpha)


if __name__ == "__main__":
    main()
