"""Resumable, inference-only T3 MG49 microgaze & ptGain LL computation using t3_cal_seed_0.pt.

Fixes the 2D/3D shape mismatch in srcs_for when passing reshaped grids, caches STN grid predictions
to disk for crash-resume, writes all LL outputs atomically, and scores strict LOFO-temperature OOF CV.
Zero training, zero external predictions.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import CalibratedWhitenedScorer, load_mouse_test_blocks, load_mouse_train_tensors, load_train_pictures, sinkhorn_log
from prod_common import (
    preprocess_train_and_test_same_session,
    fit_global_temp_nll,
    fit_eb_weights,
    apply_eb_weights,
)
from stn_v5 import DifferentiableGabor, predict_stn_tta
from prod_task3_v5_p1 import score_grid_microgaze_gpu, predict_stn_grid
from pair_ocf import score_many

A1 = Path(r"D:\data\siclink\work\lean_run\A1")
OUT = Path(r"D:\data\siclink\work\a1_fix")
GRID49 = [(float(oy), float(ox)) for oy in range(-3, 4) for ox in range(-3, 4)]


def atomic_save_npy(path: Path, arr: np.ndarray):
    tmp = path.with_suffix(".writing.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def atomic_save_npz(path: Path, **kw):
    tmp = path.with_name(path.stem + "_writing.npz")
    np.savez(tmp, **kw)
    os.replace(tmp, path)


def main():
    t_start = time.time()
    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(0.12, device=device)
    OUT.mkdir(parents=True, exist_ok=True)

    _, bin_pics = load_train_pictures()
    raw_1ch_bin = np.asarray(bin_pics, dtype=np.float32)[:, None]
    N = len(raw_1ch_bin)
    all_chars = np.arange(N)
    gabor_mod = DifferentiableGabor(gabor_scales=2).to(device).eval()

    t3_pair_batch, t3_meta = [], []

    for mouse in ("mice1", "mice2"):
        mdir = A1 / mouse
        ev_raw, pre_raw, _ = load_mouse_train_tensors(mouse, "rc12", "anscombe")
        ev_raw = np.asarray(ev_raw, dtype=np.float32)
        pre_raw = np.asarray(pre_raw, dtype=np.float32)
        D = ev_raw.shape[-2] * ev_raw.shape[-1]

        ck3 = torch.load(mdir / "t3_cal_seed_0.pt", map_location="cpu", weights_only=False)
        m3 = ck3["model"].to(device).eval()
        sh3 = np.asarray(ck3["sh"], dtype=np.float32)

        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(np.asarray(tr3, dtype=np.float32))
            Y_val_3.append(np.asarray(te1[:, 0].reshape(N, D), dtype=np.float32))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)

        single_cache = OUT / f"cache_preds_3_single_{mouse}.npy"
        grid_cache = OUT / f"cache_preds_3_grid_{mouse}.npy"

        if single_cache.exists():
            preds_3_single = np.load(single_cache)
            print(f"[T3 {mouse}] loaded cached preds_3_single", flush=True)
        else:
            preds_3_single = np.zeros((4, N, D), dtype=np.float32)
            for s in range(4):
                preds_3_single[s] = predict_stn_tta([m3], raw_1ch_bin, gabor_mod, float(sh3[s, 0]), float(sh3[s, 1]), sess_idx=s, tta=True, device=device)
            atomic_save_npy(single_cache, preds_3_single.astype(np.float32))
            print(f"[T3 {mouse}] computed & cached preds_3_single at {time.time() - t_start:.1f}s", flush=True)

        if grid_cache.exists():
            preds_3_grid = np.load(grid_cache, mmap_mode="r")
            print(f"[T3 {mouse}] loaded cached preds_3_grid", flush=True)
        else:
            grid_path = OUT / f"cache_preds_3_grid_{mouse}_memmap.npy"
            gm = np.lib.format.open_memmap(grid_path, mode="w+", dtype=np.float32, shape=(4, len(GRID49), N, D))
            for s in range(4):
                gm[s] = predict_stn_grid([m3], [(float(sh3[s, 0]), float(sh3[s, 1]))], GRID49, raw_1ch_bin, gabor_mod, s, device=device)
                gm.flush()
                print(f"[T3 {mouse}] OOF grid session {s + 1}/4 done at {time.time() - t_start:.1f}s", flush=True)
            del gm
            os.replace(grid_path, grid_cache)
            preds_3_grid = np.load(grid_cache, mmap_mode="r")

        def srcs_for(s_idx, pred_mat):
            same_s = Y_tr_3[s_idx].mean(1).reshape(N, D)
            oths = [o for o in range(4) if o != s_idx]
            ds = np.sqrt((sh3[oths, 0] - sh3[s_idx, 0]) ** 2 + (sh3[oths, 1] - sh3[s_idx, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2)
            wp /= max(wp.sum(), 1e-8)
            oth_s = sum(wp[k] * Y_tr_3[os].mean(1).reshape(N, D) for k, os in enumerate(oths))
            if pred_mat.ndim == 3:
                G = pred_mat.shape[0]
                return [np.asarray(pred_mat).reshape(G * N, D), np.tile(same_s, (G, 1)), np.tile(oth_s, (G, 1))]
            return [np.asarray(pred_mat).reshape(N, D), same_s, oth_s]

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

            p_mg = OUT / f"oof_T3_mg49_s{val_s+1}_{mouse}.npy"
            p_pt = OUT / f"oof_T3_ptg_s{val_s+1}_{mouse}.npy"
            if p_mg.exists():
                ll_mg = np.load(p_mg)
            else:
                mu_list = [m for m in apply_eb_weights(sc_cv3.W, W_eb3, srcs_for(val_s, preds_3_grid[val_s]), W_inv=W_inv3).reshape(len(GRID49), N, D)]
                ll_mg = score_grid_microgaze_gpu(Y_val_3[val_s], mu_list, GRID49, sc_cv3, V_s3[val_s],
                                                kappa=0.5, gain_sigma=0.20, temp_gaze=0.65, prior_gaze=0.15, device=device).astype(np.float32)
                atomic_save_npy(p_mg, ll_mg)
            if p_pt.exists():
                ll_ptg = np.load(p_pt)
            else:
                mu_ptg = apply_eb_weights(sc_cv3.W, W_eb3, srcs_for(val_s, preds_3_single[val_s]), W_inv=W_inv3)
                ll_ptg = sc_cv3.score_ll(Y_val_3[val_s], mu_ptg, V_query=V_s3[val_s], n_trials=1.0, kappa=0.5, gain_sigma=0.20).astype(np.float32)
                atomic_save_npy(p_pt, ll_ptg)
            oof_mg49.append(ll_mg.astype(np.float32))
            oof_ptg.append(ll_ptg.astype(np.float32))
            print(f"[T3 {mouse}] OOF val_s={val_s+1} ready at {time.time() - t_start:.1f}s", flush=True)

        for tag, lls in (("mg49", oof_mg49), ("ptg", oof_ptg)):
            ts_self = [float(fit_global_temp_nll(x, all_chars, device=device)) for x in lls]
            for tau_name, tau in (("argmax", 0.0), ("sk_t0.5", 0.5), ("sk_t0.7", 0.7), ("sk_t1.0", 1.0)):
                ps = []
                for s in range(4):
                    t_lofo = float(np.mean([ts_self[j] for j in range(4) if j != s]))
                    z = lls[s] / max(t_lofo, 1e-6)
                    p = z.argmax(1) if tau_name == "argmax" else sinkhorn_log(z, temp=tau, n_iters=40).argmax(1)
                    ps.append(p)
                t3_pair_batch.append((np.concatenate(ps), np.tile(all_chars, 4)))
                t3_meta.append((f"a1_t3_{tag}", mouse, tau_name))

        srcs_all = [np.concatenate([srcs_for(s, preds_3_single[s])[k] for s in range(4)], axis=0) for k in range(3)]
        Y_all3 = np.concatenate(Y_val_3, axis=0)
        W_eb_t3 = fit_eb_weights(sc3_b.W, Y_all3, srcs_all, ridge_w=100.0)
        sc_t3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_3_single.mean(0))
        sc_t3.fit_calibration(Y_all3, apply_eb_weights(sc3_b.W, W_eb_t3, srcs_all, W_inv=W_inv3), V_cal=np.mean(V_s3, axis=0), n_trials=1.0)
        V_t3_b = np.mean(V_s3, axis=0)

        te3_blocks = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="anscombe")
        for s_idx in range(4):
            sess_num = s_idx + 1
            p_mgb = OUT / f"blind_T3_mg49_s{sess_num}_{mouse}.npz"
            p_ptb = OUT / f"blind_T3_ptg_s{sess_num}_{mouse}.npz"
            if p_mgb.exists() and p_ptb.exists():
                continue
            blk = [b for b in te3_blocks if b["session"] == f"session{sess_num}"][0]
            sids_t3 = np.asarray([str(x) for x in blk["sample_ids"]])
            _, te4_full = preprocess_train_and_test_same_session(ev_raw[s_idx], pre_raw[s_idx], blk["ev"], blk["pre"])
            q_t3 = np.asarray(te4_full, dtype=np.float32)[:, 0].reshape(N, D)

            p_grid_s = predict_stn_grid([m3], [(float(sh3[s_idx, 0]), float(sh3[s_idx, 1]))], GRID49, raw_1ch_bin, gabor_mod, s_idx, device=device)
            mu_grid_b = apply_eb_weights(sc_t3.W, W_eb_t3, srcs_for(s_idx, p_grid_s), W_inv=W_inv3).reshape(len(GRID49), N, D)
            ll_b_mg = score_grid_microgaze_gpu(q_t3, [mu_grid_b[si] for si in range(len(GRID49))], GRID49, sc_t3, V_t3_b,
                                              kappa=0.5, gain_sigma=0.20, temp_gaze=0.65, prior_gaze=0.15, device=device).astype(np.float32)
            atomic_save_npz(p_mgb, ll=ll_b_mg, sample_ids=sids_t3)

            mu_b_s = apply_eb_weights(sc_t3.W, W_eb_t3, srcs_for(s_idx, preds_3_single[s_idx]), W_inv=W_inv3)
            ll_b_ptg = sc_t3.score_ll(q_t3, mu_b_s, V_query=V_t3_b, n_trials=1.0, kappa=0.5, gain_sigma=0.20).astype(np.float32)
            atomic_save_npz(p_ptb, ll=ll_b_ptg, sample_ids=sids_t3)
            print(f"[T3 {mouse}] blind s{sess_num} saved at {time.time() - t_start:.1f}s", flush=True)

        del m3, preds_3_grid
        torch.cuda.empty_cache()

    scs3 = score_many(t3_pair_batch)
    res3 = {}
    for (src, m, md), s in zip(t3_meta, scs3):
        res3.setdefault(src, {}).setdefault(md, []).append(round(float(s.mean()), 4))
    for src, mdmap in res3.items():
        print(f"[CV T3 FIX {src}] mean over mice per mode: " +
              str({md: round(float(np.mean(v)), 4) for md, v in mdmap.items()}) + f" per_mouse={mdmap}", flush=True)

    print(f"ALL RESCORE T3 MG49 DONE in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
