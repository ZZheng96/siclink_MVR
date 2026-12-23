"""Production v8 Training & Zero-Leakage Calibration Suite (`/data/siclink/work/prod_v8/`).

Leaves `prod_v1/`, `prod_v5/`, `prod_v6/`, `prod_v7/`, and `best_tasks/` 100% UNTOUCHED!
Scales the Round-7/Round-8 verified winning Cross-Mouse architecture (`V7_CrossMouse_HiRes4`: `K=4` continuous bilinear
subunits on `64x64 + 32x32` + zero-mean `sess_d_mu` + `eocf_t6 lam=50`) AND trains missing `seen_2408` Task-1 calibration
checkpoints for `A1_v6_eocf`, `A5_v6_eocf`, and `V7_CrossMouse_HiRes4`:
  - `--parts v7cm_t2`    : 2-seed x 4-fold Joint LOSO T2 (reuses verified seed_0 from `prod_v7/fk3/t2_fixed_ckpts/fix3_hires4/`)
                           + exact 2-pass 1.000-parity OOF T2 calibration!
  - `--parts v7cm_full`  : 4-seed full 4-session `V7_CrossMouse_HiRes4` production checkpoints!
  - `--parts v7cm_t3`    : 2-seed `rep 0..2 -> rep 3` Task 3 calibration + `calib_t3.npz` & `oof_T3_s*.npy`!
  - `--parts v7cm_t1`    : 2-seed `seen_2408` Task 1 calibration + `calib_t1.npz` for `V7_CrossMouse_HiRes4`!
  - `--parts eocf_t1cal` : 2-seed `seen_2408` Task 1 calibration + `calib_t1.npz` for `A1_v6_eocf` & `A5_v6_eocf`!

100% restartable per checkpoint. Co-tenant safe (`<= 2.2 GB` peak VRAM).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import PROD_V6_DIR
from exp_r6_track2a_eocf_all3 import train_stn_encoder_eocf
from exp_r7_fk3_encoder_poc import (
    FK3_DIR,
    V7CrossMouseModel,
    find_day_shift_v7,
    predict_v7_grid,
    train_v7_cross_mouse,
)
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    save_scorer,
)
from prod_task3_v5_p1 import GRID_9_1PX
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_train_pictures,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    compute_shift_prox_weights,
    predict_stn_tta,
    save_v5_pyramid_checkpoint,
    save_v5_v1_checkpoint,
    wait_for_free_vram,
)
from v1_encoder import compute_whitener
from v6_cross_mouse import DifferentiableGaborDoG

PROD_V8_DIR = Path("/data/siclink/work/prod_v8")
V7CM_DIR = PROD_V8_DIR / "V7_CrossMouse_HiRes4"


def save_v7cm_ckpt(path: Path, model: V7CrossMouseModel, shifts_by_mouse: Dict[str, np.ndarray]):
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "mouse_specs": model.mouse_specs,
        "shifts_by_mouse": {m: np.asarray(sh, dtype=np.float32) for m, sh in shifts_by_mouse.items()},
        "use_multisubunit": True,
        "n_subunits": 4,
        "zero_mean_dmu": True,
    }, path)


def load_v7cm_ckpt(path: Path, in_ch: int = 13, device: str = "cuda:0") -> Tuple[V7CrossMouseModel, Dict[str, np.ndarray]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = V7CrossMouseModel(
        mouse_specs=ck["mouse_specs"], in_ch=in_ch,
        high_ch=32, fine_ch=64, core_ch=128, temp_rank=6,
        use_surround=True, use_sp_resid=True,
        zero_mean_dmu=True, use_multisubunit=True, n_subunits=4,
    ).to(device)
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["shifts_by_mouse"]


@torch.inference_mode()
def predict_v7cm_tta(
    models: List[V7CrossMouseModel],
    mouse: str,
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    dy: float,
    dx: float,
    sess_idx: int | None = None,
    per_model_shifts: List[Tuple[float, float]] | None = None,
    tta: bool = True,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    coords = GRID_9_1PX if tta else [(0.0, 0.0)]
    acc = None
    for i, m in enumerate(models):
        by = dy + (per_model_shifts[i][0] if per_model_shifts is not None else 0.0)
        bx = dx + (per_model_shifts[i][1] if per_model_shifts is not None else 0.0)
        pg = predict_v7_grid(m, mouse, raw_1ch, fe_dog, (by, bx), coords, sess_idx=sess_idx, batch_size=batch_size, device=device)
        pm = pg.mean(axis=0)
        acc = pm if acc is None else (acc + pm)
    return (acc / float(len(models))).astype(np.float32)


def _prep_pow75_raw():
    raw_by_m, res_full_m, packs_full = {}, {}, {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        raw_by_m[mouse] = (ev_raw, pre_raw, U, B, D)
        Y_full = [preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])[0] for s in range(4)]
        res_f = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_full], axis=0) * np.sqrt(4.0 / 3.0)
        W_f = compute_whitener(res_f, alpha=0.60)
        su_f = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)
        init_f = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_full.npy")
        res_full_m[mouse] = res_f
        packs_full[mouse] = {"Y_list": Y_full, "W": W_f, "init_shifts": init_f, "su_mask": su_f, "U": U, "B": B}
        (V7CM_DIR / mouse).mkdir(parents=True, exist_ok=True)
        np.save(V7CM_DIR / mouse / "whitener_full.npy", W_f)
    return raw_by_m, res_full_m, packs_full


def train_v7cm_full(raw_1ch, O_dir, fe_dog, raw_by_m, packs_full, n_full: int = 4, device: str = "cuda:0"):
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    print(f"\n{'='*100}\nPROD V8: V7_CrossMouse_HiRes4 FULL 4-SESSION ({n_full} seeds)\n{'='*100}", flush=True)
    full_shs = {"mice1": [], "mice2": []}
    for sd in range(n_full):
        ck = V7CM_DIR / f"full_joint_seed_{sd}.pt"
        if ck.exists():
            sh_map = torch.load(ck, map_location="cpu", weights_only=False)["shifts_by_mouse"]
        else:
            wait_for_free_vram(1.8)
            mj, sh_map = train_v7_cross_mouse(
                raw_1ch, packs_full, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
                use_mix5x5=False, zero_mean_dmu=True, use_multisubunit=True,
                epochs=90, batch_size=64, lr=2.5e-3, seed=8700 + sd * 17, device=device,
            )
            save_v7cm_ckpt(ck, mj, sh_map)
            del mj; torch.cuda.empty_cache()
        for m in ("mice1", "mice2"):
            full_shs[m].append(sh_map[m])
        print(f"  [V7CM_FULL] seed_{sd} ready ({(time.time()-t0)/60.0:.1f}m)", flush=True)
    for m in ("mice1", "mice2"):
        np.save(V7CM_DIR / m / "full_shifts.npy", np.mean(full_shs[m], axis=0).astype(np.float32))


def train_v7cm_t2(raw_1ch, O_dir, fe_dog, raw_by_m, res_full_m, n_t2: int = 2, device: str = "cuda:0"):
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    print(f"\n{'='*100}\nPROD V8: V7_CrossMouse_HiRes4 T2 ALL-4 JOINT LOSO ({n_t2} seeds, reuses verified seed_0) + 2-PASS OOF CALIB\n{'='*100}", flush=True)

    # 1) Train/copy 2 seeds x 4 folds joint LOSO checkpoints
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        packs_f = {}
        for m in ("mice1", "mice2"):
            ev_r, pre_r, U, B, D = raw_by_m[m]
            Y_tr, _ = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            su_2 = detect_train_sess_unit_mask([ev_r[os] for os in tr_ss], ratio_thresh=4.0)
            init_2 = np.load(PROD_V5_DIR / m / "init_shifts" / f"init_t2_s{val_s+1}.npy")
            packs_f[m] = {"Y_list": Y_tr, "W": W_2, "init_shifts": init_2, "su_mask": su_2, "U": U, "B": B}

        for sd in range(n_t2):
            ck = V7CM_DIR / f"loso_t2_s{val_s+1}_seed_{sd}.pt"
            if ck.exists():
                continue
            # Reuse verified Round-7 fix3_hires4 LOSO seed 0 cleanly if present!
            src_s0 = FK3_DIR / "t2_fixed_ckpts" / "fix3_hires4" / f"loso_s{val_s+1}.pt"
            if sd == 0 and src_s0.exists():
                shutil.copy2(src_s0, ck)
                print(f"  [V7CM_T2] s{val_s+1} seed_0 copied from verified Round-7 fix3_hires4!", flush=True)
                continue
            wait_for_free_vram(1.8)
            mj, sh_map = train_v7_cross_mouse(
                raw_1ch, packs_f, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
                use_mix5x5=False, zero_mean_dmu=True, use_multisubunit=True,
                epochs=90, batch_size=64, lr=2.5e-3, seed=8800 + val_s * 30 + sd * 13, device=device,
            )
            save_v7cm_ckpt(ck, mj, sh_map)
            del mj; torch.cuda.empty_cache()
            print(f"  [V7CM_T2] s{val_s+1} seed_{sd} trained ({(time.time()-t0)/60.0:.1f}m)", flush=True)

    # 2) Strict 2-pass zero-leakage T2 calibration (exact 1.000 train-serve parity!)
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U, B, D = raw_by_m[mouse]
        mdir = V7CM_DIR / mouse
        t2_folds = []
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            ms, shs = [], []
            for sd in range(n_t2):
                mj, sh_map = load_v7cm_ckpt(V7CM_DIR / f"loso_t2_s{val_s+1}_seed_{sd}.pt", in_ch=fe_dog.out_ch, device=device)
                ms.append(mj); shs.append(sh_map[mouse])
            sh_tr = np.mean(shs, axis=0).astype(np.float32)
            # Native SwapGuard-clean find_day_shift_v7 in V7CM's own zero_mean_dmu frame (consensus fallback only if vg==0!)
            Y_val_tr = Y_val.reshape(N_CHARS_TRAIN, 4, D)
            Y_val_m = Y_val_tr.mean(1)
            p0_tmp = predict_v7_grid(ms[0], mouse, raw_1ch, fe_dog, (0.0, 0.0), [(0.0, 0.0)], sess_idx=None, device=device)[0]
            sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, p0_tmp)
            V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
            isd_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
            vy, vx, sh_g, sh_z = find_day_shift_v7(ms[0], mouse, raw_1ch, fe_dog, Y_val_m, sc_tmp.W, isd_tmp, max_shift=7, device=device, return_z=True)
            val_sh = (float(vy), float(vx))
            if sh_g == 0.0:
                with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                    cg = float(zm["shift_gain"]) if "shift_gain" in zm else 0.0
                    if cg > 0.0:
                        val_sh = tuple(float(x) for x in zm["val_shift"])
                        sh_g = cg
            print(f"    [V7CM_T2 {mouse} s{val_s+1}] shift=({val_sh[0]:+.1f},{val_sh[1]:+.1f}) g={sh_g:.5f} z={sh_z:.2f}", flush=True)
            w0_rate = compute_rate_sim_session_weights([ev_raw[os] for os in tr_ss], ev_raw[val_s], tau=0.60)
            w0_prox = compute_shift_prox_weights(w0_rate, sh_tr, val_sh, sigma_px=2.5)
            pred_al = predict_v7cm_tta(ms, mouse, raw_1ch, fe_dog, val_sh[0], val_sh[1], sess_idx=None, tta=True, device=device)
            np.savez(mdir / f"loso_t2_meta_s{val_s+1}.npz", val_shift=np.array(val_sh, dtype=np.float32), shift_gain=np.array(sh_g, dtype=np.float32), shift_z=np.array(sh_z, dtype=np.float32), w0_prox=w0_prox, pred_al=pred_al, tr_shifts=sh_tr)
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            t2_folds.append({"val_s": val_s, "res_2": res_2, "W_2": W_2, "pred_al": pred_al, "Y_emp0": Y_emp0, "Y_val_m": Y_val_m, "Y_val_tr": Y_val_tr})
            for m in ms:
                del m
            torch.cuda.empty_cache()

        t2_ts, t2_ts_g, fold_cal_objs = [], [], {}
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            fp = t2_folds[val_s]
            sc_f = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fp["res_2"], fp["pred_al"])
            W_inv = np.linalg.inv(sc_f.W)
            Yc = np.concatenate([t2_folds[cs]["Y_val_m"] for cs in cal_ss], 0)
            Pc = np.concatenate([t2_folds[cs]["pred_al"] for cs in cal_ss], 0)
            Ec = np.concatenate([t2_folds[cs]["Y_emp0"] for cs in cal_ss], 0)
            Vc = np.mean([sc_f.estimate_trial_var_from_block(t2_folds[cs]["Y_val_tr"]) for cs in cal_ss], 0)
            W_eb = fit_eb_weights(sc_f.W, Yc, [Pc, Ec], ridge_w=50.0)
            sc_f.fit_calibration(Yc, apply_eb_weights(sc_f.W, W_eb, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)
            V_blk = sc_f.estimate_trial_var_from_block(fp["Y_val_tr"])
            mu_v = apply_eb_weights(sc_f.W, W_eb, [fp["pred_al"], fp["Y_emp0"]], W_inv=W_inv)
            ll_v = sc_f.score_ll(fp["Y_val_m"], mu_v, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
            ll_v_g = sum(sc_f.score_ll(fp["Y_val_tr"][:, k], mu_v, V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
            np.save(mdir / f"oof_T2_s{val_s+1}.npy", ll_v)
            np.save(mdir / f"oof_T2_s{val_s+1}_ptgain.npy", ll_v_g)
            t2_ts.append(fit_global_temp_nll(ll_v, all_chars, device=device))
            t2_ts_g.append(fit_global_temp_nll(ll_v_g, all_chars, device=device))
            fold_cal_objs[val_s] = (sc_f, W_eb, fp["W_2"])

        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_f, W_eb, W_2_f = fold_cal_objs[val_s]
            save_scorer(mdir / f"loso_t2_calib_s{val_s+1}.npz", sc_f, extra={
                "W_eb": W_eb, "W_full_fold": W_2_f,
                "T_opt_cal": np.array(float(np.mean([t2_ts[cs] for cs in cal_ss])), dtype=np.float64),
                "T_opt_ptgain_cal": np.array(float(np.mean([t2_ts_g[cs] for cs in cal_ss])), dtype=np.float64),
            })

        sc_t2 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full_m[mouse], np.mean([fp["pred_al"] for fp in t2_folds], axis=0))
        W_inv_t2 = np.linalg.inv(sc_t2.W)
        Yc_all = np.concatenate([fp["Y_val_m"] for fp in t2_folds], 0)
        Pc_all = np.concatenate([fp["pred_al"] for fp in t2_folds], 0)
        Ec_all = np.concatenate([fp["Y_emp0"] for fp in t2_folds], 0)
        Vc_all = np.mean([sc_t2.estimate_trial_var_from_block(fp["Y_val_tr"]) for fp in t2_folds], 0)
        W_eb_t2 = fit_eb_weights(sc_t2.W, Yc_all, [Pc_all, Ec_all], ridge_w=50.0)
        sc_t2.fit_calibration(Yc_all, apply_eb_weights(sc_t2.W, W_eb_t2, [Pc_all, Ec_all], W_inv=W_inv_t2), V_cal=Vc_all, n_trials=4.0)
        save_scorer(mdir / "calib_t2.npz", sc_t2, extra={
            "W_eb": W_eb_t2, "T_opt": np.array(float(np.mean(t2_ts)), dtype=np.float64),
            "T_opt_ptgain": np.array(float(np.mean(t2_ts_g)), dtype=np.float64),
        })
        print(f"  [V7CM_T2/{mouse}] calibrated (T_opt={np.mean(t2_ts):.3f}, T_g={np.mean(t2_ts_g):.3f})", flush=True)


def train_v7cm_t3(raw_1ch, O_dir, fe_dog, raw_by_m, res_full_m, n_t3: int = 2, device: str = "cuda:0"):
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    print(f"\n{'='*100}\nPROD V8: V7_CrossMouse_HiRes4 T3 CALIBRATION ({n_t3} seeds)\n{'='*100}", flush=True)
    packs_t3, t3_data = {}, {}
    for m in ("mice1", "mice2"):
        ev_r, pre_r, U, B, D = raw_by_m[m]
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_3 = detect_train_sess_unit_mask([ev_r[s, :, :3] for s in range(4)], ratio_thresh=4.0)
        init_3 = np.load(PROD_V5_DIR / m / "init_shifts" / "init_t3.npy")
        packs_t3[m] = {"Y_list": Y_tr_3, "W": W_3, "init_shifts": init_3, "su_mask": su_3, "U": U, "B": B}
        t3_data[m] = {"Y_tr_3": Y_tr_3, "Y_val_3": Y_val_3, "res_3": res_3, "D": D}

    ms3, sh3_l = [], []
    for sd in range(n_t3):
        ck = V7CM_DIR / f"t3_joint_seed_{sd}.pt"
        if ck.exists():
            mj, shm = load_v7cm_ckpt(ck, in_ch=fe_dog.out_ch, device=device)
        else:
            wait_for_free_vram(1.8)
            mj, shm = train_v7_cross_mouse(
                raw_1ch, packs_t3, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
                use_mix5x5=False, zero_mean_dmu=True, use_multisubunit=True,
                epochs=90, batch_size=64, lr=2.5e-3, seed=8900 + sd * 19, device=device,
            )
            save_v7cm_ckpt(ck, mj, shm)
        ms3.append(mj); sh3_l.append(shm)
        print(f"  [V7CM_T3] seed_{sd} ready ({(time.time()-t0)/60.0:.1f}m)", flush=True)

    for m in ("mice1", "mice2"):
        td = t3_data[m]; D = td["D"]; mdir = V7CM_DIR / m
        sh3 = np.mean([sm[m] for sm in sh3_l], axis=0).astype(np.float32)
        np.save(mdir / "t3_shifts.npy", sh3)
        preds3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pms = [(float(sm[m][s, 0]), float(sm[m][s, 1])) for sm in sh3_l]
            preds3[s] = predict_v7cm_tta(ms3, m, raw_1ch, fe_dog, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, device=device)
        same_l = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in td["Y_tr_3"]]
        oth_l = []
        for s in range(4):
            oths = [os for os in range(4) if os != s]
            ds = np.sqrt((sh3[oths, 0] - sh3[s, 0]) ** 2 + (sh3[oths, 1] - sh3[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
            oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))
        sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(td["res_3"], preds3.mean(0))
        W_inv3 = np.linalg.inv(sc3.W)
        V_s3 = [sc3.estimate_trial_var_from_block(td["Y_tr_3"][s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
        t3_ts = []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3.W.copy(); sc_cv.V_base = sc3.V_base.copy()
            srcs_c = [np.concatenate([preds3[cs] for cs in cal_ss], 0), np.concatenate([same_l[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
            Yc = np.concatenate([td["Y_val_3"][cs] for cs in cal_ss], 0)
            Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
            sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv3), n_trials=1.0)
            ll_v = sc_cv.score_ll(td["Y_val_3"][val_s], apply_eb_weights(sc_cv.W, Web, [preds3[val_s], same_l[val_s], oth_l[val_s]], W_inv=W_inv3), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
            np.save(mdir / f"oof_T3_s{val_s+1}.npy", ll_v)
            t3_ts.append(fit_global_temp_nll(ll_v, all_chars, device=device))
        sc3_full = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full_m[m], preds3.mean(0))
        W_inv3f = np.linalg.inv(sc3_full.W)
        srcs_all = [np.concatenate([preds3[s] for s in range(4)], 0), np.concatenate([same_l[s] for s in range(4)], 0), np.concatenate([oth_l[s] for s in range(4)], 0)]
        Y3_all = np.concatenate([td["Y_val_3"][s] for s in range(4)], 0)
        Web3 = fit_eb_weights(sc3_full.W, Y3_all, srcs_all, ridge_w=100.0)
        sc3_full.fit_calibration(Y3_all, apply_eb_weights(sc3_full.W, Web3, srcs_all, W_inv=W_inv3f), n_trials=1.0)
        save_scorer(mdir / "calib_t3.npz", sc3_full, extra={"W_eb": Web3, "T_opt": np.array(float(np.mean(t3_ts)), dtype=np.float64)})
        print(f"  [V7CM_T3/{m}] calibrated (T_opt={np.mean(t3_ts):.3f})", flush=True)
    for mj in ms3:
        del mj
    torch.cuda.empty_cache()


def train_v7cm_t1(raw_1ch, O_dir, fe_dog, raw_by_m, res_full_m, n_t1: int = 2, device: str = "cuda:0"):
    t0 = time.time()
    seen_2408, unseen_340 = get_unseen_340_split()
    gt_340 = np.arange(len(unseen_340))
    raw_u = raw_1ch[unseen_340]
    print(f"\n{'='*100}\nPROD V8: V7_CrossMouse_HiRes4 TASK 1 seen_2408 CALIBRATION ({n_t1} seeds)\n{'='*100}", flush=True)
    packs_t1, t1_data = {}, {}
    for m in ("mice1", "mice2"):
        ev_r, pre_r, U, B, D = raw_by_m[m]
        Y_all = [preprocess_train_and_test_same_session(ev_r[s, seen_2408], pre_r[s, seen_2408], ev_r[s], pre_r[s])[1] for s in range(4)]
        res_1 = np.concatenate([(Y[seen_2408] - Y[seen_2408].mean(1, keepdims=True)).reshape(-1, D) for Y in Y_all], axis=0) * np.sqrt(4.0 / 3.0)
        W_1 = compute_whitener(res_1, alpha=0.60)
        su_1 = detect_train_sess_unit_mask([ev_r[s, seen_2408] for s in range(4)], ratio_thresh=4.0)
        init_1 = np.load(PROD_V5_DIR / m / "init_shifts" / "init_full.npy")
        packs_t1[m] = {"Y_list": Y_all, "W": W_1, "init_shifts": init_1, "su_mask": su_1, "U": U, "B": B}
        t1_data[m] = {"Y_all": Y_all, "res_1": res_1, "D": D}

    ms1, sh1_l = [], []
    for sd in range(n_t1):
        ck = V7CM_DIR / f"t1_cal_joint_seed_{sd}.pt"
        if ck.exists():
            mj, shm = load_v7cm_ckpt(ck, in_ch=fe_dog.out_ch, device=device)
        else:
            wait_for_free_vram(1.8)
            mj, shm = train_v7_cross_mouse(
                raw_1ch, packs_t1, seen_2408, fe_dog, O_dir=O_dir, lam_aux=50.0,
                use_mix5x5=False, zero_mean_dmu=True, use_multisubunit=True,
                epochs=90, batch_size=64, lr=2.5e-3, seed=8950 + sd * 23, device=device,
            )
            save_v7cm_ckpt(ck, mj, shm)
        ms1.append(mj); sh1_l.append(shm)
        print(f"  [V7CM_T1] seed_{sd} ready ({(time.time()-t0)/60.0:.1f}m)", flush=True)

    for m in ("mice1", "mice2"):
        td = t1_data[m]; D = td["D"]; mdir = V7CM_DIR / m
        preds_u, Yu_4, Yu_m = [], [], []
        for s in range(4):
            pms = [(float(sm[m][s, 0]), float(sm[m][s, 1])) for sm in sh1_l]
            p_u = predict_v7cm_tta(ms1, m, raw_u, fe_dog, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, device=device)
            p_u = p_u - p_u.mean(0, keepdims=True)
            preds_u.append(p_u)
            yu = td["Y_all"][s][unseen_340].reshape(len(unseen_340), 4, D)
            ym = yu.mean(1); ym = ym - ym.mean(0, keepdims=True)
            Yu_4.append(yu); Yu_m.append(ym)
        sc1 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full_m[m], np.mean(preds_u, axis=0))
        Yc = np.concatenate(Yu_m, 0); Pc = np.concatenate(preds_u, 0)
        Vc = np.mean([sc1.estimate_trial_var_from_block(y) for y in Yu_4], 0)
        sc1.fit_calibration(Yc, Pc, V_cal=Vc, n_trials=4.0)
        t_s = []
        for s in range(4):
            Vb = sc1.estimate_trial_var_from_block(Yu_4[s])
            ll = sc1.score_ll(Yu_m[s], preds_u[s], V_query=Vb, n_trials=4.0, kappa=0.30, use_calibration=True)
            np.save(mdir / f"oof_T1_unseen340_s{s+1}.npy", ll)
            t_s.append(fit_global_temp_nll(ll, gt_340, device=device))
        save_scorer(mdir / "calib_t1.npz", sc1, extra={"T_opt_sess": np.array(float(np.mean(t_s)), dtype=np.float64)})
        print(f"  [V7CM_T1/{m}] calibrated (T_opt_sess={np.mean(t_s):.3f})", flush=True)
    for mj in ms1:
        del mj
    torch.cuda.empty_cache()


def train_eocf_t1cal(raw_1ch, O_dir, n_t1: int = 2, device: str = "cuda:0"):
    """Train missing seen_2408 t1_cal checkpoints + calib_t1.npz for A1_v6_eocf & A5_v6_eocf under prod_v8/."""
    t0 = time.time()
    seen_2408, unseen_340 = get_unseen_340_split()
    gt_340 = np.arange(len(unseen_340))
    raw_u = raw_1ch[unseen_340]
    g9 = DifferentiableGabor(2).to(device)

    specs = [
        dict(name="A1_v6_eocf", arch="v1pro", is_pyr=False, rep="rc12", tf="anscombe", gabor_scales=2, dilated_res=True, temp_rank=6, per_unit_temp=True),
        dict(name="A5_v6_eocf", arch="pyramid", is_pyr=True, rep="rc12", tf="pow75", gabor_scales=2, dilated_res=True, temp_rank=6, per_unit_temp=True),
    ]
    print(f"\n{'='*100}\nPROD V8: A1_v6_eocf & A5_v6_eocf TASK 1 seen_2408 CALIBRATION ({n_t1} seeds/mouse)\n{'='*100}", flush=True)
    for sp in specs:
        for mouse in ("mice1", "mice2"):
            odir = PROD_V8_DIR / mouse / f"{sp['name']}_t1cal"
            odir.mkdir(parents=True, exist_ok=True)
            ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name=sp["rep"], transform=sp["tf"])
            B = ev_r.shape[-1]; D = U * B
            Y_all = [preprocess_train_and_test_same_session(ev_r[s, seen_2408], pre_r[s, seen_2408], ev_r[s], pre_r[s])[1] for s in range(4)]
            res_1 = np.concatenate([(Y[seen_2408] - Y[seen_2408].mean(1, keepdims=True)).reshape(-1, D) for Y in Y_all], axis=0) * np.sqrt(4.0 / 3.0)
            W_1 = compute_whitener(res_1, alpha=0.60)
            su_1 = detect_train_sess_unit_mask([ev_r[s, seen_2408] for s in range(4)], ratio_thresh=4.0)
            init_1 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_full.npy")

            Y_full = [preprocess_train_and_test_same_session(ev_r[s], pre_r[s], ev_r[s, :1], pre_r[s, :1])[0] for s in range(4)]
            res_full = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_full], axis=0) * np.sqrt(4.0 / 3.0)

            ms, shs = [], []
            for sd in range(n_t1):
                ck = odir / f"t1_cal_seed_{sd}.pt"
                if ck.exists():
                    from stn_v5 import load_v5_pyramid_checkpoint, load_v5_v1_checkpoint
                    m, sh = (load_v5_pyramid_checkpoint if sp["is_pyr"] else load_v5_v1_checkpoint)(ck, device=device)
                else:
                    wait_for_free_vram(1.8)
                    m, sh = train_stn_encoder_eocf(
                        sp["arch"], raw_1ch, Y_all, seen_2408, W_1, init_1, U, B, su_1, g9,
                        O_dir=O_dir, lam_aux=50.0, tau_m=6.0,
                        temp_rank=sp["temp_rank"], per_unit_temp=sp["per_unit_temp"], dilated_res=sp["dilated_res"],
                        epochs=85, batch_size=64, seed=8600 + sd * 19, device=device,
                    )
                    if sp["is_pyr"]:
                        save_v5_pyramid_checkpoint(ck, m, sh)
                    else:
                        save_v5_v1_checkpoint(ck, m, sp, sh)
                ms.append(m); shs.append(sh)

            preds_u, Yu_4, Yu_m = [], [], []
            for s in range(4):
                pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in shs]
                p_u = predict_stn_tta(ms, raw_u, g9, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, is_pyramid=sp["is_pyr"], device=device)
                p_u = p_u - p_u.mean(0, keepdims=True)
                preds_u.append(p_u)
                yu = Y_all[s][unseen_340].reshape(len(unseen_340), 4, D)
                ym = yu.mean(1); ym = ym - ym.mean(0, keepdims=True)
                Yu_4.append(yu); Yu_m.append(ym)
            sc1 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full, np.mean(preds_u, axis=0))
            Yc = np.concatenate(Yu_m, 0); Pc = np.concatenate(preds_u, 0)
            Vc = np.mean([sc1.estimate_trial_var_from_block(y) for y in Yu_4], 0)
            sc1.fit_calibration(Yc, Pc, V_cal=Vc, n_trials=4.0)
            t_s = []
            for s in range(4):
                Vb = sc1.estimate_trial_var_from_block(Yu_4[s])
                ll = sc1.score_ll(Yu_m[s], preds_u[s], V_query=Vb, n_trials=4.0, kappa=0.30, use_calibration=True)
                np.save(odir / f"oof_T1_unseen340_s{s+1}.npy", ll)
                t_s.append(fit_global_temp_nll(ll, gt_340, device=device))
            save_scorer(odir / "calib_t1.npz", sc1, extra={"T_opt_sess": np.array(float(np.mean(t_s)), dtype=np.float64)})
            print(f"  [{mouse}/{sp['name']}_t1cal] calibrated (T_opt_sess={np.mean(t_s):.3f}, {(time.time()-t0)/60.0:.1f}m)", flush=True)
            for m in ms:
                del m
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="v7cm_t2,v7cm_full,v7cm_t3,v7cm_t1,eocf_t1cal")
    args = ap.parse_args()
    parts = set(p.strip() for p in args.parts.split(",") if p.strip())

    t0 = time.time()
    PROD_V8_DIR.mkdir(parents=True, exist_ok=True)
    V7CM_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)

    if any(p.startswith("v7cm_") for p in parts):
        raw_by_m, res_full_m, packs_full = _prep_pow75_raw()
        if "v7cm_t2" in parts:
            train_v7cm_t2(raw_1ch, O_dir, fe_dog, raw_by_m, res_full_m, n_t2=2, device=device)
        if "v7cm_full" in parts:
            train_v7cm_full(raw_1ch, O_dir, fe_dog, raw_by_m, packs_full, n_full=4, device=device)
        if "v7cm_t3" in parts:
            train_v7cm_t3(raw_1ch, O_dir, fe_dog, raw_by_m, res_full_m, n_t3=2, device=device)
        if "v7cm_t1" in parts:
            train_v7cm_t1(raw_1ch, O_dir, fe_dog, raw_by_m, res_full_m, n_t1=2, device=device)
    if "eocf_t1cal" in parts:
        train_eocf_t1cal(raw_1ch, O_dir, n_t1=2, device=device)

    print(f"\n>>> PROD TRAIN V8 COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


if __name__ == "__main__":
    main()
