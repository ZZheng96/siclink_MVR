"""Round 9 — Track 9.1A: `v8c_a5core_hires4` Full Cross-Task Verification (`exp_r9_v8c_t1_t2_eval.py`).

After fixing the 4x `reg_loss` & BN-refresh bugs, `v8c_a5core_hires4` (Pure A5 3x3 SE-ResNet shared core + V7 K=4 subunits)
beat `V7_CrossMouse_HiRes4` (`fix3_hires4`) cleanly on ALL-8 T3 (`23.049` vs `22.959`, `+0.090`, `ex_dSG +0.112`, `MI +0.026b`, BOTH mice).

This script benchmarks `v8c_a5core_hires4` strictly head-to-head against `V7_CrossMouse_HiRes4` (`fix3_hires4`) on:
  1. Exact canonical `W_ref` (from `V6_CrossMouse` 2-sd preds, 100% matched to `fk3`) Whitened FEV (`0..20 / 20..100`)
     AND Task 3 `MG49` fusion onto `v7.1` 10-view (`25.434`) using the already-trained fixed T3 checkpoint (read-only).
  2. Task 1 strict character-disjoint `unseen_340` (`seen_2408 -> unseen_340`, `seed=7400`) + unbiased 4-rep `unseen_340` FEV.
  3. Task 2 ALL-8 Joint LOSO (`s1..s4 x 2m`, `seed=7600+val_s`) using the exact fixed 2-pass OOF calibration + native
     `find_day_shift_v7` + Shift-SG NULL audit + 5-rd warm-started `c1b` EM + `A_U` + `ptGain` + FULL 8-Fold EM-SwapGuard!

All artifacts saved strictly under `/data/siclink/work/prod_v9/v8c_eval/`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical, fit_bilinear_with_A_U
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r7_fk1a_t3_mg49_and_rankr import FK1_DIR
from exp_r7_fk3_encoder_poc import (
    V7CrossMouseModel,
    compute_unbiased_fev_bands_4rep,
    compute_unbiased_fev_bands_t3,
    extract_v7_em_features,
    find_day_shift_v7,
    fit_v7_slot_c1b_em,
    predict_v7_grid,
)
from exp_r8_crossmouse_pyramid_hires4 import SharedVisualCoreV8A5, V8_POC_DIR
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5_p1 import GRID_9_1PX, load_spec_cluster_bank, score_grid_microgaze_gpu
from prod_task3_v6 import CNN_T3_V6_SPECS, W_V6_T3, compute_krr_t3_ptgain_oof
from session_adapt import (
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
    detect_train_sess_unit_mask,
)
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
)
from stn_v5 import (
    PROD_V5_DIR,
    compute_shift_prox_weights,
    extract_v1_pyramid_features_warped,
    score_calibrated_mu_ptgain,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from v1_encoder import compute_whitener
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    _eocf_aux_loss_v6,
    load_v6_crossmouse_ckpt,
    predict_v6_tta,
)

OUT_DIR = Path("/data/siclink/work/prod_v9/v8c_eval")


def build_v8c_model(mouse_specs: Dict[str, Tuple[int, int, int]], in_ch: int, device: str = "cuda:0") -> V7CrossMouseModel:
    model = V7CrossMouseModel(
        mouse_specs=mouse_specs,
        in_ch=in_ch,
        high_ch=32,
        fine_ch=64,
        core_ch=128,
        temp_rank=6,
        use_surround=True,
        use_sp_resid=True,
        zero_mean_dmu=True,
        use_multisubunit=True,
        n_subunits=4,
    ).to(device)
    model.core = SharedVisualCoreV8A5(
        in_ch=in_ch, high_ch=32, fine_ch=64, core_ch=128, use_complex_energy=False
    ).to(device)
    return model


def train_v8c_cross_mouse(
    raw_1ch: np.ndarray,
    mouse_train_packs: Dict[str, dict],
    train_char_idx: np.ndarray,
    frontend: DifferentiableGaborDoG,
    O_dir: Optional[np.ndarray] = None,
    lam_aux: float = 50.0,
    tau_m: float = 6.0,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[V7CrossMouseModel, Dict[str, np.ndarray]]:
    """Exact bugfixed trainer 100% matched to `train_v7_cross_mouse` (`fix3_hires4`):
    `reg_loss(l2_delta=800.0) * w_mouse` (0.50) + exact BN `reset_running_stats() / momentum=None` refresh!
    """
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)

    mice = list(mouse_train_packs.keys())
    N_tr = len(train_char_idx)
    mouse_specs = {
        m: (int(mouse_train_packs[m]["U"]), int(mouse_train_packs[m]["B"]), len(mouse_train_packs[m]["Y_list"]))
        for m in mice
    }
    model = build_v8c_model(mouse_specs, in_ch=frontend.out_ch, device=device)

    raw_t = torch.as_tensor(raw_1ch[train_char_idx], dtype=torch.float32, device=device)
    O_tr_t = (
        torch.as_tensor(O_dir[np.ix_(train_char_idx, train_char_idx)], dtype=torch.float32, device=device)
        if (O_dir is not None and lam_aux > 0.0)
        else None
    )

    gpu_m, stn_params = {}, []
    for m in mice:
        pk = mouse_train_packs[m]
        U, B, S = mouse_specs[m]
        D = U * B
        n_reps = pk["Y_list"][0].shape[1]
        init_c = pk["init_shifts"][:, :2].astype(np.float32) - pk["init_shifts"][:, :2].mean(axis=0, keepdims=True)
        s_dy = nn.Parameter(torch.as_tensor(init_c[:, 0], dtype=torch.float32, device=device))
        s_dx = nn.Parameter(torch.as_tensor(init_c[:, 1], dtype=torch.float32, device=device))
        stn_params.extend([s_dy, s_dx])
        Ys_t = torch.stack(
            [torch.as_tensor(Y[train_char_idx].reshape(N_tr, n_reps, D), dtype=torch.float32, device=device) for Y in pk["Y_list"]],
            dim=0,
        )
        W_t = torch.as_tensor(pk["W"], dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(np.repeat(pk["su_mask"].astype(np.float32), B, axis=1)[:, None, :], dtype=torch.float32, device=device)
        gpu_m[m] = {"U": U, "B": B, "S": S, "D": D, "n_reps": n_reps, "s_dy": s_dy, "s_dx": s_dx, "Ys_t": Ys_t, "W_t": W_t, "mask_t": mask_t}

    steps_per_ep = max(1, (N_tr + batch_size - 1) // batch_size)
    rf_params, other_params = [], []
    for name, p in model.named_parameters():
        if any(k in name for k in ("raw_mu", "raw_sig", "raw_rho", "raw_dmu2", "raw_sig2", "surr_w", "raw_sub_dmu")):
            rf_params.append(p)
        else:
            other_params.append(p)
    opt_m = torch.optim.AdamW(
        [
            {"params": other_params, "lr": lr, "weight_decay": 1e-4},
            {"params": rf_params, "lr": lr * 3.0, "weight_decay": 0.0},
        ]
    )
    sched_m = torch.optim.lr_scheduler.OneCycleLR(
        opt_m, max_lr=[lr, lr * 3.0], epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos"
    )
    stn_warmup = 12
    opt_stn = torch.optim.Adam(stn_params, lr=1.5e-2)
    sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=max(epochs - stn_warmup, 1), eta_min=5e-4)

    ema_params, ema_stn = None, None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.992
    w_mouse = 1.0 / float(len(mice))

    model.train()
    for ep in range(epochs):
        stn_active = ep >= stn_warmup
        for p in stn_params:
            p.requires_grad_(stn_active)
        perm = torch.randperm(N_tr, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start : start + batch_size]
            B_sz = len(idx)
            rb = raw_t[idx]

            opt_m.zero_grad(set_to_none=True)
            if stn_active:
                opt_stn.zero_grad(set_to_none=True)

            for m in mice:
                gm = gpu_m[m]
                S, D = gm["S"], gm["D"]
                w_ms = w_mouse / float(S)
                jy = torch.randint(-1, 2, (B_sz,), device=device).float()
                jx = torch.randint(-1, 2, (B_sz,), device=device).float()
                for s in range(S):
                    dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
                    dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
                    xb_s = frontend(warp_raw_bicubic(rb, dy_c[s] + jy, dx_c[s] + jx))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f64_s, f32_s, f16_s = model.core(xb_s)
                    reps_s = torch.randint(0, gm["n_reps"], (B_sz,), device=device)
                    yb_s = gm["Ys_t"][s, idx, reps_s]
                    m_s = gm["mask_t"][s]
                    yb_w = torch.matmul(yb_s * m_s, gm["W_t"])

                    pred_s = model.readouts[m].forward_single(f64_s.float(), f32_s.float(), f16_s.float(), sess_idx=s).reshape(B_sz, D)
                    pred_w = torch.matmul(pred_s * m_s, gm["W_t"])
                    loss_ms = (pred_w - yb_w).square().mean()
                    if O_tr_t is not None and lam_aux > 0.0 and ep >= 8 and B_sz >= 8:
                        loss_ms = loss_ms + _eocf_aux_loss_v6(pred_w[None], yb_w[None], O_tr_t, idx, tau_m, lam_aux, D)
                    (loss_ms * w_ms).backward()
                (w_mouse * model.readouts[m].reg_loss(l2_delta=800.0)).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_m.step()
            sched_m.step()
            if stn_active:
                torch.nn.utils.clip_grad_norm_(stn_params, 2.0)
                opt_stn.step()

            if ep >= ema_start:
                with torch.no_grad():
                    if ema_params is None:
                        ema_params = [p.detach().clone() for p in model.parameters()]
                        ema_stn = [p.detach().clone() for p in stn_params]
                    else:
                        for ep_p, p in zip(ema_params, model.parameters()):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
                        for ep_p, p in zip(ema_stn, stn_params):
                            ep_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
        if stn_active:
            sched_stn.step()

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
            for p, ep_p in zip(stn_params, ema_stn):
                p.copy_(ep_p)
            model.train()
            for mod in model.modules():
                if isinstance(mod, nn.BatchNorm2d):
                    mod.reset_running_stats()
                    mod.momentum = None
            for m in mice:
                gm = gpu_m[m]
                dy_c = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0)
                dx_c = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0)
                for s in range(gm["S"]):
                    for start in range(0, N_tr, 128):
                        rb = raw_t[start : start + 128]
                        xb = frontend(warp_raw_bicubic(rb, dy_c[s], dx_c[s]))
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            _ = model.core(xb)

    model.eval()
    shifts_out = {}
    for m in mice:
        gm = gpu_m[m]
        dy_f = (gm["s_dy"] - gm["s_dy"].mean()).clamp(-7.0, 7.0).detach().cpu().numpy()
        dx_f = (gm["s_dx"] - gm["s_dx"].mean()).clamp(-7.0, 7.0).detach().cpu().numpy()
        shifts_out[m] = np.stack([dy_f, dx_f], axis=1).astype(np.float32)
    return model, shifts_out


def build_canonical_fk3_w_ref(raw_1ch: np.ndarray, fe_dog: DifferentiableGaborDoG, device: str = "cuda:0") -> Dict[str, np.ndarray]:
    """Build exact canonical W_ref 100% matched to `exp_r7_fk3_encoder_poc.py:run_baseline_fev_diag`."""
    W_ref = {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]
        D = U * B
        Y_tr_3 = []
        for s in range(4):
            tr3, _ = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3)
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
        cm_ms, cm_shs = [], []
        for sd in range(2):
            m, shm, _ = load_v6_crossmouse_ckpt(PROD_V6_DIR / "V6_CrossMouse" / f"t3_joint_seed_{sd}.pt", device=device)
            cm_ms.append(m)
            cm_shs.append(shm[mouse])
        preds_cm = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in cm_shs]
            preds_cm[s] = predict_v6_tta(cm_ms, mouse, raw_1ch, fe_dog, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, device=device)
        for m in cm_ms:
            del m
        torch.cuda.empty_cache()
        sc_ref = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_cm.mean(0))
        W_ref[mouse] = sc_ref.W.astype(np.float32)
    return W_ref


def eval_v8c_t3_canonical_and_fusion(
    raw_1ch: np.ndarray,
    bin_pics: np.ndarray,
    O_dir: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    W_ref_by_m: Dict[str, np.ndarray],
    device: str = "cuda:0",
) -> dict:
    """Verify exact canonical FK3 FEV & MG49 fusion onto v7.1 10-view (`25.434`) for saved `v8c_a5core_hires4_fixed_t3_seed42.pt`."""
    print("\n" + "=" * 124)
    print("TRACK 9.1A-0: SAVED `v8c_a5core_hires4` CANONICAL FK3 FEV + MG49 FUSION ONTO v7.1 10-VIEW T3 (25.434)")
    print("=" * 124, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    ck_p = V8_POC_DIR / "v8c_a5core_hires4_fixed_t3_seed42.pt"
    assert ck_p.exists(), f"Missing {ck_p}"
    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
    sh_t3 = ck["shifts_by_mouse"]
    raw_by_m = {m: load_mouse_train_tensors(m, rep_name="rc12", transform="pow75") for m in ("mice1", "mice2")}
    mouse_specs = {m: (raw_by_m[m][2], raw_by_m[m][0].shape[-1], 4) for m in ("mice1", "mice2")}
    model = build_v8c_model(mouse_specs, in_ch=fe_dog.out_ch, device=device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    idx_9 = [GRID_49_3PX.index(sh) for sh in GRID_9_1PX]
    c0_idx = GRID_49_3PX.index((0.0, 0.0))
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    _, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)

    v8c_mg49_lls, v8c_fev = {}, {}
    for m in ("mice1", "mice2"):
        ev_r, pre_r, U = raw_by_m[m]
        B = ev_r.shape[-1]
        D = U * B
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
            Y_tr_3.append(tr3)
            Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)

        pg_all = []
        preds_tta = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        preds_c0 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pg = predict_v7_grid(model, m, raw_1ch, fe_dog, (float(sh_t3[m][s, 0]), float(sh_t3[m][s, 1])), GRID_49_3PX, sess_idx=s, batch_size=256, device=device)
            pg_all.append(pg)
            preds_tta[s] = pg[idx_9].mean(axis=0)
            preds_c0[s] = pg[c0_idx]
        v8c_fev[m] = {
            "fev_fk3ref_c0": compute_unbiased_fev_bands_t3(Y_tr_3, Y_val_3, preds_c0, W_ref_by_m[m]),
            "fev_fk3ref_tta": compute_unbiased_fev_bands_t3(Y_tr_3, Y_val_3, preds_tta, W_ref_by_m[m]),
        }

        same_l = [Y_tr_3[s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
        sh = sh_t3[m]
        oth_l = []
        for s in range(4):
            oths = [os for os in range(4) if os != s]
            ds = np.sqrt((sh[oths, 0] - sh[s, 0]) ** 2 + (sh[oths, 1] - sh[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2)
            wp /= np.maximum(wp.sum(), 1e-8)
            oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

        sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_tta.mean(0))
        W_inv = np.linalg.inv(sc3.W)
        V_s3 = [sc3.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
        lls_mg49 = []
        for vs in range(4):
            cal_ss = [s for s in range(4) if s != vs]
            sc_cv = CalibratedWhitenedScorer(alpha=0.45)
            sc_cv.W = sc3.W.copy()
            sc_cv.V_base = sc3.V_base.copy()
            srcs_c = [np.concatenate([preds_tta[cs] for cs in cal_ss], 0), np.concatenate([same_l[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
            Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], 0)
            Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
            sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv), n_trials=1.0)
            W_gpu = torch.as_tensor(sc_cv.W, dtype=torch.float32, device=device)
            b_gpu = torch.as_tensor(sc_cv.b, dtype=torch.float32, device=device)
            w0_g = torch.as_tensor(Web[:, 0], dtype=torch.float32, device=device)
            w1_g = torch.as_tensor(Web[:, 1], dtype=torch.float32, device=device)
            w2_g = torch.as_tensor(Web[:, 2], dtype=torch.float32, device=device)
            base_w_g = (torch.as_tensor(same_l[vs], dtype=torch.float32, device=device) @ W_gpu) * w1_g[None, :] + (torch.as_tensor(oth_l[vs], dtype=torch.float32, device=device) @ W_gpu) * w2_g[None, :]
            mu_g_w = [
                (b_gpu[None, :] * ((torch.as_tensor(pg_all[vs][si], dtype=torch.float32, device=device) @ W_gpu) * w0_g[None, :] + base_w_g)).cpu().numpy().astype(np.float32)
                for si in range(len(GRID_49_3PX))
            ]
            del W_gpu, b_gpu, w0_g, w1_g, w2_g, base_w_g
            lls_mg49.append(score_grid_microgaze_gpu(Y_val_3[vs], mu_g_w, GRID_49_3PX, sc_cv, V_s3[vs], kappa=0.5, gain_sigma=0.20, temp_gaze=0.65, prior_gaze=0.15, device=device, templates_in_w_space=True))
        v8c_mg49_lls[m] = lls_mg49
        del pg_all
    del model
    torch.cuda.empty_cache()

    print(
        f"  [v8c Canonical FK3 W_ref FEV] m1 c0={v8c_fev['mice1']['fev_fk3ref_c0']['FEV_0..20']:.1f}/{v8c_fev['mice1']['fev_fk3ref_c0']['FEV_20..100']:.1f}% "
        f"(tta {v8c_fev['mice1']['fev_fk3ref_tta']['FEV_20..100']:.1f}%, V7 c0 84.0/39.3) "
        f"| m2 c0={v8c_fev['mice2']['fev_fk3ref_c0']['FEV_0..20']:.1f}/{v8c_fev['mice2']['fev_fk3ref_c0']['FEV_20..100']:.1f}% "
        f"(tta {v8c_fev['mice2']['fev_fk3ref_tta']['FEV_20..100']:.1f}%, V7 c0 86.5/21.2)",
        flush=True,
    )

    # Check exact Spec435 fusion onto v7.1 10-view MG49 (`25.434`)
    keys_10v = [k for k, w in W_V6_T3.items() if w > 0]
    ws_10v = [W_V6_T3[k] for k in keys_10v]
    fusion_res = {}
    configs = [
        ("base_v7_10v", None, 0.0),
        ("add_v8c_w0.06", "add", 0.06),
        ("add_v8c_w0.10", "add", 0.10),
        ("swap_v6cm_to_v8c", "swap", 0.0),
    ]
    base_cache = {}
    for m in ("mice1", "mice2"):
        cdir_mg49 = FK1_DIR / "t3_mg49_oof_cache" / m
        oof_lls, oof_ts = {}, {}
        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            with np.load(cdir_mg49 / f"{vk}_mg49_multi.npz", allow_pickle=False) as z:
                oof_lls[vk] = [z[f"mg49_t065_p15_s{s+1}"].astype(np.float32) for s in range(4)]
            oof_ts[vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls[vk]]
        oof_lls["KRR_v5"] = compute_krr_t3_ptgain_oof(m, raw_1ch, ref_stats, device=device)
        oof_ts["KRR_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["KRR_v5"]]
        oof_lls["C_v5"] = [np.load(PROD_V5_DIR / m / "C_contrastive_fine24_v5" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["C_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["C_v5"]]
        oof_lls["D_white_gated_v6"] = [np.load(PROD_V6_DIR / m / "D_white_gated_v6" / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["D_white_gated_v6"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["D_white_gated_v6"]]
        oof_lls["v8c_1sd"] = v8c_mg49_lls[m]
        oof_ts["v8c_1sd"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in v8c_mg49_lls[m]]
        base_cache[m] = (oof_lls, oof_ts)

    for cname, cmode, w_add in configs:
        m_o, m_d, m_mi = [], [], []
        for m in ("mice1", "mice2"):
            mult = 0.85 if m == "mice1" else 0.95
            oof_lls, oof_ts = base_cache[m]
            fused_s, ts_s = [], []
            for s in range(4):
                cal_ss = [cs for cs in range(4) if cs != s]
                if cmode is None:
                    ks, ws = keys_10v, ws_10v
                elif cmode == "add":
                    ks = keys_10v + ["v8c_1sd"]
                    ws = [w * (1.0 - w_add) for w in ws_10v] + [w_add]
                else:
                    ks = ["v8c_1sd" if k == "V6_CrossMouse" else k for k in keys_10v]
                    ws = ws_10v
                t_cal = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in ks]
                ll_f = fuse_calibrated_lls([oof_lls[k][s] for k in ks], ws, t_cal)
                fused_s.append(ll_f)
                ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))
            for vs in range(4):
                cal_ss = [cs for cs in range(4) if cs != vs]
                tc = float(np.mean([ts_s[cs] for cs in cal_ss]))
                P = sinkhorn_log(fused_s[vs], temp=tc * mult, n_iters=50, device=device)
                act = mbr_select(P, O_exp, device=device)
                ocf = float(O_exp[act, all_chars].mean())
                ex_n = float(O_exp[act].mean())
                r_mi = eval_ll_exact_analytical(fused_s[vs], all_chars, O_dir, sink_temp=tc * mult, device=device)
                m_o.append(ocf)
                m_d.append(ocf - ex_n)
                m_mi.append(r_mi["MI"])
        fusion_res[cname] = {
            "ALL8_Spec435": float(np.mean(m_o)),
            "ex_dSG": float(np.mean(m_d)),
            "MI": float(np.mean(m_mi)),
            "m1": float(np.mean(m_o[:4])),
            "m2": float(np.mean(m_o[4:])),
        }
        print(
            f"  [T3 Fusion {cname:18s}] Spec435={np.mean(m_o):6.3f} (ex_dSG={np.mean(m_d):+6.3f}, MI={np.mean(m_mi):.3f}b) "
            f"| m1={np.mean(m_o[:4]):5.2f} m2={np.mean(m_o[4:]):5.2f}",
            flush=True,
        )
    return {"fev_fk3ref": v8c_fev, "t3_mg49_fusion": fusion_res}


def run_v8c_t1_unseen340(raw_1ch: np.ndarray, O_dir: np.ndarray, fe_dog: DifferentiableGaborDoG, W_ref_by_m: Dict[str, np.ndarray], device: str = "cuda:0") -> dict:
    print("\n" + "=" * 124)
    print("TRACK 9.1A-1: `v8c_a5core_hires4` vs `V7_CrossMouse_HiRes4` — TASK 1 STRICT CHAR-DISJOINT `unseen_340` (`seed=7400`)")
    print("=" * 124, flush=True)
    seen_idx, unseen_idx = get_unseen_340_split()
    O_un = O_dir[np.ix_(unseen_idx, unseen_idx)]
    gt_un = np.arange(len(unseen_idx))

    packs_t1, data_t1 = {}, {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]
        D = U * B
        Y_t1 = []
        for s in range(4):
            tr_s, ev_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s], pre_raw[s])
            arr = ev_s.copy()
            arr[seen_idx] = tr_s
            Y_t1.append(arr)
        res_t1 = np.concatenate([(Y_t1[s][seen_idx] - Y_t1[s][seen_idx].mean(1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
        W_t1 = compute_whitener(res_t1, alpha=0.60)
        su_1 = detect_train_sess_unit_mask([ev_raw[s, seen_idx] for s in range(4)], ratio_thresh=4.0)
        init_sh1 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t1.npy")
        packs_t1[mouse] = {"Y_list": Y_t1, "W": W_t1, "init_shifts": init_sh1, "su_mask": su_1, "U": U, "B": B}
        data_t1[mouse] = {"Y_t1": Y_t1, "res_t1": res_t1, "D": D}

    ck_p = OUT_DIR / "v8c_t1_seed7400.pt"
    if ck_p.exists():
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        mt1 = build_v8c_model(ck["mouse_specs"], in_ch=fe_dog.out_ch, device=device)
        mt1.load_state_dict(ck["state_dict"])
        mt1.eval()
        sht1 = ck["shifts_by_mouse"]
    else:
        wait_for_free_vram(1.8)
        mt1, sht1 = train_v8c_cross_mouse(raw_1ch, packs_t1, seen_idx, fe_dog, O_dir=O_dir, lam_aux=50.0, epochs=90, seed=7400, device=device)
        torch.save({"state_dict": {k: v.cpu() for k, v in mt1.state_dict().items()}, "mouse_specs": mt1.mouse_specs, "shifts_by_mouse": sht1}, ck_p)

    t1_res = {}
    for mouse in ("mice1", "mice2"):
        dm = data_t1[mouse]
        D = dm["D"]
        Y_t1 = dm["Y_t1"]
        sh = sht1[mouse]
        preds_tta = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        preds_c0 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pg_s = predict_v7_grid(mt1, mouse, raw_1ch, fe_dog, (float(sh[s, 0]), float(sh[s, 1])), GRID_9_1PX, sess_idx=s, device=device)
            preds_tta[s] = pg_s.mean(axis=0)
            preds_c0[s] = pg_s[GRID_9_1PX.index((0.0, 0.0))]
        fev_un = compute_unbiased_fev_bands_4rep([Y_t1[s][unseen_idx] for s in range(4)], [preds_c0[s, unseen_idx] for s in range(4)], W_ref_by_m[mouse])
        sc1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(dm["res_t1"], preds_tta[:, seen_idx].mean(0))
        Y_un_m = [Y_t1[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in range(4)]
        V_un = [sc1.estimate_trial_var_from_block(Y_t1[s][unseen_idx].reshape(len(unseen_idx), 4, D)) for s in range(4)]
        ocfs, dsgs, mis, t1s = [], [], [], []
        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            sc_cv = CalibratedWhitenedScorer(alpha=0.30)
            sc_cv.W = sc1.W.copy()
            sc_cv.V_base = sc1.V_base.copy()
            sc_cv.fit_calibration(
                np.concatenate([Y_un_m[cs] for cs in cs_l], 0),
                np.concatenate([preds_tta[cs, unseen_idx] for cs in cs_l], 0),
                V_cal=np.mean([V_un[cs] for cs in cs_l], 0),
                n_trials=4.0,
            )
            t_c = float(np.mean([fit_global_temp_nll(sc_cv.score_ll(Y_un_m[cs], preds_tta[cs, unseen_idx], V_query=V_un[cs], n_trials=4.0, kappa=0.30), gt_un, device=device) for cs in cs_l]))
            ll_v = sc_cv.score_ll(Y_un_m[vs], preds_tta[vs, unseen_idx], V_query=V_un[vs], n_trials=4.0, kappa=0.30)
            r = eval_ll_exact_analytical(ll_v, gt_un, O_un, sink_temp=t_c * 0.85, device=device)
            ocfs.append(r["OCF"])
            dsgs.append(r["ex_dSG"])
            mis.append(r["MI"])
            t1s.append(r["Top1"])
        t1_res[mouse] = {
            "OCF": float(np.mean(ocfs)),
            "ex_dSG": float(np.mean(dsgs)),
            "MI": float(np.mean(mis)),
            "Top1": float(np.mean(t1s)),
            "folds": [round(x, 2) for x in ocfs],
            "fev_unseen_c0": fev_un,
        }
    del mt1
    torch.cuda.empty_cache()
    print(
        f"  [T1 v8c_a5core_hires4] m1={t1_res['mice1']['OCF']:6.2f} (vs V7 78.46, d={t1_res['mice1']['OCF']-78.461:+5.2f}, "
        f"MI={t1_res['mice1']['MI']:.3f}b [V7 6.456b], T1={t1_res['mice1']['Top1']:5.2f}%, FEV={t1_res['mice1']['fev_unseen_c0']['FEV_0..20']:4.1f}/{t1_res['mice1']['fev_unseen_c0']['FEV_20..100']:4.1f}% [V7 85.3/33.3]) "
        f"| m2={t1_res['mice2']['OCF']:6.2f} (vs V7 57.99, d={t1_res['mice2']['OCF']-57.987:+5.2f}, "
        f"MI={t1_res['mice2']['MI']:.3f}b [V7 5.234b], T1={t1_res['mice2']['Top1']:5.2f}%, FEV={t1_res['mice2']['fev_unseen_c0']['FEV_0..20']:4.1f}/{t1_res['mice2']['fev_unseen_c0']['FEV_20..100']:4.1f}% [V7 88.1/14.2])",
        flush=True,
    )
    return t1_res


def run_v8c_t2_loso_fixed(raw_1ch: np.ndarray, O_dir: np.ndarray, fe_dog: DifferentiableGaborDoG, W_ref_by_m: Dict[str, np.ndarray], device: str = "cuda:0") -> dict:
    """Exact fixed 2-pass OOF + native shift + Shift-SG + 5-rd c1b EM + A_U + ptGain + FULL 8-Fold EM-SwapGuard!"""
    print("\n" + "=" * 124)
    print("TRACK 9.1A-2: `v8c_a5core_hires4` vs `V7_CrossMouse_HiRes4` — FIXED 2-PASS OOF TASK 2 ALL-8 JOINT LOSO + 8-FOLD EM-SG")
    print("=" * 124, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    raw_by_m = {m: load_mouse_train_tensors(m, rep_name="rc12", transform="pow75") for m in ("mice1", "mice2")}
    t2_dir = OUT_DIR / "t2_loso_ckpts"
    t2_dir.mkdir(parents=True, exist_ok=True)

    folds_by_m = {"mice1": [], "mice2": []}
    shift_sg_logs = []
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        packs_f, fdata = {}, {}
        for m in ("mice1", "mice2"):
            ev_r, pre_r, U = raw_by_m[m]
            B = ev_r.shape[-1]
            D = U * B
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
            res_tr = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            W_tr = compute_whitener(res_tr, alpha=0.60)
            su_m = detect_train_sess_unit_mask([ev_r[os] for os in tr_ss], ratio_thresh=4.0)
            init_sh = np.load(PROD_V5_DIR / m / "init_shifts" / f"init_t2_s{val_s+1}.npy")
            packs_f[m] = {"Y_list": Y_tr, "W": W_tr, "init_shifts": init_sh, "su_mask": su_m, "U": U, "B": B}
            fdata[m] = {"Y_tr": Y_tr, "Y_val": Y_val, "res_tr": res_tr, "W_tr": W_tr, "U": U, "B": B, "D": D, "ev_tr": [ev_r[os] for os in tr_ss], "ev_val": ev_r[val_s]}

        ck_p = t2_dir / f"v8c_loso_s{val_s+1}.pt"
        if ck_p.exists():
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            mf = build_v8c_model(ck["mouse_specs"], in_ch=fe_dog.out_ch, device=device)
            mf.load_state_dict(ck["state_dict"])
            mf.eval()
            shf = ck["shifts_by_mouse"]
        else:
            wait_for_free_vram(1.8)
            t_f = time.time()
            mf, shf = train_v8c_cross_mouse(raw_1ch, packs_f, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0, epochs=90, seed=7600 + val_s, device=device)
            torch.save({"state_dict": {k: v.cpu() for k, v in mf.state_dict().items()}, "mouse_specs": mf.mouse_specs, "shifts_by_mouse": shf}, ck_p)
            print(f"  [Trained v8c LOSO s{val_s+1}] in {(time.time()-t_f)/60.0:.2f}m", flush=True)

        for m in ("mice1", "mice2"):
            fd = fdata[m]
            U, B, D = fd["U"], fd["B"], fd["D"]
            Y_val_tr = fd["Y_val"].reshape(N_CHARS_TRAIN, 4, D)
            Y_val_m = Y_val_tr.mean(1)
            meta_p = t2_dir / f"meta_{m}_s{val_s+1}.npz"
            if meta_p.exists():
                with np.load(meta_p, allow_pickle=False) as zm:
                    vsh = tuple(float(x) for x in zm["val_shift"])
                    vg = float(zm["shift_gain"])
                    vz = float(zm["shift_z"])
                    pred0 = zm["pred0"].astype(np.float32)
                    pred_c0 = zm["pred_c0"].astype(np.float32)
                    w0_prox = zm["w0_prox"].astype(np.float32)
            else:
                p0 = predict_v7_grid(mf, m, raw_1ch, fe_dog, (0.0, 0.0), [(0.0, 0.0)], sess_idx=None, device=device)[0]
                sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fd["res_tr"], p0)
                V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
                isd_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
                vy, vx, vg, vz = find_day_shift_v7(mf, m, raw_1ch, fe_dog, Y_val_m, sc_tmp.W, isd_tmp, max_shift=7, device=device, return_z=True)
                vsh = (float(vy), float(vx))
                if val_s == 0:
                    perm_u = np.random.default_rng(9100 + (0 if m == "mice1" else 50)).permutation(U)
                    Y_null_m = Y_val_m.reshape(N_CHARS_TRAIN, U, B)[:, perm_u, :].reshape(N_CHARS_TRAIN, D)
                    ny, nx, _, nz = find_day_shift_v7(mf, m, raw_1ch, fe_dog, Y_null_m, sc_tmp.W, isd_tmp, max_shift=7, device=device, return_z=True)
                    shift_sg_logs.append({"mouse": m, "s": 1, "null_sh": [ny, nx], "null_z": round(nz, 2)})
                    print(f"    [Shift-SG NULL v8c {m} s1] shift=({ny:+.1f},{nx:+.1f}) z={nz:.2f}", flush=True)
                pg9 = predict_v7_grid(mf, m, raw_1ch, fe_dog, vsh, GRID_9_1PX, sess_idx=None, device=device)
                pred0 = pg9.mean(axis=0)
                pred_c0 = pg9[GRID_9_1PX.index((0.0, 0.0))]
                w0_rate = compute_rate_sim_session_weights(fd["ev_tr"], fd["ev_val"], tau=0.60)
                w0_prox = compute_shift_prox_weights(w0_rate, shf[m], vsh, sigma_px=2.5)
                np.savez(meta_p, val_shift=np.array(vsh, np.float32), shift_gain=np.array(vg, np.float32), shift_z=np.array(vz, np.float32), pred0=pred0, pred_c0=pred_c0, w0_prox=w0_prox)
            print(f"  [v8c T2 {m} s{val_s+1}] native_shift=({vsh[0]:+.1f},{vsh[1]:+.1f}) z={vz:.2f}", flush=True)
            Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in fd["Y_tr"]]
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in fd["Y_tr"]], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            folds_by_m[m].append({
                "val_s": val_s, "vsh": vsh, "vz": vz, "res_tr": fd["res_tr"], "W_tr": fd["W_tr"],
                "U": U, "B": B, "D": D, "pred0": pred0, "pred_c0": pred_c0,
                "w0_prox": w0_prox, "Y_emp_s": Y_emp_s, "Y_emp0": Y_emp0,
                "Y_val_m": Y_val_m, "Y_val_tr": Y_val_tr, "Y_val_4d": fd["Y_val"], "ck_p": ck_p,
            })
        del mf
        torch.cuda.empty_cache()

    t2_m = {}
    for m in ("mice1", "mice2"):
        lam_u = 2500.0 if m == "mice1" else 3500.0
        flds = folds_by_m[m]
        pre_lls, pre_g_lls, post_lls, post_sg_nulls, fold_cal = [], [], [], [], []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            fp = flds[val_s]
            sc_f = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fp["res_tr"], fp["pred0"])
            W_inv = np.linalg.inv(sc_f.W)
            Yc = np.concatenate([flds[cs]["Y_val_m"] for cs in cal_ss], 0)
            Pc = np.concatenate([flds[cs]["pred0"] for cs in cal_ss], 0)
            Ec = np.concatenate([flds[cs]["Y_emp0"] for cs in cal_ss], 0)
            Vc = np.mean([sc_f.estimate_trial_var_from_block(flds[cs]["Y_val_tr"]) for cs in cal_ss], 0)
            W_eb = fit_eb_weights(sc_f.W, Yc, [Pc, Ec], ridge_w=50.0)
            sc_f.fit_calibration(Yc, apply_eb_weights(sc_f.W, W_eb, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)
            V_blk = sc_f.estimate_trial_var_from_block(fp["Y_val_tr"])
            mu0 = apply_eb_weights(sc_f.W, W_eb, [fp["pred0"], fp["Y_emp0"]], W_inv=W_inv)
            pre_lls.append(sc_f.score_ll(fp["Y_val_m"], mu0, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True))
            pre_g_lls.append(sum(sc_f.score_ll(fp["Y_val_tr"][:, k], mu0, V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4)))
            fold_cal.append((sc_f, W_inv, W_eb, V_blk, mu0))

        ts_pre = [fit_global_temp_nll(ll, all_chars, device=device) for ll in pre_lls]
        ts_pre_g = [fit_global_temp_nll(ll, all_chars, device=device) for ll in pre_g_lls]

        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            t_oof = float(np.mean([ts_pre[cs] for cs in cal_ss]))
            fp = flds[val_s]
            sc_f, W_inv, W_eb, V_blk, mu0 = fold_cal[val_s]
            ck = torch.load(fp["ck_p"], map_location="cpu", weights_only=False)
            mf = build_v8c_model(ck["mouse_specs"], in_ch=fe_dog.out_ch, device=device)
            mf.load_state_dict(ck["state_dict"])
            mf.eval()
            feats_em = extract_v7_em_features(mf, m, raw_1ch, fe_dog, fp["vsh"][0], fp["vsh"][1], tta=True, device=device)

            def _run_5rd_em(shuffle_perm=None):
                Y_tr_u = fp["Y_val_tr"][shuffle_perm] if shuffle_perm is not None else fp["Y_val_tr"]
                Y_m_u = Y_tr_u.mean(1)
                V_b_u = sc_f.estimate_trial_var_from_block(Y_tr_u)
                ll_c = sc_f.score_ll(Y_m_u, mu0, V_query=V_b_u, n_trials=4.0, kappa=0.30, use_calibration=True)
                em_st, mu_al = None, None
                for mult in (2.2, 1.7, 1.35, 1.10, 0.90):
                    P_s = sinkhorn_log(ll_c, temp=t_oof * mult, n_iters=35, device=device)
                    pred_em, em_st = fit_v7_slot_c1b_em(mf, m, feats_em, Y_m_u, P_s, fp["W_tr"], l2_pull=5.0, steps=70, lr=2e-2, init_state=em_st, device=device)
                    Y_emp_em, _ = _fit_per_unit_session_weights(fp["Y_emp_s"], Y_m_u, P_s, fp["U"], fp["B"], ridge_w=500.0, prior_w=fp["w0_prox"])
                    mu_eb = apply_eb_weights(sc_f.W, W_eb, [pred_em, Y_emp_em], W_inv=W_inv)
                    mw = mu_eb.astype(np.float64) @ sc_f.W
                    mu_cal0 = ((sc_f.a[None] + sc_f.b[None] * mw) @ W_inv).astype(np.float32)
                    mu_al, _ = fit_bilinear_with_A_U(mu_cal0, Y_m_u, P_s, fp["U"], fp["B"], lam_u=lam_u)
                    ll_c = _score_calibrated_mu_direct(sc_f, Y_m_u, mu_al, V_b_u, n_trials=4.0, kappa=0.30)
                return score_calibrated_mu_ptgain(sc_f, Y_tr_u, mu_al, V_b_u, kappa=0.30, gain_sigma=0.20)

            post_lls.append(_run_5rd_em(None))
            perm_sg = np.random.default_rng(9500 + val_s + (0 if m == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            r_sg = eval_ll_exact_analytical(_run_5rd_em(perm_sg), all_chars, O_dir, sink_temp=t_oof * 0.65, device=device)
            post_sg_nulls.append({"s": val_s + 1, "null_ocf": round(r_sg["OCF"], 2), "null_t1": round(r_sg["Top1"], 2)})
            del feats_em, mf
            torch.cuda.empty_cache()

        ts_post = [fit_global_temp_nll(ll, all_chars, device=device) for ll in post_lls]
        r_pre, r_preg, r_post = [], [], []
        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            r_pre.append(eval_ll_exact_analytical(pre_lls[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_pre[cs] for cs in cs_l])) * 0.65, device=device))
            r_preg.append(eval_ll_exact_analytical(pre_g_lls[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_pre_g[cs] for cs in cs_l])) * 0.65, device=device))
            r_post.append(eval_ll_exact_analytical(post_lls[vs], all_chars, O_dir, sink_temp=float(np.mean([ts_post[cs] for cs in cs_l])) * 0.65, device=device))
        fev_cd = compute_unbiased_fev_bands_4rep([fp["Y_val_4d"] for fp in flds], [fp["pred_c0"] for fp in flds], W_ref_by_m[m])
        t2_m[m] = {
            "pre_OCF": float(np.mean([r["OCF"] for r in r_pre])),
            "pre_ex_dSG": float(np.mean([r["ex_dSG"] for r in r_pre])),
            "pre_MI": float(np.mean([r["MI"] for r in r_pre])),
            "pre_folds": [round(r["OCF"], 2) for r in r_pre],
            "preg_OCF": float(np.mean([r["OCF"] for r in r_preg])),
            "post_OCF": float(np.mean([r["OCF"] for r in r_post])),
            "post_ex_dSG": float(np.mean([r["ex_dSG"] for r in r_post])),
            "post_MI": float(np.mean([r["MI"] for r in r_post])),
            "post_Top1": float(np.mean([r["Top1"] for r in r_post])),
            "post_folds": [round(r["OCF"], 2) for r in r_post],
            "em_sg_nulls": post_sg_nulls,
            "shifts": [list(fp["vsh"]) for fp in flds],
            "fev_xday_c0": fev_cd,
        }
    t2_m["shift_sg_nulls"] = shift_sg_logs
    o_pre = 0.5 * (t2_m["mice1"]["pre_OCF"] + t2_m["mice2"]["pre_OCF"])
    o_post = 0.5 * (t2_m["mice1"]["post_OCF"] + t2_m["mice2"]["post_OCF"])
    d_post = 0.5 * (t2_m["mice1"]["post_ex_dSG"] + t2_m["mice2"]["post_ex_dSG"])
    mi_post = 0.5 * (t2_m["mice1"]["post_MI"] + t2_m["mice2"]["post_MI"])
    sg_max = max(x["null_ocf"] for m in ("mice1", "mice2") for x in t2_m[m]["em_sg_nulls"])
    sg_t1 = max(x["null_t1"] for m in ("mice1", "mice2") for x in t2_m[m]["em_sg_nulls"])
    t2_m["ALL8"] = {"pre_OCF": o_pre, "post_OCF": o_post, "post_ex_dSG": d_post, "post_MI": mi_post, "em_sg_max": sg_max, "em_sg_maxT1": sg_t1}
    print(
        f"  [T2-FIXED v8c_a5core_hires4] Pre={o_pre:6.3f} (vs V7 39.135, d={o_pre-39.135:+5.3f}; m1={t2_m['mice1']['pre_OCF']:5.2f}, m2={t2_m['mice2']['pre_OCF']:5.2f}) "
        f"| PostEM5+G={o_post:6.3f} (vs V7 40.936, d={o_post-40.936:+5.3f}; ex_dSG={d_post:+6.3f} [V7 +29.038], MI={mi_post:.3f}b [V7 5.867b], "
        f"m1={t2_m['mice1']['post_OCF']:5.2f} {t2_m['mice1']['post_folds']}, m2={t2_m['mice2']['post_OCF']:5.2f} {t2_m['mice2']['post_folds']}) "
        f"| FEV m1={t2_m['mice1']['fev_xday_c0']['FEV_0..20']:4.1f}/{t2_m['mice1']['fev_xday_c0']['FEV_20..100']:4.1f}% "
        f"m2={t2_m['mice2']['fev_xday_c0']['FEV_0..20']:4.1f}/{t2_m['mice2']['fev_xday_c0']['FEV_20..100']:4.1f}% "
        f"| 8-Fold EM-SG_max={sg_max:.2f} ({sg_t1:.2f}%)",
        flush=True,
    )
    return t2_m


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.0)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    W_ref_by_m = build_canonical_fk3_w_ref(raw_1ch, fe_dog, device=device)

    summary_p = OUT_DIR / "r9_v8c_t1_t2_summary.json"
    summary = {"refs": {"V7_T3_MG25": 22.959, "V7_T1_m1": 78.461, "V7_T1_m2": 57.987, "V7_T2_Pre": 39.135, "V7_T2_Post": 40.936}}

    summary["t3_fev_and_fusion"] = eval_v8c_t3_canonical_and_fusion(raw_1ch, bin_pics, O_dir, fe_dog, W_ref_by_m, device=device)
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary["t1_unseen340"] = run_v8c_t1_unseen340(raw_1ch, O_dir, fe_dog, W_ref_by_m, device=device)
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary["t2_loso_fixed"] = run_v8c_t2_loso_fixed(raw_1ch, O_dir, fe_dog, W_ref_by_m, device=device)
    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> TRACK 9.1A COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {summary_p} <<<", flush=True)


if __name__ == "__main__":
    main()
