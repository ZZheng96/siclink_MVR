"""Round 6 — Track 2C: Strictly Leak-Free Offline Validation of Same-Day Transductive `T0` Anchor Training.

Protocol (100% Zero Leakage — NEVER touches `test/task1` until offline CV strictly passes!):
  1. Split 2,748 train characters into `seen_2408` (`seen_idx`) and `unseen_340` (`unseen_idx`, treated as UNLABELED!).
  2. Using ONLY `seen_2408`-trained `prod_v5` `t1_cal` checkpoints (`A1 + A5`), decode `unseen_340` on `s1..s4`
     (using `zscore_test_by_train=False` + centering, mimicking real `test/task1`!), compute Sinkhorn posterior `P_un`,
     and select ONLY high-confidence `maxP > 0.95` pseudo-labeled anchors (zero ground-truth labels used for selection!).
  3. Train identical 1-seed `A5` (`V1PyramidSE`, same seed/hparams) on:
       - `base_seen2408`: ONLY `seen_2408`
       - `plus_anchors_stoch`: `seen_2408` + high-conf `maxP > 0.95` pseudo-labeled `unseen_340` (stochastic reps)
       - `plus_anchors_mean`:  `seen_2408` + high-conf `maxP > 0.95` pseudo-labeled `unseen_340` (multi-rep mean, mimicking 20-rep T0 SNR!)
  4. Evaluate strictly on `seen_2408` (`2,408`-way `O_dir[seen, seen]`, exact analytical E[OCF_null]) across:
       - ALL-8 T3 (`s1..s4 x 2m`, `rep=0..2 -> rep=3`, anchors decoded strictly from `rep=0..2`!)
       - ALL-8 T2 LOSO (`s1..s4 x 2m`, anchors strictly from 3 training sessions `tr_ss`, ZERO `val_s`!)
"""
from __future__ import annotations

import json
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from exp_r6_track1_t2_upgrades import PROD_V6_DIR, eval_ll_exact_analytical
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    compute_shift_prox_weights,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_stn_tta,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from v1_encoder import compute_whitener
from v1_pyramid_se import V1PyramidSEEncoder


def train_a5_with_masked_anchors(
    raw_1ch_aug: np.ndarray,      # (N_aug, 1, 64, 64)
    Y_sess_aug: List[np.ndarray], # S arrays (N_aug, R, D)
    char_valid_mask: np.ndarray,  # (S, N_aug) float32 in {0, 1}
    whitener: np.ndarray,
    init_shifts: np.ndarray,
    n_units: int,
    n_bins: int,
    sess_unit_mask: np.ndarray,
    gabor_mod: DifferentiableGabor,
    epochs: int = 85,
    batch_size: int = 64,
    lr: float = 2.8e-3,
    seed: int = 42,
    device: str = "cuda:0",
) -> Tuple[V1PyramidSEEncoder, np.ndarray]:
    """SessionSTN_v2 A5 trainer supporting per-session valid-character anchor masks (zero leakage!)."""
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    S = len(Y_sess_aug)
    D = n_units * n_bins
    N_tr = len(raw_1ch_aug)
    n_reps = Y_sess_aug[0].shape[1]

    model = V1PyramidSEEncoder(
        n_units=n_units, n_bins=n_bins, n_sessions=S,
        in_ch=1 + 4 * gabor_mod.gabor_scales, fine_ch=48, core_ch=64, temp_rank=6, fine_rank=2,
    ).to(device)

    init_c = init_shifts[:, :2].astype(np.float32) - init_shifts[:, :2].mean(axis=0, keepdims=True)
    sess_dy = nn.Parameter(torch.as_tensor(init_c[:, 0], dtype=torch.float32, device=device))
    sess_dx = nn.Parameter(torch.as_tensor(init_c[:, 1], dtype=torch.float32, device=device))
    stn_params = [sess_dy, sess_dx]

    raw_t = torch.as_tensor(raw_1ch_aug, dtype=torch.float32, device=device)
    Ys_t = torch.stack([torch.as_tensor(Y.reshape(N_tr, n_reps, D), dtype=torch.float32, device=device) for Y in Y_sess_aug], dim=0)
    cvalid_t = torch.as_tensor(char_valid_mask, dtype=torch.float32, device=device)  # (S, N_tr)
    W_t = torch.as_tensor(whitener, dtype=torch.float32, device=device)
    mask_t = torch.as_tensor(np.repeat(sess_unit_mask.astype(np.float32), n_bins, axis=1)[:, None, :], dtype=torch.float32, device=device)
    sess_ar = torch.arange(S, device=device)[:, None]

    steps_per_ep = max(1, (N_tr + batch_size - 1) // batch_size)
    opt_m = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched_m = torch.optim.lr_scheduler.OneCycleLR(opt_m, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15, anneal_strategy="cos")
    stn_warmup = 12
    opt_stn = torch.optim.Adam(stn_params, lr=1.5e-2)
    sched_stn = torch.optim.lr_scheduler.CosineAnnealingLR(opt_stn, T_max=max(epochs - stn_warmup, 1), eta_min=5e-4)

    ema_params, ema_stn = None, None
    ema_start = int(epochs * 0.55)
    ema_decay = 0.992

    model.train()
    for ep in range(epochs):
        stn_active = (ep >= stn_warmup)
        for p in stn_params:
            p.requires_grad_(stn_active)
        perm = torch.randperm(N_tr, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            B_sz = len(idx)
            rb = raw_t[idx]
            jy = torch.randint(-1, 2, (B_sz,), device=device).float()
            jx = torch.randint(-1, 2, (B_sz,), device=device).float()
            dy_c = (sess_dy - sess_dy.mean()).clamp(-7.0, 7.0)
            dx_c = (sess_dx - sess_dx.mean()).clamp(-7.0, 7.0)

            rb_rep = rb[None].expand(S, B_sz, 1, 64, 64).reshape(S * B_sz, 1, 64, 64)
            dy_all = (dy_c[:, None] + jy[None, :]).reshape(S * B_sz)
            dx_all = (dx_c[:, None] + jx[None, :]).reshape(S * B_sz)

            opt_m.zero_grad(set_to_none=True)
            if stn_active:
                opt_stn.zero_grad(set_to_none=True)

            xb_all = gabor_mod(warp_raw_bicubic(rb_rep, dy_all, dx_all))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                f32_all, f16_all = model.forward_pyramid(xb_all)
            f32_s = f32_all.float().reshape(S, B_sz, model.fine_ch, 1024)
            f16_s = f16_all.float().reshape(S, B_sz, model.core_ch, 256)
            sp32 = torch.einsum("uky,ukx->uyx", model.fine_row, model.fine_col).reshape(n_units, 1024)
            hf = torch.einsum("sncp,up->snuc", f32_s, sp32)
            sp = model.spatial[None] + model.sess_d_spatial
            fw = model.feat_w[None] + model.sess_d_feat
            fnw = model.fine_w[None] + model.sess_d_fine_w
            hc = torch.einsum("sncp,sup->snuc", f16_s, sp)
            z = torch.einsum("snuc,sucr->snur", hc, fw) + torch.einsum("snuc,sucr->snur", hf, fnw)
            T = model.temp_basis[None] + model.temp_delta
            y = torch.einsum("snur,urb->snub", z, T) + model.shared_bias[None, None]
            pred = (y * model.sess_gain[:, None] + model.sess_bias[:, None]).reshape(S, B_sz, D)

            reps = torch.randint(0, n_reps, (S, B_sz), device=device)
            yb = Ys_t[sess_ar, idx[None, :], reps]
            cv = cvalid_t[:, idx][:, :, None]  # (S, B_sz, 1)
            diff_w = torch.matmul((pred - yb) * mask_t, W_t) * cv
            denom = cv.sum().clamp_min(1.0) * float(D)
            loss = diff_w.square().sum() / denom + model.reg_loss(l1_spatial=0.05, l2_delta=500.0)
            loss.backward()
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
                        for es_p, p in zip(ema_stn, stn_params):
                            es_p.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
        if stn_active:
            sched_stn.step()

    if ema_params is not None:
        with torch.no_grad():
            for p, ep_p in zip(model.parameters(), ema_params):
                p.copy_(ep_p)
            for p, es_p in zip(stn_params, ema_stn):
                p.copy_(es_p)

    with torch.no_grad():
        dy_f = (sess_dy - sess_dy.mean()).clamp(-7.0, 7.0)
        dx_f = (sess_dx - sess_dx.mean()).clamp(-7.0, 7.0)
        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.reset_running_stats()
                m.momentum = None
        for start in range(0, N_tr, 128):
            rb = raw_t[start:start + 128]
            B_sz = len(rb)
            rb_rep = rb[None].expand(S, B_sz, 1, 64, 64).reshape(S * B_sz, 1, 64, 64)
            dy_all = dy_f[:, None].expand(S, B_sz).reshape(S * B_sz)
            dx_all = dx_f[:, None].expand(S, B_sz).reshape(S * B_sz)
            xb = gabor_mod(warp_raw_bicubic(rb_rep, dy_all, dx_all))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                model.forward_pyramid(xb)
        model.eval()
        shifts_np = torch.stack([dy_f, dx_f], dim=1).cpu().numpy().astype(np.float32)
    del raw_t, Ys_t, cvalid_t
    torch.cuda.empty_cache()
    return model, shifts_np


def decode_unseen340_pseudo_anchors(
    mouse: str,
    raw_1ch: np.ndarray,
    seen_idx: np.ndarray,
    unseen_idx: np.ndarray,
    n_reps_use: int,
    g9: DifferentiableGabor,
    device: str = "cuda:0",
    conf_thresh: float = 0.95,
) -> Dict[int, dict]:
    """Decode held-out `unseen_340` strictly from `seen_2408`-only `t1_cal` A1+A5 models -> high-conf pseudo-anchors!"""
    raw_un = raw_1ch[unseen_idx]
    lls_by_s = {s: [] for s in range(4)}
    ts_by_v = []
    for vn, tf, is_pyr in (("A1_v1pro_rc12_ansc", "anscombe", False), (A5_NAME, "pow75", True)):
        vd = PROD_V5_DIR / mouse / vn
        sc_t1, ex_t1 = load_scorer(vd / "calib_t1.npz")
        ts_by_v.append(float(ex_t1["T_opt_sess"]))
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=tf)
        D = U * ev_raw.shape[-1]
        models, sh_l = [], []
        for sd in range(2):
            m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(vd / f"t1_cal_seed_{sd}.pt", device=device)
            models.append(m); sh_l.append(sh)
        for s in range(4):
            _, Y_un = preprocess_train_and_test_same_session(
                ev_raw[s, seen_idx, :n_reps_use], pre_raw[s, seen_idx, :n_reps_use],
                ev_raw[s, unseen_idx, :n_reps_use], pre_raw[s, unseen_idx, :n_reps_use],
                zscore_test_by_train=False,
            )
            Y_tr = Y_un.reshape(len(unseen_idx), n_reps_use, D)
            Ym = Y_tr.mean(1); Ym_c = Ym - Ym.mean(0, keepdims=True)
            V_blk = sc_t1.estimate_trial_var_from_block(Y_tr)
            pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_l]
            mu = predict_stn_tta(models, raw_un, g9, 0.0, 0.0, sess_idx=s, per_model_shifts=pms, tta=True, is_pyramid=is_pyr, device=device)
            mu_c = mu - mu.mean(0, keepdims=True)
            ll = sc_t1.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=float(n_reps_use), kappa=0.30, use_calibration=True)
            lls_by_s[s].append(ll)
        for m in models:
            del m
        torch.cuda.empty_cache()

    anchors = {}
    for s in range(4):
        ll_f = fuse_calibrated_lls(lls_by_s[s], [0.45, 0.55], ts_by_v)
        # Standard OOS Sinkhorn decoding (strictly no ground-truth labels used!)
        P = sinkhorn_log(ll_f, temp=0.90, n_iters=50, device=device)
        pred_local = P.argmax(axis=1)
        max_p = P.max(axis=1)
        keep = np.where(max_p >= conf_thresh)[0]
        # Map unique pseudo-label column -> row (1-to-1 bijection check)
        row_to_cand = {}
        seen_c = set()
        for r in keep[np.argsort(-max_p[keep])]:
            c = int(pred_local[r])
            if c not in seen_c:
                seen_c.add(c)
                row_to_cand[int(r)] = c
        # Honest diagnostic precision (NOT used for selection!)
        n_sel = len(row_to_cand)
        n_ok = sum(1 for r, c in row_to_cand.items() if r == c)
        anchors[s] = {
            "row_to_cand": row_to_cand, "n_sel": n_sel,
            "precision_pct": (100.0 * n_ok / max(n_sel, 1)),
            "mean_maxP": float(max_p.mean()),
        }
    return anchors


def main():
    t0 = time.time()
    device = "cuda:0"
    PROD_V6_DIR.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    seen_idx, unseen_idx = get_unseen_340_split()
    N_seen = len(seen_idx)
    N_un = len(unseen_idx)
    O_seen = O_dir[np.ix_(seen_idx, seen_idx)]
    gt_seen = np.arange(N_seen)
    g9 = DifferentiableGabor(2).to(device)

    print("=" * 124)
    print("TRACK 2C: LEAK-FREE OFFLINE VALIDATION OF TRANSDUCTIVE `unseen_340` HIGH-CONF (maxP>0.95) ANCHORS ON `seen_2408`")
    print("=" * 124, flush=True)

    summary = {"anchor_stats": {}, "t3": {}, "t2": {}}
    # Decode anchors strictly for T3 (3 reps) and T2 (4 reps)
    anc_t3, anc_t2 = {}, {}
    for mouse in ("mice1", "mice2"):
        anc_t3[mouse] = decode_unseen340_pseudo_anchors(mouse, raw_1ch, seen_idx, unseen_idx, n_reps_use=3, g9=g9, device=device)
        anc_t2[mouse] = decode_unseen340_pseudo_anchors(mouse, raw_1ch, seen_idx, unseen_idx, n_reps_use=4, g9=g9, device=device)
        summary["anchor_stats"][mouse] = {
            "t3_3rep": [(s, anc_t3[mouse][s]["n_sel"], round(anc_t3[mouse][s]["precision_pct"], 2)) for s in range(4)],
            "t2_4rep": [(s, anc_t2[mouse][s]["n_sel"], round(anc_t2[mouse][s]["precision_pct"], 2)) for s in range(4)],
        }
        print(f"  [{mouse} Pseudo-Anchors maxP>0.95] T3(3rep)={summary['anchor_stats'][mouse]['t3_3rep']} | T2(4rep)={summary['anchor_stats'][mouse]['t2_4rep']}", flush=True)

    # ---- PART 1: T3 ALL-8 ON `seen_2408` ----
    print("\n--- PART 1: T3 ALL-8 (`seen_2408`, 2,408-way `O_seen`, EXACT ANALYTICAL E[null]) ---", flush=True)
    variants = ("base_seen2408", "plus_anchors_stoch", "plus_anchors_mean")
    t3_res = {v: [] for v in variants}
    t3_dsg = {v: [] for v in variants}
    t3_mi = {v: [] for v in variants}

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        Y_tr_seen, Y_val_seen, Y_tr_un = [], [], []
        for s in range(4):
            tr_s, te_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx, :3], pre_raw[s, seen_idx, :3], ev_raw[s, seen_idx, 3:4], pre_raw[s, seen_idx, 3:4])
            _, un_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx, :3], pre_raw[s, seen_idx, :3], ev_raw[s, unseen_idx, :3], pre_raw[s, unseen_idx, :3], zscore_test_by_train=False)
            Y_tr_seen.append(tr_s); Y_val_seen.append(te_s[:, 0].reshape(N_seen, D)); Y_tr_un.append(un_s)
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_seen], axis=0) * np.sqrt(3.0 / 2.0)
        W_3 = compute_whitener(res_3, alpha=0.60)
        su_3 = detect_train_sess_unit_mask([ev_raw[s, seen_idx, :3] for s in range(4)], ratio_thresh=4.0)
        init_sh3 = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_t1.npy")
        Y_s_m = [Y.mean(1).reshape(N_seen, D).astype(np.float32) for Y in Y_tr_seen]

        # Build augmented dataset: seen_2408 + unseen_340 (indexed by pseudo-label candidate c in 0..339!)
        raw_aug = np.concatenate([raw_1ch[seen_idx], raw_1ch[unseen_idx]], axis=0)  # (2748, 1, 64, 64)

        for vname in variants:
            wait_for_free_vram(2.2)
            if vname == "base_seen2408":
                raw_use = raw_1ch[seen_idx]
                Y_use = Y_tr_seen
                cvalid = np.ones((4, N_seen), dtype=np.float32)
            else:
                raw_use = raw_aug
                Y_use = []
                cvalid = np.zeros((4, N_seen + N_un), dtype=np.float32)
                cvalid[:, :N_seen] = 1.0
                for s in range(4):
                    Y_pad = np.zeros((N_seen + N_un, 3, U, B), dtype=np.float32)
                    Y_pad[:N_seen] = Y_tr_seen[s]
                    for r_row, c_pred in anc_t3[mouse][s]["row_to_cand"].items():
                        if vname == "plus_anchors_mean":
                            Y_pad[N_seen + c_pred] = Y_tr_un[s][r_row].mean(axis=0, keepdims=True)
                        else:
                            Y_pad[N_seen + c_pred] = Y_tr_un[s][r_row]
                        cvalid[s, N_seen + c_pred] = 1.0
                    Y_use.append(Y_pad)

            m, sh = train_a5_with_masked_anchors(
                raw_use, Y_use, cvalid, W_3, init_sh3, U, B, su_3, g9,
                epochs=85, batch_size=64, lr=2.8e-3, seed=7600, device=device,
            )
            preds = np.zeros((4, N_seen, D), dtype=np.float32)
            for s in range(4):
                preds[s] = predict_stn_tta([m], raw_1ch[seen_idx], g9, float(sh[s, 0]), float(sh[s, 1]), sess_idx=s, tta=True, is_pyramid=True, device=device)
            del m; torch.cuda.empty_cache()

            oth_l = []
            for si in range(4):
                oths = [os for os in range(4) if os != si]
                ds = np.sqrt((sh[oths, 0] - sh[si, 0]) ** 2 + (sh[oths, 1] - sh[si, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
                oth_l.append(sum(wp[k] * Y_s_m[os] for k, os in enumerate(oths)))

            sc3 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds.mean(0))
            W_inv = np.linalg.inv(sc3.W)
            V_s3 = [sc3.estimate_trial_var_from_block(Y_tr_seen[s].reshape(N_seen, 3, D)) for s in range(4)]

            ocfs, dsgs, mis = [], [], []
            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3.W.copy(); sc_cv.V_base = sc3.V_base.copy()
                srcs_c = [np.concatenate([preds[cs] for cs in cal_ss], 0), np.concatenate([Y_s_m[cs] for cs in cal_ss], 0), np.concatenate([oth_l[cs] for cs in cal_ss], 0)]
                Yc = np.concatenate([Y_val_seen[cs] for cs in cal_ss], 0)
                Web = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
                sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, Web, srcs_c, W_inv=W_inv), n_trials=1.0)
                t_c = float(np.mean([
                    fit_sinkhorn_temp_nll(sc_cv.score_ll(Y_val_seen[cs], apply_eb_weights(sc_cv.W, Web, [preds[cs], Y_s_m[cs], oth_l[cs]], W_inv=W_inv), V_query=V_s3[cs], n_trials=1.0, kappa=0.5), gt_seen, n_iters=40, device=device)
                    for cs in cal_ss
                ]))
                ll_v = sc_cv.score_ll(Y_val_seen[val_s], apply_eb_weights(sc_cv.W, Web, [preds[val_s], Y_s_m[val_s], oth_l[val_s]], W_inv=W_inv), V_query=V_s3[val_s], n_trials=1.0, kappa=0.5)
                r = eval_ll_exact_analytical(ll_v, gt_seen, O_seen, sink_temp=t_c * 0.90, device=device)
                ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"])
            t3_res[vname].extend(ocfs); t3_dsg[vname].extend(dsgs); t3_mi[vname].extend(mis)
            print(f"  [T3 {mouse} {vname:20s}] OCF={np.mean(ocfs):6.3f} ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b | {[round(x,2) for x in ocfs]}", flush=True)

    b3 = float(np.mean(t3_res["base_seen2408"]))
    for vname in variants:
        mo = float(np.mean(t3_res[vname]))
        summary["t3"][vname] = {"ALL8": mo, "delta": mo - b3, "ex_dSG": float(np.mean(t3_dsg[vname])), "MI": float(np.mean(t3_mi[vname])), "m1": float(np.mean(t3_res[vname][:4])), "m2": float(np.mean(t3_res[vname][4:]))}
        print(f"  >>> T3 ALL-8 [{vname:20s}]: {mo:6.3f} ({mo-b3:+6.3f}) ex_dSG={np.mean(t3_dsg[vname]):+6.3f} MI={np.mean(t3_mi[vname]):.3f}b | m1={np.mean(t3_res[vname][:4]):5.2f} m2={np.mean(t3_res[vname][4:]):5.2f}", flush=True)

    # ---- PART 2: T2 ALL-8 LOSO ON `seen_2408` ----
    print("\n--- PART 2: T2 ALL-8 LOSO (`seen_2408`, anchors strictly from 3 training sessions `tr_ss`, ZERO `val_s`!) ---", flush=True)
    t2_variants = ("base_seen2408", "plus_anchors_mean")
    t2_lls = {v: [] for v in t2_variants}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        raw_aug = np.concatenate([raw_1ch[seen_idx], raw_1ch[unseen_idx]], axis=0)
        for vname in t2_variants:
            fpack = []
            for val_s in range(4):
                tr_ss = [s for s in range(4) if s != val_s]
                Y_tr_s, Y_val_s = preprocess_train_and_test_cross_day(
                    [ev_raw[s, seen_idx] for s in tr_ss], [pre_raw[s, seen_idx] for s in tr_ss],
                    ev_raw[val_s, seen_idx], pre_raw[val_s, seen_idx],
                )
                res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_s], axis=0) * np.sqrt(4.0 / 3.0)
                W_2 = compute_whitener(res_2, alpha=0.60)
                su_2 = detect_train_sess_unit_mask([ev_raw[s, seen_idx] for s in tr_ss], ratio_thresh=4.0)
                init_sh2 = np.load(PROD_V5_DIR / mouse / "init_shifts" / f"init_t2_s{val_s+1}.npy")

                if vname == "base_seen2408":
                    raw_use = raw_1ch[seen_idx]; Y_use = Y_tr_s; cvalid = np.ones((3, N_seen), dtype=np.float32)
                else:
                    # Preprocess unseen_340 strictly per training session using training-only stats!
                    Y_un_tr = [
                        preprocess_train_and_test_same_session(
                            ev_raw[os, seen_idx], pre_raw[os, seen_idx], ev_raw[os, unseen_idx], pre_raw[os, unseen_idx], zscore_test_by_train=False
                        )[1] for os in tr_ss
                    ]
                    raw_use = raw_aug
                    Y_use = []
                    cvalid = np.zeros((3, N_seen + N_un), dtype=np.float32)
                    cvalid[:, :N_seen] = 1.0
                    for k_i, os in enumerate(tr_ss):
                        Y_pad = np.zeros((N_seen + N_un, 4, U, B), dtype=np.float32)
                        Y_pad[:N_seen] = Y_tr_s[k_i]
                        for r_row, c_pred in anc_t2[mouse][os]["row_to_cand"].items():
                            Y_pad[N_seen + c_pred] = Y_un_tr[k_i][r_row].mean(axis=0, keepdims=True)
                            cvalid[k_i, N_seen + c_pred] = 1.0
                        Y_use.append(Y_pad)

                wait_for_free_vram(2.2)
                m, sh = train_a5_with_masked_anchors(raw_use, Y_use, cvalid, W_2, init_sh2, U, B, su_2, g9, epochs=85, batch_size=64, lr=2.8e-3, seed=7700 + val_s, device=device)
                with np.load(PROD_V5_DIR / mouse / A5_NAME / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                    val_sh = tuple(float(x) for x in zm["val_shift"])
                pred0 = predict_stn_tta([m], raw_1ch[seen_idx], g9, val_sh[0], val_sh[1], sess_idx=None, tta=True, is_pyramid=True, device=device)
                del m; torch.cuda.empty_cache()

                w0_rate = compute_rate_sim_session_weights([ev_raw[os, seen_idx] for os in tr_ss], ev_raw[val_s, seen_idx], tau=0.60)
                w0_prox = compute_shift_prox_weights(w0_rate, sh, val_sh, sigma_px=2.5)
                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr_s], axis=-1), w0_prox).reshape(N_seen, D).astype(np.float32)
                fpack.append({"res_2": res_2, "pred0": pred0, "Y_emp0": Y_emp0, "Y_val_m": Y_val_s.mean(1).reshape(N_seen, D), "Y_val_tr": Y_val_s.reshape(N_seen, 4, D)})

            for val_s in range(4):
                cal_ss = [s for s in range(4) if s != val_s]
                fp = fpack[val_s]
                sc = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fp["res_2"], fp["pred0"])
                W_inv = np.linalg.inv(sc.W)
                Yc = np.concatenate([fpack[cs]["Y_val_m"] for cs in cal_ss], 0)
                Pc = np.concatenate([fpack[cs]["pred0"] for cs in cal_ss], 0)
                Ec = np.concatenate([fpack[cs]["Y_emp0"] for cs in cal_ss], 0)
                Vc = np.mean([sc.estimate_trial_var_from_block(fpack[cs]["Y_val_tr"]) for cs in cal_ss], 0)
                Web = fit_eb_weights(sc.W, Yc, [Pc, Ec], ridge_w=50.0)
                sc.fit_calibration(Yc, apply_eb_weights(sc.W, Web, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)
                mu0 = apply_eb_weights(sc.W, Web, [fp["pred0"], fp["Y_emp0"]], W_inv=W_inv)
                ll_v = sc.score_ll(fp["Y_val_m"], mu0, V_query=sc.estimate_trial_var_from_block(fp["Y_val_tr"]), n_trials=4.0, kappa=0.30, use_calibration=True)
                t2_lls[vname].append(ll_v)

    b2 = None
    for vname in t2_variants:
        t_l = [fit_global_temp_nll(ll, gt_seen, device=device) for ll in t2_lls[vname]]
        ocfs, dsgs, mis = [], [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            tc = float(np.mean([t_l[j] for j in range(bm, bm + 4) if j != fi]))
            r = eval_ll_exact_analytical(t2_lls[vname][fi], gt_seen, O_seen, sink_temp=tc * 0.65, device=device)
            ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"])
        mo = float(np.mean(ocfs))
        if b2 is None:
            b2 = mo
        summary["t2"][vname] = {"ALL8": mo, "delta": mo - b2, "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])), "folds": [round(x, 2) for x in ocfs]}
        print(f"  >>> T2 ALL-8 [{vname:20s}]: {mo:6.3f} ({mo-b2:+6.3f}) ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}", flush=True)

    out_p = PROD_V6_DIR / "track2c_t1_anchors_offline.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> TRACK 2C OFFLINE COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_p} <<<", flush=True)


if __name__ == "__main__":
    main()
