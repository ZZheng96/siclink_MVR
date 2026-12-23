"""Zero-Leakage Task 1 Verification of:
  1. Iterative Cross-Block Variational Subset-Prior EM on the 1,700-char discovery pool
     (testing real spikes vs SwapGuard-shuffled spikes -> must collapse to ~1/40 on shuffled!).
  2. Proper Whitened-Eigenbasis Cross-Session Unseen-340 EB (`apply_eb_weights` in sc.W space)
     vs Round-1 clean (NO raw 0.75/0.25 noise injection that lost -46.7 OCF!).
"""
from __future__ import annotations

import time
import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    sinkhorn_log,
)
from v1_encoder import build_image_inputs, compute_whitener, predict_encoder_tta, train_v1_encoder
from session_adapt import detect_train_sess_unit_mask
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    preprocess_train_and_test_same_session,
)


def sinkhorn_t0_constrained_prior(
    ll: np.ndarray,
    n_t0: int = 300,
    extra_log_prior: np.ndarray | None = None,
    temp: float = 1.0,
    n_iters: int = 500,
    device: str = "cuda:0",
) -> np.ndarray:
    """Exact log-domain T0-constrained Sinkhorn with optional extra-column log-odds prior."""
    with torch.inference_mode():
        L = torch.as_tensor(ll, dtype=torch.float64, device=device) / max(float(temp), 1e-6)
        N, M = L.shape
        if extra_log_prior is not None:
            pr = torch.as_tensor(extra_log_prior, dtype=torch.float64, device=device)
            L[:, n_t0:] = L[:, n_t0:] + pr[None, :]
        L = L - L.max(dim=1, keepdim=True).values
        slack = torch.zeros((1, M), dtype=torch.float64, device=device)
        slack[0, :n_t0] = -1e9
        L_pad = torch.cat([L, slack], dim=0)
        log_r = torch.zeros(N + 1, dtype=torch.float64, device=device)
        log_r[-1] = float(np.log(float(M - N)))
        log_u = torch.zeros(N + 1, dtype=torch.float64, device=device)
        log_v = torch.zeros(M, dtype=torch.float64, device=device)
        for _ in range(n_iters):
            log_u = log_r - torch.logsumexp(L_pad + log_v[None, :], dim=1)
            log_v = -torch.logsumexp(L_pad + log_u[:, None], dim=0)
        P = torch.exp(L_pad[:N] + log_u[:N, None] + log_v[None, :])
        P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return P.cpu().numpy().astype(np.float32)


def run_subset_prior_em(
    ll_blocks: list[np.ndarray],
    n_t0: int = 300,
    temp: float = 1.0,
    n_rounds: int = 4,
    eta: float = 0.65,
    prior_clip: float = 2.5,
    n_iters: int = 500,
    device: str = "cuda:0",
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Variational Subset-Prior EM across B blocks sharing the same 40 unknown extra characters."""
    M = ll_blocks[0].shape[1]
    M_ex = M - n_t0
    prior = np.zeros(M_ex, dtype=np.float64)
    Ps = []
    for rd in range(n_rounds):
        Ps = [
            sinkhorn_t0_constrained_prior(ll_b, n_t0=n_t0, extra_log_prior=(prior if rd > 0 else None), temp=temp, n_iters=n_iters, device=device)
            for ll_b in ll_blocks
        ]
        # Mean column inclusion probability across blocks for extra columns [n_t0:M]
        m_ex = np.mean([P[:, n_t0:].sum(axis=0) for P in Ps], axis=0)
        m_cl = np.clip(m_ex, 1e-3, 1.0 - 1e-3)
        # Log-odds relative to baseline inclusion rate (40 / M_ex)
        base_lo = np.log((40.0 / M_ex) / (1.0 - 40.0 / M_ex))
        raw_lo = np.log(m_cl / (1.0 - m_cl)) - base_lo
        prior = np.clip(eta * raw_lo, -prior_clip, prior_clip)
    mass_tot = sum(P.sum(axis=0) for P in Ps)
    return mass_tot, Ps


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix()
    seen_idx, unseen_idx = get_unseen_340_split()
    O_unseen = O_mat[np.ix_(unseen_idx, unseen_idx)]
    bin_unseen = bin_pics[unseen_idx]
    gt_340 = np.arange(len(unseen_idx))
    img_inputs = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)

    rng_pool = np.random.default_rng(101)
    distractors = np.sort(rng_pool.choice(seen_idx, size=1360, replace=False))
    disc_idx = np.concatenate([unseen_idx[:300], unseen_idx[300:], distractors])
    true_extra_local = set(range(300, 340))

    print("=" * 94)
    print("TASK 1 VERIFICATION: SUBSET-PRIOR EM DISCOVERY + EIGENBASIS CROSS-SESSION EB + SWAPGUARD")
    print("=" * 94, flush=True)

    for mouse in ["mice1", "mice2"]:
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]
        D = U * B
        su_mask = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)

        rng_d = np.random.default_rng(2026 if mouse == "mice1" else 2027)
        ev_un_dr, pre_un_dr = [], []
        for s in range(4):
            g_u = np.exp(rng_d.normal(0.0, 0.12, size=(1, 1, U, 1))).astype(np.float32)
            b_u = rng_d.normal(0.03, 0.04, size=(1, 1, U, 1)).astype(np.float32)
            ev_un_dr.append(np.maximum(ev_raw[s, unseen_idx] * g_u + b_u, 0.0))
            pre_un_dr.append(np.maximum(pre_raw[s, unseen_idx] * g_u + b_u, 0.0))

        Y_seen_clean, Y_te_s = [], []
        for s in range(4):
            tr_c, te_c = preprocess_train_and_test_same_session(
                ev_raw[s, seen_idx], pre_raw[s, seen_idx],
                ev_un_dr[s], pre_un_dr[s],
                zscore_test_by_train=False,
            )
            Y_seen_clean.append(tr_c)
            Y_te_s.append(te_c.reshape(340, 4, D))

        res_seen = np.concatenate([(Y - Y.mean(axis=1, keepdims=True)).reshape(-1, D) for Y in Y_seen_clean], axis=0) * np.sqrt(4.0 / 3.0)
        W_seen = compute_whitener(res_seen, alpha=0.60)
        Y_tr_pad = []
        for s in range(4):
            arr = np.zeros((N_CHARS_TRAIN, 4, U, B), dtype=np.float32)
            arr[seen_idx] = Y_seen_clean[s]
            Y_tr_pad.append(arr)
        models = [
            train_v1_encoder(
                img_inputs, Y_tr_pad, seen_idx, W_seen, U, B,
                epochs=85, batch_size=64, temp_rank=6, per_unit_temp=True,
                l1_spatial=0.05, l2_delta=500.0, dilated_res=True, use_ema=True,
                sess_unit_mask=su_mask, seed=5100 + sd, device=device,
            )
            for sd in range(2)
        ]

        preds_un = [sum(predict_encoder_tta(m, img_inputs[unseen_idx], sess_idx=s, tta_shifts=True, device=device) for m in models) / 2.0 for s in range(4)]
        preds_un = [p - p[:300].mean(axis=0, keepdims=True) for p in preds_un]
        preds_seen = sum(predict_encoder_tta(m, img_inputs[seen_idx], sess_idx=None, tta_shifts=False, device=device) for m in models) / 2.0
        preds_disc = [sum(predict_encoder_tta(m, img_inputs[disc_idx], sess_idx=s, tta_shifts=True, device=device) for m in models) / 2.0 for s in range(4)]
        preds_disc = [p - p[:300].mean(axis=0, keepdims=True) for p in preds_disc]

        sc = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_seen, preds_seen)
        Y_cal = np.concatenate([Y_te_s[0].mean(1) - Y_te_s[0].mean(1).mean(0, keepdims=True), Y_te_s[1].mean(1) - Y_te_s[1].mean(1).mean(0, keepdims=True)], axis=0)
        Mu_cal = np.concatenate([preds_un[0], preds_un[1]], axis=0)
        V_cal = 0.5 * (sc.estimate_trial_var_from_block(Y_te_s[0]) + sc.estimate_trial_var_from_block(Y_te_s[1]))
        sc.fit_calibration(Y_cal, Mu_cal, V_cal=V_cal, n_trials=4.0)

        lls_340, lls_disc, Ym_c_list, V_blks = [], [], [], []
        for s in range(4):
            Ym = Y_te_s[s].mean(1); Ym = Ym - Ym.mean(axis=0, keepdims=True)
            V_blk = sc.estimate_trial_var_from_block(Y_te_s[s])
            Ym_c_list.append(Ym); V_blks.append(V_blk)
            lls_340.append(sc.score_ll(Ym, preds_un[s], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True))
            lls_disc.append(sc.score_ll(Ym, preds_disc[s], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True))

        t_cal = 0.5 * (fit_global_temp_nll(lls_340[0], gt_340, device=device) + fit_global_temp_nll(lls_340[1], gt_340, device=device))

        print(f"\n=== {mouse.upper()} (zTr=False, cal=True, kappa=0.30, T_cal={t_cal:.2f}) ===", flush=True)

        # 1) Subset-Prior EM Discovery (Real vs SwapGuard NULL!)
        for n_rd, eta in [(1, 0.0), (4, 0.50), (4, 0.80)]:
            m_tot, _ = run_subset_prior_em(lls_disc, n_t0=300, temp=t_cal, n_rounds=n_rd, eta=eta, device=device)
            top40 = 300 + np.argsort(-m_tot[300:])[:40]
            hit = len(set(top40.tolist()) & true_extra_local)
            # Cliff ratio: #40 vs #41
            s_ex = np.sort(m_tot[300:])[::-1]
            print(f"  Discovery (rounds={n_rd}, eta={eta:.2f}): hits={hit:2d}/40 | #40={s_ex[39]:.3f} -> #41={s_ex[40]:.3f}", flush=True)

        # Mandatory SwapGuard NULL on Subset-Prior EM (randomly permute extra columns 300..1699 independently per block!)
        rng_sw = np.random.default_rng(777)
        lls_disc_sw = []
        for ll in lls_disc:
            ll_s = ll.copy()
            ll_s[:, 300:] = ll[:, 300 + rng_sw.permutation(ll.shape[1] - 300)]
            lls_disc_sw.append(ll_s)
        m_sw, _ = run_subset_prior_em(lls_disc_sw, n_t0=300, temp=t_cal, n_rounds=4, eta=0.65, device=device)
        hit_sw = len(set((300 + np.argsort(-m_sw[300:])[:40]).tolist()) & true_extra_local)
        s_sw = np.sort(m_sw[300:])[::-1]
        print(f"  Discovery SwapGuard NULL (4rd, 0.65): hits={hit_sw:2d}/40 (expect ~1.1/40!) | #1={s_sw[0]:.3f} #40={s_sw[39]:.3f} #41={s_sw[40]:.3f}", flush=True)

        # 2) Proper Whitened-Eigenbasis Cross-Session EB (fit W_eb strictly on s0, s1 -> eval on s2, s3!)
        P_r1 = [sinkhorn_log(lls_340[s], temp=t_cal * 0.90, n_iters=50, device=device) for s in range(4)]
        emp_oth_list = []
        for s in range(4):
            eo = sum((P_r1[os].T.astype(np.float64) @ Ym_c_list[os].astype(np.float64)) for os in range(4) if os != s) / 3.0
            emp_oth_list.append(eo.astype(np.float32))
        W_eb_xs = fit_eb_weights(
            sc.W,
            np.concatenate([Ym_c_list[0], Ym_c_list[1]], axis=0),
            [np.concatenate([preds_un[0], preds_un[1]], axis=0), np.concatenate([emp_oth_list[0], emp_oth_list[1]], axis=0)],
            ridge_w=100.0,
        )
        sc_eb = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_seen, preds_seen)
        Mu_eb_cal = apply_eb_weights(sc.W, W_eb_xs, [np.concatenate([preds_un[0], preds_un[1]], 0), np.concatenate([emp_oth_list[0], emp_oth_list[1]], 0)])
        sc_eb.fit_calibration(np.concatenate([Ym_c_list[0], Ym_c_list[1]], 0), Mu_eb_cal, V_cal=V_cal, n_trials=4.0)

        r1_ocfs, r1_dsgs, eb_ocfs, eb_dsgs = [], [], [], []
        for s in [2, 3]:
            r1 = eval_ll_with_swapguard(lls_340[s], gt_340, bin_unseen, O_unseen, sink_temp=t_cal * 0.90, device=device)
            r1_ocfs.append(r1["OCF_mbr"]); r1_dsgs.append(r1["Delta_SwapGuard"])
            Mu_s = apply_eb_weights(sc.W, W_eb_xs, [preds_un[s], emp_oth_list[s]])
            ll_eb = sc_eb.score_ll(Ym_c_list[s], Mu_s, V_query=V_blks[s], n_trials=4.0, kappa=0.30, use_calibration=True)
            reb = eval_ll_with_swapguard(ll_eb, gt_340, bin_unseen, O_unseen, sink_temp=t_cal * 0.90, device=device)
            eb_ocfs.append(reb["OCF_mbr"]); eb_dsgs.append(reb["Delta_SwapGuard"])
        print(f"  Decoding (s3,s4): Round-1 OCF={np.mean(r1_ocfs):.2f} (dSG={np.mean(r1_dsgs):+.2f}) | "
              f"Eigenbasis XSession-EB OCF={np.mean(eb_ocfs):.2f} ({np.mean(eb_ocfs)-np.mean(r1_ocfs):+.2f}, dSG={np.mean(eb_dsgs):+.2f}) | "
              f"mean W_eb=[enc:{W_eb_xs[:,0].mean():.3f}, emp:{W_eb_xs[:,1].mean():.3f}]", flush=True)

        for m in models:
            del m
        torch.cuda.empty_cache()

    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
