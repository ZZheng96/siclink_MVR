"""Round 8 — Track 8.0 Fast Structural Diagnostics (`exp_r8_diag_raw_and_order.py`).

Zero-training structural ceiling forensics:
  Part 0: Raw dataset window / spike bounds / trial-block layout across all 26 blocks in catalog.json.
  Part 1: Fine temporal resolution & window ceiling (`rc12` vs `rc16/rc20/rc24/rc32` vs `bin43_5ms` vs `bin50_5ms`):
          - Strictly out-of-sample split-character (1374/1374) cross-repeat (r01 vs r23) whitened Fisher SNR,
            significant-mode count (>2.5 SE), top-20 / top-100 / total unbiased 1-trial & 4-trial Gaussian MI (bits),
            AND direct empirical same-day (r0..2 -> r3) & cross-day (s1..s3 -> s4) template decoding OCF/MI.
  Part 2: Trial-order autocorrelation & within-session repeat/time-block drift (`train/` AND `test/task1,2,3`):
          - Lag-1..lag-10 autocorrelation of evoked rate, pre-evoked rate, top-3 residual PCs, and decoded
            per-trial gaze-shift posterior delta_hat_t = (dy_t, dx_t).
          - Systematic repeat-block drift across rep=0,1,2,3 (train s1..s4 & test/task2 session5) and rep=0..19 (test/task1):
            mean rate, unit gain/baseline F-stat, cross-repeat correlation matrix, AND per-repeat decoded gaze-shift
            (dy_r, dx_r) + chronological trial-quartile gaze-shift drift!

All outputs saved strictly under `/data/siclink/work/prod_v8/diag/`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import PROD_V6_DIR
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from prod_common import preprocess_train_and_test_cross_day
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    _bin_per_trial,
    _raised_cos_per_trial,
    fit_apply_causal_pre_cond,
    load_catalog,
    load_mouse_train_tensors,
    load_npz,
    load_train_pictures,
    zscore_session,
)
from stn_v5 import (
    DifferentiableGabor,
    load_v5_v1_checkpoint,
    predict_stn_tta,
    wait_for_free_vram,
    warp_raw_bicubic,
)

OUT_DIR = Path("/data/siclink/work/prod_v8/diag")


def extract_custom_rep(d: dict, n_units: int, rep_name: str) -> Tuple[np.ndarray, np.ndarray]:
    if rep_name == "rc12":
        ev = _raised_cos_per_trial(d, n_units, np.linspace(38.0, 245.0, 12), 24.0)
    elif rep_name == "rc16":
        ev = _raised_cos_per_trial(d, n_units, np.linspace(38.0, 245.0, 16), 18.0)
    elif rep_name == "rc20":
        ev = _raised_cos_per_trial(d, n_units, np.linspace(38.0, 245.0, 20), 15.0)
    elif rep_name == "rc24":
        ev = _raised_cos_per_trial(d, n_units, np.linspace(38.0, 245.0, 24), 12.0)
    elif rep_name == "rc32":
        ev = _raised_cos_per_trial(d, n_units, np.linspace(38.0, 245.0, 32), 9.0)
    elif rep_name == "bin43_5ms":
        ev = _bin_per_trial(d, n_units, np.linspace(35.0, 250.0, 44))
    elif rep_name == "bin50_5ms":
        ev = _bin_per_trial(d, n_units, np.linspace(0.0, 250.0, 51))
    else:
        raise ValueError(rep_name)
    pre = _bin_per_trial(d, n_units, [0.0, 18.0, 35.0])
    ev = np.sqrt(ev + 0.375).astype(np.float32)
    pre = np.sqrt(pre + 0.375).astype(np.float32)
    return ev, pre


def load_mouse_custom_train(mouse: str, rep_name: str) -> Tuple[np.ndarray, np.ndarray, int]:
    cat = load_catalog()
    blocks = sorted(
        [b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == mouse],
        key=lambda x: x["session"],
    )
    U = blocks[0]["n_units"]
    ev_sess, pre_sess = [], []
    for b in blocks:
        d = load_npz(b["path"])
        ev, pre = extract_custom_rep(d, U, rep_name)
        B = ev.shape[-1]
        arr_ev = np.zeros((N_CHARS_TRAIN, 4, U, B), dtype=np.float32)
        arr_pre = np.zeros((N_CHARS_TRAIN, 4, U, 2), dtype=np.float32)
        cnt = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
        for i, c in enumerate(d["target"]):
            r = cnt[c]
            arr_ev[c, r] = ev[i]
            arr_pre[c, r] = pre[i]
            cnt[c] += 1
        assert np.all(cnt == 4)
        ev_sess.append(arr_ev)
        pre_sess.append(arr_pre)
    return np.stack(ev_sess, axis=0), np.stack(pre_sess, axis=0), U


def autocorr_lags(x: np.ndarray, max_lag: int = 10) -> List[float]:
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    v = float(np.dot(x, x))
    if v < 1e-12:
        return [0.0] * max_lag
    out = []
    for lag in range(1, max_lag + 1):
        out.append(round(float(np.dot(x[:-lag], x[lag:]) / v), 5))
    return out


def part0_catalog_and_layout() -> dict:
    print("=" * 110)
    print("PART 0: RAW DATASET WINDOW, SPIKE BOUNDS & TRIAL-ORDER / REPEAT LAYOUT FORENSICS")
    print("=" * 110, flush=True)
    cat = load_catalog()
    rec = {"window_ms": cat["window_ms"], "stimulus_ms": cat["stimulus_ms"], "sample_rate_hz": cat["sample_rate_hz"], "blocks": {}}
    max_ms_all = 0.0
    min_ms_all = 1e9
    for b in cat["blocks"]:
        d = load_npz(b["path"])
        sp = d["spike_samples"]
        ms_min = float(sp.min()) / 30.0
        ms_max = float(sp.max()) / 30.0
        max_ms_all = max(max_ms_all, ms_max)
        min_ms_all = min(min_ms_all, ms_min)
        info = {
            "n_units": b["n_units"],
            "n_samples": b["n_samples"],
            "n_trials": int(len(d["trial_ptr"]) - 1),
            "ms_min": round(ms_min, 3),
            "ms_max": round(ms_max, 3),
            "mean_spikes_per_trial": round(float(len(sp)) / max(1, len(d["trial_ptr"]) - 1), 2),
        }
        if b["split"] == "train":
            tgt = d["target"]
            # Check if repeats are presented in 4 sequential blocks of 2748 or interleaved!
            uniq_per_q = [int(len(np.unique(tgt[q * 2748:(q + 1) * 2748]))) for q in range(4)]
            # Compute mean trial index for rep 0, 1, 2, 3
            rep_tidx = np.zeros((N_CHARS_TRAIN, 4), dtype=np.int64)
            cnt = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
            for i, c in enumerate(tgt):
                rep_tidx[c, cnt[c]] = i
                cnt[c] += 1
            info["uniq_chars_per_quarter"] = uniq_per_q
            info["rep_tidx_mean"] = [round(float(rep_tidx[:, r].mean()), 1) for r in range(4)]
            info["rep_tidx_min"] = [int(rep_tidx[:, r].min()) for r in range(4)]
            info["rep_tidx_max"] = [int(rep_tidx[:, r].max()) for r in range(4)]
            info["same_char_min_gap"] = int(np.diff(rep_tidx, axis=1).min())
        rec["blocks"][b["path"]] = info
    rec["global_ms_range"] = [round(min_ms_all, 3), round(max_ms_all, 3)]
    print(f"  Global spike time range across ALL 26 blocks: [{min_ms_all:.3f}, {max_ms_all:.3f}] ms (window_ms={cat['window_ms']})", flush=True)
    for m in ("mice1", "mice2"):
        for s in range(1, 5):
            k = f"train/{m}/session{s}.npz"
            bi = rec["blocks"][k]
            print(
                f"  [{k:28s}] uniq_per_Q={bi['uniq_chars_per_quarter']} "
                f"rep_tidx_mean={bi['rep_tidx_mean']} ranges={list(zip(bi['rep_tidx_min'], bi['rep_tidx_max']))} "
                f"min_gap={bi['same_char_min_gap']}",
                flush=True,
            )
    return rec


def _eigh_gpu_f64(mat: np.ndarray, device: str = "cuda:0") -> Tuple[np.ndarray, np.ndarray]:
    t = torch.as_tensor(mat, dtype=torch.float64, device=device)
    ev, vec = torch.linalg.eigh(t)
    ev_np = ev.cpu().numpy()
    vec_np = vec.cpu().numpy()
    del t, ev, vec
    torch.cuda.empty_cache()
    return ev_np, vec_np


def eval_temporal_basis_unbiased(
    ev_all: np.ndarray,
    pre_all: np.ndarray,
    alphas: Tuple[float, ...] = (0.45, 0.70),
    device: str = "cuda:0",
) -> dict:
    """Strictly OOS split-char (1374/1374) unbiased whitened Fisher SNR, MI, per-unit temporal ceiling, and decoding."""
    S, N, R, U, B = ev_all.shape
    D = U * B
    rng = np.random.default_rng(202608)
    perm_c = rng.permutation(N)
    half_A = np.sort(perm_c[:N // 2])
    half_B = np.sort(perm_c[N // 2:])

    Y_sess = []
    for s in range(S):
        ev_z, _, _ = zscore_session(ev_all[s])
        pre_z, _, _ = zscore_session(pre_all[s])
        ev_A_res = (ev_z[half_A] - ev_z[half_A].mean(axis=1, keepdims=True)).reshape(-1, U, B)
        pre_A_flat = pre_z[half_A].reshape(-1, U, 2)
        ev_all_c = fit_apply_causal_pre_cond(
            ev_A_res, pre_A_flat, ev_z.reshape(-1, U, B), pre_z.reshape(-1, U, 2), n_pop_pcs=8, ridge=200.0
        ).reshape(N, R, U, B)
        Y_s, _, _ = zscore_session(ev_all_c)
        Y_sess.append(Y_s.astype(np.float32))  # (N, 4, U, B)

    # 0) Per-unit temporal Fisher SNR / MI (B x B exact cov on 4122 trials: B/N <= 0.012, ZERO D-estimation confound!)
    unit_snr1_l, unit_mi1_l, unit_mi4_l = [], [], []
    for s in range(S):
        YA_u = Y_sess[s][half_A].astype(np.float64)  # (N_A, 4, U, B)
        YB_u = Y_sess[s][half_B].astype(np.float64)
        tot_snr1, tot_mi1, tot_mi4 = 0.0, 0.0, 0.0
        for u in range(U):
            ya = YA_u[:, :, u, :]  # (N_A, 4, B)
            yb = YB_u[:, :, u, :]
            ra = (ya - ya.mean(1, keepdims=True)).reshape(-1, B)
            sn = (ra.T @ ra) / float(len(half_A) * (R - 1))
            sn = 0.95 * sn + 0.05 * np.diag(np.diag(sn))
            ev_n, vec_n = np.linalg.eigh(sn)
            isq = (vec_n * (1.0 / np.sqrt(np.maximum(ev_n, 1e-6)))[None, :]) @ vec_n.T
            za01 = ya[:, :2].mean(1) @ isq; za01 -= za01.mean(0, keepdims=True)
            za23 = ya[:, 2:].mean(1) @ isq; za23 -= za23.mean(0, keepdims=True)
            csig = 0.5 * ((za01.T @ za23) + (za23.T @ za01)) / float(len(half_A))
            ea, ua = np.linalg.eigh(csig)
            wu = isq @ ua[:, np.argsort(ea)[::-1]]  # (B, B)
            zb = (yb.reshape(-1, B) @ wu).reshape(len(half_B), R, B)
            z01 = zb[:, :2].mean(1); z01 -= z01.mean(0, keepdims=True)
            z23 = zb[:, 2:].mean(1); z23 -= z23.mean(0, keepdims=True)
            prod = z01 * z23
            lam = prod.mean(0)
            se = prod.std(0) / np.sqrt(float(len(half_B)))
            vw = np.maximum(((zb - zb.mean(1, keepdims=True)) ** 2).mean((0, 1)) * (4.0 / 3.0), 1e-8)
            msk = lam > (2.5 * se)
            s1 = np.maximum(lam, 0.0) / vw
            tot_snr1 += float(s1[msk].sum())
            tot_mi1 += float(0.5 * np.sum(np.log2(1.0 + s1[msk])))
            tot_mi4 += float(0.5 * np.sum(np.log2(1.0 + 4.0 * s1[msk])))
        unit_snr1_l.append(tot_snr1); unit_mi1_l.append(tot_mi1); unit_mi4_l.append(tot_mi4)

    res_out = {
        "D": D,
        "B": B,
        "unit_exact_snr1": round(float(np.mean(unit_snr1_l)), 3),
        "unit_exact_mi1_bits": round(float(np.mean(unit_mi1_l)), 3),
        "unit_exact_mi4_bits": round(float(np.mean(unit_mi4_l)), 3),
        "by_alpha": {},
    }

    # 1) Full cross-unit whitened eigenspectrum + empirical same-day & cross-day decoding across alphas
    for alpha in alphas:
        snr1_tot_l, snr1_top20_l, snr1_top100_l = [], [], []
        mi1_sig_l, mi4_sig_l, n_sig_l = [], [], []
        same_day_t1_l, same_day_mi_l = [], []

        for s in range(S):
            Y = Y_sess[s].reshape(N, R, D)
            YA = Y[half_A].astype(np.float64)
            YB = Y[half_B].astype(np.float64)

            resA = (YA - YA.mean(axis=1, keepdims=True)).reshape(-1, D)
            dofA = len(half_A) * (R - 1)
            Sn_A = (resA.T @ resA) / float(dofA)
            d_var = np.diag(Sn_A).copy()
            Sn_reg = (1.0 - alpha) * Sn_A + alpha * np.diag(d_var)
            ev_n, vec_n = _eigh_gpu_f64(Sn_reg, device=device)
            isq_t = (torch.as_tensor(vec_n, dtype=torch.float64, device=device) * torch.as_tensor(1.0 / np.sqrt(np.maximum(ev_n, 1e-6)), dtype=torch.float64, device=device)[None, :]) @ torch.as_tensor(vec_n.T, dtype=torch.float64, device=device)

            ZA_01 = torch.as_tensor(YA[:, :2].mean(1), dtype=torch.float64, device=device) @ isq_t
            ZA_23 = torch.as_tensor(YA[:, 2:].mean(1), dtype=torch.float64, device=device) @ isq_t
            ZA_01 -= ZA_01.mean(dim=0, keepdim=True)
            ZA_23 -= ZA_23.mean(dim=0, keepdim=True)
            C_sig_A = 0.5 * ((ZA_01.T @ ZA_23) + (ZA_23.T @ ZA_01)) / float(len(half_A))
            eig_A_t, U_A_t = torch.linalg.eigh(C_sig_A)
            order_t = torch.argsort(eig_A_t, descending=True)
            W_A_t = isq_t @ U_A_t[:, order_t]  # (D, D) GPU float64
            eig_sorted = eig_A_t[order_t].cpu().numpy()

            # Fast GPU matmul for Half B (100x faster than CPU np.einsum!)
            YB_t = torch.as_tensor(YB.reshape(-1, D), dtype=torch.float64, device=device)
            ZB_4 = (YB_t @ W_A_t).reshape(len(half_B), R, D)
            ZB_01 = ZB_4[:, :2].mean(dim=1)
            ZB_23 = ZB_4[:, 2:].mean(dim=1)
            ZB_01_c = ZB_01 - ZB_01.mean(dim=0, keepdim=True)
            ZB_23_c = ZB_23 - ZB_23.mean(dim=0, keepdim=True)
            prod_B = (ZB_01_c * ZB_23_c).cpu().numpy()
            lam_oos = prod_B.mean(0)
            se_oos = prod_B.std(0) / np.sqrt(float(len(half_B)))
            var_w_B = (((ZB_4 - ZB_4.mean(dim=1, keepdim=True)) ** 2).mean(dim=(0, 1)) * (4.0 / 3.0)).cpu().numpy()
            var_w_B = np.maximum(var_w_B, 1e-8)

            sig_mask = lam_oos > (2.5 * se_oos)
            snr1 = np.maximum(lam_oos, 0.0) / var_w_B
            n_sig_l.append(int(sig_mask.sum()))
            snr1_tot_l.append(float(snr1[sig_mask].sum()))
            snr1_top20_l.append(float(snr1[:min(20, D)].sum()))
            snr1_top100_l.append(float(snr1[:min(100, D)].sum()))
            mi1_sig_l.append(float(0.5 * np.sum(np.log2(1.0 + snr1[sig_mask]))))
            mi4_sig_l.append(float(0.5 * np.sum(np.log2(1.0 + 4.0 * snr1[sig_mask]))))

            # Direct empirical same-day 1-trial decoding on Half B (r0..2 -> r3) using top-K shrinkage / EB
            lam_pos = np.maximum(eig_sorted, 0.0)
            w_eb = (lam_pos / (lam_pos + 1.0 / 3.0)).astype(np.float32)
            prec_eff = (1.0 / (1.0 + (1.0 / 3.0) * w_eb)).astype(np.float32)
            Zt_t = ZB_4[:, :3].mean(dim=1).float() * torch.as_tensor(w_eb, device=device)[None, :]
            Zq_t = ZB_4[:, 3].float()
            pe_t = torch.as_tensor(prec_eff, device=device)
            q_norm = ((Zq_t ** 2) * pe_t[None]).sum(dim=1, keepdim=True)
            t_norm = ((Zt_t ** 2) * pe_t[None]).sum(dim=1)[None]
            ll = -0.5 * (q_norm + t_norm - 2.0 * (Zq_t * pe_t[None]) @ Zt_t.T)
            gt = torch.arange(len(half_B), device=device)
            top1 = float((ll.argmax(dim=1) == gt).float().mean().item()) * 100.0
            ll_c = ll - ll.mean(dim=1, keepdim=True)
            gt_v = ll_c[gt, gt]
            best_nll = min(
                float((torch.logsumexp(ll_c / float(t), dim=1) - gt_v / float(t)).mean().item())
                for t in np.geomspace(0.2, 128.0, 60)
            )
            mi_emp = float((np.log(float(len(half_B))) - best_nll) / np.log(2.0))
            same_day_t1_l.append(top1)
            same_day_mi_l.append(mi_emp)
            del isq_t, ZA_01, ZA_23, C_sig_A, eig_A_t, U_A_t, W_A_t, YB_t, ZB_4, Zt_t, Zq_t, ll, ll_c
            torch.cuda.empty_cache()

        # Cross-day 4-trial empirical template decoding (s1..s3 -> s4)
        Y_tr_x, Y_val_x = preprocess_train_and_test_cross_day(
            [ev_all[0], ev_all[1], ev_all[2]], [pre_all[0], pre_all[1], pre_all[2]], ev_all[3], pre_all[3]
        )
        Y_tr_f = [y.reshape(N, 4, D) for y in Y_tr_x]
        Y_val_f = Y_val_x.reshape(N, 4, D)
        res_x = np.concatenate([(y - y.mean(1, keepdims=True)).reshape(-1, D) for y in Y_tr_f], axis=0).astype(np.float64)
        Sn_x = (res_x.T @ res_x) / float(3 * N * 3)
        Sn_xr = (1.0 - alpha) * Sn_x + alpha * np.diag(np.diag(Sn_x))
        ev_x, vec_x = _eigh_gpu_f64(Sn_xr, device=device)
        W_x_t = ((torch.as_tensor(vec_x, dtype=torch.float64, device=device) * torch.as_tensor(1.0 / np.sqrt(np.maximum(ev_x, 1e-6)), dtype=torch.float64, device=device)[None, :]) @ torch.as_tensor(vec_x.T, dtype=torch.float64, device=device)).float()
        Zt_x = torch.as_tensor(np.mean([y.mean(1) for y in Y_tr_f], axis=0), dtype=torch.float32, device=device) @ W_x_t
        Zq_x = torch.as_tensor(Y_val_f.mean(1), dtype=torch.float32, device=device) @ W_x_t
        ll_x = -0.5 * ((Zq_x ** 2).sum(1, keepdim=True) + (Zt_x ** 2).sum(1)[None] - 2.0 * (Zq_x @ Zt_x.T))
        gt_x = torch.arange(N, device=device)
        xday_t1 = float((ll_x.argmax(1) == gt_x).float().mean().item()) * 100.0
        ll_xc = ll_x - ll_x.mean(1, keepdim=True)
        gt_xv = ll_xc[gt_x, gt_x]
        best_nll_x = min(
            float((torch.logsumexp(ll_xc / float(t), dim=1) - gt_xv / float(t)).mean().item())
            for t in np.geomspace(0.2, 128.0, 60)
        )
        xday_mi = float((np.log(float(N)) - best_nll_x) / np.log(2.0))
        del W_x_t, Zt_x, Zq_x, ll_x, ll_xc
        torch.cuda.empty_cache()

        res_out["by_alpha"][f"{alpha:.2f}"] = {
            "n_sig_modes": round(float(np.mean(n_sig_l)), 1),
            "fisher_snr1_sig": round(float(np.mean(snr1_tot_l)), 3),
            "fisher_snr1_top20": round(float(np.mean(snr1_top20_l)), 3),
            "fisher_snr1_top100": round(float(np.mean(snr1_top100_l)), 3),
            "mi1_sig_bits": round(float(np.mean(mi1_sig_l)), 3),
            "mi4_sig_bits": round(float(np.mean(mi4_sig_l)), 3),
            "sameday_1tr_top1": round(float(np.mean(same_day_t1_l)), 2),
            "sameday_1tr_mi": round(float(np.mean(same_day_mi_l)), 3),
            "xday_s4_4tr_top1": round(xday_t1, 2),
            "xday_s4_4tr_mi": round(xday_mi, 3),
        }
    return res_out


def part1_temporal_ceiling(device: str = "cuda:0") -> dict:
    print("\n" + "=" * 110)
    print("PART 1: FINE TEMPORAL RESOLUTION & WINDOW CEILING (rc12 vs rc16/20/24/32 vs raw 5ms)")
    print("=" * 110, flush=True)
    reps = ["rc12", "rc16", "rc20", "rc24", "rc32", "bin43_5ms", "bin50_5ms"]
    out = {}
    for mouse in ("mice1", "mice2"):
        out[mouse] = {}
        print(f"\n--- {mouse} (split-char 1374/1374 strictly OOS unbiased; per-unit B×B exact + full D×D a=0.45 & 0.70) ---", flush=True)
        base_u = None
        base_a45 = None
        base_a70 = None
        for rn in reps:
            t0 = time.time()
            ev, pre, _ = load_mouse_custom_train(mouse, rn)
            res = eval_temporal_basis_unbiased(ev, pre, alphas=(0.45, 0.70), device=device)
            if base_u is None:
                base_u = res["unit_exact_mi1_bits"]
                base_a45 = res["by_alpha"]["0.45"]["mi1_sig_bits"]
                base_a70 = res["by_alpha"]["0.70"]["mi1_sig_bits"]
            du = 100.0 * (res["unit_exact_mi1_bits"] - base_u) / max(base_u, 1e-9)
            r45 = res["by_alpha"]["0.45"]
            r70 = res["by_alpha"]["0.70"]
            d45 = 100.0 * (r45["mi1_sig_bits"] - base_a45) / max(base_a45, 1e-9)
            d70 = 100.0 * (r70["mi1_sig_bits"] - base_a70) / max(base_a70, 1e-9)
            res["d_unit_mi1_pct"] = round(du, 2)
            res["d_a45_mi1_pct"] = round(d45, 2)
            res["d_a70_mi1_pct"] = round(d70, 2)
            out[mouse][rn] = res
            print(
                f"  [{rn:10s} D={res['D']:4d}] UnitExact: SNR1={res['unit_exact_snr1']:6.3f} MI1={res['unit_exact_mi1_bits']:5.3f}b ({du:+5.2f}%) MI4={res['unit_exact_mi4_bits']:5.2f}b | "
                f"a45: nSig={r45['n_sig_modes']:4.1f} MI1={r45['mi1_sig_bits']:5.3f}b ({d45:+5.2f}%) 1tr={r45['sameday_1tr_mi']:5.3f}b xday={r45['xday_s4_4tr_mi']:5.3f}b | "
                f"a70: nSig={r70['n_sig_modes']:4.1f} MI1={r70['mi1_sig_bits']:5.3f}b ({d70:+5.2f}%) 1tr={r70['sameday_1tr_mi']:5.3f}b xday={r70['xday_s4_4tr_mi']:5.3f}b ({time.time()-t0:.1f}s)",
                flush=True,
            )
    return out


@torch.no_grad()
def compute_trial_gaze_posteriors(
    mouse: str,
    raw_1ch: np.ndarray,
    gmod: DifferentiableGabor,
    device: str = "cuda:0",
) -> dict:
    """Decode per-trial gaze-shift posterior delta_hat_t = (dy_t, dx_t) using A1_v6_eocf 49-shift grid on:
      - train s1..s4 (chronological trial order 0..10991 + rep 0..3 breakdown + quartile breakdown)
      - test/task2 session5 (sample order 0..2747 & repeat 0..3 using cached v6.1 MAP char!)
      - test/task3 s1..s4 (sample order 0..2747 using cached v6.1 MAP char!)
    """
    a1_dir = PROD_V6_DIR / mouse / "A1_v6_eocf"
    ms = [load_v5_v1_checkpoint(a1_dir / f"full_seed_{sd}.pt", device=device)[0] for sd in range(2)]
    # Load learned train shifts from seed 0
    _, tr_sh = load_v5_v1_checkpoint(a1_dir / "full_seed_0.pt", device="cpu")
    from prod_common import load_scorer
    sc_t3, _ = load_scorer(a1_dir / "calib_t3.npz")
    W_t = torch.as_tensor(sc_t3.W, dtype=torch.float32, device=device)  # (D, D)

    # Precompute 49-shift whitened templates for canonical (0,0) center (for train sess s, center around tr_sh[s])
    def build_49_templates(center_dy: float, center_dx: float, sess_idx: int | None) -> torch.Tensor:
        # Returns (49, 2748, D) whitened on CPU/GPU -> keep on CPU FP16 (~280 MB for mice1)
        out_w = np.empty((49, N_CHARS_TRAIN, sc_t3.W.shape[1]), dtype=np.float16)
        for si, (oy, ox) in enumerate(GRID_49_3PX):
            p = predict_stn_tta(ms, raw_1ch, gmod, center_dy + oy, center_dx + ox, sess_idx=sess_idx, tta=False, is_pyramid=False, device=device)
            pw = (torch.as_tensor(p, device=device) @ W_t).half().cpu().numpy()
            out_w[si] = pw
        return torch.as_tensor(out_w, dtype=torch.float16)

    coords = np.asarray(GRID_49_3PX, dtype=np.float64)  # (49, 2)
    coords_t = torch.as_tensor(coords, dtype=torch.float32, device=device)
    res_gaze = {"train": {}, "test_task2": {}, "test_task3": {}}

    def decode_shifts_for_trials(Y_w: np.ndarray, char_ids: np.ndarray, tpl_49_cpu: torch.Tensor, temp: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """For each trial i with known/MAP char_ids[i], score all 49 shifts -> posterior mean (dy_i, dx_i) and MAP (dy, dx)."""
        Nt = len(char_ids)
        dy_hat = np.empty(Nt, dtype=np.float32)
        dx_hat = np.empty(Nt, dtype=np.float32)
        # Compute per-mode inv variance from trials themselves (robust)
        prec = 1.0 / np.maximum(np.var(Y_w, axis=0), 0.25)
        prec_t = torch.as_tensor(prec, dtype=torch.float32, device=device)
        # Score in batches of 512 trials
        tpl_gpu = tpl_49_cpu.to(device)  # (49, 2748, D) fp16 (~0.4 GB)
        bs = 256
        for st in range(0, Nt, bs):
            en = min(Nt, st + bs)
            yb = torch.as_tensor(Y_w[st:en], dtype=torch.float32, device=device)  # (b, D)
            cb = torch.as_tensor(char_ids[st:en], dtype=torch.long, device=device)
            tb = tpl_gpu[:, cb, :].float()  # (49, b, D)
            diff = yb[None, :, :] - tb  # (49, b, D)
            ll49 = -0.5 * (diff.square() * prec_t[None, None, :]).sum(dim=2).T  # (b, 49)
            # Softmax with mild temperature scaled by 1/sqrt(D) or exact 1.0
            # Note: since W whitens single-trial noise to var ~1, exact Bayesian posterior uses temp=1.0 (or 2.0 for robustness)
            p49 = torch.softmax((ll49 - ll49.max(dim=1, keepdim=True).values) / float(temp), dim=1)
            mu_sh = p49 @ coords_t  # (b, 2)
            dy_hat[st:en] = mu_sh[:, 0].cpu().numpy()
            dx_hat[st:en] = mu_sh[:, 1].cpu().numpy()
        del tpl_gpu
        torch.cuda.empty_cache()
        return dy_hat, dx_hat

    # A) Train sessions s1..s4 (chronological trial order 0..10991)
    cat = load_catalog()
    tr_blocks = sorted([b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == mouse], key=lambda x: x["session"])
    for s_idx, b in enumerate(tr_blocks):
        d = load_npz(b["path"])
        U = b["n_units"]
        ev, pre = extract_custom_rep(d, U, "rc12")
        ev_z, _, _ = zscore_session(ev)
        D = U * 12
        Y_w = (ev_z.reshape(len(ev_z), D) @ sc_t3.W).astype(np.float32)
        tgt = d["target"]
        cy, cx = float(tr_sh[s_idx, 0]), float(tr_sh[s_idx, 1])
        tpl = build_49_templates(cy, cx, sess_idx=s_idx)
        dy_h, dx_h = decode_shifts_for_trials(Y_w, tgt, tpl, temp=2.0)
        del tpl

        # Track rep index per trial
        rep_idx = np.zeros(len(tgt), dtype=np.int32)
        cnt = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
        for i, c in enumerate(tgt):
            rep_idx[i] = cnt[c]
            cnt[c] += 1

        res_gaze["train"][f"s{s_idx+1}"] = {
            "base_shift": [round(cy, 2), round(cx, 2)],
            "dy_ac1_10": autocorr_lags(dy_h, 10),
            "dx_ac1_10": autocorr_lags(dx_h, 10),
            "dy_by_rep": [round(float(dy_h[rep_idx == r].mean()), 4) for r in range(4)],
            "dx_by_rep": [round(float(dx_h[rep_idx == r].mean()), 4) for r in range(4)],
            "dy_by_quarter": [round(float(dy_h[q * 2748:(q + 1) * 2748].mean()), 4) for q in range(4)],
            "dx_by_quarter": [round(float(dx_h[q * 2748:(q + 1) * 2748].mean()), 4) for q in range(4)],
            "dy_std": round(float(dy_h.std()), 4),
            "dx_std": round(float(dx_h.std()), 4),
        }

    # B) Test Task 2 (session5, 2748 samples x 4 repeats) using cached v6.1 MAP chars!
    t2_block = [b for b in cat["blocks"] if b["split"] == "test" and b["task"] == "task2" and b["mouse"] == mouse][0]
    d2 = load_npz(t2_block["path"])
    U = t2_block["n_units"]
    ev2, _ = extract_custom_rep(d2, U, "rc12")
    ev2_z, _, _ = zscore_session(ev2)
    P_t2 = np.load(PROD_V6_DIR / "v6_1_fixed" / f"t2_v6_P_final_{mouse}.npy")
    map_c2 = P_t2.argmax(axis=1)  # (2748,)
    maxp2 = P_t2.max(axis=1)
    # Use high-confidence subset (maxP > 0.5) AND all samples
    hc_mask = maxp2 > 0.5
    s5_sh = (1.5, 0.0) if mouse == "mice1" else (2.0, -0.5)
    tpl_s5 = build_49_templates(s5_sh[0], s5_sh[1], sess_idx=None)
    Y2_w = (ev2_z.reshape(N_CHARS_TRAIN * 4, U * 12) @ sc_t3.W).astype(np.float32)
    c2_rep = np.repeat(map_c2, 4)
    dy2, dx2 = decode_shifts_for_trials(Y2_w, c2_rep, tpl_s5, temp=2.0)
    del tpl_s5
    dy2_4 = dy2.reshape(N_CHARS_TRAIN, 4)
    dx2_4 = dx2.reshape(N_CHARS_TRAIN, 4)
    res_gaze["test_task2"] = {
        "n_hc_gt05": int(hc_mask.sum()),
        "dy_by_rep_all": [round(float(dy2_4[:, r].mean()), 4) for r in range(4)],
        "dx_by_rep_all": [round(float(dx2_4[:, r].mean()), 4) for r in range(4)],
        "dy_by_rep_hc": [round(float(dy2_4[hc_mask, r].mean()), 4) for r in range(4)] if hc_mask.any() else [],
        "dx_by_rep_hc": [round(float(dx2_4[hc_mask, r].mean()), 4) for r in range(4)] if hc_mask.any() else [],
        "dy_rep0_ac1_5": autocorr_lags(dy2_4[:, 0], 5),
        "dx_rep0_ac1_5": autocorr_lags(dx2_4[:, 0], 5),
        "dy_sample_mean_ac1_5": autocorr_lags(dy2_4.mean(1), 5),
        "dx_sample_mean_ac1_5": autocorr_lags(dx2_4.mean(1), 5),
        "dy_rep_corr_mat": np.round(np.corrcoef(dy2_4[hc_mask].T), 4).tolist() if hc_mask.sum() > 20 else [],
        "dx_rep_corr_mat": np.round(np.corrcoef(dx2_4[hc_mask].T), 4).tolist() if hc_mask.sum() > 20 else [],
    }

    # C) Test Task 3 (s1..s4, 2748 samples x 1 trial) using cached v6.1 MAP chars!
    t3_blocks = sorted([b for b in cat["blocks"] if b["split"] == "test" and b["task"] == "task3" and b["mouse"] == mouse], key=lambda x: x["session"])
    for s_idx, b in enumerate(t3_blocks):
        d3 = load_npz(b["path"])
        ev3, _ = extract_custom_rep(d3, U, "rc12")
        ev3_z, _, _ = zscore_session(ev3)
        ll3 = np.load(PROD_V6_DIR / "v6_1_fixed" / f"t3_v6_ll_ens_{mouse}_s{s_idx+1}.npy")
        map_c3 = ll3.argmax(axis=1)
        cy, cx = float(tr_sh[s_idx, 0]), float(tr_sh[s_idx, 1])
        tpl3 = build_49_templates(cy, cx, sess_idx=s_idx)
        Y3_w = (ev3_z.reshape(N_CHARS_TRAIN, U * 12) @ sc_t3.W).astype(np.float32)
        dy3, dx3 = decode_shifts_for_trials(Y3_w, map_c3, tpl3, temp=2.0)
        del tpl3
        res_gaze["test_task3"][f"s{s_idx+1}"] = {
            "dy_ac1_5": autocorr_lags(dy3, 5),
            "dx_ac1_5": autocorr_lags(dx3, 5),
            "dy_by_quarter": [round(float(dy3[q * 687:(q + 1) * 687].mean()), 4) for q in range(4)],
            "dx_by_quarter": [round(float(dx3[q * 687:(q + 1) * 687].mean()), 4) for q in range(4)],
        }

    for m in ms:
        del m
    torch.cuda.empty_cache()
    return res_gaze


def part2_order_and_repeat_drift(device: str = "cuda:0") -> dict:
    print("\n" + "=" * 110)
    print("PART 2: TRIAL-ORDER AUTOCORRELATION & WITHIN-SESSION REPEAT DRIFT (train + test/task1,2,3)")
    print("=" * 110, flush=True)
    cat = load_catalog()
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    gmod = DifferentiableGabor(2).to(device)
    out = {}

    for mouse in ("mice1", "mice2"):
        out[mouse] = {"train": {}, "test_task1": {}, "test_task2": {}, "test_task3": {}}
        print(f"\n--- {mouse} Rate, Residual-PC & Repeat-Block Drift ---", flush=True)

        # 1) Train s1..s4
        tr_blocks = sorted([b for b in cat["blocks"] if b["split"] == "train" and b["mouse"] == mouse], key=lambda x: x["session"])
        for s_idx, b in enumerate(tr_blocks):
            d = load_npz(b["path"])
            U = b["n_units"]
            ev = _bin_per_trial(d, U, [35.0, 250.0])[:, :, 0]  # (10992, U) raw evoked spike counts
            pre = _bin_per_trial(d, U, [0.0, 35.0])[:, :, 0]   # (10992, U) raw pre spike counts
            tgt = d["target"]
            rep_idx = np.zeros(len(tgt), dtype=np.int32)
            cnt = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
            for i, c in enumerate(tgt):
                rep_idx[i] = cnt[c]
                cnt[c] += 1
            # Character-mean residual matrix (10992, U)
            char_mu = np.zeros((N_CHARS_TRAIN, U), dtype=np.float64)
            for c in range(N_CHARS_TRAIN):
                char_mu[c] = ev[tgt == c].mean(0)
            res_u = ev - char_mu[tgt]
            # Top 3 residual PCs via SVD
            _, _, vt = np.linalg.svd(res_u - res_u.mean(0), full_matrices=False)
            pcs = (res_u - res_u.mean(0)) @ vt[:3].T  # (10992, 3)

            pop_ev = ev.mean(1)
            pop_pre = pre.mean(1)
            # Repeat-block drift: mean pop rate per rep, per-unit F-ratio across 4 repeats, cross-rep corr
            rep_ev_mu = [round(float(pop_ev[rep_idx == r].mean()), 4) for r in range(4)]
            rep_pre_mu = [round(float(pop_pre[rep_idx == r].mean()), 4) for r in range(4)]
            q_ev_mu = [round(float(pop_ev[q * 2748:(q + 1) * 2748].mean()), 4) for q in range(4)]

            # Unit-level ANOVA F-stat across 4 repeats (on character-subtracted residuals!)
            # F = (MSB / MSW); under H0 (no repeat drift), E[F] = 1.0!
            u_rep_mu = np.stack([res_u[rep_idx == r].mean(0) for r in range(4)], axis=0)  # (4, U)
            msb = (N_CHARS_TRAIN / 3.0) * (u_rep_mu ** 2).sum(0)
            msw = (res_u ** 2).mean(0)
            f_stats = msb / np.maximum(msw, 1e-8)

            # Pairwise cross-repeat signal correlation (char x U)
            arr_4 = np.zeros((N_CHARS_TRAIN, 4, U), dtype=np.float64)
            for i, c in enumerate(tgt):
                arr_4[c, rep_idx[i]] = ev[i]
            arr_4c = arr_4 - arr_4.mean(0, keepdims=True)
            rep_corr = np.zeros((4, 4))
            for r1 in range(4):
                for r2 in range(4):
                    a, bb = arr_4c[:, r1].ravel(), arr_4c[:, r2].ravel()
                    rep_corr[r1, r2] = float(np.dot(a, bb) / (np.linalg.norm(a) * np.linalg.norm(bb) + 1e-12))

            rec_s = {
                "pop_ev_ac1_10": autocorr_lags(pop_ev, 10),
                "pop_pre_ac1_10": autocorr_lags(pop_pre, 10),
                "pc1_res_ac1_10": autocorr_lags(pcs[:, 0], 10),
                "pc2_res_ac1_5": autocorr_lags(pcs[:, 1], 5),
                "pc3_res_ac1_5": autocorr_lags(pcs[:, 2], 5),
                "rep_ev_mu": rep_ev_mu,
                "rep_pre_mu": rep_pre_mu,
                "q_ev_mu": q_ev_mu,
                "unit_rep_F_median": round(float(np.median(f_stats)), 2),
                "unit_rep_F_max": round(float(np.max(f_stats)), 2),
                "frac_units_F_gt_5": round(float((f_stats > 5.0).mean()), 3),
                "rep_corr_offdiag": [round(float(rep_corr[0, 1]), 4), round(float(rep_corr[0, 2]), 4), round(float(rep_corr[0, 3]), 4), round(float(rep_corr[2, 3]), 4)],
            }
            out[mouse]["train"][f"s{s_idx+1}"] = rec_s
            print(
                f"  [train s{s_idx+1}] pop_ev_ac1..3={rec_s['pop_ev_ac1_10'][:3]} pc1_ac1..3={rec_s['pc1_res_ac1_10'][:3]} | "
                f"rep_mu={rep_ev_mu} | F_med={rec_s['unit_rep_F_median']:.2f} F_max={rec_s['unit_rep_F_max']:.1f} (F>5:{rec_s['frac_units_F_gt_5']:.2f}) | "
                f"r(01,02,03,23)={rec_s['rep_corr_offdiag']}",
                flush=True,
            )

        # 2) Test Task 2 (session5)
        b2 = [b for b in cat["blocks"] if b["split"] == "test" and b["task"] == "task2" and b["mouse"] == mouse][0]
        d2 = load_npz(b2["path"])
        U = b2["n_units"]
        ev2 = _bin_per_trial(d2, U, [35.0, 250.0])[:, :, 0].reshape(N_CHARS_TRAIN, 4, U)
        pre2 = _bin_per_trial(d2, U, [0.0, 35.0])[:, :, 0].reshape(N_CHARS_TRAIN, 4, U)
        res2 = (ev2 - ev2.mean(1, keepdims=True)).reshape(-1, U)
        _, _, vt2 = np.linalg.svd(res2 - res2.mean(0), full_matrices=False)
        pcs2 = (res2 - res2.mean(0)) @ vt2[:3].T
        u_rep_mu2 = (ev2 - ev2.mean(1, keepdims=True)).mean(0)  # (4, U)
        f2 = ((N_CHARS_TRAIN / 3.0) * (u_rep_mu2 ** 2).sum(0)) / np.maximum((res2 ** 2).mean(0), 1e-8)
        ev2c = ev2 - ev2.mean(0, keepdims=True)
        rc2 = []
        for (r1, r2) in ((0, 1), (0, 2), (0, 3), (2, 3)):
            a, bb = ev2c[:, r1].ravel(), ev2c[:, r2].ravel()
            rc2.append(round(float(np.dot(a, bb) / (np.linalg.norm(a) * np.linalg.norm(bb) + 1e-12)), 4))
        t2_rec = {
            "sample_mean_ev_ac1_10": autocorr_lags(ev2.mean((1, 2)), 10),
            "sample_mean_pre_ac1_5": autocorr_lags(pre2.mean((1, 2)), 5),
            "flat_trial_ev_ac1_6": autocorr_lags(ev2.mean(2).ravel(), 6),
            "pc1_res_rep0_ac1_5": autocorr_lags(pcs2.reshape(N_CHARS_TRAIN, 4, 3)[:, 0, 0], 5),
            "rep_ev_mu": [round(float(ev2[:, r].mean()), 4) for r in range(4)],
            "rep_pre_mu": [round(float(pre2[:, r].mean()), 4) for r in range(4)],
            "unit_rep_F_median": round(float(np.median(f2)), 2),
            "unit_rep_F_max": round(float(np.max(f2)), 2),
            "frac_units_F_gt_5": round(float((f2 > 5.0).mean()), 3),
            "rep_corr_01_02_03_23": rc2,
        }
        out[mouse]["test_task2"] = t2_rec
        print(
            f"  [test T2 s5] samp_ac1..3={t2_rec['sample_mean_ev_ac1_10'][:3]} flat_ac1..4={t2_rec['flat_trial_ev_ac1_6'][:4]} | "
            f"rep_mu={t2_rec['rep_ev_mu']} | F_med={t2_rec['unit_rep_F_median']:.2f} F_max={t2_rec['unit_rep_F_max']:.1f} (F>5:{t2_rec['frac_units_F_gt_5']:.2f}) | "
            f"r(01,02,03,23)={rc2}",
            flush=True,
        )

        # 3) Test Task 1 (s1..s4, 340 samples x 20 trials)
        t1_blocks = sorted([b for b in cat["blocks"] if b["split"] == "test" and b["task"] == "task1" and b["mouse"] == mouse], key=lambda x: x["session"])
        for s_idx, b in enumerate(t1_blocks):
            d1 = load_npz(b["path"])
            ev1 = _bin_per_trial(d1, U, [35.0, 250.0])[:, :, 0].reshape(340, 20, U)
            res1 = ev1 - ev1.mean(1, keepdims=True)
            u_rep1 = res1.mean(0)  # (20, U)
            f1 = ((340.0 / 19.0) * (u_rep1 ** 2).sum(0)) / np.maximum((res1 ** 2).mean((0, 1)), 1e-8)
            out[mouse]["test_task1"][f"s{s_idx+1}"] = {
                "sample_mean_ev_ac1_5": autocorr_lags(ev1.mean((1, 2)), 5),
                "rep_ev_mu_first4_last4": [round(float(ev1[:, r].mean()), 4) for r in (0, 1, 2, 3, 16, 17, 18, 19)],
                "unit_rep20_F_median": round(float(np.median(f1)), 2),
                "unit_rep20_F_max": round(float(np.max(f1)), 2),
            }
        print(
            f"  [test T1 s1..s4] rep20 F_med={[out[mouse]['test_task1'][f's{i}']['unit_rep20_F_median'] for i in range(1,5)]} "
            f"samp_ac1={[out[mouse]['test_task1'][f's{i}']['sample_mean_ev_ac1_5'][0] for i in range(1,5)]}",
            flush=True,
        )

        # 4) Test Task 3 (s1..s4, 2748 samples x 1 trial)
        t3_blocks = sorted([b for b in cat["blocks"] if b["split"] == "test" and b["task"] == "task3" and b["mouse"] == mouse], key=lambda x: x["session"])
        for s_idx, b in enumerate(t3_blocks):
            d3 = load_npz(b["path"])
            ev3 = _bin_per_trial(d3, U, [35.0, 250.0])[:, :, 0]
            pre3 = _bin_per_trial(d3, U, [0.0, 35.0])[:, :, 0]
            _, _, vt3 = np.linalg.svd(ev3 - ev3.mean(0), full_matrices=False)
            pc1_3 = (ev3 - ev3.mean(0)) @ vt3[0]
            out[mouse]["test_task3"][f"s{s_idx+1}"] = {
                "pop_ev_ac1_5": autocorr_lags(ev3.mean(1), 5),
                "pop_pre_ac1_5": autocorr_lags(pre3.mean(1), 5),
                "pc1_ac1_5": autocorr_lags(pc1_3, 5),
                "q_ev_mu": [round(float(ev3[q * 687:(q + 1) * 687].mean()), 4) for q in range(4)],
            }
        print(
            f"  [test T3 s1..s4] pop_ev_ac1={[out[mouse]['test_task3'][f's{i}']['pop_ev_ac1_5'][0] for i in range(1,5)]} "
            f"pc1_ac1={[out[mouse]['test_task3'][f's{i}']['pc1_ac1_5'][0] for i in range(1,5)]}",
            flush=True,
        )

        # 5) Decoded Gaze-Shift Posterior Autocorrelation & Repeat Drift!
        print(f"  --- {mouse} Decoded Per-Trial Gaze-Shift Posterior (dy_hat, dx_hat) ---", flush=True)
        gaze_res = compute_trial_gaze_posteriors(mouse, raw_1ch, gmod, device=device)
        out[mouse]["gaze"] = gaze_res
        for s in range(1, 5):
            g = gaze_res["train"][f"s{s}"]
            print(
                f"    [train s{s} base={g['base_shift']}] dy_ac1..3={g['dy_ac1_10'][:3]} dx_ac1..3={g['dx_ac1_10'][:3]} | "
                f"dy_rep={g['dy_by_rep']} dx_rep={g['dx_by_rep']} | dy_Q={g['dy_by_quarter']} dx_Q={g['dx_by_quarter']}",
                flush=True,
            )
        gt2 = gaze_res["test_task2"]
        print(
            f"    [test T2 s5 hc={gt2['n_hc_gt05']}] dy_rep_hc={gt2['dy_by_rep_hc']} dx_rep_hc={gt2['dx_by_rep_hc']} | "
            f"dy_rep_all={gt2['dy_by_rep_all']} dx_rep_all={gt2['dx_by_rep_all']} | "
            f"dy_samp_ac1..3={gt2['dy_sample_mean_ac1_5'][:3]} dx_samp_ac1..3={gt2['dx_sample_mean_ac1_5'][:3]}",
            flush=True,
        )
        for s in range(1, 5):
            g3 = gaze_res["test_task3"][f"s{s}"]
            print(
                f"    [test T3 s{s}] dy_ac1..3={g3['dy_ac1_5'][:3]} dx_ac1..3={g3['dx_ac1_5'][:3]} | "
                f"dy_Q={g3['dy_by_quarter']} dx_Q={g3['dx_by_quarter']}",
                flush=True,
            )

    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.0)

    r0 = part0_catalog_and_layout()
    r1 = part1_temporal_ceiling(device=device)
    r2 = part2_order_and_repeat_drift(device=device)

    summary = {"part0_layout": r0, "part1_temporal_ceiling": r1, "part2_order_and_repeat_drift": r2, "runtime_sec": round(time.time() - t0, 1)}
    out_path = OUT_DIR / "r8_track80_diag_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> TRACK 8.0 COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_path} <<<", flush=True)


if __name__ == "__main__":
    main()
