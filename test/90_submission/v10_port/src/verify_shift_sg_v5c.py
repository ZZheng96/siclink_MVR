"""45s Exact Test of Signal-Subspace Spectrum-Locked Cosine Sinkhorn Shift Objective (`find_day_shift_v5`) across ALL 8 Folds.

Key insight:
  Let w_d = max(b_cal[d], 0) (or sd0[d] when uncalibrated).
  Weight BOTH sides symmetrically by sqrt(w_d) so the 1,550 pure-noise eigenmodes do NOT pollute ||Yw||:
    A = Yw_c * sqrt(w_d)  -> A_hat = A / ||A||_row
    B = Pw_raw_c * sqrt(w_d) (per-mode spectrum-locked to B0) -> B_hat = B_sp / ||B_sp||_row
  Then A_hat @ B_hat.T is the EXACT signal-subspace whitened cosine similarity!
  Tested across ALL 8 v4 A1 folds on REAL + ALL 3 NULLS (proper unit-perm, adversarial unit-perm, 180-deg rotated glyphs)
  with BOTH calibrated (b_cal) and uncalibrated (sd0) modes!
"""
from __future__ import annotations

import time
import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
)
from prod_common import (
    PROD_DIR,
    apply_eb_weights,
    load_scorer,
    load_v1_checkpoint,
    preprocess_train_and_test_cross_day,
)
from session_adapt import compute_rate_sim_session_weights
from diag_shift_obj_and_gabor import DifferentiableGabor9Ch
from fix_probe2c_session_stn_v2 import predict_warped_g9_tta


@torch.inference_mode()
def sinkhorn_stats_from_cos(cos_mat: torch.Tensor, temp_cos: float = 0.03, n_iters: int = 15) -> tuple[float, float]:
    L = cos_mat / temp_cos
    lmax = L.max(dim=1, keepdim=True).values
    Ls = L - lmax
    lu = torch.zeros(Ls.shape[0], device=Ls.device, dtype=Ls.dtype)
    lv = torch.zeros(Ls.shape[1], device=Ls.device, dtype=Ls.dtype)
    for _ in range(n_iters):
        lu = -torch.logsumexp(Ls + lv[None, :], dim=1)
        lv = -torch.logsumexp(Ls + lu[:, None], dim=0)
    P = torch.exp(Ls + lu[:, None] + lv[None, :])
    P = P / P.sum(dim=1, keepdim=True).clamp_min(1e-12)
    e_cos = float((P * cos_mat).sum().item() / cos_mat.shape[0])
    fe = float((lmax.squeeze(1).mean() - lu.mean() - lv.mean()).item())
    return fe, e_cos


@torch.inference_mode()
def score_subspace_cos_sink(
    P_grid: list[np.ndarray],
    grid_shifts: list[tuple[float, float]],
    Y_m: np.ndarray,
    W: np.ndarray,
    inv_std: np.ndarray,
    b_cal: np.ndarray | None = None,
    temp_cos: float = 0.03,
    device: str = "cuda:0",
):
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    isd = torch.as_tensor(inv_std, dtype=torch.float32, device=device)

    Yw = (torch.as_tensor(Y_m, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
    Yw_c = Yw - Yw.mean(0, keepdim=True)

    Pw0 = (torch.as_tensor(P_grid[0], dtype=torch.float32, device=device) @ W_t) * isd[None, :]
    Pw0_c = Pw0 - Pw0.mean(0, keepdim=True)
    sd_raw0 = Pw0_c.std(0, keepdim=True).clamp_min(1e-6)

    if b_cal is not None:
        w_d = torch.as_tensor(np.maximum(b_cal, 0.0), dtype=torch.float32, device=device)[None, :]
    else:
        # Uncalibrated signal weight: use Pw0's own per-mode signal std (strictly training-derived, zero test leakage!)
        w_d = sd_raw0
    sw = torch.sqrt(w_d.clamp_min(0.0))

    A = Yw_c * sw
    A_hat = A / A.norm(dim=1, keepdim=True).clamp_min(1e-6)
    B0 = Pw0_c * sw
    sd_b0 = B0.std(0, keepdim=True).clamp_min(1e-6)

    fes, ecos = [], []
    for (dy, dx), p_np in zip(grid_shifts, P_grid):
        Pw = (torch.as_tensor(p_np, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Pw_c = Pw - Pw.mean(0, keepdim=True)
        B = Pw_c * sw
        sd_b = B.std(0, keepdim=True).clamp_min(1e-6)
        B_sp = B * (sd_b0 / sd_b).clamp(0.4, 2.5)
        B_hat = B_sp / B_sp.norm(dim=1, keepdim=True).clamp_min(1e-6)
        cos_mat = A_hat @ B_hat.T
        fe, ec = sinkhorn_stats_from_cos(cos_mat, temp_cos=temp_cos, n_iters=15)
        fes.append(fe)
        ecos.append(ec)
    return fes, ecos


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    raw_rot180 = raw_1ch[:, :, ::-1, ::-1].copy()
    g9 = DifferentiableGabor9Ch(gabor_scales=2).to(device)

    grid_7 = [(0.0, 0.0)]
    for dy in (-6, -4, -2, 0, 2, 4, 6):
        for dx in (-6, -4, -2, 0, 2, 4, 6):
            if (float(dy), float(dx)) not in grid_7:
                grid_7.append((float(dy), float(dx)))
    for sh in [(1.0, -5.0), (2.0, -5.0), (2.0, -1.0), (-2.0, 3.0), (0.0, 2.0), (-3.0, 0.0), (3.0, 0.0), (-7.0, 7.0), (7.0, 7.0)]:
        if sh not in grid_7:
            grid_7.append(sh)

    cfgs = [
        ("Cal_FE_t03", True, 0.03, 0),
        ("Cal_EC_t03", True, 0.03, 1),
        ("Uncal_FE_t03", False, 0.03, 0),
        ("Uncal_EC_t03", False, 0.03, 1),
        ("Uncal_FE_t05", False, 0.05, 0),
    ]
    stats = {c[0]: {"mi": [], "rg": [], "n1g": [], "n2g": [], "n3g": []} for c in cfgs}
    base_mis = []

    print(f"Testing Signal-Subspace Spectrum-Locked Cosine Sinkhorn across ALL 8 v4 A1 folds ({len(grid_7)} shifts [-7..+7]px)...", flush=True)
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            w0 = compute_rate_sim_session_weights([ev_raw[s] for s in tr_ss], ev_raw[val_s], tau=0.60)
            Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            Y_emp = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr_2], axis=-1), w0).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, 4, D); Y_m = Y_val_tr.mean(1)

            sc, extra = load_scorer(a1_dir / f"loso_t2_calib_s{val_s+1}.npz")
            t_cal = float(extra["T_opt_cal"]); W_eb = extra["W_eb"]; W_inv = np.linalg.inv(sc.W)
            V_blk = sc.estimate_trial_var_from_block(Y_val_tr)
            isd_cal = 1.0 / np.sqrt(np.maximum(V_blk / 4.0 + 0.30 * sc.H, 1e-5))
            isd_unc = 1.0 / np.sqrt(np.maximum(V_blk / 4.0, 1e-5))
            ms = [load_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device) for sd in range(2)]

            P_grid = [predict_warped_g9_tta(ms[:1], raw_1ch, g9, dy, dx, tta=False, batch_size=512, device=device) for dy, dx in grid_7]
            P_grid_rot = [predict_warped_g9_tta(ms[:1], raw_rot180, g9, dy, dx, tta=False, batch_size=512, device=device) for dy, dx in grid_7]

            up = np.random.default_rng(7700 + val_s + (0 if mouse == "mice1" else 100)).permutation(U)
            Y_val_up_tr = Y_val_2[:, :, up, :].reshape(N_CHARS_TRAIN, 4, D)
            V_blk_up = sc.estimate_trial_var_from_block(Y_val_up_tr)
            isd_up_cal = 1.0 / np.sqrt(np.maximum(V_blk_up / 4.0 + 0.30 * sc.H, 1e-5))
            isd_up_unc = 1.0 / np.sqrt(np.maximum(V_blk_up / 4.0, 1e-5))

            def mi_at(sh):
                p = predict_warped_g9_tta(ms, raw_1ch, g9, sh[0], sh[1], tta=True, device=device)
                mu = apply_eb_weights(sc.W, W_eb, [p, Y_emp], W_inv=W_inv)
                ll = sc.score_ll(Y_m, mu, V_query=V_blk, n_trials=4.0, kappa=0.30)
                return eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device, eval_ocf=False)["MI_bits"]

            mi0 = mi_at((0.0, 0.0))
            base_mis.append(mi0)
            mi_c = {(0.0, 0.0): mi0}

            cache_eval = {}
            parts = [f"MI0={mi0:.3f}"]
            for name, use_cal, tc, idx_out in cfgs:
                key = (use_cal, tc)
                if key not in cache_eval:
                    b_use = sc.b if use_cal else None
                    isd_r = isd_cal if use_cal else isd_unc
                    isd_u = isd_up_cal if use_cal else isd_up_unc
                    rr = score_subspace_cos_sink(P_grid, grid_7, Y_m, sc.W, isd_r, b_cal=b_use, temp_cos=tc, device=device)
                    rn1 = score_subspace_cos_sink(P_grid, grid_7, Y_val_up_tr.mean(1), sc.W, isd_u, b_cal=b_use, temp_cos=tc, device=device)
                    rn2 = score_subspace_cos_sink(P_grid, grid_7, Y_val_up_tr.mean(1), sc.W, isd_r, b_cal=b_use, temp_cos=tc, device=device)
                    rn3 = score_subspace_cos_sink(P_grid_rot, grid_7, Y_m, sc.W, isd_r, b_cal=b_use, temp_cos=tc, device=device)
                    cache_eval[key] = (rr, rn1, rn2, rn3)
                rr, rn1, rn2, rn3 = cache_eval[key]
                vr, v1, v2, v3 = rr[idx_out], rn1[idx_out], rn2[idx_out], rn3[idx_out]
                ir = int(np.argmax(vr))
                i1, i2, i3 = int(np.argmax(v1)), int(np.argmax(v2)), int(np.argmax(v3))
                shr = grid_7[ir]
                if shr not in mi_c:
                    mi_c[shr] = mi_at(shr)
                gr, g1, g2, g3 = vr[ir] - vr[0], v1[i1] - v1[0], v2[i2] - v2[0], v3[i3] - v3[0]
                stats[name]["mi"].append(mi_c[shr]); stats[name]["rg"].append(gr)
                stats[name]["n1g"].append(g1); stats[name]["n2g"].append(g2); stats[name]["n3g"].append(g3)
                if name in ("Cal_FE_t03", "Uncal_FE_t03", "Uncal_FE_t05"):
                    parts.append(f"{name}:R={shr}({gr:+.4f},MI={mi_c[shr]:.3f}) N1={g1:+.4f} N2={g2:+.4f} N3={g3:+.4f}")
            print(f"  [{mouse} s{val_s+1}] " + " | ".join(parts), flush=True)
            del ms, P_grid, P_grid_rot; torch.cuda.empty_cache()

    print("\n" + "=" * 124)
    print(f"SUMMARY ALL 8 FOLDS (Base (0,0) Mean MI = {np.mean(base_mis):.3f}b; ZERO spatial prior applied!):")
    for name, _, _, _ in cfgs:
        s = stats[name]
        print(
            f"  {name:14s}: REAL MI={np.mean(s['mi']):.3f}b({np.mean(s['mi'])-np.mean(base_mis):+.3f}b) "
            f"| real_g=[{min(s['rg']):+.4f}..{max(s['rg']):+.4f}] "
            f"| N1_upV_max={max(s['n1g']):+.4f} | N2_adv_max={max(s['n2g']):+.4f} | N3_rot_max={max(s['n3g']):+.4f}",
            flush=True,
        )
    print(f"DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
