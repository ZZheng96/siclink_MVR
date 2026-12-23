"""45s Bulletproof Shift-Finder Verification: Spectrum-Locked Objective + Proper Null Audit across ALL 8 Folds.

Tests 3 critical insights discovered in verify_shift_sg_v5:
  1. Why NULL blew up before:
     (a) `Y_m_null` (unit-permuted) was scored with UNPERMUTED `V_blk` (35x variance mismatch!)
     (b) Even with proper `V_blk_null`, shifting to +-7px changes the per-mode variance spectrum `sd(Pw[:, d])`,
         reducing effective rank D_eff and inflating random-matrix Sinkhorn/LSE scores on pure noise!
  2. Fix: **Per-Mode Spectrum-Locked Whitened LL / Sinkhorn** (`Pw_u[:, d] = Pw_c[:, d] * (sd0[d] / sd_p[d])`,
     weighted by calibrated signal `sc.b` when available or `inv_std = 1/sqrt(V_blk/4 + 0.3*H)`)
     + bounded `[-7..+7]px` + tiny prior `-0.0005*(dy^2+dx^2)` (so +0.05..+1.2 real gains are untouched!).
  3. Tests ALL 3 rigorous nulls on ALL 8 folds:
     - Null 1: Unit-Permuted `Y_val_tr` with properly recomputed `V_blk_null`
     - Null 2: Unit-Permuted `Y_val_tr` with UNPERMUTED `V_blk` (adversarial stress test!)
     - Null 3: 180-deg-Rotated Glyphs (100% real `Y_val` and `W_t`, broken visual-neural correspondence!)
"""
from __future__ import annotations

import time
import numpy as np
import torch

from siclink_core import (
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
def sinkhorn_fe_from_L(L: torch.Tensor, n_iters: int = 15) -> float:
    lmax = L.max(dim=1, keepdim=True).values
    Ls = L - lmax
    lu = torch.zeros(Ls.shape[0], device=Ls.device, dtype=Ls.dtype)
    lv = torch.zeros(Ls.shape[1], device=Ls.device, dtype=Ls.dtype)
    for _ in range(n_iters):
        lu = -torch.logsumexp(Ls + lv[None, :], dim=1)
        lv = -torch.logsumexp(Ls + lu[:, None], dim=0)
    return float((lmax.squeeze(1).mean() - lu.mean() - lv.mean()).item())


@torch.inference_mode()
def score_grid_methods(
    P_grid: list[np.ndarray],  # precomputed predictions for grid_shifts (0 is (0,0))
    grid_shifts: list[tuple[float, float]],
    Y_m: np.ndarray,
    W: np.ndarray,
    inv_std: np.ndarray,
    b_cal: np.ndarray | None = None,
    temp_ev: float = 1.5,
    prior_lam: float = 0.0005,
    device: str = "cuda:0",
):
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    isd = torch.as_tensor(inv_std, dtype=torch.float32, device=device)
    b_t = torch.as_tensor(b_cal, dtype=torch.float32, device=device) if b_cal is not None else None

    Yw = (torch.as_tensor(Y_m, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
    Yw_c = Yw - Yw.mean(0, keepdim=True)
    # Also normalize Yw_c per-mode to match unit energy? No, keep calibrated noise variance!
    # Wait: for adversarial unpermuted-V_blk unit-perm, normalize global Yw_c RMS to 1.0 so scale is invariant!
    yw_rms = Yw_c.square().mean().sqrt().clamp_min(1e-6)
    Yw_n = Yw_c / yw_rms
    yn2_n = Yw_n.square().sum(1, keepdim=True)
    # And per-char L2-normalized Yw_cos (100% immune to any norm distortion!)
    Yw_cos = Yw_c / Yw_c.norm(dim=1, keepdim=True).clamp_min(1e-6)

    def proj_p(p_np):
        Pw = (torch.as_tensor(p_np, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        if b_t is not None:
            Pw = Pw * b_t[None, :]
        return Pw - Pw.mean(0, keepdim=True)

    Pw0 = proj_p(P_grid[0])
    rms0 = Pw0.square().mean().sqrt().clamp_min(1e-6)
    sd0 = Pw0.std(0, keepdim=True).clamp_min(1e-6)  # (1, D) exact reference spectrum!

    # Compute exact effective temp for cosine Sinkhorn
    # Note: <Yw_cos[i], Pw_cos[j]> has std ~ 1/sqrt(D_eff) ~ 0.03-0.10, so temp_cos = 0.05 gives crisp Sinkhorn!
    out = {"M1_specLSE": [], "M2_specSinkFE": [], "M3_specCosSink": [], "M4_rawRMS_LSE": []}
    for (dy, dx), p_np in zip(grid_shifts, P_grid):
        Pw = proj_p(p_np)
        prior = -prior_lam * (dy * dy + dx * dx)

        # (a) Global RMS-locked (old v2 style, with global Yw_n scale lock)
        rms_p = Pw.square().mean().sqrt().clamp_min(1e-6)
        Pw_rms = Pw * (rms0 / rms_p) / yw_rms  # match Yw_n scale
        # Actually for M4 keep exact original scale:
        Pw_orig = Pw * (rms0 / rms_p)
        yn2_o = Yw_c.square().sum(1, keepdim=True)
        pn2_o = Pw_orig.square().sum(1)[None, :]
        ll_o = -0.5 * (yn2_o + pn2_o - 2.0 * (Yw_c @ Pw_orig.T)).clamp_min(0.0)
        out["M4_rawRMS_LSE"].append(float(torch.logsumexp(ll_o / max(temp_ev, 0.25), dim=1).mean().item()) + prior)

        # (b) Per-Mode Spectrum-Locked Pw_sp: EXACT SAME variance in EVERY eigenmode d across ALL shifts!
        sd_p = Pw.std(0, keepdim=True).clamp_min(1e-6)
        # Prevent tiny dead-mode noise amplification: clamp gain <= 2.5
        gain = (sd0 / sd_p).clamp(0.4, 2.5)
        Pw_sp = Pw * gain
        # Re-lock exact global RMS after clamp
        Pw_sp = Pw_sp * (rms0 / Pw_sp.square().mean().sqrt().clamp_min(1e-6))

        # M1: Spectrum-locked LSE (using Yw_n scaled to match Pw_sp / rms0? Keep exact calibrated scale!)
        pn2_sp = Pw_sp.square().sum(1)[None, :]
        yp_sp = Yw_c @ Pw_sp.T
        ll_sp = -0.5 * (yn2_o + pn2_sp - 2.0 * yp_sp).clamp_min(0.0)
        out["M1_specLSE"].append(float(torch.logsumexp(ll_sp / max(temp_ev, 0.25), dim=1).mean().item()) + prior)

        # M2: Spectrum-locked Doubly-Stochastic Sinkhorn Free Energy (scale-normalized by yw_rms so adversarial Yw_null can't blow up!)
        # Note: in Sinkhorn, L = (Yw_n @ Pw_sp_n.T) / t_eff where Pw_sp_n = Pw_sp / rms0 -> std(L) is invariant to yw_rms!
        # Even better: scale yp_sp by (rms_y_ref / yw_rms) -> wait, we know yw_rms! Use exact cosine-like Sinkhorn:
        Pw_sp_n = Pw_sp / rms0  # global RMS == 1.0, exact reference mode spectrum!
        # Normalize each char's energy? Check BOTH M2 (global-norm Sinkhorn on Yw_n @ Pw_sp_n.T) and M3 (char-cosine Sinkhorn!)
        # Expected variance of (Yw_n @ Pw_sp_n.T)[i, j] = sum_d var(Yw_n[:,d]) * var(Pw_sp_n[:,d]) ~ D -> divide by sqrt(D) or use t=temp_ev*yw_rms*rms0!
        # Wait: on real data, yw_rms * rms0 ~ 1.0, while on unpermuted-V_blk null yw_rms is ~6x larger! Dividing by yw_rms fixes that!
        yp_norm = (Yw_n @ Pw_sp_n.T) * rms0  # invariant to global yw_rms blowup!
        out["M2_specSinkFE"].append(sinkhorn_fe_from_L(yp_norm / max(temp_ev, 0.25), n_iters=15) + prior)

        # M3: Spectrum-locked Per-Char Cosine Sinkhorn (100% invariant to BOTH char clipping AND Yw norm blowup!)
        Pw_cos = Pw_sp / Pw_sp.norm(dim=1, keepdim=True).clamp_min(1e-6)
        cos_mat = Yw_cos @ Pw_cos.T  # in [-1, 1]
        out["M3_specCosSink"].append(sinkhorn_fe_from_L(cos_mat / 0.04, n_iters=15) + prior * 2.0)

    return out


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

    methods = ("M1_specLSE", "M2_specSinkFE", "M3_specCosSink", "M4_rawRMS_LSE")
    stats = {m: {"mi": [], "rg": [], "n1g": [], "n2g": [], "n3g": [], "n1z": 0, "n2z": 0, "n3z": 0} for m in methods}
    base_mis = []

    print(f"Testing {len(grid_7)} shifts [-7..+7]px on ALL 8 v4 A1 folds (using calibrated b_cal + V_blk/4 + 0.3*H)...", flush=True)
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
            inv_std = 1.0 / np.sqrt(np.maximum(V_blk / 4.0 + 0.30 * sc.H, 1e-5))
            ms = [load_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device) for sd in range(2)]

            # Precompute P_grid ONCE per fold!
            P_grid = [predict_warped_g9_tta(ms[:1], raw_1ch, g9, dy, dx, tta=False, batch_size=512, device=device) for dy, dx in grid_7]
            P_grid_rot = [predict_warped_g9_tta(ms[:1], raw_rot180, g9, dy, dx, tta=False, batch_size=512, device=device) for dy, dx in grid_7]

            # Real
            r_real = score_grid_methods(P_grid, grid_7, Y_m, sc.W, inv_std, b_cal=sc.b, temp_ev=max(t_cal, 0.5), device=device)
            # Null 1: Unit-perm WITH properly recomputed V_blk_null
            up = np.random.default_rng(7700 + val_s + (0 if mouse == "mice1" else 100)).permutation(U)
            Y_val_up_tr = Y_val_2[:, :, up, :].reshape(N_CHARS_TRAIN, 4, D)
            V_blk_up = sc.estimate_trial_var_from_block(Y_val_up_tr)
            isd_up = 1.0 / np.sqrt(np.maximum(V_blk_up / 4.0 + 0.30 * sc.H, 1e-5))
            r_n1 = score_grid_methods(P_grid, grid_7, Y_val_up_tr.mean(1), sc.W, isd_up, b_cal=sc.b, temp_ev=max(t_cal, 0.5), device=device)
            # Null 2: Unit-perm WITH unpermuted V_blk (adversarial!)
            r_n2 = score_grid_methods(P_grid, grid_7, Y_val_up_tr.mean(1), sc.W, inv_std, b_cal=sc.b, temp_ev=max(t_cal, 0.5), device=device)
            # Null 3: 180-deg rotated glyphs (100% real Y_m & W_t!)
            r_n3 = score_grid_methods(P_grid_rot, grid_7, Y_m, sc.W, inv_std, b_cal=sc.b, temp_ev=max(t_cal, 0.5), device=device)

            def mi_at(sh):
                p = predict_warped_g9_tta(ms, raw_1ch, g9, sh[0], sh[1], tta=True, device=device)
                mu = apply_eb_weights(sc.W, W_eb, [p, Y_emp], W_inv=W_inv)
                ll = sc.score_ll(Y_m, mu, V_query=V_blk, n_trials=4.0, kappa=0.30)
                return eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device, eval_ocf=False)["MI_bits"]

            mi0 = mi_at((0.0, 0.0))
            base_mis.append(mi0)
            mi_c = {(0.0, 0.0): mi0}
            row_s = [f"MI0={mi0:.3f}"]
            for m in methods:
                ir = int(np.argmax(r_real[m]))
                i1, i2, i3 = int(np.argmax(r_n1[m])), int(np.argmax(r_n2[m])), int(np.argmax(r_n3[m]))
                shr = grid_7[ir]
                if shr not in mi_c:
                    mi_c[shr] = mi_at(shr)
                gr = r_real[m][ir] - r_real[m][0]
                g1 = r_n1[m][i1] - r_n1[m][0]
                g2 = r_n2[m][i2] - r_n2[m][0]
                g3 = r_n3[m][i3] - r_n3[m][0]
                stats[m]["mi"].append(mi_c[shr]); stats[m]["rg"].append(gr)
                stats[m]["n1g"].append(g1); stats[m]["n2g"].append(g2); stats[m]["n3g"].append(g3)
                stats[m]["n1z"] += int(i1 == 0); stats[m]["n2z"] += int(i2 == 0); stats[m]["n3z"] += int(i3 == 0)
                row_s.append(f"{m[:6]}:R={shr}({gr:+.3f},MI={mi_c[shr]:.3f}) N1={g1:+.3f} N2={g2:+.3f} N3={g3:+.3f}")
            print(f"  [{mouse} s{val_s+1}] " + " | ".join(row_s), flush=True)
            del ms, P_grid, P_grid_rot; torch.cuda.empty_cache()

    print("\n" + "=" * 124)
    print(f"SUMMARY ALL 8 FOLDS (Base (0,0) Mean MI = {np.mean(base_mis):.3f}b):")
    for m in methods:
        s = stats[m]
        print(
            f"  {m:15s}: REAL MI={np.mean(s['mi']):.3f}b({np.mean(s['mi'])-np.mean(base_mis):+.3f}b) "
            f"| real_g=[{min(s['rg']):+.4f}..{max(s['rg']):+.4f}] "
            f"| N1_upV=[max={max(s['n1g']):+.4f}, 00={s['n1z']}/8] "
            f"| N2_adv=[max={max(s['n2g']):+.4f}, 00={s['n2z']}/8] "
            f"| N3_rot=[max={max(s['n3g']):+.4f}, 00={s['n3z']}/8]",
            flush=True,
        )
    print(f"DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
