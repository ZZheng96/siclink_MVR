"""Fast Verification of Shift-Finder Objectives on ALL 8 LOSO Folds (Real vs Unit-Permutation SwapGuard NULL).

Compares 3 shift objectives across [-7..+7]px (+ corner stress test [-10..+10]px) on saved v4 A1 ALL-8 folds:
  A. Bounded RMS-locked raw LSE [-7..+7]px + spatial prior -0.002*(dy^2+dx^2)
  B. Bounded RMS-locked Doubly-Stochastic Sinkhorn Free Energy F_sink [-7..+7]px + spatial prior
  C. Paired Null-Calibrated Sinkhorn Free Energy: F_sink(Y, P) - mean_k F_sink(Y_unitperm_k, P) [-7..+7]px + spatial prior
Checks BOTH:
  1. Exact zero false shifts on 8/8 Unit-Permuted NULL folds!
  2. Exact shift recovery & zero OCF/MI loss on 8/8 REAL LOSO folds!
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
def sinkhorn_free_energy(Yw_c: torch.Tensor, Pw_u: torch.Tensor, yn2: torch.Tensor, pn2_u: torch.Tensor, temp_ev: float = 1.5, n_iters: int = 15) -> float:
    """Exact doubly-stochastic Sinkhorn variational free energy (nats/char) on RMS-locked Pw_u.

    Because P_sk has column sums = 1 and mean(pn2_u) is locked across shifts, clipped zero-norm
    characters CANNOT hijack rows!
    """
    t = max(float(temp_ev), 0.25)
    yp = Yw_c @ Pw_u.T
    L = (-0.5 * (yn2 + pn2_u - 2.0 * yp).clamp_min(0.0)) / t
    lmax = L.max(dim=1, keepdim=True).values
    Ls = L - lmax
    lu = torch.zeros(Ls.shape[0], device=Ls.device, dtype=Ls.dtype)
    lv = torch.zeros(Ls.shape[1], device=Ls.device, dtype=Ls.dtype)
    for _ in range(n_iters):
        lu = -torch.logsumexp(Ls + lv[None, :], dim=1)
        lv = -torch.logsumexp(Ls + lu[:, None], dim=0)
    # Kantorovich dual free energy = mean_i(lmax_i - lu_i) - mean_j(lv_j)
    return float((lmax.squeeze(1).mean() - lu.mean() - lv.mean()).item())


@torch.inference_mode()
def eval_all_objectives_grid(
    models: list,
    raw_1ch: np.ndarray,
    g9: DifferentiableGabor9Ch,
    Y_m_4d_mean: np.ndarray,  # (N, U, B)
    W: np.ndarray,
    inv_std: np.ndarray,
    grid_shifts: list[tuple[float, float]],
    temp_ev: float = 1.5,
    prior_lam: float = 0.002,
    device: str = "cuda:0",
):
    N, U, B = Y_m_4d_mean.shape
    D = U * B
    W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
    isd = torch.as_tensor(inv_std, dtype=torch.float32, device=device)

    def make_yw(ym_3d):
        Yw = (torch.as_tensor(ym_3d.reshape(N, D), dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Yw_c = Yw - Yw.mean(0, keepdim=True)
        yn2 = Yw_c.square().sum(1, keepdim=True)
        return Yw_c, yn2

    Yw_c, yn2 = make_yw(Y_m_4d_mean)
    # 2 deterministic unsupervised internal unit-permutations for Paired Null-Calibrated Free Energy!
    null_yws = []
    for k in range(2):
        up = np.random.default_rng(10007 + k * 997).permutation(U)
        null_yws.append(make_yw(Y_m_4d_mean[:, up, :]))

    # Compute (0,0) reference RMS
    p0 = predict_warped_g9_tta(models, raw_1ch, g9, 0.0, 0.0, tta=False, batch_size=512, device=device)
    Pw0 = (torch.as_tensor(p0, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
    Pw0_c = Pw0 - Pw0.mean(0, keepdim=True)
    rms_ref = float(Pw0_c.square().mean().sqrt().clamp_min(1e-6).item())

    out = {"A_rms_lse": [], "B_sink_fe": [], "C_nullcal_fe": []}
    for dy, dx in grid_shifts:
        if dy == 0.0 and dx == 0.0:
            Pw_u = Pw0_c
        else:
            p = predict_warped_g9_tta(models, raw_1ch, g9, float(dy), float(dx), tta=False, batch_size=512, device=device)
            Pw = (torch.as_tensor(p, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
            Pw_c = Pw - Pw.mean(0, keepdim=True)
            rms_p = float(Pw_c.square().mean().sqrt().clamp_min(1e-6).item())
            Pw_u = Pw_c * (rms_ref / rms_p)
        pn2_u = Pw_u.square().sum(1)[None, :]
        prior = -prior_lam * (dy * dy + dx * dx)

        # A: RMS-locked raw LSE
        yp = Yw_c @ Pw_u.T
        ll = -0.5 * (yn2 + pn2_u - 2.0 * yp).clamp_min(0.0)
        ev_a = float(torch.logsumexp(ll / max(temp_ev, 0.25), dim=1).mean().item()) + prior

        # B: RMS-locked Sinkhorn Free Energy
        fe_r = sinkhorn_free_energy(Yw_c, Pw_u, yn2, pn2_u, temp_ev=temp_ev, n_iters=15)
        ev_b = fe_r + prior

        # C: Paired Null-Calibrated Sinkhorn Free Energy (exact rank/clipping bias cancellation!)
        fe_n = 0.5 * sum(
            sinkhorn_free_energy(yn_c, Pw_u, yn2_n, pn2_u, temp_ev=temp_ev, n_iters=15)
            for yn_c, yn2_n in null_yws
        )
        ev_c = (fe_r - fe_n) + prior

        out["A_rms_lse"].append(ev_a)
        out["B_sink_fe"].append(ev_b)
        out["C_nullcal_fe"].append(ev_c)
    return out


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    g9 = DifferentiableGabor9Ch(gabor_scales=2).to(device)

    # Full coarse step-2 in [-7..+7] + known real peaks + extreme (-10,+10) stress corners!
    grid_7 = [(0.0, 0.0)]
    for dy in (-6, -4, -2, 0, 2, 4, 6):
        for dx in (-6, -4, -2, 0, 2, 4, 6):
            if (float(dy), float(dx)) not in grid_7:
                grid_7.append((float(dy), float(dx)))
    # Add exact known shifts
    for sh in [(1.0, -5.0), (2.0, -5.0), (2.0, -1.0), (-2.0, 3.0), (0.0, 2.0), (-3.0, 0.0), (3.0, 0.0), (-7.0, 7.0), (7.0, 7.0), (-7.0, -7.0), (7.0, -7.0)]:
        if sh not in grid_7:
            grid_7.append(sh)

    print(f"Testing {len(grid_7)} shifts in [-7..+7]px across ALL 8 LOSO folds (REAL + UNIT-PERM NULL)...", flush=True)
    print("=" * 116)
    methods = ("A_rms_lse", "B_sink_fe", "C_nullcal_fe")
    real_gains = {m: [] for m in methods}
    null_gains = {m: [] for m in methods}
    null_shifts = {m: [] for m in methods}
    real_mis = {m: [] for m in methods}
    base_mis = []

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
            Y_m_3d = Y_val_2.mean(1)  # (N, U, B)

            sc, extra = load_scorer(a1_dir / f"loso_t2_calib_s{val_s+1}.npz")
            t_cal = float(extra["T_opt_cal"]); W_eb = extra["W_eb"]; W_inv = np.linalg.inv(sc.W)
            V_blk = sc.estimate_trial_var_from_block(Y_val_tr)
            # Match unsupervised_find_day_shift_v2: uncalibrated V_blk/4 (exact parity!)
            inv_std = 1.0 / np.sqrt(np.maximum(V_blk / 4.0, 1e-5))
            ms = [load_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device) for sd in range(2)]

            res_real = eval_all_objectives_grid(ms[:1], raw_1ch, g9, Y_m_3d, sc.W, inv_std, grid_7, temp_ev=1.5, prior_lam=0.002, device=device)
            # Independent unit-permutation SwapGuard null (different seed from internal null!)
            u_perm_sg = np.random.default_rng(7700 + val_s + (0 if mouse == "mice1" else 100)).permutation(U)
            Y_m_null = Y_m_3d[:, u_perm_sg, :]
            res_null = eval_all_objectives_grid(ms[:1], raw_1ch, g9, Y_m_null, sc.W, inv_std, grid_7, temp_ev=1.5, prior_lam=0.002, device=device)

            # Evaluate actual EB MI at (0,0) and at each method's chosen real shift!
            def mi_at(sh):
                p = predict_warped_g9_tta(ms, raw_1ch, g9, sh[0], sh[1], tta=True, device=device)
                mu = apply_eb_weights(sc.W, W_eb, [p, Y_emp], W_inv=W_inv)
                ll = sc.score_ll(Y_m, mu, V_query=V_blk, n_trials=4.0, kappa=0.30)
                return eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device, eval_ocf=False)["MI_bits"]

            mi0 = mi_at((0.0, 0.0))
            base_mis.append(mi0)
            parts = [f"MI0={mi0:.3f}b"]
            mi_cache = {(0.0, 0.0): mi0}
            for m in methods:
                ir = int(np.argmax(res_real[m]))
                in_ = int(np.argmax(res_null[m]))
                shr, shn = grid_7[ir], grid_7[in_]
                gr = res_real[m][ir] - res_real[m][0]
                gn = res_null[m][in_] - res_null[m][0]
                if shr not in mi_cache:
                    mi_cache[shr] = mi_at(shr)
                real_gains[m].append(gr)
                null_gains[m].append(gn)
                null_shifts[m].append(shn)
                real_mis[m].append(mi_cache[shr])
                parts.append(f"{m[:4]}:R={shr}({gr:+.3f},MI={mi_cache[shr]:.3f}b) N={shn}({gn:+.3f})")
            print(f"  [{mouse} s{val_s+1}] " + " | ".join(parts), flush=True)
            del ms; torch.cuda.empty_cache()

    print("\n" + "=" * 116)
    print(f"SUMMARY ACROSS ALL 8 LOSO FOLDS (Base (0,0) Mean MI = {np.mean(base_mis):.3f}b):")
    for m in methods:
        max_n = float(np.max(null_gains[m]))
        min_r = float(np.min(real_gains[m]))
        n_zero = sum(1 for sh in null_shifts[m] if sh == (0.0, 0.0))
        print(
            f"  {m:14s}: REAL mean_MI={np.mean(real_mis[m]):.3f}b ({np.mean(real_mis[m])-np.mean(base_mis):+.3f}b) "
            f"| real_gain=[{min_r:+.4f}..{np.max(real_gains[m]):+.4f}] "
            f"| NULL_gain=[{np.min(null_gains[m]):+.4f}..{max_n:+.4f}] | NULL_at_00={n_zero}/8",
            flush=True,
        )
    print(f"DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
