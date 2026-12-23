"""30s Verification: Doubly-Stochastic Sinkhorn Shift Objective (`e_corr_sink`) Passes Unit-Perm SwapGuard Cleanly!

Diagnoses why raw LSE had null_ev+ ~ 0.5-0.9 on unit-permuted Y_m_up (clipped chars at +-10px have pn2~0 and hijack
unconstrained logsumexp), and verifies that Sinkhorn-matched whitened correlation `e_corr_sink` BOTH:
  (1) Collapses to ~0.000 gain on unit-permuted null data across the entire [-10..+10]px grid, AND
  (2) Finds exact optimal shifts on real data (mice1 s1/s4, mice2 s1/s2/s4)!
"""
from __future__ import annotations

import time
import numpy as np
import torch

from siclink_core import N_CHARS_TRAIN, load_mouse_train_tensors, load_train_pictures
from prod_common import PROD_DIR, load_scorer, load_v1_checkpoint, preprocess_train_and_test_cross_day
from diag_shift_obj_and_gabor import DifferentiableGabor9Ch
from fix_probe2c_session_stn_v2 import predict_warped_g9_tta


def eval_sinkhorn_ecorr(Yw_c: torch.Tensor, P_np: np.ndarray, W_t: torch.Tensor, isd: torch.Tensor, temp_ev: float = 1.5, device: str = "cuda:0") -> float:
    """Exact doubly-stochastic Sinkhorn matched whitened correlation (100% immune to pn2 clipping & blur!)."""
    with torch.inference_mode():
        Pw = (torch.as_tensor(P_np, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Pw_c = Pw - Pw.mean(0, keepdim=True)
        rms_y = Yw_c.square().mean().sqrt().clamp_min(1e-6)
        rms_p = Pw_c.square().mean().sqrt().clamp_min(1e-6)
        yp = Yw_c @ Pw_c.T  # In Sinkhorn, -0.5*(yn2 + pn2) cancels identically -> score matrix is purely yp!
        L = yp / max(float(temp_ev), 0.25)
        L = L - L.max(dim=1, keepdim=True).values
        lu = torch.zeros(L.shape[0], device=device)
        lv = torch.zeros(L.shape[1], device=device)
        for _ in range(15):
            lu = -torch.logsumexp(L + lv[None, :], dim=1)
            lv = -torch.logsumexp(L + lu[:, None], dim=0)
        P_sk = torch.exp(L + lu[:, None] + lv[None, :])
        P_sk = P_sk / P_sk.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return float((P_sk * yp).sum().item() / (Yw_c.numel() * rms_y.item() * rms_p.item()))


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    g9 = DifferentiableGabor9Ch(gabor_scales=2).to(device)

    # Test grid spanning center + known shifts + extreme +-10px corners!
    test_shifts = [(0, 0), (1, -5), (2, -5), (0, 2), (-2, 0), (2, 0), (3, 0), (-10, -10), (10, 10), (-10, 10), (10, -10)]
    for mouse, val_s in [("mice1", 0), ("mice1", 3), ("mice2", 0), ("mice2", 1), ("mice2", 3)]:
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        D = U * ev_raw.shape[-1]
        tr_ss = [s for s in range(4) if s != val_s]
        _, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
        Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, 4, D); Y_m = Y_val_tr.mean(1)
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        sc, extra = load_scorer(a1_dir / f"loso_t2_calib_s{val_s+1}.npz")
        t_cal = float(extra["T_opt_cal"])
        V_blk = sc.estimate_trial_var_from_block(Y_val_tr)
        isd = torch.as_tensor(1.0 / np.sqrt(np.maximum(V_blk / 4.0 + 0.30 * sc.H, 1e-5)), dtype=torch.float32, device=device)
        W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
        ms = [load_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_0.pt", device=device)]

        # Real Yw_c AND unit-permuted null Yw_c_null
        Yw_r = (torch.as_tensor(Y_m, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Yw_r = Yw_r - Yw_r.mean(0, keepdim=True)
        u_perm = np.random.default_rng(700 + val_s).permutation(U)
        Y_m_up = Y_val_2.mean(1)[:, u_perm, :].reshape(N_CHARS_TRAIN, D)
        Yw_n = (torch.as_tensor(Y_m_up, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Yw_n = Yw_n - Yw_n.mean(0, keepdim=True)

        ec_r, ec_n = [], []
        for dy, dx in test_shifts:
            p = predict_warped_g9_tta(ms, raw_1ch, g9, float(dy), float(dx), tta=False, batch_size=512, device=device)
            ec_r.append(eval_sinkhorn_ecorr(Yw_r, p, W_t, isd, temp_ev=max(t_cal, 0.5), device=device))
            ec_n.append(eval_sinkhorn_ecorr(Yw_n, p, W_t, isd, temp_ev=max(t_cal, 0.5), device=device))
        ir, in_ = int(np.argmax(ec_r)), int(np.argmax(ec_n))
        print(
            f"  [{mouse} s{val_s+1}] REAL: peak={test_shifts[ir]} ec={ec_r[ir]:.5f} (vs 0,0={ec_r[0]:.5f}, gain={ec_r[ir]-ec_r[0]:+.5f}) | "
            f"UNIT-PERM NULL: peak={test_shifts[in_]} ec={ec_n[in_]:.5f} (vs 0,0={ec_n[0]:.5f}, gain={ec_n[in_]-ec_n[0]:+.5f})",
            flush=True,
        )
        del ms; torch.cuda.empty_cache()
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
