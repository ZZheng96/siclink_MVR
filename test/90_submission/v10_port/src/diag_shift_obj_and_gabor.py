"""Fast 30s verification of:
1. Differentiable GPU 9-ch Gabor parity vs v1_encoder.build_image_inputs (<1e-5).
2. Scale-invariant unsupervised shift objective (RMS-matched LSE & Sinkhorn E_corr) vs broken raw LSE
   on saved v4 A1 ALL-8 T2 LOSO folds (especially mice2 s4 where raw LSE failed by -1.41 OCF!)
   + saved v4 A5 (s1..s4) shift & pt_gain check!
"""
from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink_core import (
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    sinkhorn_log,
)
from v1_encoder import build_image_inputs, shift_image_batch
from session_adapt import compute_rate_sim_session_weights
from prod_common import (
    PROD_DIR,
    apply_eb_weights,
    fit_global_temp_nll,
    load_scorer,
    load_v1_checkpoint,
    preprocess_train_and_test_cross_day,
)
from probe2c_aligned_training_poc import warp_image_batch_affine


class DifferentiableGabor9Ch(nn.Module):
    """Exact differentiable GPU replica of v1_encoder.build_image_inputs(use_gabor=True, gabor_scales=2)."""

    def __init__(self, gabor_scales: int = 2):
        super().__init__()
        self.gabor_scales = gabor_scales
        kxx = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32)[None, None]
        kyy = kxx.transpose(-1, -2).contiguous()
        kxy = torch.tensor([[0.25, 0, -0.25], [0, 0, 0], [-0.25, 0, 0.25]], dtype=torch.float32)[None, None]
        self.register_buffer("k_deriv", torch.cat([kxx, kyy, kxy], dim=0))  # (3, 1, 3, 3)

        sigmas = (1.5,) if gabor_scales == 1 else (1.2, 2.8)
        self.sigmas = sigmas
        self.rads = []
        for idx, sig in enumerate(sigmas):
            rad = int(math.ceil(3.0 * sig))
            self.rads.append(rad)
            coords = torch.arange(-rad, rad + 1, dtype=torch.float32)
            g1 = torch.exp(-0.5 * (coords / sig) ** 2)
            g1 = g1 / g1.sum()
            g2 = g1[:, None] * g1[None, :]
            self.register_buffer(f"g2_{idx}", g2[None, None])
        # Precompute orientation coefficients (4, 3): [c^2, s^2, 2*s*c]
        oris = []
        for deg in (0.0, 45.0, 90.0, 135.0):
            th = math.radians(deg)
            c, s = math.cos(th), math.sin(th)
            oris.append([c * c, s * s, 2.0 * s * c])
        self.register_buffer("ori_w", torch.tensor(oris, dtype=torch.float32))  # (4, 3)

    def forward(self, x_lum: torch.Tensor) -> torch.Tensor:
        """x_lum: (B, 1, H, W) float32 in [0, 1] -> (B, 1 + 4*scales, H, W)."""
        chans = [x_lum]
        for idx, (sig, rad) in enumerate(zip(self.sigmas, self.rads)):
            g2 = getattr(self, f"g2_{idx}")
            xs = F.conv2d(x_lum, g2, padding=rad)
            d3 = F.conv2d(xs, self.k_deriv, padding=1)  # (B, 3, H, W) -> [dxx, dyy, dxy]
            # (4, 3) x (B, 3, H, W) -> (B, 4, H, W)
            d_phi = torch.einsum("oc,bchw->bohw", self.ori_w, d3)
            scale_gain = 3.0 if sig <= 1.8 else 6.0
            chans.append(torch.sqrt(d_phi.square() + 1e-4) * scale_gain)
        return torch.cat(chans, dim=1)


def score_shift_objectives(
    Y_m: np.ndarray,
    P_s: np.ndarray,
    W: np.ndarray,
    inv_std: np.ndarray,
    temp_ev: float = 1.5,
    b_fixed: float = 0.55,
    device: str = "cuda:0",
) -> dict[str, float]:
    """Compare raw unnormalized LSE vs scale-invariant RMS-matched LSE vs Sinkhorn whitened correlation."""
    with torch.inference_mode():
        W_t = torch.as_tensor(W, dtype=torch.float32, device=device)
        isd = torch.as_tensor(inv_std, dtype=torch.float32, device=device)
        Yw = (torch.as_tensor(Y_m, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Pw = (torch.as_tensor(P_s, dtype=torch.float32, device=device) @ W_t) * isd[None, :]
        Yw_c = Yw - Yw.mean(0, keepdim=True)
        Pw_c = Pw - Pw.mean(0, keepdim=True)

        rms_y = Yw_c.square().mean().sqrt().clamp_min(1e-6)
        rms_p = Pw_c.square().mean().sqrt().clamp_min(1e-6)
        # 1. Raw unnormalized LL (the buggy objective from probe2c!)
        yn2 = Yw_c.square().sum(1, keepdim=True)
        pn2 = Pw_c.square().sum(1)[None, :]
        yp = Yw_c @ Pw_c.T
        ll_raw = -0.5 * (yn2 + pn2 - 2.0 * yp).clamp_min(0.0)
        raw_lse = float(torch.logsumexp(ll_raw / temp_ev, dim=1).mean().item())

        # 2. Scale-invariant RMS-matched Gaussian LL: lock E[||Pw_u||^2] == E[||Yw||^2] -> zero norm-shrinkage bias!
        Pw_u = Pw_c * (rms_y / rms_p)
        pn2_u = Pw_u.square().sum(1)[None, :]
        yp_u = Yw_c @ Pw_u.T
        ll_rms = -0.5 * (yn2 + (b_fixed ** 2) * pn2_u - 2.0 * b_fixed * yp_u).clamp_min(0.0)
        # Subtract row-mean or exact baseline? Since E[yn2] and E[pn2_u] are IDENTICAL across shifts,
        # mean(logsumexp(ll_rms / temp_ev)) has ZERO norm-shrinkage bias!
        rms_lse = float(torch.logsumexp(ll_rms / temp_ev, dim=1).mean().item())

        # 3. Exact scale-invariant cosine-Sinkhorn R (doubly stochastic expected whitened correlation!)
        # Normalize each row/col? No, keep per-char SNR differences via global RMS norm, run 15-iter Sinkhorn:
        L = ll_rms / max(temp_ev, 0.2)
        L = L - L.max(dim=1, keepdim=True).values
        lu = torch.zeros(L.shape[0], device=device)
        lv = torch.zeros(L.shape[1], device=device)
        for _ in range(15):
            lu = -torch.logsumexp(L + lv[None, :], dim=1)
            lv = -torch.logsumexp(L + lu[:, None], dim=0)
        P_sk = torch.exp(L + lu[:, None] + lv[None, :])
        P_sk = P_sk / P_sk.sum(dim=1, keepdim=True).clamp_min(1e-12)
        e_corr = float((P_sk * yp_u).sum().item() / (Yw_c.numel() * (rms_y.item() ** 2)))
        return {"raw_lse": raw_lse, "rms_lse": rms_lse, "e_corr": e_corr, "rms_p": float(rms_p.item())}


def main():
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    O_mat = load_ocf_matrix(prefer_exact=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]

    # 1. Parity test for DifferentiableGabor9Ch
    g9 = DifferentiableGabor9Ch(gabor_scales=2).to(device)
    with torch.inference_mode():
        x_raw = torch.as_tensor(raw_1ch[:64], device=device)
        out_g9 = g9(x_raw).cpu().numpy()
    max_err = float(np.abs(out_g9 - img_9ch[:64]).max())
    print(f"[Parity] DifferentiableGabor9Ch max abs diff vs build_image_inputs = {max_err:.2e}", flush=True)
    assert max_err < 1e-5, f"Parity failed: {max_err}"

    # Check blur shrinkage at half-pixel shift (0.5, 0.5) for raw-warp->Gabor vs Gabor-warp!
    with torch.inference_mode():
        x_g0 = torch.as_tensor(img_9ch[:256], device=device)
        x_r0 = torch.as_tensor(raw_1ch[:256], device=device)
        w_gabor = warp_image_batch_affine(x_g0, torch.tensor(0.5, device=device), torch.tensor(0.5, device=device))
        w_raw_g = g9(warp_image_batch_affine(x_r0, torch.tensor(0.5, device=device), torch.tensor(0.5, device=device)))
        print(
            f"[Blur Check at (+0.5,+0.5)px] ch1..4 (sigma=1.2) std ratio: "
            f"warp_9ch={float(w_gabor[:,1:5].std()/x_g0[:,1:5].std()):.4f} vs raw_warp->Gabor={float(w_raw_g[:,1:5].std()/x_g0[:,1:5].std()):.4f}",
            flush=True,
        )

    # 2. Test unsupervised shift objectives on mice2 s4 (where raw_lse picked (+2,0) and LOST -1.41 OCF!) and mice1 s1/s4!
    print("\n[Shift Objective Diagnostic on saved v4 A1: mice2 s4 (problem fold!) & mice1 s1, s2, s4]", flush=True)
    for mouse, val_s in [("mice2", 3), ("mice2", 2), ("mice2", 0), ("mice2", 1), ("mice1", 0), ("mice1", 3)]:
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        D = U * ev_raw.shape[-1]
        tr_ss = [s for s in range(4) if s != val_s]
        w0 = compute_rate_sim_session_weights([ev_raw[s] for s in tr_ss], ev_raw[val_s], tau=0.60)
        Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
        Y_emp = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr_2], axis=-1), w0).reshape(N_CHARS_TRAIN, D).astype(np.float32)
        Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, 4, D); Y_m = Y_val_tr.mean(1)
        a1_dir = PROD_DIR / mouse / "A1_v1pro_rc12_ansc"
        sc, extra = load_scorer(a1_dir / f"loso_t2_calib_s{val_s+1}.npz")
        t_cal = float(extra["T_opt_cal"]); W_eb = extra["W_eb"]; W_inv = np.linalg.inv(sc.W)
        V_blk = sc.estimate_trial_var_from_block(Y_val_tr)
        inv_std = 1.0 / np.sqrt(np.maximum(V_blk / 4.0 + 0.30 * sc.H, 1e-5))
        ms = [load_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device) for sd in range(2)]

        # Scan candidate shifts around known range including half-pixels!
        cands = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, -0.5), (-0.5, 0.0),
                 (1.0, 0.0), (2.0, 0.0), (3.0, 0.0), (-2.0, 0.0),
                 (1.0, -5.0), (1.5, -5.0), (0.0, 2.0), (-0.5, 2.0)]
        rows = []
        for dy, dx in cands:
            p = np.zeros((N_CHARS_TRAIN, D), dtype=np.float32)
            with torch.inference_mode():
                for m in ms:
                    for st in range(0, N_CHARS_TRAIN, 512):
                        xr = torch.as_tensor(raw_1ch[st:st + 512], device=device)
                        xb = g9(warp_image_batch_affine(xr, torch.tensor(dy, device=device), torch.tensor(dx, device=device)))
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            y = m.readout_from_feat(m.forward_core(xb), sess_idx=None).float()
                        p[st:st + 512] += y.reshape(len(xb), D).cpu().numpy() / len(ms)
            ob = score_shift_objectives(Y_m, p, sc.W, inv_std, temp_ev=max(t_cal, 0.5), b_fixed=0.55, device=device)
            # Also check actual EB OCF (diagnostic only!)
            mu = apply_eb_weights(sc.W, W_eb, [p, Y_emp], W_inv=W_inv)
            ll = sc.score_ll(Y_m, mu, V_query=V_blk, n_trials=4.0, kappa=0.30)
            r = eval_ll_with_swapguard(ll, all_chars, bin_pics, O_mat, sink_temp=t_cal * 0.80, device=device, eval_ocf=False)
            rows.append((dy, dx, ob["raw_lse"], ob["rms_lse"], ob["e_corr"], ob["rms_p"], r["MI_bits"], r["Top1_sink"]))
        best_raw = max(rows, key=lambda x: x[2])
        best_rms = max(rows, key=lambda x: x[3])
        best_ec = max(rows, key=lambda x: x[4])
        best_mi = max(rows, key=lambda x: x[6])
        print(f"  [{mouse} s{val_s+1}] ORACLE_MI: ({best_mi[0]:+.1f},{best_mi[1]:+.1f}) MI={best_mi[6]:.3f}b Top1={best_mi[7]:.1f}% | "
              f"raw_lse->({best_raw[0]:+.1f},{best_raw[1]:+.1f}) MI={best_raw[6]:.3f}b | "
              f"rms_lse->({best_rms[0]:+.1f},{best_rms[1]:+.1f}) MI={best_rms[6]:.3f}b | "
              f"e_corr->({best_ec[0]:+.1f},{best_ec[1]:+.1f}) MI={best_ec[6]:.3f}b", flush=True)
        # Also print (0,0), (0.5,0), and oracle rms_p
        r00 = rows[0]
        r05 = rows[1]
        print(f"      (0,0): rms_p={r00[5]:.4f} raw={r00[2]:.2f} rms={r00[3]:.2f} ec={r00[4]:.5f} MI={r00[6]:.3f}b | "
              f"(+0.5,0): rms_p={r05[5]:.4f} raw={r05[2]:.2f} rms={r05[3]:.2f} ec={r05[4]:.5f} MI={r05[6]:.3f}b", flush=True)
        del ms; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
