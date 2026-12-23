"""30s Read-Only Forensic Check of test/task3 vs train rep=3:
  1. Firing-rate ratio drift between test/task3 and train/s1..s4 (vs train rep=3 vs rep=0..2 control!).
  2. Unsupervised retinotopic shift scan (BOTH Sinkhorn sharpness AND ZCA-whitened cosine!)
     on train rep=3 (KNOWN 0-shift control!) vs test/task3 (blind!).
"""
from __future__ import annotations

import time
import numpy as np
import torch

from siclink_core import (
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
)
from prod_common import load_scorer, preprocess_train_and_test_same_session
from stn_v5 import PROD_V5_DIR, DifferentiableGabor, load_v5_v1_checkpoint, predict_stn_tta


def check_shift_grid(m0, raw_1ch, g9, base_sh, sess_idx, Y_q, sc, V_s, device):
    """Test [-3..+3] integer shift grid using BOTH Sinkhorn I_free AND raw LL top1-top2 gap."""
    best_I, best_g = [], []
    for ddy in range(-3, 4):
        for ddx in range(-3, 4):
            p = predict_stn_tta([m0], raw_1ch, g9, float(base_sh[0] + ddy), float(base_sh[1] + ddx), sess_idx=sess_idx, tta=False, batch_size=512, device=device)
            ll = sc.score_ll(Y_q, p, V_query=V_s, n_trials=1.0, kappa=0.5, use_calibration=True)
            Lt = torch.as_tensor(ll, dtype=torch.float32, device=device) / 1.5
            Ls = Lt - Lt.max(1, keepdim=True).values
            lu = torch.zeros(Ls.shape[0], device=device); lv = torch.zeros(Ls.shape[1], device=device)
            for _ in range(15):
                lu = -torch.logsumexp(Ls + lv[None, :], dim=1)
                lv = -torch.logsumexp(Ls + lu[:, None], dim=0)
            P = torch.exp(Ls + lu[:, None] + lv[None, :])
            P = P / P.sum(1, keepdim=True).clamp_min(1e-12)
            ent = float(-(P * torch.log2(P.clamp_min(1e-12))).sum(1).mean().item())
            I_free = float(np.log2(N_CHARS_TRAIN) - ent)
            s_ll = np.sort(ll, axis=1)
            gap = float((s_ll[:, -1] - s_ll[:, -2]).mean())
            best_I.append((I_free, ddy, ddx))
            best_g.append((gap, ddy, ddx))
    best_I.sort(reverse=True); best_g.sort(reverse=True)
    i00 = [x for x in best_I if x[1] == 0 and x[2] == 0][0][0]
    g00 = [x for x in best_g if x[1] == 0 and x[2] == 0][0][0]
    return (best_I[0][1], best_I[0][2]), best_I[0][0], i00, (best_g[0][1], best_g[0][2]), best_g[0][0], g00


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    g9 = DifferentiableGabor(2).to(device)

    print("=" * 116)
    print("READ-ONLY FORENSICS: test/task3 vs train rep=3 (FIRING-RATE DRIFT & RETINOTOPIC SHIFT CONTROL!)")
    print("=" * 116, flush=True)

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="raw")
        ev_an, pre_an, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        te3_raw = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="raw")
        te3_an = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="anscombe")
        D = U * ev_an.shape[-1]

        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        sc_t3, _ = load_scorer(a1_dir / "calib_t3.npz")
        m_full, sh_full = load_v5_v1_checkpoint(a1_dir / "full_seed_0.pt", device=device)
        m_t3, sh_t3 = load_v5_v1_checkpoint(a1_dir / "t3_cal_seed_0.pt", device=device)

        for s in range(4):
            # 1) Firing-rate ratio drift: train rep=3 vs rep=0..2 AND test/task3 vs train rep=0..3
            r_tr3 = ev_raw[s, :, :3].mean(axis=(0, 1, 3))
            r_rep3 = ev_raw[s, :, 3].mean(axis=(0, 2))
            r_tr4 = ev_raw[s].mean(axis=(0, 1, 3))
            r_te3 = te3_raw[s]["ev"][:, 0].mean(axis=(0, 2))
            log_ctrl = np.abs(np.log((r_rep3 + 0.05) / (r_tr3 + 0.05)))
            log_test = np.abs(np.log((r_te3 + 0.05) / (r_tr4 + 0.05)))
            # Mean shift in z-scored anscombe space (when zscored by train!)
            tr_c_ctrl, te_c_ctrl = preprocess_train_and_test_same_session(ev_an[s, :, :3], pre_an[s, :, :3], ev_an[s, :, 3:4], pre_an[s, :, 3:4], zscore_test_by_train=True)
            tr_c_test, te_c_test = preprocess_train_and_test_same_session(ev_an[s], pre_an[s], te3_an[s]["ev"], te3_an[s]["pre"], zscore_test_by_train=True)
            z_mean_ctrl = float(np.abs(te_c_ctrl[:, 0].mean(0)).mean())
            z_mean_test = float(np.abs(te_c_test[:, 0].mean(0)).mean())
            z_sd_ctrl = float(np.abs(te_c_ctrl[:, 0].std(0) - 1.0).mean())
            z_sd_test = float(np.abs(te_c_test[:, 0].std(0) - 1.0).mean())

            # 2) Shift grid scan on CTRL (train rep=3) vs BLIND (test/task3)
            V_ctrl = sc_t3.estimate_trial_var_from_block(tr_c_ctrl.reshape(N_CHARS_TRAIN, 3, D))
            V_test = sc_t3.estimate_trial_var_from_block(tr_c_test.reshape(N_CHARS_TRAIN, 4, D))
            sh_c, ic_b, ic_0, _, _, _ = check_shift_grid(m_t3, raw_1ch, g9, sh_t3[s], s, te_c_ctrl[:, 0].reshape(N_CHARS_TRAIN, D), sc_t3, V_ctrl, device)
            sh_t, it_b, it_0, _, _, _ = check_shift_grid(m_full, raw_1ch, g9, sh_full[s], s, te_c_test[:, 0].reshape(N_CHARS_TRAIN, D), sc_t3, V_test, device)

            # Also check test/task3 with zscore_test_by_train=False!
            _, te_c_false = preprocess_train_and_test_same_session(ev_an[s], pre_an[s], te3_an[s]["ev"], te3_an[s]["pre"], zscore_test_by_train=False)
            sh_tf, itf_b, itf_0, _, _, _ = check_shift_grid(m_full, raw_1ch, g9, sh_full[s], s, te_c_false[:, 0].reshape(N_CHARS_TRAIN, D), sc_t3, V_test, device)

            print(
                f"  [{mouse} s{s+1}] RateLogDiff: ctrl={log_ctrl.mean():.4f}(max={log_ctrl.max():.3f}) vs test={log_test.mean():.4f}(max={log_test.max():.3f}) "
                f"| Zmean: {z_mean_ctrl:.3f} vs {z_mean_test:.3f} | ZsdErr: {z_sd_ctrl:.3f} vs {z_sd_test:.3f}\n"
                f"             ShiftScan: CTRL(rep3)={str(sh_c):7s}({ic_b-ic_0:+.4f}b, I0={ic_0:.3f}) "
                f"| TEST(zTr=T)={str(sh_t):7s}({it_b-it_0:+.4f}b, I0={it_0:.3f}) "
                f"| TEST(zTr=F)={str(sh_tf):7s}({itf_b-itf_0:+.4f}b, I0={itf_0:.3f})",
                flush=True,
            )
        del m_full, m_t3; torch.cuda.empty_cache()

    print(f"\nFORENSIC CHECK DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
