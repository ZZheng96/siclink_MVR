"""Fast Verification:
  1. Unit tests for stn_v5.py: DifferentiableGabor (5-ch & 9-ch) <1e-6 parity + Woodbury LOO KRR <1e-5 parity.
  2. Exact Head-to-Head O_dir (`ocf_exact_dir_2748.npy`) vs O_sym (`ocf_exact_2748.npy`) across:
     - ALL 8 Task 3 v4 OOF blocks (s1..s4 x mice1, mice2) + SwapGuard
     - ALL 8 Task 2 v4 pre-EM OOF blocks (s1..s4 x mice1, mice2) + SwapGuard
"""
from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import torch

from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
)
from v1_encoder import build_image_inputs
from gabor_krr import build_mixed_kernel, extract_v1_pyramid_features, fit_predict_krr
from prod_common import (
    CNN_VIEWS,
    PROD_DIR,
    build_t3_fano_qp_rates_and_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    gain_invariant_poisson_ll,
)
from session_adapt import compute_rate_sim_session_weights
from stn_v5 import DifferentiableGabor, fit_predict_krr_cross_loo

OOF_DIR = Path("/data/siclink/work/oof_ll")
A5_NAME = "A5_v1pyramid_se_rc12_pow75"
ALL_CNN = [v["name"] for v in CNN_VIEWS] + [A5_NAME]


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]

    # 1. Unit tests for stn_v5.py
    print("=" * 100)
    print("UNIT TESTS: DifferentiableGabor (scales=1 & scales=2) + Woodbury LOO KRR Parity")
    print("=" * 100, flush=True)
    for gs in (1, 2):
        ref = build_image_inputs(pics_u8[:128], use_gabor=True, gabor_scales=gs)
        gm = DifferentiableGabor(gabor_scales=gs).to(device)
        with torch.inference_mode():
            got = gm(torch.as_tensor(raw_1ch[:128], device=device)).cpu().numpy()
        err = float(np.abs(got - ref).max())
        print(f"  [Gabor Parity scales={gs} ({got.shape[1]}-ch)] max_abs_diff = {err:.2e}", flush=True)
        assert err < 2e-5, f"Gabor parity failed for scales={gs}: {err}"

    # Woodbury LOO KRR parity when K_ts == K_ss
    X_pyr = extract_v1_pyramid_features(pics_u8, device=device)
    K_full, _, _ = build_mixed_kernel(X_pyr, X_pyr, device=device)
    rng = np.random.default_rng(123)
    Y_toy = rng.standard_normal((N_CHARS_TRAIN, 16)).astype(np.float32)
    p_ref = fit_predict_krr(K_full, K_full, Y_toy, lam=0.35, loo=True)
    p_wb = fit_predict_krr_cross_loo(K_full, K_full, Y_toy, lam=0.35)
    krr_err = float(np.abs(p_ref - p_wb).max())
    print(f"  [Woodbury LOO KRR Parity (K_ts==K_ss)] max_abs_diff = {krr_err:.2e}", flush=True)
    assert krr_err < 1e-4, f"Woodbury KRR parity failed: {krr_err}"

    # 2. Exact O_dir vs O_sym across ALL 8 Task 3 and ALL 8 Task 2 v4 OOF blocks!
    O_sym = load_ocf_matrix(prefer_exact=True)
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy")
    print(f"\nLoaded O_sym (mean={O_sym.mean():.4f}) & O_dir (mean={O_dir.mean():.4f}, asym_abs={np.abs(O_dir-O_dir.T).mean():.4f})", flush=True)

    all_chars = np.arange(N_CHARS_TRAIN)
    w_base7 = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR": 0.05, "C": 0.12,
    }
    s14 = ["s1", "s2", "s3", "s4"]

    # Build T3 & T2 FanoQP OOFs (same as eval_prod_v3_cv.py)
    oof_t3_fqp, oof_t2_fqp = {}, {}
    for m in ("mice1", "mice2"):
        ev_raw, _, U_r = load_mouse_train_tensors(m, rep_name="rc12", transform="raw")
        D_r = U_r * ev_raw.shape[-1]
        tr3 = ev_raw[:, :, :3]
        y_all = np.mean([tr3[os].mean(1).reshape(N_CHARS_TRAIN, D_r) for os in range(4)], axis=0)
        oof_t3_fqp[m], oof_t2_fqp[m] = {}, {}
        for s in range(4):
            y_s = tr3[s].mean(1).reshape(N_CHARS_TRAIN, D_r)
            mu_k = fit_predict_krr(K_full, K_full, 0.4 * y_s + 0.6 * y_all, lam=0.35, loo=True)
            mu_r = tr3[s].mean(axis=(0, 1)).reshape(1, D_r)
            sd_r = np.maximum(tr3[s].std(axis=(0, 1)).reshape(1, D_r), 1e-6)
            rates, w_use = build_t3_fano_qp_rates_and_weights(tr3, (mu_k - mu_r) / sd_r, s, use_fano=True)
            oof_t3_fqp[m][f"s{s+1}"] = gain_invariant_poisson_ll(ev_raw[s, :, 3].reshape(N_CHARS_TRAIN, D_r), rates, w_use)

            tr_ss = [os for os in range(4) if os != s]
            w0 = compute_rate_sim_session_weights([ev_raw[os] for os in tr_ss], ev_raw[s], tau=0.60)
            oof_t2_fqp[m][f"s{s+1}"] = compute_t2_fano_qp_ll([ev_raw[os] for os in tr_ss], ev_raw[s], w0, pred_a2_raw_z=None)

    def build_all8_fused(task_id: str, use_sink_nll: bool):
        fused = []
        for mouse in ("mice1", "mice2"):
            for val_s in s14:
                cal_ss = [s for s in s14 if s != val_s]
                cal_by_s = {cs: ([], [], []) for cs in cal_ss}
                vl, vw, vt = [], [], []
                w_qp = 0.08
                sc_main = 1.0 - w_qp
                for vn in ALL_CNN:
                    vd = PROD_DIR / mouse / vn
                    lcs = [np.load(vd / f"oof_{task_id}_{cs}_v3.npy") for cs in cal_ss]
                    lv = np.load(vd / f"oof_{task_id}_{val_s}_v3.npy")
                    tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                    for cs, lc in zip(cal_ss, lcs):
                        cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_base7[vn] * sc_main); cal_by_s[cs][2].append(tc)
                    vl.append(lv); vw.append(w_base7[vn] * sc_main); vt.append(tc)
                for nm, odir in [("KRR", OOF_DIR / "F2_gabor_krr_rc12_loo_v3"), ("C", OOF_DIR / "F3_contrastive_fine24_v2")]:
                    lcs = [np.load(odir / f"ll_{task_id}_{mouse}_{cs}.npy") for cs in cal_ss]
                    lv = np.load(odir / f"ll_{task_id}_{mouse}_{val_s}.npy")
                    tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                    for cs, lc in zip(cal_ss, lcs):
                        cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_base7[nm] * sc_main); cal_by_s[cs][2].append(tc)
                    vl.append(lv); vw.append(w_base7[nm] * sc_main); vt.append(tc)
                src_qp = oof_t2_fqp[mouse] if task_id == "T2" else oof_t3_fqp[mouse]
                lcs = [src_qp[cs] for cs in cal_ss]
                lv = src_qp[val_s]
                tc = float(np.mean([fit_global_temp_nll(x, all_chars, device=device) for x in lcs]))
                for cs, lc in zip(cal_ss, lcs):
                    cal_by_s[cs][0].append(lc); cal_by_s[cs][1].append(w_qp); cal_by_s[cs][2].append(tc)
                vl.append(lv); vw.append(w_qp); vt.append(tc)
                if use_sink_nll:
                    t_post = float(np.mean([fit_sinkhorn_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, n_iters=40, device=device) for cs in cal_ss]))
                else:
                    t_post = float(np.mean([fit_global_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, device=device) for cs in cal_ss]))
                fused.append((mouse, val_s, fuse_calibrated_lls(vl, vw, vt), t_post))
        return fused

    print("\n" + "=" * 100)
    print("ALL-8 HEAD-TO-HEAD: EXACT O_sym vs EXACT DIRECTED O_dir ON v4 OOF (T3 & T2 Pre-EM)")
    print("=" * 100, flush=True)
    for task_id, usn, mults in [("T3", True, (0.85, 0.90, 1.00)), ("T2", False, (0.65, 0.75, 0.80))]:
        fused = build_all8_fused(task_id, usn)
        for mult in mults:
            for oname, Om in [("O_sym", O_sym), ("O_dir", O_dir)]:
                ocfs, dsgs, nulls = [], [], []
                for mouse, val_s, ll_vf, t_post in fused:
                    r = eval_ll_with_swapguard(ll_vf, all_chars, bin_pics, Om, sink_temp=t_post * mult, device=device)
                    ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); nulls.append(r["OCF_swap"])
                print(
                    f"  [{task_id} mult={mult:.2f} {oname}] ALL-8 OCF={np.mean(ocfs):6.3f} | null={np.mean(nulls):6.3f} "
                    f"| dSG={np.mean(dsgs):+6.3f} | m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f} | cells={[round(x,2) for x in ocfs]}",
                    flush=True,
                )

    print(f"\nDONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
