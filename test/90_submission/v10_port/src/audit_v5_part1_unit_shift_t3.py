"""Step 2 Break-It Audit Part 1:
  1. Unit parity deep-dive: DifferentiableGabor TF32 vs IEEE FP32 (<1e-6 check!),
     Woodbury LOO KRR with K_ts != K_ss (exact naive LOO comparison!), per-seed shift spread.
  2. Re-verify verify_v5_all8_t1_t3.py + Leave-One-View-Out ablation on ALL-8 T3 & ALL-8 T2 pre-EM
     (checking if C_v5 or any other view hurts v5!).
  3. Brutal Unit-Perm (5 perms x 8 folds = 40 nulls) + Rot-180 (8 nulls) Stress Test of
     find_day_shift_v5 on sharp SessionSTN_v2 A1 LOSO folds + blind session5 + test/task3 shift check!
"""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import torch

from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
)
from v1_encoder import build_image_inputs
from gabor_krr import build_mixed_kernel, fit_predict_krr
from prod_common import (
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_v1_pyramid_features_warped,
    find_day_shift_v5,
    fit_predict_krr_cross_loo,
    load_v5_v1_checkpoint,
    predict_stn_tta,
)
from prod_train_v5 import V5_CNN_VIEWS

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]


def part1_unit_tests(pics_u8: np.ndarray, raw_1ch: np.ndarray, device: str):
    print("=" * 108)
    print("PART 1A: DifferentiableGabor FP32 vs TF32 & Cross-Shift Woodbury LOO KRR (K_ts != K_ss)")
    print("=" * 108, flush=True)

    for gs in (1, 2):
        ref = build_image_inputs(pics_u8[:128], use_gabor=True, gabor_scales=gs)
        gm = DifferentiableGabor(gabor_scales=gs).to(device)
        # Default CUDA (TF32 enabled)
        prev_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = True
        with torch.inference_mode():
            got_tf32 = gm(torch.as_tensor(raw_1ch[:128], device=device)).cpu().numpy()
        # Strict IEEE FP32
        torch.backends.cudnn.allow_tf32 = False
        with torch.inference_mode():
            got_fp32 = gm(torch.as_tensor(raw_1ch[:128], device=device)).cpu().numpy()
        # CPU FP32
        with torch.inference_mode():
            got_cpu = DifferentiableGabor(gabor_scales=gs)(torch.as_tensor(raw_1ch[:128])).numpy()
        torch.backends.cudnn.allow_tf32 = prev_tf32
        print(
            f"  [Gabor scales={gs} ({ref.shape[1]}-ch)] "
            f"CUDA(TF32) max_err={np.abs(got_tf32 - ref).max():.2e} | "
            f"CUDA(FP32) max_err={np.abs(got_fp32 - ref).max():.2e} | "
            f"CPU(FP32) max_err={np.abs(got_cpu - ref).max():.2e}",
            flush=True,
        )

    # Woodbury LOO KRR with NON-EQUAL K_ts != K_ss (dy=2.5, dx=-3.5)!
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    N_sub = 400
    X_s, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch[:N_sub], 1.0, -3.5, ref_stats=ref_stats, device=device)
    X_t, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch[:N_sub], -2.0, 2.5, ref_stats=ref_stats, device=device)
    K_ss, _, _ = build_mixed_kernel(X_s, X_s, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)
    K_ts, _, _ = build_mixed_kernel(X_t, X_s, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)
    rng = np.random.default_rng(999)
    Y_sub = rng.standard_normal((N_sub, 12)).astype(np.float32)
    pred_wb = fit_predict_krr_cross_loo(K_ss, K_ts, Y_sub, lam=0.35)
    # Exact brute-force leave-one-out on 24 chars
    max_err_cross = 0.0
    for c in range(24):
        keep = [i for i in range(N_sub) if i != c]
        A_loo = K_ss[np.ix_(keep, keep)].astype(np.float64) + 0.35 * np.eye(N_sub - 1)
        alpha_loo = np.linalg.solve(A_loo, Y_sub[keep].astype(np.float64))
        p_true = (K_ts[c, keep].astype(np.float64) @ alpha_loo).astype(np.float32)
        max_err_cross = max(max_err_cross, float(np.abs(pred_wb[c] - p_true).max()))
    print(f"  [Woodbury Cross-Shift LOO (K_ts != K_ss, 24 exact brute-force LOO checks)] max_abs_diff = {max_err_cross:.2e}", flush=True)

    # Per-seed shift consistency across full_seed_*.pt for all 5 CNN views
    print("\n  [Per-Seed Learned Canonical Shift Spread (max std across seeds, px)]:", flush=True)
    for mouse in ("mice1", "mice2"):
        parts = []
        for vcfg in V5_CNN_VIEWS:
            vd = PROD_V5_DIR / mouse / vcfg["name"]
            shs = np.stack([torch.load(vd / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)["sess_shifts"] for sd in range(vcfg["n_full"])], axis=0)
            parts.append(f"{vcfg['name'][:2]}={shs.std(0).max():.3f}px")
        print(f"    {mouse}: " + ", ".join(parts), flush=True)

    # Compare v4 C_v2 vs v5 C_v5
    v4_c_p = Path("/data/siclink/work/oof_ll/F3_contrastive_fine24_v2/summary.json")
    if v4_c_p.exists():
        v4_c = json.loads(v4_c_p.read_text())["cells"]
        print("\n  [Family C Comparison: v4 F3_contrastive_fine24_v2 vs v5 C_contrastive_fine24_v5]:", flush=True)
        for m in ("mice1", "mice2"):
            v5_c = json.loads((PROD_V5_DIR / m / "C_contrastive_fine24_v5/done_v5.json").read_text())
            print(
                f"    {m}: T1 v4={v4_c[f'T1_{m}']['OCF_mbr']:.2f} vs v5={v5_c['T1_ocf']:.2f} | "
                f"T2 v4={v4_c[f'T2_{m}']['OCF_mbr']:.2f} vs v5={v5_c['T2_all4_ocf']:.2f} | "
                f"T3 v4={v4_c[f'T3_{m}']['OCF_mbr']:.2f} vs v5={v5_c['T3_all4_ocf']:.2f}",
                flush=True,
            )


def part2_lovo_ablation(bin_pics: np.ndarray, O_sym: np.ndarray, O_dir: np.ndarray, device: str):
    print("\n" + "=" * 108)
    print("PART 1B: LEAVE-ONE-VIEW-OUT ABLATION ON ALL-8 TASK 3 (O_dir) & ALL-8 TASK 2 PRE-EM (O_sym)")
    print("=" * 108, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    w_base = {
        "A1_v1pro_rc12_ansc": 0.21, "A2_v1pro_rc12_raw": 0.21,
        "A3_v1pro_rc12ns_ansc": 0.13, "A4_v1pro_bin5_ansc": 0.08,
        A5_NAME: 0.20, "KRR_v5": 0.05, "C_contrastive_fine24_v5": 0.12,
    }
    views7 = ALL_CNN + ["KRR_v5", "C_contrastive_fine24_v5"]

    for task_id, usn, mult, O_use in [("T3", True, 0.90, O_dir), ("T2", False, 0.75, O_sym)]:
        # Preload all OOF LLs and single-view NLL temps
        oof = {}
        t_sv = {}
        for m in ("mice1", "mice2"):
            for vn in views7:
                vd = PROD_V5_DIR / m / vn
                for s in range(4):
                    ll = np.load(vd / f"oof_{task_id}_s{s+1}.npy")
                    oof[(m, vn, s)] = ll
                    t_sv[(m, vn, s)] = fit_global_temp_nll(ll, all_chars, device=device)

        print(f"\n  --- {task_id} ALL-8 Leave-One-View-Out (7v Base + Drop Each View) ---", flush=True)
        for drop_v in [None] + views7:
            ocfs, dsgs, mis = [], [], []
            for m in ("mice1", "mice2"):
                for vs in range(4):
                    cs_l = [s for s in range(4) if s != vs]
                    cal_by_s = {cs: ([], [], []) for cs in cs_l}
                    vl, vw, vt = [], [], []
                    for vn in views7:
                        if vn == drop_v:
                            continue
                        tc = float(np.mean([t_sv[(m, vn, cs)] for cs in cs_l]))
                        for cs in cs_l:
                            cal_by_s[cs][0].append(oof[(m, vn, cs)]); cal_by_s[cs][1].append(w_base[vn]); cal_by_s[cs][2].append(tc)
                        vl.append(oof[(m, vn, vs)]); vw.append(w_base[vn]); vt.append(tc)
                    if usn:
                        t_post = float(np.mean([fit_sinkhorn_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, n_iters=40, device=device) for cs in cs_l]))
                    else:
                        t_post = float(np.mean([fit_global_temp_nll(fuse_calibrated_lls(*cal_by_s[cs]), all_chars, device=device) for cs in cs_l]))
                    r = eval_ll_with_swapguard(fuse_calibrated_lls(vl, vw, vt), all_chars, bin_pics, O_use, sink_temp=t_post * mult, device=device)
                    ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mis.append(r["MI_bits"])
            lbl = "ALL_7V" if drop_v is None else f"drop_{drop_v[:10]}"
            print(
                f"    [{lbl:16s}] ALL-8={np.mean(ocfs):6.3f} | dSG={np.mean(dsgs):+6.3f} | MI={np.mean(mis):.3f}b "
                f"| m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f}",
                flush=True,
            )


def part3_shift_sg_brutal(raw_1ch: np.ndarray, device: str):
    print("\n" + "=" * 108)
    print("PART 1C: BRUTAL UNIT-PERM (40 NULLS) + ROT-180 (8 NULLS) STRESS TEST OF find_day_shift_v5 + test/task3 SHIFT CHECK")
    print("=" * 108, flush=True)
    g9 = DifferentiableGabor(2).to(device)
    raw_rot180 = raw_1ch[:, :, ::-1, ::-1].copy()

    n_fp_up, n_tot_up = 0, 0
    n_fp_rot, n_tot_rot = 0, 0
    real_gains, up_gains, rot_gains = [], [], []

    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"

        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, 4, D); Y_m = Y_val_tr.mean(1)
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_2], axis=0) * np.sqrt(4.0 / 3.0)

            ms = [load_v5_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(2)]
            p_ref = predict_stn_tta(ms, raw_1ch, g9, 0.0, 0.0, tta=False, is_pyramid=False, batch_size=512, device=device)
            sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, p_ref)
            V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
            isd = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))

            # Real shift with current gate_min=0.0008 AND ungated (gate_min=0.0)
            ry, rx, rg = find_day_shift_v5(ms, raw_1ch, g9, Y_m, sc_tmp.W, isd, max_shift=7, gate_min=0.0008, device=device)
            ry0, rx0, rg0 = find_day_shift_v5(ms, raw_1ch, g9, Y_m, sc_tmp.W, isd, max_shift=7, gate_min=0.0, device=device)
            real_gains.append((f"{mouse}_s{val_s+1}", (ry, rx), rg, (ry0, rx0), rg0))

            # 5 independent unit-perm nulls using ALL 2 models (matching production!)
            up_str = []
            for k in range(5):
                up = np.random.default_rng(8100 + val_s * 10 + k + (0 if mouse == "mice1" else 500)).permutation(U)
                Y_up_tr = Y_val_2[:, :, up, :].reshape(N_CHARS_TRAIN, 4, D)
                V_up = sc_tmp.estimate_trial_var_from_block(Y_up_tr)
                isd_up = 1.0 / np.sqrt(np.maximum(V_up / 4.0, 1e-5))
                ny, nx, ng = find_day_shift_v5(ms, raw_1ch, g9, Y_up_tr.mean(1), sc_tmp.W, isd_up, max_shift=7, gate_min=0.0008, device=device)
                n_tot_up += 1
                if ng > 0.0:
                    n_fp_up += 1
                up_gains.append((f"{mouse}_s{val_s+1}_p{k}", (ny, nx), ng))
                up_str.append(f"({ny:+.1f},{nx:+.1f}):{ng:.5f}")

            # 180-deg rotated glyph null
            gy_r, gx_r, gg_r = find_day_shift_v5(ms, raw_rot180, g9, Y_m, sc_tmp.W, isd, max_shift=7, gate_min=0.0008, device=device)
            n_tot_rot += 1
            if gg_r > 0.0:
                n_fp_rot += 1
            rot_gains.append((f"{mouse}_s{val_s+1}", (gy_r, gx_r), gg_r))

            print(
                f"  [{mouse} s{val_s+1}] REAL=({ry:+.1f},{rx:+.1f}) g={rg:.5f} (ungated=({ry0:+.1f},{rx0:+.1f}):{rg0:.5f}) "
                f"| ROT180=({gy_r:+.1f},{gx_r:+.1f}):{gg_r:.5f} | UP_5=[{', '.join(up_str)}]",
                flush=True,
            )
            del ms; torch.cuda.empty_cache()

        # Check blind session5 against 5 unit-perm nulls too
        sc_t2, _ = load_scorer(a1_dir / "calib_t2.npz")
        s5_blk = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform="anscombe")[0]
        _, Y_s5 = preprocess_train_and_test_cross_day([ev_raw[s] for s in range(4)], [pre_raw[s] for s in range(4)], s5_blk["ev"], s5_blk["pre"])
        Y_s5_tr = Y_s5.reshape(N_CHARS_TRAIN, -1, D); n_tr = float(Y_s5_tr.shape[1])
        V_s5 = sc_t2.estimate_trial_var_from_block(Y_s5_tr)
        isd_s5 = 1.0 / np.sqrt(np.maximum(V_s5 / n_tr, 1e-5))
        ms_f = [load_v5_v1_checkpoint(a1_dir / f"full_seed_{sd}.pt", device=device)[0] for sd in range(4)]
        sy, sx, sg = find_day_shift_v5(ms_f, raw_1ch, g9, Y_s5_tr.mean(1), sc_t2.W, isd_s5, max_shift=7, gate_min=0.0008, device=device)
        s5_nulls = []
        for k in range(3):
            up = np.random.default_rng(9100 + k + (0 if mouse == "mice1" else 50)).permutation(U)
            Y_up = Y_s5[:, :, up, :].reshape(N_CHARS_TRAIN, -1, D)
            V_up = sc_t2.estimate_trial_var_from_block(Y_up)
            isd_up = 1.0 / np.sqrt(np.maximum(V_up / n_tr, 1e-5))
            ny, nx, ng = find_day_shift_v5(ms_f, raw_1ch, g9, Y_up.mean(1), sc_t2.W, isd_up, max_shift=7, gate_min=0.0008, device=device)
            s5_nulls.append(f"({ny:+.1f},{nx:+.1f}):{ng:.5f}")
        print(f"  [{mouse} BLIND s5] REAL=({sy:+.1f},{sx:+.1f}) g={sg:.5f} | UP_3=[{', '.join(s5_nulls)}]", flush=True)

        # Read-only check: does test/task3 have ANY relative shift vs train/s1..s4?
        te3_blks = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="anscombe")
        sc_t3, _ = load_scorer(a1_dir / "calib_t3.npz")
        full_sh = np.load(a1_dir / "full_shifts.npy")
        for s in range(4):
            tr_c, te_c = preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], te3_blks[s]["ev"], te3_blks[s]["pre"], zscore_test_by_train=True)
            Y_te1 = te_c[:, 0].reshape(N_CHARS_TRAIN, D)
            V_s = sc_t3.estimate_trial_var_from_block(tr_c.reshape(N_CHARS_TRAIN, 4, D))
            isd_3 = 1.0 / np.sqrt(np.maximum(V_s, 1e-5))
            # Check relative shift around full_sh[s] using seed 0 on small [-3..+3] grid
            m0 = ms_f[0]
            scores_3 = []
            for ddy in (-2, -1, 0, 1, 2):
                for ddx in (-2, -1, 0, 1, 2):
                    p = predict_stn_tta([m0], raw_1ch, g9, float(full_sh[s, 0] + ddy), float(full_sh[s, 1] + ddx), sess_idx=s, tta=False, batch_size=512, device=device)
                    ll = sc_t3.score_ll(Y_te1, p, V_query=V_s, n_trials=1.0, kappa=0.5, use_calibration=True)
                    # Sinkhorn sharpness proxy (10 iters)
                    Lt = torch.as_tensor(ll, dtype=torch.float32, device=device) / 1.5
                    Ls = Lt - Lt.max(1, keepdim=True).values
                    lu = torch.zeros(Ls.shape[0], device=device); lv = torch.zeros(Ls.shape[1], device=device)
                    for _ in range(12):
                        lu = -torch.logsumexp(Ls + lv[None, :], dim=1)
                        lv = -torch.logsumexp(Ls + lu[:, None], dim=0)
                    P = torch.exp(Ls + lu[:, None] + lv[None, :])
                    P = P / P.sum(1, keepdim=True).clamp_min(1e-12)
                    ent = float(-(P * torch.log2(P.clamp_min(1e-12))).sum(1).mean().item())
                    scores_3.append((float(np.log2(N_CHARS_TRAIN) - ent), ddy, ddx))
            scores_3.sort(reverse=True)
            s00 = [x for x in scores_3 if x[1] == 0 and x[2] == 0][0]
            print(f"  [{mouse} test/task3 s{s+1}] best_rel_shift=({scores_3[0][1]:+d},{scores_3[0][2]:+d}) I={scores_3[0][0]:.4f}b vs (0,0)={s00[0]:.4f}b (delta={scores_3[0][0]-s00[0]:+.4f}b)", flush=True)

        del ms_f; torch.cuda.empty_cache()

    print(f"\n>>> SHIFT-SG SUMMARY (current gate_min=0.0008): Unit-Perm FP = {n_fp_up}/{n_tot_up} | Rot-180 FP = {n_fp_rot}/{n_tot_rot} <<<", flush=True)


def main():
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_sym = load_ocf_matrix(prefer_exact=True)
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy")

    part1_unit_tests(pics_u8, raw_1ch, device)
    part2_lovo_ablation(bin_pics, O_sym, O_dir, device)
    part3_shift_sg_brutal(raw_1ch, device)
    print(f"\nAUDIT PART 1 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
