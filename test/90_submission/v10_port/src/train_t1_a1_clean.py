"""Independent Task-1 SessionSTN A1 models trained ONLY on the 2,408 seen training characters.

Follows AlexBingo prod_train_v5.py T1 calibration protocol (Apache-2.0 recipe, clean local paths):
- seen_idx (2,408 chars) for training; unseen_idx (340 chars) strictly held out from training for OOS CV & calibration.
- epochs=85, batch_size=64, lr=3e-3, temp_rank=6, per_unit_temp=True, dilated_res=True, 2-DOF SessionSTN with non-zero init_shifts.
- Honest LOFO-across-sessions calibration on unseen_idx; saves raw OOF LLs.
- Blind inference on pool340_bowen gray glyphs (pixel-exact stimuli): T0(300)-anchor macroscopic block-shift search,
  session-specific readout at total shift, calibrated scorer n_trials=20, kappa=0.30. Saves raw blind LLs atomically.
External predictions are never touched here.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import (
    CalibratedWhitenedScorer,
    get_unseen_340_split,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
)
from v1_encoder import compute_whitener, build_image_inputs
from prod_common import preprocess_train_and_test_same_session, fit_global_temp_nll
from stn_v5 import DifferentiableGabor, train_session_stn_v1pro, predict_stn_tta
from session_adapt import detect_train_sess_unit_mask
from probe2c_aligned_training_poc import estimate_train_v1_shifts
from prod_task1_v5 import find_block_shift_t0_v5
from pair_ocf import score_many

OUT_ROOT = Path(r"D:\data\siclink\work\t1_a1_cal")
POOL_NPZ = Path(r"D:\WORK\siclink\test\90_submission\pool340_bowen.npz")


def main():
    global OUT_ROOT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--init-from", default=None, help="Optional directory containing cached per-mouse init_t1.npy to reuse")
    args = ap.parse_args()
    OUT_ROOT = Path(args.out_root)
    seed_off = args.seed_offset
    device = "cuda:0"
    torch.cuda.set_per_process_memory_fraction(0.16, device=device)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    pics_u8, bin_pics = load_train_pictures()
    bin_pics = np.asarray(bin_pics, dtype=np.float32)
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    img_9ch = build_image_inputs(pics_u8, use_gabor=True, gabor_scales=2)

    pool = np.load(POOL_NPZ)
    pool_gray = pool["gray340"].astype(np.float32)
    pool_bin_u8 = pool["bin340"].astype(np.uint8)
    raw_pool_1ch = (pool_gray / 255.0)[:, None, :, :]

    seen_idx, unseen_idx = get_unseen_340_split()
    N = len(raw_1ch)
    gabor_mod = DifferentiableGabor(gabor_scales=2).to(device).eval()

    out = {
        "seen_idx": seen_idx.astype(np.int64),
        "unseen_idx": unseen_idx.astype(np.int64),
        "bin340": pool_bin_u8,
    }
    summary = {"cv": {}, "blind": {}}

    for mouse in ("mice1", "mice2"):
        tm = time.time()
        print(f"\n================ T1 A1 clean {mouse} ================", flush=True)
        mdir = OUT_ROOT / mouse
        mdir.mkdir(parents=True, exist_ok=True)
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, "rc12", "anscombe")
        ev_raw = np.asarray(ev_raw, dtype=np.float32)
        pre_raw = np.asarray(pre_raw, dtype=np.float32)
        B = ev_raw.shape[-1]
        D = U * B

        Y_t1_list = []
        for s in range(4):
            tr_s, ev_s = preprocess_train_and_test_same_session(ev_raw[s, seen_idx], pre_raw[s, seen_idx], ev_raw[s], pre_raw[s])
            arr = np.asarray(ev_s, dtype=np.float32).copy()
            arr[seen_idx] = np.asarray(tr_s, dtype=np.float32)
            Y_t1_list.append(arr)
        res_t1 = np.concatenate([(Y_t1_list[s][seen_idx] - Y_t1_list[s][seen_idx].mean(1, keepdims=True)).reshape(-1, D) for s in range(4)], axis=0) * np.sqrt(4.0 / 3.0)
        W_t1 = compute_whitener(res_t1, alpha=0.60)
        su_mask_t1 = detect_train_sess_unit_mask([ev_raw[s, seen_idx] for s in range(4)], ratio_thresh=4.0)

        init_p = mdir / "init_t1.npy"
        init_src = Path(args.init_from) / mouse / "init_t1.npy" if args.init_from else None
        if init_p.exists():
            init_t1 = np.load(init_p)
            print(f"  [cache] init_t1 {np.round(init_t1, 2).tolist()}", flush=True)
        elif init_src is not None and init_src.exists():
            init_t1 = np.load(init_src)
            np.save(init_p, init_t1)
            print(f"  [reused init_from] init_t1 {np.round(init_t1, 2).tolist()}", flush=True)
        else:
            t0 = time.time()
            init_t1 = estimate_train_v1_shifts(img_9ch, Y_t1_list, seen_idx, W_t1, U, B, su_mask_t1, device=device, seed=5200 + seed_off)
            np.save(init_p, init_t1)
            print(f"  [init_t1 computed in {time.time() - t0:.1f}s] {np.round(init_t1, 2).tolist()}", flush=True)

        ck_p = mdir / "t1_cal_seed_0.pt"
        if ck_p.exists():
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            m = ck["model"].to(device).eval()
            sh = ck["sh"]
            print(f"  [cache] t1_cal_seed_0.pt sh={np.round(sh, 2).tolist()}", flush=True)
        else:
            t0 = time.time()
            m, sh = train_session_stn_v1pro(
                raw_1ch, Y_t1_list, seen_idx, W_t1, init_t1, U, B, su_mask_t1, gabor_mod,
                temp_rank=6, per_unit_temp=True, dilated_res=True,
                epochs=85, batch_size=64, lr=3e-3, seed=(6100 if mouse == "mice1" else 6113) + seed_off, device=device,
            )
            torch.save({"model": m.cpu(), "sh": sh}, ck_p)
            m = m.to(device).eval()
            print(f"  [trained t1_cal_seed_0.pt in {time.time() - t0:.1f}s] sh={np.round(sh, 2).tolist()}", flush=True)

        np.save(mdir / "t1_shifts.npy", sh.astype(np.float32))

        # Predict unseen_idx on all 4 sessions (OOS characters)
        preds_un = np.zeros((4, len(unseen_idx), D), dtype=np.float32)
        for s in range(4):
            preds_un[s] = predict_stn_tta([m], raw_1ch[unseen_idx], gabor_mod, float(sh[s, 0]), float(sh[s, 1]), sess_idx=s, tta=True, device=device)

        # LOFO-across-sessions calibration & raw OOF LL (official prod_train_v5 lines 275-289)
        ll_oof_raw = np.zeros((4, len(unseen_idx), len(unseen_idx)), dtype=np.float32)
        t_sess_list = []
        for fit_pair, eval_pair in (((0, 1), (2, 3)), ((2, 3), (0, 1))):
            sc_cv1 = CalibratedWhitenedScorer(alpha=0.30)
            sc_full_basis = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds_un.mean(axis=0))
            sc_cv1.W = sc_full_basis.W.copy()
            sc_cv1.V_base = sc_full_basis.V_base.copy()
            Y_fit = np.concatenate([Y_t1_list[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in fit_pair], axis=0)
            M_fit = np.concatenate([preds_un[s] for s in fit_pair], axis=0)
            V_fit = np.mean([
                sc_cv1.estimate_trial_var_from_block(Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D))
                for s in fit_pair
            ], axis=0)
            sc_cv1.fit_calibration(Y_fit, M_fit, V_cal=V_fit, n_trials=4.0)
            for s in eval_pair:
                Y_un_tr = Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D)
                V_blk = sc_cv1.estimate_trial_var_from_block(Y_un_tr)
                ll_s = sc_cv1.score_ll(Y_un_tr.mean(1), preds_un[s], V_query=V_blk, n_trials=4.0, kappa=0.5, use_calibration=True)
                ll_oof_raw[s] = ll_s.astype(np.float32)
                t_sess_list.append(float(fit_global_temp_nll(ll_s, np.arange(len(unseen_idx)), device=device)))
        t_opt_sess = float(np.mean(t_sess_list))
        out[f"oof_ll_s_{mouse}"] = ll_oof_raw  # (4, 340, 340), row/col local to unseen_idx

        # Full OOS calibration for blind inference (calibrated strictly on unseen_idx, never on pool340 or test labels)
        sc_t1 = CalibratedWhitenedScorer(alpha=0.30).fit_basis(res_t1, preds_un.mean(axis=0))
        Y_un_cal = np.concatenate([Y_t1_list[s][unseen_idx].mean(1).reshape(len(unseen_idx), D) for s in range(4)], axis=0)
        Mu_un_cal = np.concatenate([preds_un[s] for s in range(4)], axis=0)
        V_un_cal = np.mean([
            sc_t1.estimate_trial_var_from_block(Y_t1_list[s][unseen_idx].reshape(len(unseen_idx), 4, D))
            for s in range(4)
        ], axis=0)
        sc_t1.fit_calibration(Y_un_cal, Mu_un_cal, V_cal=V_un_cal, n_trials=4.0)
        out[f"t_sess_{mouse}"] = np.array(t_opt_sess, dtype=np.float64)

        # Blind T1 per-session decoding LLs (raw, 20-trial query)
        te_blks = load_mouse_test_blocks(mouse, "task1", rep_name="rc12", transform="anscombe")
        for s in range(4):
            blk = [b for b in te_blks if b["session"] == f"session{s + 1}"][0]
            sids = np.asarray([str(x) for x in blk["sample_ids"]])
            _, te_c = preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], blk["ev"], blk["pre"], zscore_test_by_train=False)
            Y_tr_s = np.asarray(te_c, dtype=np.float32).reshape(340, 20, D)
            Ym = Y_tr_s.mean(1)
            Ym_c = Ym - Ym.mean(0, keepdims=True)
            V_blk = sc_t1.estimate_trial_var_from_block(Y_tr_s)

            bsh, g_best, g_00 = find_block_shift_t0_v5(
                m, (float(sh[s, 0]), float(sh[s, 1])), raw_pool_1ch[:300], gabor_mod, Ym_c, V_blk, sc_t1,
                sess_idx=s, max_shift=5, margin_gap=0.30, device=device,
            )
            mu = predict_stn_tta(
                [m], raw_pool_1ch, gabor_mod, float(bsh[0]), float(bsh[1]), sess_idx=s,
                per_model_shifts=[(float(sh[s, 0]), float(sh[s, 1]))], tta=True, device=device,
            )
            mu_c = mu - mu[:300].mean(0, keepdims=True)
            ll_b = sc_t1.score_ll(Ym_c, mu_c, V_query=V_blk, n_trials=20.0, kappa=0.30, use_calibration=True)
            out[f"blind_ll_{mouse}_s{s + 1}"] = ll_b.astype(np.float32)
            out[f"blind_sids_{mouse}_s{s + 1}"] = sids
            out[f"block_shift_{mouse}_s{s + 1}"] = np.array(bsh, dtype=np.float32)
            print(f"  [blind {mouse} s{s+1}] bsh={bsh} gap {g_00:.3f}->{g_best:.3f} ll_std={float(ll_b.std()):.2f} t_sess_cv={t_opt_sess:.3f}", flush=True)

        # Quick CV exact OCF (single-session LOFO calibrated + 4-session summed LL for ~16-trial effective sharpness)
        gt_local = np.arange(len(unseen_idx))
        pair_batch, meta = [], []
        for s in range(4):
            z = ll_oof_raw[s] / max(t_opt_sess, 1e-6)
            from scipy.optimize import linear_sum_assignment
            from siclink_core import sinkhorn_log
            for md in ("argmax", "hung", "sk_1.0", "sk_2.0"):
                if md == "argmax":
                    p = z.argmax(1)
                elif md == "hung":
                    r, c = linear_sum_assignment(-z)
                    p = np.empty(len(r), dtype=int); p[r] = c
                else:
                    tau = float(md.split("_")[1])
                    p = sinkhorn_log(z, temp=tau, n_iters=40).argmax(1)
                pair_batch.append((unseen_idx[p], unseen_idx[gt_local]))
                meta.append((f"s{s+1}", md))
        # 4-session posterior sum (rows still local 340, average LL then decode)
        z_sum = sum(ll_oof_raw[s] / max(float(fit_global_temp_nll(ll_oof_raw[s], gt_local, device=device)), 1e-6) for s in range(4)) / 4.0
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-z_sum)
        p_sum_hung = np.empty(len(r), dtype=int); p_sum_hung[r] = c
        pair_batch.append((unseen_idx[p_sum_hung], unseen_idx[gt_local]))
        meta.append(("sum4sess", "hung"))

        scs = score_many(pair_batch)
        cv_res = {}
        for k, sc in zip(meta, scs):
            cv_res.setdefault(k[0], {})[k[1]] = round(float(sc.mean()), 4)
        # Aggregate single-session per-mode mean
        per_mode_all = {}
        for md in ("argmax", "hung", "sk_1.0", "sk_2.0"):
            per_mode_all[md] = round(float(np.mean([cv_res[f"s{s+1}"][md] for s in range(4)])), 4)
        summary["cv"][mouse] = {"per_session": cv_res, "single_sess_mean": per_mode_all, "sum4sess_hung_ocf": round(float(scs[-1].mean()), 4),
                                "t_opt_sess": round(t_opt_sess, 4)}
        print(f"[CV T1 A1 clean {mouse}] single_sess_mean={per_mode_all} sum4sess_hung={summary['cv'][mouse]['sum4sess_hung_ocf']}", flush=True)

        del m
        torch.cuda.empty_cache()
        print(f"{mouse} T1 done in {time.time() - tm:.1f}s", flush=True)

    # Atomic save of LLs
    tmp = OUT_ROOT / "t1_a1_ll_writing.npz"
    np.savez(tmp, **out)
    os.replace(tmp, OUT_ROOT / "t1_a1_ll.npz")
    (OUT_ROOT / "cv_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL T1 A1 CLEAN DONE in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
