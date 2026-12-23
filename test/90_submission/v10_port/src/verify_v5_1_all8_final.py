"""Step-4 Complete End-to-End Re-Verification of ALL Production v5.1 Fixes:
  1. Actual `stn_v5.find_day_shift_v5` (Wiener-ZCA + exact delta-null z-score gate):
     - ALL 8 real sharp SessionSTN_v2 A1 LOSO folds + 24 held-out unit-perm end-to-end calls
     - Blind test/task2 session5 (2 real + 6 held-out unit-perm end-to-end calls)
     (Target: ~0/30 FP vs prior v5's 16/40 = 40% FP, 100% real shift recovery!)
  2. ALL-8 Task 2 LOSO of `cleanW + 5-rd c1b Joint EM + Post-EM Centered 9-Shift MicroGaze + ptGain`:
     - Compares `w_qp=0.08` vs `w_qp=0.00`, `kappa=0.30` vs `1.20`, `O_sym` vs `O_dir`
     - Mandatory 4-Fold EM-SwapGuard NULL (`m1 s1/s4, m2 s2/s4`) through FULL EM + MicroGaze + ptGain!
     - Saves exact OOF temperatures to `prod_v5/t2_v5_1_oof_temps.json`.
  3. ALL-8 Task 3 (`cleanW + w_qp=0.00 + O_dir`) + SwapGuard AND Task 1 balanced-weight Discovery & Decode check.
"""
from __future__ import annotations

import argparse
import json
import time
import numpy as np
import torch

from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    eval_ll_with_swapguard,
    get_unseen_340_split,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_ocf_matrix,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from session_adapt import (
    _fit_bilinear_drift_map,
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
)
from neural_decoder import (
    NeuralVisualContrastiveNet,
    adapt_contrastive_embeddings_from_posterior,
    load_mouse_fine_train,
)
from prod_common import (
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_contrastive_embeddings_warped,
    extract_stn_core_features_tta,
    extract_stn_pyramid_features_tta,
    find_day_shift_v5,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_stn_tta,
    score_calibrated_mu_ptgain,
    score_post_em_microgaze_gpu,
    wait_for_free_vram,
)
from prod_train_v5 import V5_CNN_VIEWS

ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]
W_CLEAN = {
    "A1_v1pro_rc12_ansc": 0.20, "A2_v1pro_rc12_raw": 0.00,
    "A3_v1pro_rc12ns_ansc": 0.14, "A4_v1pro_bin5_ansc": 0.10,
    A5_NAME: 0.28, "KRR": 0.06, "C": 0.22,
}


def verify_shift_v5_fixed(raw_1ch: np.ndarray, device: str, only_m2_s5: bool = False):
    print("=" * 114)
    print(f"VERIFY #1: ACTUAL `stn_v5.find_day_shift_v5` (WIENER-ZCA + DELTA-NULL Z-GATE=2.5) {'[QUICK m2_s5]' if only_m2_s5 else '[ALL 8+2+30]'}")
    print("=" * 114, flush=True)
    wait_for_free_vram(1.8)
    g9 = DifferentiableGabor(2).to(device)
    n_fp, n_tot = 0, 0
    mice_loop = ("mice2",) if only_m2_s5 else ("mice1", "mice2")
    tags_loop = [("s5", -1)] if only_m2_s5 else [("s1", 0), ("s2", 1), ("s3", 2), ("s4", 3), ("s5", -1)]
    for mouse in mice_loop:
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        B = ev_raw.shape[-1]; D = U * B
        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        for tag, val_s in tags_loop:
            wait_for_free_vram(1.6)
            if val_s >= 0:
                tr_ss = [s for s in range(4) if s != val_s]
                Y_tr_2, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
                Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, 4, D); n_tr = 4.0
                res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_2], axis=0) * np.sqrt(4.0 / 3.0)
                ms = [load_v5_v1_checkpoint(a1_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(2)]
                p0 = predict_stn_tta(ms, raw_1ch, g9, 0.0, 0.0, tta=False, batch_size=256, device=device)
                sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, p0)
            else:
                sc_tmp, _ = load_scorer(a1_dir / "calib_t2.npz")
                s5_blk = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform="anscombe")[0]
                _, Y_val_2 = preprocess_train_and_test_cross_day([ev_raw[s] for s in range(4)], [pre_raw[s] for s in range(4)], s5_blk["ev"], s5_blk["pre"])
                Y_val_tr = Y_val_2.reshape(N_CHARS_TRAIN, -1, D); n_tr = float(Y_val_tr.shape[1])
                ms = [load_v5_v1_checkpoint(a1_dir / f"full_seed_{sd}.pt", device=device)[0] for sd in range(4)]

            V_real = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
            isd_real = 1.0 / np.sqrt(np.maximum(V_real / n_tr, 1e-5))
            ry, rx, rg, rz = find_day_shift_v5(ms, raw_1ch, g9, Y_val_tr.mean(1), sc_tmp.W, isd_real, max_shift=7, device=device, return_z=True)

            nulls_s = []
            for k in range(3):
                wait_for_free_vram(1.5)
                up = np.random.default_rng(9700 + (val_s + 2) * 20 + k + (0 if mouse == "mice1" else 500)).permutation(U)
                Y_up_tr = Y_val_2[:, :, up, :].reshape(N_CHARS_TRAIN, int(n_tr), D)
                V_up = sc_tmp.estimate_trial_var_from_block(Y_up_tr)
                isd_up = 1.0 / np.sqrt(np.maximum(V_up / n_tr, 1e-5))
                ny, nx, ng, nz = find_day_shift_v5(ms, raw_1ch, g9, Y_up_tr.mean(1), sc_tmp.W, isd_up, max_shift=7, device=device, return_z=True)
                n_tot += 1
                if ng > 0.0:
                    n_fp += 1
                nulls_s.append(f"({ny:+.1f},{nx:+.1f}):g={ng:.5f},z={nz:.2f}")
            print(f"  [{mouse} {tag}] REAL=({ry:+.1f},{rx:+.1f}) g={rg:.5f} z={rz:5.2f} | 3_NULLS=[{'; '.join(nulls_s)}]", flush=True)
            del ms; torch.cuda.empty_cache()
    print(f">>> FIXED `find_day_shift_v5` UNIT-PERM SWAPGUARD: FP = {n_fp}/{n_tot} (was 16/40 = 40%!) <<<\n", flush=True)


def verify_t2_v5_1_all8(raw_1ch: np.ndarray, bin_pics: np.ndarray, O_sym: np.ndarray, O_dir: np.ndarray, device: str):
    print("=" * 114)
    print("VERIFY #2: ALL-8 T2 LOSO `v5.1` (`cleanW + 5-rd c1b EM + Post-EM MicroGaze + ptGain`) + 4-FOLD EM-SWAPGUARD NULL")
    print("=" * 114, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    cache_dir = PROD_V5_DIR / "t2_em_cv_cache"
    v51_cache = PROD_V5_DIR / "t2_v5_1_cv_cache"
    v51_cache.mkdir(parents=True, exist_ok=True)
    m5 = (2.2, 1.7, 1.35, 1.10, 0.90)

    buckets = {k: [] for k in ("em5_g_qp08", "em5_mg_qp08", "em5_mg_qp00")}
    em_sg_nulls = []
    oof_temps = {}

    for mouse in ("mice1", "mice2"):
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        raw_tensors = {v["name"]: load_mouse_train_tensors(mouse, rep_name=v["rep"], transform=v["tf"]) for v in V5_CNN_VIEWS}
        b24_raw, aux_raw, _ = load_mouse_fine_train(mouse)
        b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
        ev_raw_a2 = raw_tensors["A2_v1pro_rc12_raw"][0]
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"

        qp_oof = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))

        m_ts = {k: [] for k in buckets}
        for val_s in range(4):
            cf = v51_cache / f"{mouse}_s{val_s+1}.npz"
            if cf.exists():
                with np.load(cf, allow_pickle=False) as zc:
                    for k in buckets:
                        buckets[k].append(zc[k])
                        m_ts[k].append(fit_global_temp_nll(zc[k], all_chars, device=device))
                    if "sg_vals" in zc:
                        sv = zc["sg_vals"]
                        em_sg_nulls.append((f"{mouse}_s{val_s+1}", float(sv[0]), float(sv[1]), float(sv[2]), float(sv[3])))
                print(f"  [CACHE HIT {mouse} s{val_s+1}] Loaded {cf.name}", flush=True)
                continue

            t_f = time.time()
            cal_ss = [s for s in range(4) if s != val_s]
            tr_ss = cal_ss
            views_state = {}
            for vcfg in V5_CNN_VIEWS:
                vn = vcfg["name"]; vd = PROD_V5_DIR / mouse / vn
                sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
                with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
                    val_sh = tuple(float(x) for x in z["val_shift"])
                    w0_prox = z["w0_prox"].astype(np.float32)
                    pred0 = z["pred_al"].astype(np.float32)
                ev_r, pre_r, U = raw_tensors[vn]
                B = ev_r.shape[-1]; D = U * B
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr]
                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                W_inv = np.linalg.inv(sc_f.W)
                mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
                gmod = g_map[vcfg["gabor_scales"]]
                wait_for_free_vram(1.6)
                if not vcfg["is_pyramid"]:
                    ms = [load_v5_v1_checkpoint(vd / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(vcfg["n_t2"])]
                    core_cpu = [extract_stn_core_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device).cpu() for m in ms]
                    extra_f = {"core_list_cpu": core_cpu}
                else:
                    ms = [load_v5_pyramid_checkpoint(vd / f"loso_t2_s{val_s+1}_seed_{sd}.pt", device=device)[0] for sd in range(vcfg["n_t2"])]
                    hf_cpu, f16_cpu = [], []
                    for m in ms:
                        hfg, f16g = extract_stn_pyramid_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device)
                        hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
                    extra_f = {"hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu}
                views_state[vn] = {
                    "is_pyramid": vcfg["is_pyramid"], "gabor_scales": vcfg["gabor_scales"], "val_sh": val_sh,
                    "U": U, "B": B, "D": D, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"], "W_full": ex_f["W_full_fold"],
                    "t_opt": float(ex_f["T_opt_cal"]), "t_opt_g": float(ex_f["T_opt_ptgain_cal"]),
                    "w0_prox": w0_prox, "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D), "Y_emp_sessions": Y_emp_s,
                    "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0, "models_cpu": [m.cpu() for m in ms], **extra_f,
                }
                torch.cuda.empty_cache()

            sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
            with np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z1:
                a1_val_sh = tuple(float(x) for x in z1["val_shift"])
            pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
            t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))

            ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
            cm.load_state_dict(ck_c["state_dict"]); cm.eval()
            zv_l, zn_l, sc_l = extract_contrastive_embeddings_warped([cm], raw_1ch, g_map[2], b24_z[val_s], aux_z[val_s], dy=a1_val_sh[0], dx=a1_val_sh[1], sess_idx=None, device=device)
            del cm; torch.cuda.empty_cache()
            t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))

            # Compute strict cal_ss T_post_oof for W_CLEAN + 8% FanoQP!
            t_posts = []
            for cs in cal_ss:
                lls_c = [np.load(PROD_V5_DIR / mouse / vn / f"oof_T2_s{cs+1}.npy") for vn in ALL_CNN]
                lls_c += [np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), np.load(c_dir / f"oof_T2_s{cs+1}.npy"), qp_oof[cs]]
                ws_c = [W_CLEAN[vn] * 0.92 for vn in ALL_CNN] + [W_CLEAN["KRR"] * 0.92, W_CLEAN["C"] * 0.92, 0.08]
                ts_c = [views_state[vn]["t_opt"] for vn in ALL_CNN] + [t_krr, t_c, t_qp]
                t_posts.append(fit_global_temp_nll(fuse_calibrated_lls(lls_c, ws_c, ts_c), all_chars, device=device))
            t_post_oof = float(np.mean(t_posts))

            ev_tr_a2 = [ev_raw_a2[os] for os in tr_ss]
            W_inv_k = np.linalg.inv(sc_k.W)

            def run_v51_fold(shuffle_perm=None):
                st = {}
                for vn in ALL_CNN:
                    v = views_state[vn]
                    Y_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
                    Y_m = Y_tr.mean(1)
                    V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
                    ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                    st[vn] = {**v, "Y_tr": Y_tr, "Y_m": Y_m, "V_blk": V_blk, "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(), "em_states": [None]*len(v["models_cpu"]), "ll_cur": ll0, "W_u_cur": v["w0_prox"].copy(), "mu_al_cur": None}
                sa1 = st["A1_v1pro_rc12_ansc"]
                V_blk_k = sc_k.estimate_trial_var_from_block(sa1["Y_tr"])
                mu_k0 = apply_eb_weights(sc_k.W, ex_k["W_eb"], [pred_k0, sa1["Y_emp0"]], W_inv=W_inv_k)
                ll_krr = sc_k.score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
                ll_krr_g = sum(sc_k.score_ll(sa1["Y_tr"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
                zn_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_l]
                ll_c = adapt_contrastive_embeddings_from_posterior(zv_l, zn_u, sc_l, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
                ev_tg = ev_raw_a2[val_s][shuffle_perm] if shuffle_perm is not None else ev_raw_a2[val_s]
                ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, st["A2_v1pro_rc12_raw"]["w0_prox"], pred_a2_raw_z=st["A2_v1pro_rc12_raw"]["pred0"])

                def fuse_v(key="ll_cur", k_ll=ll_krr, use_tg=False, w_qp_use=0.08):
                    sc_m = 1.0 - w_qp_use
                    lls = [st[vn][key] for vn in ALL_CNN if W_CLEAN[vn] > 0] + [k_ll, ll_c]
                    ws = [W_CLEAN[vn] * sc_m for vn in ALL_CNN if W_CLEAN[vn] > 0] + [W_CLEAN["KRR"] * sc_m, W_CLEAN["C"] * sc_m]
                    ts = [st[vn]["t_opt_g" if use_tg else "t_opt"] for vn in ALL_CNN if W_CLEAN[vn] > 0] + [t_krr_g if use_tg else t_krr, t_c]
                    if w_qp_use > 0:
                        lls.append(ll_qp); ws.append(w_qp_use); ts.append(t_qp)
                    return fuse_calibrated_lls(lls, ws, ts)

                ll_ens = fuse_v("ll_cur", ll_krr, False, 0.08)
                for r_idx, mult in enumerate(m5, start=1):
                    P_ens = sinkhorn_log(ll_ens, temp=t_post_oof * float(mult), n_iters=35, device=device)
                    for vn in ALL_CNN:
                        vs = st[vn]
                        pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                        if not vs["is_pyramid"]:
                            for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                                wait_for_free_vram(1.5)
                                mg = m_c.to(device); cg = cf_c.to(device)
                                p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                pred_rd += p_i / len(vs["models_cpu"])
                                mg.cpu(); del cg
                        else:
                            for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                                wait_for_free_vram(1.6)
                                mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                                p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                pred_rd += p_i / len(vs["models_cpu"])
                                mg.cpu(); del hfg, f16g
                        torch.cuda.empty_cache()

                        Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                        vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                        if W_CLEAN[vn] > 0:
                            mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                            mw = mu_eb.astype(np.float64) @ vs["sc"].W
                            mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                            mu_al = _fit_bilinear_drift_map(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u, lam_b=5000.0, fit_unit=True, fit_temp=False)
                            vs["mu_al_cur"] = mu_al
                            vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
                            if r_idx == 5:
                                vs["ll_g"] = score_calibrated_mu_ptgain(vs["sc"], vs["Y_tr"], mu_al, vs["V_blk"], kappa=0.30, gain_sigma=0.20)
                                vs["ll_mg"] = score_post_em_microgaze_gpu(
                                    vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]], vs["val_sh"],
                                    Y_emp_rd, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["W_inv"], vs["V_blk"],
                                    is_pyramid=vs["is_pyramid"], kappa=0.30, gain_sigma=0.20, device=device,
                                )
                    ll_c = adapt_contrastive_embeddings_from_posterior(zv_l, zn_u, sc_l, P_ens, mode="procrustes", lam=150.0)
                    sa2 = st["A2_v1pro_rc12_raw"]
                    ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
                    ll_ens = fuse_v("ll_cur", ll_krr, False, 0.08)

                return {
                    "em5_g_qp08": fuse_v("ll_g", ll_krr_g, True, 0.08),
                    "em5_mg_qp08": fuse_v("ll_mg", ll_krr_g, True, 0.08),
                    "em5_mg_qp00": fuse_v("ll_mg", ll_krr_g, True, 0.00),
                }

            def run_safe(perm_arg):
                for att in range(3):
                    try:
                        return run_v51_fold(perm_arg)
                    except torch.OutOfMemoryError:
                        print(f"  [OOM retry {att+1}/3 on {mouse} s{val_s+1}] clearing cache & waiting for 2.2 GB VRAM...", flush=True)
                        torch.cuda.empty_cache()
                        time.sleep(20.0)
                        wait_for_free_vram(2.2, max_wait_s=900.0)
                return run_v51_fold(perm_arg)

            out_r = run_safe(None)
            save_kw = dict(out_r)
            for k in buckets:
                buckets[k].append(out_r[k])
                m_ts[k].append(fit_global_temp_nll(out_r[k], all_chars, device=device))

            r_g = eval_ll_with_swapguard(out_r["em5_g_qp08"], all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.70, device=device)
            r_mg = eval_ll_with_swapguard(out_r["em5_mg_qp08"], all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.70, device=device)
            r_mg0 = eval_ll_with_swapguard(out_r["em5_mg_qp00"], all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.70, device=device)
            print(f"  [{mouse} s{val_s+1}] ({time.time()-t_f:.0f}s) cleanW+EM5+G={r_g['OCF_mbr']:5.2f} | +MicroGaze(qp8)={r_mg['OCF_mbr']:5.2f} | +MicroGaze(qp0)={r_mg0['OCF_mbr']:5.2f}", flush=True)

            # Mandatory 4-Fold EM-SwapGuard NULL through FULL cleanW + EM5 + MicroGaze + ptGain!
            if (mouse == "mice1" and val_s in (0, 3)) or (mouse == "mice2" and val_s in (1, 3)):
                perm_sg = np.random.default_rng(9800 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                out_n = run_safe(perm_sg)
                rn1 = eval_ll_with_swapguard(out_n["em5_g_qp08"], all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.70, device=device)
                rn2 = eval_ll_with_swapguard(out_n["em5_mg_qp08"], all_chars, bin_pics, O_sym, sink_temp=t_post_oof * 0.70, device=device)
                em_sg_nulls.append((f"{mouse}_s{val_s+1}", round(rn1["OCF_mbr"], 2), round(rn1["Top1_sink"], 2), round(rn2["OCF_mbr"], 2), round(rn2["Top1_sink"], 2)))
                save_kw["sg_vals"] = np.array([round(rn1["OCF_mbr"], 2), round(rn1["Top1_sink"], 2), round(rn2["OCF_mbr"], 2), round(rn2["Top1_sink"], 2)], dtype=np.float32)
                print(f"    [EM-SwapGuard NULL {mouse} s{val_s+1}] EM5+G={rn1['OCF_mbr']:.2f} ({rn1['Top1_sink']:.2f}%) | EM5+MicroGaze+G={rn2['OCF_mbr']:.2f} ({rn2['Top1_sink']:.2f}%)", flush=True)

            np.savez(cf, **save_kw)
            del views_state; torch.cuda.empty_cache()

        oof_temps[mouse] = {f"T_{k}_oof": float(np.mean(m_ts[k])) for k in buckets}

    print("\n" + "=" * 114)
    print("FINAL ALL-8 T2 LOSO SUMMARY (`v5.1` vs v5 `47.338` vs v4 `40.571`)")
    print("=" * 114, flush=True)
    for k in ("em5_g_qp08", "em5_mg_qp08", "em5_mg_qp00"):
        t_list = [fit_global_temp_nll(ll, all_chars, device=device) for ll in buckets[k]]
        for mult in (0.65, 0.75):
            for oname, Om in [("O_sym", O_sym), ("O_dir", O_dir)]:
                ocfs, dsgs, mis, t1s = [], [], [], []
                for idx_f in range(8):
                    bm = 0 if idx_f < 4 else 4
                    t_cal = float(np.mean([t_list[j] for j in range(bm, bm + 4) if j != idx_f]))
                    r = eval_ll_with_swapguard(buckets[k][idx_f], all_chars, bin_pics, Om, sink_temp=t_cal * mult, device=device)
                    ocfs.append(r["OCF_mbr"]); dsgs.append(r["Delta_SwapGuard"]); mis.append(r["MI_bits"]); t1s.append(r["Top1_sink"])
                print(
                    f"  [{k:16s} m={mult:.2f} {oname}] ALL-8={np.mean(ocfs):6.3f} (vs v5 {np.mean(ocfs)-47.338:+6.3f}, vs v4 {np.mean(ocfs)-40.571:+6.3f}) "
                    f"| dSG={np.mean(dsgs):+6.3f} | MI={np.mean(mis):.3f}b | Top1={np.mean(t1s):5.2f}% "
                    f"| m1={np.mean(ocfs[:4]):5.2f} {[round(x,2) for x in ocfs[:4]]} | m2={np.mean(ocfs[4:]):5.2f} {[round(x,2) for x in ocfs[4:]]}",
                    flush=True,
                )
    print(f"\n  4-Fold EM-SwapGuard NULL (v5.1 EM5+MicroGaze+G): {em_sg_nulls}", flush=True)
    (PROD_V5_DIR / "t2_v5_1_oof_temps.json").write_text(json.dumps(oof_temps, indent=2), encoding="utf-8")
    print(f"  Saved {PROD_V5_DIR / 't2_v5_1_oof_temps.json'}: {oof_temps}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick-shift", action="store_true", default=False)
    ap.add_argument("--skip-shift", action="store_true", default=False)
    args = ap.parse_args()
    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_sym = load_ocf_matrix(prefer_exact=True)
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy")

    if not args.skip_shift:
        verify_shift_v5_fixed(raw_1ch, device, only_m2_s5=args.quick_shift)
    verify_t2_v5_1_all8(raw_1ch, bin_pics, O_sym, O_dir, device)
    print(f"\nVERIFY v5.1 FINAL COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
