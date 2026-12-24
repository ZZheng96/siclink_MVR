"""Production v6 Task 2 ALL-8 LOSO Verifier + Mandatory 4-Fold Full EM-SwapGuard (`verify_v6_t2_all8_em.py`).

Evaluates the complete 9-View Production v6 Task 2 pipeline (ALL verified Round-6 winners integrated inside ONE
5-round `c1b` Joint Multi-View EM loop!):
  - Upgraded `A1_v6_eocf` (0.14) & `A5_v6_eocf` (0.19) [`eocf_t6 lam=50`]
  - Verified `prod_v5` `A3_v5` (0.09), `A4_v5` (0.06), `A2_v5` (0.00, feeds 8% `FanoQP-EM`), `KRR_v5` (0.04), `C_v5` (0.16, Procrustes EM)
  - NEW `V6_CrossMouse` (0.18) [Shared Core `core_ch=128` + DoG + 2-Lobe Signed Gaussian2D RF + `eocf_t6`, native `c1b` EM!]
  - NEW `D_white_gated_v6` (0.14) [Top-192 Whitened-Subspace SwiGLU + Aux + OCF-SoftCE, native Procrustes EM!]
  - NEW Track 1A `mg49_au_t065_p15` (and paired `mg25_au_t055_p05`!) across ALL 5 active CNN views at Round 5!

Computes exact analytical E[OCF_null], strict LOFO OOF temperatures (saved to `prod_v6/t2_v6_oof_temps.json`),
and full 4-Fold EM-SwapGuard NULL (`m1 s1/s4, m2 s2/s4`).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import (
    PROD_V6_DIR,
    _compute_em_shift_preds_gpu,
    eval_ll_exact_analytical,
    fit_bilinear_with_A_U,
    score_post_em_microgaze_multi_gpu,
)
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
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
    load_o_dir_matrix,
    load_scorer,
    preprocess_train_and_test_cross_day,
)
from prod_task3_v5_p1 import GRID_25_2PX
from prod_train_v6 import project_dwhite_features
from session_adapt import _fit_per_unit_session_weights, _score_calibrated_mu_direct
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    compute_shift_prox_weights,
    extract_contrastive_embeddings_warped,
    extract_stn_core_features_tta,
    extract_stn_pyramid_features_tta,
    extract_v1_pyramid_features_warped,
    find_day_shift_v5,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_stn_tta,
    wait_for_free_vram,
    warp_raw_bicubic,
)
from session_adapt import compute_rate_sim_session_weights
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    extract_v6_features_tta,
    fit_v6_gaussian_slot_c1b_em,
    load_v6_crossmouse_ckpt,
    predict_v6_tta,
)

# Clean, principled 9-view Production v6 Task 2 weights (summing to 1.00 before 8% FanoQP-EM)
W_V6_T2 = {
    "A1_v6_eocf": 0.14,
    "A2_v5": 0.00,           # EM runs strictly to update 8% FanoQP-EM
    "A3_v5": 0.09,
    "A4_v5": 0.06,
    "A5_v6_eocf": 0.19,
    "V6_CrossMouse": 0.18,
    "KRR_v5": 0.04,
    "C_v5": 0.16,
    "D_white_gated_v6": 0.14,
}
CNN_V6_SPECS = [
    dict(key="A1_v6_eocf",    kind="v1pro",      root="v6", subdir="A1_v6_eocf",           rep="rc12",    tf="anscombe", gabor_scales=2, n_t2=2, n_full=4),
    dict(key="A2_v5",         kind="v1pro",      root="v5", subdir="A2_v1pro_rc12_raw",    rep="rc12",    tf="raw",      gabor_scales=2, n_t2=2, n_full=4),
    dict(key="A3_v5",         kind="v1pro",      root="v5", subdir="A3_v1pro_rc12ns_ansc", rep="rc12_ns", tf="anscombe", gabor_scales=1, n_t2=1, n_full=3),
    dict(key="A4_v5",         kind="v1pro",      root="v5", subdir="A4_v1pro_bin5_ansc",   rep="bin5",    tf="anscombe", gabor_scales=1, n_t2=1, n_full=3),
    dict(key="A5_v6_eocf",    kind="pyramid",    root="v6", subdir="A5_v6_eocf",           rep="rc12",    tf="pow75",    gabor_scales=2, n_t2=2, n_full=4),
    dict(key="V6_CrossMouse", kind="crossmouse", root="cm", subdir="V6_CrossMouse",        rep="rc12",    tf="pow75",    gabor_scales=2, n_t2=2, n_full=4),
]
ALL_CNN_V6 = [s["key"] for s in CNN_V6_SPECS]


@torch.no_grad()
def compute_v6_crossmouse_em_shift_preds_gpu(
    models_cpu: list,
    em_states: list,
    mouse: str,
    raw_1ch: np.ndarray,
    frontend: DifferentiableGaborDoG,
    day_shift: Tuple[float, float],
    shift_coords: List[Tuple[float, float]],
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Model-outer GPU 49-shift EM-adapted prediction for `V6CrossMouseModel` (100% matched to `fit_v6_gaussian_slot_c1b_em`)."""
    M_cand = len(raw_1ch)
    ro0 = models_cpu[0].readouts[mouse]
    U, B_bins = ro0.n_units, ro0.n_bins
    D = U * B_bins
    S_grid = len(shift_coords)
    vy, vx = float(day_shift[0]), float(day_shift[1])
    out = np.zeros((S_grid, M_cand, D), dtype=np.float32)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)

    for m_c, es in zip(models_cpu, em_states):
        wait_for_free_vram(1.5)
        mg = m_c.to(device)
        mg.eval()
        try:
            ro = mg.readouts[mouse]
            sp32, _ = ro.build_spatial_masks(sess_idx=None)
            _, sp16_em = ro.build_spatial_masks(
                d_mu_override=es["d_mu"].to(device),
                d_raw_sig_override=es["d_sig"].to(device),
                d_surr_override=(es["d_surr"].to(device) if ro.use_surround else None),
            )
            fw_em = ro.feat_w.detach() + es["d_fw"].to(device)
            fnw_em = ro.fine_w.detach() + es["d_fnw"].to(device)
            T_em = (ro.temp_basis[None] + ro.temp_delta).detach() + es["d_T"].to(device)
            gn_em = es["gain"].to(device)
            bs_em = es["bias"].to(device)
            b0 = ro.shared_bias.detach()
            inv_nm = 1.0 / float(len(models_cpu))

            for si, (oy, ox) in enumerate(shift_coords):
                dy_t = torch.tensor(float(vy + oy), dtype=torch.float32, device=device)
                dx_t = torch.tensor(float(vx + ox), dtype=torch.float32, device=device)
                p_cur = np.empty((M_cand, D), dtype=np.float32)
                for st in range(0, M_cand, batch_size):
                    rb = raw_gpu[st:st + batch_size]
                    xb = frontend(warp_raw_bicubic(rb, dy_t, dx_t))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        f32, f16 = mg.core(xb)
                    hf = torch.einsum("ncp,up->nuc", f32.float().flatten(2), sp32)
                    hc = torch.einsum("ncp,up->nuc", f16.float(), sp16_em)
                    z = torch.einsum("nuc,ucr->nur", hc, fw_em) + torch.einsum("nuc,ucr->nur", hf, fnw_em)
                    y = torch.einsum("nur,urb->nub", z, T_em) + b0[None]
                    p_cur[st:st + batch_size] = (y * gn_em[None] + bs_em[None]).reshape(len(rb), D).cpu().numpy()
                out[si] += p_cur * inv_nm
        finally:
            mg.cpu()
            torch.cuda.empty_cache()
    del raw_gpu
    torch.cuda.empty_cache()
    return out


def _view_dir(spec: dict, mouse: str) -> Path:
    if spec["root"] == "v6":
        return PROD_V6_DIR / mouse / spec["subdir"]
    if spec["root"] == "v5":
        return PROD_V5_DIR / mouse / spec["subdir"]
    return PROD_V6_DIR / spec["subdir"] / mouse


def _ckpt_path(spec: dict, mouse: str, name: str) -> Path:
    if spec["root"] == "cm":
        return PROD_V6_DIR / spec["subdir"] / name
    return _view_dir(spec, mouse) / name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-tag", type=str, default="v2")
    ap.add_argument("--all8-sg", action="store_true", default=True)
    ap.add_argument("--four-fold-sg", dest="all8_sg", action="store_false")
    ap.add_argument("--active-views", type=str, default=None)
    ap.add_argument("--skip-a2-cnn", action="store_true")
    args = ap.parse_args()

    all_w_keys = list(W_V6_T2.keys())
    active_set = set(k.strip() for k in args.active_views.split(",") if k.strip()) if args.active_views else set(all_w_keys)
    skip_a2 = bool(args.skip_a2_cnn) or ("A2_v5" not in active_set)
    if skip_a2:
        assert "A1_v6_eocf" in active_set, "--skip-a2-cnn requires A1_v6_eocf in active views for FanoQP reference"
    specs_active = [s for s in CNN_V6_SPECS if s["key"] in active_set]
    cnn_load_specs = [s for s in specs_active if not (skip_a2 and s["key"] == "A2_v5")]
    active_cnn_keys = [s["key"] for s in specs_active if W_V6_T2[s["key"]] > 0.0]
    has_krr = "KRR_v5" in active_set
    has_c = "C_v5" in active_set
    has_dw = "D_white_gated_v6" in active_set
    assert "A1_v6_eocf" in active_set or (not has_c and not has_dw), "C_v5 / D_white in prod v6 reference A1_v6_eocf frame"
    print(f"[verify] active_cnn={active_cnn_keys}, krr={has_krr}, C={has_c}, dw={has_dw}, skip_a2={skip_a2}", flush=True)

    t0 = time.time()
    device = "cuda:0"
    cache_dir = PROD_V6_DIR / (f"t2_v6_cv_cache_{args.cache_tag}" if args.cache_tag else "t2_v6_cv_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = load_o_dir_matrix()
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    idx_25 = [GRID_49_3PX.index(sh) for sh in GRID_25_2PX]
    idx_49 = list(range(len(GRID_49_3PX)))
    mg_configs = [
        ("mg49_au_t065_p15", idx_49, 0.65, 0.15),
        ("mg25_au_t055_p05", idx_25, 0.55, 0.05),
    ]
    m5 = (2.2, 1.7, 1.35, 1.10, 0.90)

    buckets: Dict[str, List[np.ndarray]] = {"em5_mg49_au": [], "em5_mg25_au": [], "em5_mean": []}
    sg_nulls = []
    shift_sg_nulls = []
    oof_temps = {}

    print("=" * 124)
    print(f"PRODUCTION V6 TASK 2 ALL-8 LOSO VERIFICATION (EXACT 1.000 OOF TEMP PARITY + {'8-FOLD' if args.all8_sg else '4-FOLD'} EM-SG + LIVE SHIFT-SG)")
    print("=" * 124, flush=True)

    for mouse in ("mice1", "mice2"):
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        raw_tensors = {(s["rep"], s["tf"]): load_mouse_train_tensors(mouse, rep_name=s["rep"], transform=s["tf"]) for s in CNN_V6_SPECS}
        b24_raw, aux_raw, _ = load_mouse_fine_train(mouse)
        b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
        ev_raw_a2 = raw_tensors[("rc12", "raw")][0]
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"

        qp_oof = {}
        qp_meta_dir = (PROD_V6_DIR / mouse / "A1_v6_eocf") if skip_a2 else a2_dir
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(qp_meta_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))

        # Precompute strict OOF per-session temperatures for active CNN views (EXACT 1.000 train-serve parity with calib_t2.npz!)
        cnn_oof_t = {}
        cnn_oof_tg = {}
        for spec in cnn_load_specs:
            vk = spec["key"]
            vd = _view_dir(spec, mouse)
            cnn_oof_t[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}.npy"), all_chars, device=device) for s in range(4)]
            cnn_oof_tg[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}_ptgain.npy"), all_chars, device=device) for s in range(4)]

        m_ts = {k: [] for k in buckets}
        for val_s in range(4):
            cf = cache_dir / f"{mouse}_s{val_s+1}.npz"
            mf = cache_dir / f"{mouse}_s{val_s+1}_meta.json"
            if cf.exists() and mf.exists():
                with np.load(cf, allow_pickle=False) as zc:
                    for k in buckets:
                        buckets[k].append(zc[k])
                        m_ts[k].append(fit_global_temp_nll(zc[k], all_chars, device=device))
                meta = json.loads(mf.read_text())
                if "sg" in meta:
                    sg_nulls.append(meta["sg"])
                if "shift_sg" in meta:
                    shift_sg_nulls.append(meta["shift_sg"])
                print(f"  [CACHE HIT {mouse} s{val_s+1}]", flush=True)
                continue

            t_f = time.time()
            cal_ss = [s for s in range(4) if s != val_s]
            tr_ss = cal_ss

            # Unsupervised cross-view consensus shift across {A1_v6_eocf, A5_v6_eocf} (SwapGuard-clean: both return 0 on NULL!)
            consensus_sh = (0.0, 0.0)
            best_g = 0.0
            for cname in [k for k in ("A1_v6_eocf", "A5_v6_eocf") if k in active_set]:
                with np.load(PROD_V6_DIR / mouse / cname / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zc_s:
                    cg = float(zc_s["shift_gain"]) if "shift_gain" in zc_s else 0.0
                    if cg > best_g:
                        best_g = cg
                        consensus_sh = tuple(float(x) for x in zc_s["val_shift"])

            views_state = {}
            for spec in cnn_load_specs:
                vk = spec["key"]
                vd = _view_dir(spec, mouse)
                sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
                with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
                    val_sh = tuple(float(x) for x in z["val_shift"])
                    sh_g_v = float(z["shift_gain"]) if "shift_gain" in z else (1.0 if val_sh != (0.0, 0.0) else 0.0)
                    w0_prox = z["w0_prox"].astype(np.float32)
                    pred0 = z["pred_al"].astype(np.float32)
                    tr_sh_v = z["tr_shifts"].astype(np.float32) if "tr_shifts" in z else None
                ev_r, pre_r, U = raw_tensors[(spec["rep"], spec["tf"])]
                B = ev_r.shape[-1]; D = U * B
                Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr]

                need_repred = (sh_g_v == 0.0 and best_g > 0.0 and val_sh == (0.0, 0.0))
                if need_repred:
                    val_sh = consensus_sh
                    if tr_sh_v is not None:
                        w0_rate = compute_rate_sim_session_weights([ev_r[os] for os in tr_ss], ev_r[val_s], tau=0.60)
                        w0_prox = compute_shift_prox_weights(w0_rate, tr_sh_v, val_sh, sigma_px=2.5)
                    print(f"    [Consensus Shift Fallback {mouse} s{val_s+1} {vk}] (0,0) -> {val_sh}", flush=True)

                wait_for_free_vram(1.6)
                if spec["kind"] == "v1pro":
                    gmod = g_map[spec["gabor_scales"]]
                    ms = [load_v5_v1_checkpoint(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    if need_repred:
                        pred0 = predict_stn_tta(ms, raw_1ch, gmod, val_sh[0], val_sh[1], sess_idx=None, tta=True, is_pyramid=False, device=device)
                    core_cpu = [extract_stn_core_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device).cpu() for m in ms]
                    extra_f = {"core_list_cpu": core_cpu}
                elif spec["kind"] == "pyramid":
                    gmod = g_map[spec["gabor_scales"]]
                    ms = [load_v5_pyramid_checkpoint(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    if need_repred:
                        pred0 = predict_stn_tta(ms, raw_1ch, gmod, val_sh[0], val_sh[1], sess_idx=None, tta=True, is_pyramid=True, device=device)
                    hf_cpu, f16_cpu = [], []
                    for m in ms:
                        hfg, f16g = extract_stn_pyramid_features_tta(m, raw_1ch, gmod, val_sh[0], val_sh[1], tta=True, device=device)
                        hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
                    extra_f = {"hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu}
                else:
                    ms = [load_v6_crossmouse_ckpt(_ckpt_path(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    if need_repred:
                        pred0 = predict_v6_tta(ms, mouse, raw_1ch, fe_dog, val_sh[0], val_sh[1], sess_idx=None, tta=True, device=device)
                    hf_cpu, f16_cpu = [], []
                    for m in ms:
                        hfg, f16g = extract_v6_features_tta(m, mouse, raw_1ch, fe_dog, val_sh[0], val_sh[1], tta=True, device=device)
                        hf_cpu.append(hfg.cpu()); f16_cpu.append(f16g.cpu()); del hfg, f16g
                    extra_f = {"hf_list_cpu": hf_cpu, "f16_list_cpu": f16_cpu}

                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
                W_inv = np.linalg.inv(sc_f.W)
                mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)

                # Strict LOFO OOF temperatures from cal_ss (100% matched to calib_t2.npz!)
                t_opt_oof = float(np.mean([cnn_oof_t[vk][cs] for cs in cal_ss]))
                t_opt_g_oof = float(np.mean([cnn_oof_tg[vk][cs] for cs in cal_ss]))

                views_state[vk] = {
                    "kind": spec["kind"], "gabor_scales": spec["gabor_scales"], "val_sh": val_sh,
                    "U": U, "B": B, "D": D, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"], "W_full": ex_f["W_full_fold"],
                    "t_opt": t_opt_oof, "t_opt_g": t_opt_g_oof,
                    "w0_prox": w0_prox, "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D), "Y_val_4d": Y_val,
                    "Y_emp_sessions": Y_emp_s, "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0,
                    "models_cpu": [m.cpu() for m in ms], **extra_f,
                }
                torch.cuda.empty_cache()

            if skip_a2:
                views_state["A2_v5"] = dict(views_state["A1_v6_eocf"])

            # KRR_v5
            t_krr = t_krr_g = None
            if has_krr:
                sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
                W_inv_k = np.linalg.inv(sc_k.W)
                pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
                t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
                t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))

            a1_val_sh = views_state["A1_v6_eocf"]["val_sh"]
            # C_v5
            t_c = None
            if has_c:
                ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
                cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
                cm.load_state_dict(ck_c["state_dict"]); cm.eval()
                zv_c, zn_c, sc_c = extract_contrastive_embeddings_warped([cm], raw_1ch, g_map[2], b24_z[val_s], aux_z[val_s], dy=a1_val_sh[0], dx=a1_val_sh[1], sess_idx=None, device=device)
                del cm; torch.cuda.empty_cache()
                t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))

            # D_white_gated_v6 (5 seeds!)
            t_dw = None
            if has_dw:
                dw_ms = []
                P_y_dw, P_a_dw = None, None
                for sd in range(5):
                    d_ck = torch.load(dw_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", map_location="cpu", weights_only=False)
                    if P_y_dw is None:
                        P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
                    dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
                    dm.load_state_dict(d_ck["state_dict"]); dm.eval()
                    dw_ms.append(dm)
                V_dw_val, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, a1_val_sh[0], a1_val_sh[1], ref_stats=ref_stats, device=device)
                X_dw_val = project_dwhite_features(views_state["A1_v6_eocf"]["Y_val_4d"], aux_z[val_s], P_y_dw, P_a_dw)
                _, zv_dw, zn_dw, sc_dw = score_dwhite_models(dw_ms, X_dw_val, sess_idx=None, V_query=V_dw_val, return_embs=True, device=device)
                for dm in dw_ms:
                    del dm
                torch.cuda.empty_cache()
                t_dw = float(np.mean([fit_global_temp_nll(np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))

            # Strict LOFO T_post_oof for Round-0 ensemble over active views
            t_posts = []
            for cs in cal_ss:
                lls_c = [np.load(_view_dir(spec, mouse) / f"oof_T2_s{cs+1}.npy") for spec in specs_active if W_V6_T2[spec["key"]] > 0]
                ws_c = [W_V6_T2[spec["key"]] * 0.92 for spec in specs_active if W_V6_T2[spec["key"]] > 0]
                ts_c = [views_state[spec["key"]]["t_opt"] for spec in specs_active if W_V6_T2[spec["key"]] > 0]
                if has_krr:
                    lls_c.append(np.load(krr_dir / f"oof_T2_s{cs+1}.npy")); ws_c.append(W_V6_T2["KRR_v5"] * 0.92); ts_c.append(t_krr)
                if has_c:
                    lls_c.append(np.load(c_dir / f"oof_T2_s{cs+1}.npy")); ws_c.append(W_V6_T2["C_v5"] * 0.92); ts_c.append(t_c)
                if has_dw:
                    lls_c.append(np.load(dw_dir / f"oof_T2_s{cs+1}.npy")); ws_c.append(W_V6_T2["D_white_gated_v6"] * 0.92); ts_c.append(t_dw)
                lls_c.append(qp_oof[cs]); ws_c.append(0.08); ts_c.append(t_qp)
                t_posts.append(fit_global_temp_nll(fuse_calibrated_lls(lls_c, ws_c, ts_c), all_chars, device=device))
            t_post_oof = float(np.mean(t_posts))
            ev_tr_a2 = [ev_raw_a2[os] for os in tr_ss]

            def run_v6_fold(shuffle_perm=None):
                st = {}
                for vk in views_state:
                    v = views_state[vk]
                    Y_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
                    Y_m = Y_tr.mean(1)
                    V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
                    ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                    st[vk] = {**v, "Y_tr": Y_tr, "Y_m": Y_m, "V_blk": V_blk, "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(), "em_states": [None]*len(v["models_cpu"]), "ll_cur": ll0, "W_u_cur": v["w0_prox"].copy(), "mu_al_cur": None, "A_U_cur": None}
                ll_krr = ll_krr_g = None
                if has_krr:
                    sa1 = st["A1_v6_eocf"]
                    V_blk_k = sc_k.estimate_trial_var_from_block(sa1["Y_tr"])
                    mu_k0 = apply_eb_weights(sc_k.W, ex_k["W_eb"], [pred_k0, sa1["Y_emp0"]], W_inv=W_inv_k)
                    ll_krr = sc_k.score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
                    ll_krr_g = sum(sc_k.score_ll(sa1["Y_tr"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
                ll_c = ll_dw = None
                zn_c_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_c] if has_c else None
                zn_dw_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_dw] if has_dw else None
                if has_c:
                    ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_u, sc_c, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
                if has_dw:
                    ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_u, sc_dw, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
                ev_tg = ev_raw_a2[val_s][shuffle_perm] if shuffle_perm is not None else ev_raw_a2[val_s]
                ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, st["A2_v5"]["w0_prox"], pred_a2_raw_z=st["A2_v5"]["pred0"])

                def fuse_v(key="ll_cur", k_ll=ll_krr, use_tg=False):
                    act_cnns = [vk for vk in active_cnn_keys]
                    lls = [st[vk][key] for vk in act_cnns]
                    ws = [W_V6_T2[vk] * 0.92 for vk in act_cnns]
                    ts = [st[vk]["t_opt_g" if use_tg else "t_opt"] for vk in act_cnns]
                    if has_krr:
                        lls.append(k_ll); ws.append(W_V6_T2["KRR_v5"] * 0.92); ts.append(t_krr_g if use_tg else t_krr)
                    if has_c:
                        lls.append(ll_c); ws.append(W_V6_T2["C_v5"] * 0.92); ts.append(t_c)
                    if has_dw:
                        lls.append(ll_dw); ws.append(W_V6_T2["D_white_gated_v6"] * 0.92); ts.append(t_dw)
                    lls.append(ll_qp); ws.append(0.08); ts.append(t_qp)
                    return fuse_calibrated_lls(lls, ws, ts)

                ll_ens = fuse_v("ll_cur", ll_krr, False)
                for r_idx, mult in enumerate(m5, start=1):
                    P_ens = sinkhorn_log(ll_ens, temp=t_post_oof * float(mult), n_iters=35, device=device)
                    for vk in list(st.keys()):
                        vs = st[vk]
                        if vk == "A2_v5" and skip_a2:
                            vs["pred_cur"] = st["A1_v6_eocf"]["pred_cur"].copy()
                            vs["W_u_cur"] = st["A1_v6_eocf"]["W_u_cur"].copy()
                            continue
                        pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                        if vs["kind"] == "v1pro":
                            for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                                wait_for_free_vram(1.4)
                                mg = m_c.to(device); cg = cf_c.to(device)
                                p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                pred_rd += p_i / len(vs["models_cpu"])
                                mg.cpu(); del cg
                        elif vs["kind"] == "pyramid":
                            for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                                wait_for_free_vram(1.5)
                                mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                                p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                pred_rd += p_i / len(vs["models_cpu"])
                                mg.cpu(); del hfg, f16g
                        else:
                            for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                                wait_for_free_vram(1.5)
                                mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                                p_i, vs["em_states"][i] = fit_v6_gaussian_slot_c1b_em(mg, mouse, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                pred_rd += p_i / len(vs["models_cpu"])
                                mg.cpu(); del hfg, f16g
                        torch.cuda.empty_cache()

                        Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                        vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                        if W_V6_T2[vk] > 0:
                            mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                            mw = mu_eb.astype(np.float64) @ vs["sc"].W
                            mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                            mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u)
                            vs["mu_al_cur"] = mu_al; vs["A_U_cur"] = A_U
                            vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
                            if r_idx == 5:
                                if vs["kind"] == "crossmouse":
                                    pg = compute_v6_crossmouse_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], mouse, raw_1ch, fe_dog, vs["val_sh"], GRID_49_3PX, batch_size=256, device=device)
                                else:
                                    pg = _compute_em_shift_preds_gpu(vs["models_cpu"], vs["em_states"], raw_1ch, g_map[vs["gabor_scales"]], vs["val_sh"], GRID_49_3PX, is_pyramid=(vs["kind"] == "pyramid"), batch_size=256, device=device)
                                mres = score_post_em_microgaze_multi_gpu(pg, GRID_49_3PX, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"], configs=mg_configs, A_U=A_U, kappa=0.30, gain_sigma=0.20, device=device)
                                vs["ll_mg49"] = mres["mg49_au_t065_p15"]
                                vs["ll_mg25"] = mres["mg25_au_t055_p05"]
                                del pg
                    if has_c:
                        ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_u, sc_c, P_ens, mode="procrustes", lam=150.0)
                    if has_dw:
                        ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_u, sc_dw, P_ens, mode="procrustes", lam=150.0)
                    sa2 = st["A2_v5"]
                    ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
                    ll_ens = fuse_v("ll_cur", ll_krr, False)

                v_diags = {}
                if shuffle_perm is None:
                    for vk in active_cnn_keys:
                        r_v = eval_ll_exact_analytical(st[vk]["ll_mg49"], all_chars, O_dir, sink_temp=st[vk]["t_opt_g"] * 0.65, device=device)
                        v_diags[vk] = round(r_v["OCF"], 2)
                    non_cnn_d = []
                    if has_krr:
                        non_cnn_d.append(("KRR_v5", ll_krr_g, t_krr_g))
                    if has_c:
                        non_cnn_d.append(("C_v5", ll_c, t_c))
                    if has_dw:
                        non_cnn_d.append(("D_white_v6", ll_dw, t_dw))
                    non_cnn_d.append(("FanoQP", ll_qp, t_qp))
                    for nm_d, ll_d, td_d in non_cnn_d:
                        r_v = eval_ll_exact_analytical(ll_d, all_chars, O_dir, sink_temp=td_d * 0.65, device=device)
                        v_diags[nm_d] = round(r_v["OCF"], 2)

                return {
                    "em5_mg49_au": fuse_v("ll_mg49", ll_krr_g, True),
                    "em5_mg25_au": fuse_v("ll_mg25", ll_krr_g, True),
                    "em5_mean": ll_ens,
                    "view_ocfs": v_diags,
                }

            out_r = run_v6_fold(None)
            v_diags = out_r.pop("view_ocfs")
            for k in buckets:
                buckets[k].append(out_r[k])
                m_ts[k].append(fit_global_temp_nll(out_r[k], all_chars, device=device))

            r49 = eval_ll_exact_analytical(out_r["em5_mg49_au"], all_chars, O_dir, sink_temp=t_post_oof * 0.65, device=device)
            r25 = eval_ll_exact_analytical(out_r["em5_mg25_au"], all_chars, O_dir, sink_temp=t_post_oof * 0.65, device=device)
            rm = eval_ll_exact_analytical(out_r["em5_mean"], all_chars, O_dir, sink_temp=t_post_oof * 0.65, device=device)
            print(f"  [{mouse} s{val_s+1}] ({time.time()-t_f:4.0f}s) v6_mean={rm['OCF']:5.2f} | v6+mg25_au={r25['OCF']:5.2f} | v6+mg49_au={r49['OCF']:5.2f} (dSG={r49['ex_dSG']:+5.2f}, MI={r49['MI']:.3f}b, T1={r49['Top1']:5.2f}%)", flush=True)
            print(f"    [Rd5 Per-View OCF] {v_diags}", flush=True)

            meta = {"view_ocfs": v_diags}
            # Live consensus shift-finder SwapGuard on mice1 s1 & mice2 s2 (re-runs find_day_shift_v5 on unit-permuted Y!)
            if (mouse == "mice1" and val_s == 0) or (mouse == "mice2" and val_s == 1):
                sh_sg_rec = {"fold": f"{mouse}_s{val_s+1}"}
                for vk_sh in [k for k in ("A1_v6_eocf", "A5_v6_eocf") if k in views_state]:
                    vs_sh = views_state[vk_sh]
                    perm_u = np.random.default_rng(7950 + val_s + (0 if mouse == "mice1" else 50)).permutation(vs_sh["U"])
                    Y_up = vs_sh["Y_val_4d"][:, :, perm_u, :].reshape(N_CHARS_TRAIN, 4, vs_sh["D"])
                    V_up = vs_sh["sc"].estimate_trial_var_from_block(Y_up)
                    isd_up = 1.0 / np.sqrt(np.maximum(V_up / 4.0, 1e-5))
                    wait_for_free_vram(1.6)
                    ms_g = [m.to(device) for m in vs_sh["models_cpu"]]
                    dy_n, dx_n, g_n, z_n = find_day_shift_v5(
                        ms_g, raw_1ch, g_map[vs_sh["gabor_scales"]], Y_up.mean(1), vs_sh["sc"].W, isd_up,
                        max_shift=7, is_pyramid=(vs_sh["kind"] == "pyramid"), device=device, return_z=True,
                    )
                    for m in ms_g:
                        m.cpu()
                    torch.cuda.empty_cache()
                    sh_sg_rec[vk_sh] = {"shift": [float(dy_n), float(dx_n)], "g": round(float(g_n), 5), "z": round(float(z_n), 2)}
                meta["shift_sg"] = sh_sg_rec
                shift_sg_nulls.append(sh_sg_rec)
                print(f"    [LIVE SHIFT-SG NULL {mouse} s{val_s+1}] {sh_sg_rec}", flush=True)

            run_sg_this = args.all8_sg or (mouse == "mice1" and val_s in (0, 3)) or (mouse == "mice2" and val_s in (1, 3))
            if run_sg_this:
                perm_sg = np.random.default_rng(9800 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
                out_n = run_v6_fold(perm_sg)
                rn49 = eval_ll_exact_analytical(out_n["em5_mg49_au"], all_chars, O_dir, sink_temp=t_post_oof * 0.65, device=device)
                rn25 = eval_ll_exact_analytical(out_n["em5_mg25_au"], all_chars, O_dir, sink_temp=t_post_oof * 0.65, device=device)
                sg_rec = {"fold": f"{mouse}_s{val_s+1}", "mg49_null": round(rn49["OCF"], 2), "mg49_t1": round(rn49["Top1"], 2), "mg25_null": round(rn25["OCF"], 2), "mg25_t1": round(rn25["Top1"], 2)}
                meta["sg"] = sg_rec
                sg_nulls.append(sg_rec)
                print(f"    [V6 EM-SG NULL {mouse} s{val_s+1}] {sg_rec}", flush=True)

            np.savez(cf, **out_r)
            mf.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            del views_state, out_r
            torch.cuda.empty_cache()

        oof_temps[mouse] = {f"T_{k}_oof": float(np.mean(m_ts[k])) for k in buckets}

    print("\n" + "=" * 124)
    print("FINAL ALL-8 T2 LOSO SUMMARY — PRODUCTION V6 (9-VIEW INTEGRATED EM + mg49_au vs v5.1 47.801 vs live v5 47.338)")
    print("=" * 124, flush=True)
    summary = {}
    for k in ("em5_mean", "em5_mg25_au", "em5_mg49_au"):
        t_list = [fit_global_temp_nll(ll, all_chars, device=device) for ll in buckets[k]]
        for mult in (0.60, 0.65, 0.70):
            ocfs, dsgs, mis, t1s = [], [], [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                tc = float(np.mean([t_list[j] for j in range(bm, bm + 4) if j != fi]))
                r = eval_ll_exact_analytical(buckets[k][fi], all_chars, O_dir, sink_temp=tc * mult, device=device)
                ocfs.append(r["OCF"]); dsgs.append(r["ex_dSG"]); mis.append(r["MI"]); t1s.append(r["Top1"])
            mo = float(np.mean(ocfs))
            summary[f"{k}_m{mult:.2f}"] = {
                "ALL8": mo, "d_vs_v5": mo - 47.338, "d_vs_v51": mo - 47.801,
                "ex_dSG": float(np.mean(dsgs)), "MI": float(np.mean(mis)), "Top1": float(np.mean(t1s)),
                "m1": float(np.mean(ocfs[:4])), "m2": float(np.mean(ocfs[4:])), "folds": [round(x, 3) for x in ocfs],
            }
            print(
                f"  [{k:14s} m={mult:.2f}] ALL8={mo:6.3f} (vs v5 {mo-47.338:+6.3f}, vs v5.1 {mo-47.801:+6.3f}) "
                f"ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b T1={np.mean(t1s):5.2f}% "
                f"| m1={np.mean(ocfs[:4]):5.2f} {[round(x,2) for x in ocfs[:4]]} | m2={np.mean(ocfs[4:]):5.2f} {[round(x,2) for x in ocfs[4:]]}",
                flush=True,
            )
    print(f"\n  EM-SwapGuard NULL ({len(sg_nulls)} folds): {sg_nulls}", flush=True)
    print(f"  Live Shift-SG NULL ({len(shift_sg_nulls)} folds): {shift_sg_nulls}", flush=True)
    (PROD_V6_DIR / "t2_v6_oof_temps.json").write_text(json.dumps(oof_temps, indent=2), encoding="utf-8")
    (PROD_V6_DIR / "t2_v6_all8_summary.json").write_text(json.dumps({"summary": summary, "oof_temps": oof_temps, "sg_nulls": sg_nulls, "shift_sg_nulls": shift_sg_nulls}, indent=2), encoding="utf-8")
    print(f"  Saved t2_v6_oof_temps.json: {oof_temps}", flush=True)
    print(f"\n>>> VERIFY V6 T2 ALL-8 COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


if __name__ == "__main__":
    main()
