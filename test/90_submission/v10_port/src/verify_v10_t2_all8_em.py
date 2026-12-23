"""Production v10 Task 2 ALL-8 LOSO Verifier (`verify_v10_t2_all8_em.py`):
5-Seed Triple-`NeuroCLIP` (`nc_ansc` + `nc_pow75` + `nc_cm`, `MG49`) + Multi-Seed `V8C_A5Core_HiRes4`
+ `SupEM_Aff6` (In-EM Woodbury LOO-Ridge + `ptGain` + Gated 6-DOF Affine `z_gate=2.5`) + Post-EM `B_nc_vis` / `Z_nc` / KRR.

Zero-leakage validation guarantees:
  1. Verifies exact `T_ratio == 1.000000` 2-pass OOF calibration parity across `V8C_A5Core_HiRes4` & all 3 `NeuroCLIP` families.
  2. Unit-tests exact Woodbury LOO-Ridge parity (`< 1e-4`) and `max|H_jj^LOO| < 1e-5`.
  3. Runs 100% STRICT Nested-LOFO (outer fold `fi` NEVER touches any family temp, unary temp, `w_nc`, `lam_gw`, or `t_pg`!).
  4. Runs FULL 8/8 3-way TRUE neural-unit-permutation SwapGuard (`ColPermAbl`, `E2E_SG`, `TrueUC_SG` permuting actual `U`
     neural units prior to whitening & `encode_neural`), Shift/Aff6-SG `0/8` null FP check, PLUS Stage 4 full-EM TRUE
     unit-permutation verification across all 8 folds on the winning configuration.
  5. Writes strictly under `/data/siclink/work/prod_v10/`; reads `prod_v5..v9` strictly read-only.

Modular `--parts` (100% cache-resumable):
  - `stage1`: Fast Stage-1 ablations on cached `v8.1` & `SupEM_Aff6` (5-sd Triple-NC `tta9`/`mg49_t05`/`mg49_t10` + `B_nc_vis` + `Z_nc` + LOO-KRR)
  - `stage2_nc`: Full ALL-8 `SupEM_Aff6` (`10v v8` + In-EM 5-sd Triple-NC + `B_nc_vis`) + 8/8 `E2E_SG` + `m1 s1` 2-DOF check
  - `stage2_v8c`: Full ALL-8 `SupEM_Aff6` (`11v +V8C_A5Core_HiRes4` + In-EM 5-sd Triple-NC + `B_nc_vis`) + 8/8 `E2E_SG` + `m1 s1` 2-DOF check
  - `stage3_eval`: Full head-to-head Strict Nested-LOFO (1D & 2D) + Fixed-param LOFO + 8/8 3-way `TrueUC_SG` + exports `t2_v10_all8_summary.json`
  - `stage4_true_up_em`: Full 8/8 end-to-end 5-round EM on TRUE unit-permuted neural inputs for the winning variant!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from exp_r6_track1_t2_upgrades import (
    PROD_V6_DIR,
    eval_ll_exact_analytical,
    fit_bilinear_with_A_U,
    score_post_em_microgaze_multi_gpu,
)
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
from exp_r7_fk3_encoder_poc import fit_v7_slot_c1b_em
from exp_r8_t2_gw_and_transport import (
    build_unsupervised_signal_embedding,
    build_unsupervised_signal_subspace_4rep,
    sinkhorn_gpu_t,
    warp_raw_affine6_bicubic,
)
from exp_r9_neuroclip_poc import (
    NeuroCLIPNet,
    fit_unit_spatial_whitener,
    make_dual_channel_neural,
)
from exp_r9_t2_super_em import (
    OUT_DIR as SUP_R9_DIR,
    compute_em_shift_preds_affine6_gpu,
    extract_cnn_feats_affine6_tta,
    run_post_em_joint_kernel_gw,
    run_post_em_parallel_loo_krr_gw,
    unit_test_joint_kernel_loo,
)
from exp_r10_neuroclip_v2_poc import (
    CM_DIR,
    POW75_DIR,
    PROD_V10_DIR,
    NeuroCLIPCrossMouseNet,
    NeuroCLIPPow75Net,
)
from gabor_krr import build_mixed_kernel
from neural_decoder import (
    NeuralVisualContrastiveNet,
    adapt_contrastive_embeddings_from_posterior,
    load_mouse_fine_train,
)
from prod_common import (
    apply_eb_weights,
    compute_t2_fano_qp_ll,
    fit_global_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    preprocess_train_and_test_cross_day,
)
from prod_task3_v5_p1 import GRID_9_1PX, GRID_25_2PX
from prod_train_v6 import project_dwhite_features
from prod_train_v8 import PROD_V8_DIR, V7CM_DIR, load_v7cm_ckpt
from prod_train_v10 import ANSC_DIR, MG_CFGS_PROD, V8C_DIR, load_v8c_ckpt
from session_adapt import (
    _fit_per_unit_session_weights,
    _score_calibrated_mu_direct,
    compute_rate_sim_session_weights,
)
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    PROD_V5_DIR,
    DifferentiableGabor,
    compute_shift_prox_weights,
    extract_contrastive_embeddings_warped,
    extract_v1_pyramid_features_warped,
    fit_pyramid_slot_c1b_em,
    fit_v1pro_slot_c1b_em,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    wait_for_free_vram,
)
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    fit_v6_gaussian_slot_c1b_em,
    load_v6_crossmouse_ckpt,
)
from verify_v8_t2_all8_em import (
    ALL_CNN_V8,
    CNN_V8_SPECS,
    W_V8_T2,
    build_rich_b_all,
    compute_dual_subspace_gw_potential,
    run_post_em_dual_gw,
)

V10_CV_DIR = PROD_V10_DIR / "t2_v10_cv"
NC_FAMS = ("ansc", "pow75", "cm")
NC_DIRS = {"ansc": ANSC_DIR, "pow75": POW75_DIR, "cm": CM_DIR}

# Clean 11-view Production v10 Task 2 CNN+aux weights (summing to 1.00 before 8% FanoQP-EM)
W_V10_T2 = {
    "A1_v6_eocf": 0.12,
    "A2_v5": 0.00,                    # EM runs strictly to update 8% FanoQP-EM
    "A3_v5": 0.07,
    "A4_v5": 0.05,
    "A5_v6_eocf": 0.14,
    "V8C_A5Core_HiRes4": 0.13,        # NEW bugfixed A5 3x3 SE-ResNet + V7 K=4 subunits!
    "V7_CrossMouse_HiRes4": 0.10,     # Retained for 5x5 + K=4 architectural diversity
    "V6_CrossMouse": 0.05,            # Retained for 1-lobe diversity
    "KRR_v5": 0.04,
    "C_v5": 0.16,
    "D_white_gated_v6": 0.14,
}
CNN_V10_SPECS = CNN_V8_SPECS + [
    dict(key="V8C_A5Core_HiRes4", kind="v8c", root="v8c", subdir="V8C_A5Core_HiRes4", rep="rc12", tf="pow75", gabor_scales=2, n_t2=2, n_full=4),
]
ALL_CNN_V10 = [s["key"] for s in CNN_V10_SPECS]


def _view_dir_v10(spec: dict, mouse: str) -> Path:
    if spec["root"] == "v6":
        return PROD_V6_DIR / mouse / spec["subdir"]
    if spec["root"] == "v5":
        return PROD_V5_DIR / mouse / spec["subdir"]
    if spec["root"] == "cm":
        return PROD_V6_DIR / spec["subdir"] / mouse
    if spec["root"] == "v7c":
        return V7CM_DIR / mouse
    if spec["root"] == "v8c":
        return V8C_DIR / mouse
    raise ValueError(f"Unknown spec root: {spec['root']}")


def _ckpt_path_v10(spec: dict, mouse: str, name: str) -> Path:
    if spec["root"] == "cm":
        return PROD_V6_DIR / spec["subdir"] / name
    if spec["root"] == "v7c":
        return V7CM_DIR / name
    if spec["root"] == "v8c":
        return V8C_DIR / name
    return _view_dir_v10(spec, mouse) / name


# =============================================================================
# 1. AFFINE-AWARE NEUROCLIP SCORER & FEATURE BUILDERS (`B_nc_vis` & `Z_nc`)
# =============================================================================
@torch.inference_mode()
def score_neuroclip_microgaze_affine6_gpu(
    models: list,
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    X_eval: np.ndarray,
    Aux_eval: np.ndarray,
    dy: float,
    dx: float,
    aff_cfg: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    sess_idx: Optional[int] = None,
    mouse: Optional[str] = None,
    mg_configs: Optional[List[Tuple[str, str, float, float, str]]] = None,
    return_embs: bool = False,
    device: str = "cuda:0",
) -> Tuple[Dict[str, np.ndarray], Optional[dict]]:
    """Single-pass 6-DOF affine-aware NeuroCLIP `tta9` + `MG49` scorer (+ optional 9-shift TTA `zv_seeds` & `zn4_seeds`).

    Identical to `score_neuroclip_microgaze_multi_gpu` when `aff_cfg == (1.0, 0.0, 0.0)`.
    """
    if mg_configs is None:
        mg_configs = MG_CFGS_PROD
    sc_v, rt_v, sh_v = aff_cfg
    N, R = X_eval.shape[:2]
    M_cand = len(raw_1ch)
    n_models = len(models)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    X_g = torch.as_tensor(X_eval, dtype=torch.float32, device=device)
    A_g = torch.as_tensor(Aux_eval, dtype=torch.float32, device=device)

    need_49 = any(cfg[1] == "mg49" for cfg in mg_configs)
    shift_coords = GRID_49_3PX if need_49 else GRID_25_2PX
    S_grid = len(shift_coords)
    set_9 = set(GRID_9_1PX)
    set_25 = set(GRID_25_2PX)
    is_9 = [sh in set_9 for sh in shift_coords]
    is_25 = [sh in set_25 for sh in shift_coords]
    r2_vals = [float(oy * oy + ox * ox) for (oy, ox) in shift_coords]

    Zv_grid_list, Zv_tta9_list, Zn_rep_list, Zn_mean_list, sc_list = [], [], [], [], []
    for m in models:
        m.eval()
        emb_dim = m.emb_dim
        if mouse is not None and hasattr(m, "logit_scales"):
            sc = float(m.logit_scales[mouse].exp().clamp(max=50.0).item())
        else:
            sc = float(m.logit_scale.exp().clamp(max=50.0).item())
        sc_list.append(sc)

        zv_all = torch.empty((S_grid, M_cand, emb_dim), dtype=torch.float16, device=device)
        zv_9 = torch.zeros((M_cand, emb_dim), dtype=torch.float32, device=device)
        for si, (oy, ox) in enumerate(shift_coords):
            for st in range(0, M_cand, 256):
                rb = raw_gpu[st : st + 256]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    wb = warp_raw_affine6_bicubic(rb, float(dy + oy), float(dx + ox), sc_v, rt_v, sh_v)
                    xb = fe_dog(wb)
                    zv_b = m.encode_visual(xb, mouse=mouse) if mouse is not None else m.encode_visual(xb)
                zv_all[si, st : st + 256] = zv_b.to(torch.float16)
                if is_9[si]:
                    zv_9[st : st + 256] += zv_b.float()
        Zv_grid_list.append(zv_all)
        Zv_tta9_list.append(F.normalize(zv_9, dim=-1))

        zn_r = torch.empty((R, N, emb_dim), dtype=torch.float32, device=device)
        for r in range(R):
            for st in range(0, N, 256):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if mouse is not None:
                        zn_b = m.encode_neural(X_g[st : st + 256, r], A_g[st : st + 256, r], mouse=mouse, sess_idx=sess_idx)
                    else:
                        zn_b = m.encode_neural(X_g[st : st + 256, r], A_g[st : st + 256, r], sess_idx=sess_idx)
                zn_r[r, st : st + 256] = zn_b.float()
        Zn_rep_list.append(zn_r)
        Zn_mean_list.append(F.normalize(zn_r.mean(dim=0), dim=-1))

    ll_tta9 = torch.zeros((N, M_cand), dtype=torch.float32, device=device)
    for m_i in range(n_models):
        ll_tta9 += (sc_list[m_i] / float(n_models)) * (Zn_mean_list[m_i] @ Zv_tta9_list[m_i].T)
    out: Dict[str, np.ndarray] = {"tta9": ll_tta9.cpu().numpy().astype(np.float32)}
    del ll_tta9

    pr_cfgs = [c for c in mg_configs if c[4] == "per_rep"]
    if pr_cfgs:
        pr_tot = {c[0]: torch.zeros((N, M_cand), dtype=torch.float32, device=device) for c in pr_cfgs}
        for r in range(R):
            lse_r: Dict[str, Optional[torch.Tensor]] = {c[0]: None for c in pr_cfgs}
            for si in range(S_grid):
                S_si = torch.zeros((N, M_cand), dtype=torch.float32, device=device)
                for m_i in range(n_models):
                    S_si += (sc_list[m_i] / float(n_models)) * (Zn_rep_list[m_i][r] @ Zv_grid_list[m_i][si].float().T)
                r2 = r2_vals[si]
                in25 = is_25[si]
                for cname, gname, tau_mg, prior_mg, _ in pr_cfgs:
                    if gname == "mg25" and not in25:
                        continue
                    val = S_si / float(tau_mg) - float(prior_mg) * r2
                    lse_r[cname] = val if lse_r[cname] is None else torch.logaddexp(lse_r[cname], val)
                del S_si
            for cname, _, tau_mg, _, _ in pr_cfgs:
                pr_tot[cname] += (float(tau_mg) / float(R)) * lse_r[cname]
            del lse_r
        for cname in pr_tot:
            out[cname] = pr_tot[cname].cpu().numpy().astype(np.float32)
        del pr_tot

    embs = None
    if return_embs:
        embs = {
            "zv_seeds": np.stack([z.cpu().numpy() for z in Zv_tta9_list], axis=0).astype(np.float16),
            "zn_seeds": np.stack([z.cpu().numpy() for z in Zn_mean_list], axis=0).astype(np.float16),
            "zn4_seeds": np.stack([z.transpose(0, 1).cpu().numpy() for z in Zn_rep_list], axis=0).astype(np.float16),
            "scales": np.array(sc_list, dtype=np.float32),
        }
    del raw_gpu, X_g, A_g, Zv_grid_list, Zv_tta9_list, Zn_rep_list, Zn_mean_list
    torch.cuda.empty_cache()
    return out, embs


@torch.no_grad()
def build_nc_vis_basis(zv_list: List[np.ndarray], max_rank: int = 160, device: str = "cuda:0") -> torch.Tensor:
    """Build unit-row-normalized character geometry basis `B_nc_vis` `(N, r)` from stacked NeuroCLIP visual embeddings.

    Each element of `zv_list` has shape `(n_seeds, N, emb_dim)`. Purely source-character side (ZERO target labels).
    """
    blocks = []
    for zv_s in zv_list:
        # zv_s: (S, N, D) -> (N, S*D)
        S_sd, N_c, D_e = zv_s.shape
        m = torch.as_tensor(zv_s, dtype=torch.float32, device=device).permute(1, 0, 2).reshape(N_c, S_sd * D_e)
        m = m - m.mean(dim=0, keepdim=True)
        m = m / m.norm().clamp_min(1e-6) * math.sqrt(float(N_c))
        blocks.append(m)
    Z_cat = torch.cat(blocks, dim=1)
    U_svd, S_svd, _ = torch.linalg.svd(Z_cat, full_matrices=False)
    k = min(max_rank, len(S_svd))
    s2 = (S_svd[:k] ** 2) / float(len(Z_cat))
    w = torch.sqrt(s2 / (s2 + 0.05))
    B_nc = U_svd[:, :k] * (S_svd[:k] * w)[None, :]
    B_nc = B_nc - B_nc.mean(dim=0, keepdim=True)
    B_nc = B_nc / B_nc.norm(dim=1, keepdim=True).clamp_min(1e-6)
    del blocks, Z_cat, U_svd, S_svd
    return B_nc


@torch.no_grad()
def build_nc_neural_subspace_4rep(
    zn4_list: List[np.ndarray],
    proj_dim: int = 384,
    alpha: float = 0.45,
    max_rank: int = 160,
    device: str = "cuda:0",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build unsupervised 4-rep target subspace `(Z4_nc, Zm_nc, ww_nc)` from NeuroCLIP per-repeat embeddings `zn4_seeds`.

    Projects stacked `(N*R, sum(S*D))` onto its top `proj_dim` unsupervised PCA directions (symmetric across all trials/repeats)
    and runs exact `build_unsupervised_signal_subspace_4rep`.
    """
    blocks = []
    N_c, R_c = zn4_list[0].shape[1], zn4_list[0].shape[2]
    for z4_s in zn4_list:
        S_sd, _, _, D_e = z4_s.shape
        m = torch.as_tensor(z4_s, dtype=torch.float32, device=device).permute(1, 2, 0, 3).reshape(N_c * R_c, S_sd * D_e)
        m = m - m.mean(dim=0, keepdim=True)
        m = m / m.norm().clamp_min(1e-6) * math.sqrt(float(N_c * R_c))
        blocks.append(m)
    X_all = torch.cat(blocks, dim=1)  # (N*R, total_D)
    # Economy SVD on (N*R, total_D) -> take top proj_dim principal coordinates
    U_s, S_s, _ = torch.linalg.svd(X_all, full_matrices=False)
    kp = min(proj_dim, len(S_s))
    Y_proj = (U_s[:, :kp] * S_s[:kp][None, :]).reshape(N_c, R_c, kp).cpu().numpy().astype(np.float32)
    del blocks, X_all, U_s, S_s
    return build_unsupervised_signal_subspace_4rep(Y_proj, alpha=alpha, max_rank=max_rank, device=device)


@torch.no_grad()
def augment_b_with_nc(B_base: torch.Tensor, B_nc: torch.Tensor, w_b_nc: float) -> torch.Tensor:
    if w_b_nc <= 0.0:
        return B_base
    B_out = torch.cat([B_base, B_nc * float(w_b_nc)], dim=1)
    B_out = B_out - B_out.mean(dim=0, keepdim=True)
    return B_out / B_out.norm(dim=1, keepdim=True).clamp_min(1e-6)


# =============================================================================
# 2. INTEGRITY & `T_ratio == 1.000000` PARITY VERIFICATION + NEUROCLIP LOADER
# =============================================================================
def verify_t_ratio_parity(all_chars: np.ndarray, device: str = "cuda:0") -> dict:
    """Assert exact `T_ratio == 1.000000` 2-pass OOF calibration parity for `V8C_A5Core_HiRes4` & all 3 `NeuroCLIP` families!"""
    report = {"v8c": {}, "neuroclip": {}}
    for mouse in ("mice1", "mice2"):
        vd = V8C_DIR / mouse
        _, ex_f = load_scorer(vd / "calib_t2.npz")
        t_full, tg_full = float(ex_f["T_opt"]), float(ex_f["T_opt_ptgain"])
        t_cals, tg_cals = [], []
        for s in range(4):
            _, ex_s = load_scorer(vd / f"loso_t2_calib_s{s+1}.npz")
            t_cals.append(float(ex_s["T_opt_cal"]))
            tg_cals.append(float(ex_s["T_opt_ptgain_cal"]))
        r_t = float(np.mean(t_cals)) / t_full
        r_tg = float(np.mean(tg_cals)) / tg_full
        assert abs(r_t - 1.0) < 1e-5 and abs(r_tg - 1.0) < 1e-5, f"V8C T_ratio skew on {mouse}: {r_t}, {r_tg}"
        report["v8c"][mouse] = {"T_full": round(t_full, 5), "Tg_full": round(tg_full, 5), "T_ratio": round(r_t, 6), "Tg_ratio": round(r_tg, 6)}

    for fam in NC_FAMS:
        d = NC_DIRS[fam]
        cal = json.loads((d / "calib_t2.json").read_text(encoding="utf-8"))
        report["neuroclip"][fam] = {}
        for mouse in ("mice1", "mice2"):
            fm = {}
            for k in ("tta9", "mg49_t05", "mg49_t10"):
                folds_t = [float(x) for x in cal["mice"][mouse][k]["folds"]]
                lofo_means = [float(np.mean([folds_t[j] for j in range(4) if j != i])) for i in range(4)]
                mean_saved = float(cal["mice"][mouse][k]["mean"])
                ratio = float(np.mean(lofo_means)) / mean_saved
                assert abs(ratio - 1.0) < 1e-4, f"NC {fam}/{mouse}/{k} T_ratio skew: {ratio}"
                fm[k] = {"mean": round(mean_saved, 5), "T_ratio": round(ratio, 6)}
            report["neuroclip"][fam][mouse] = fm
    print("[PARITY PASS] V8C_A5Core_HiRes4 & Triple-NeuroCLIP T_ratio == 1.000000 verified across all 8 folds!", flush=True)
    return report


def load_all8_neuroclip_bundle(
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    affine_info: dict,
    all_chars: np.ndarray,
    n_seeds: int = 5,
    device: str = "cuda:0",
) -> Tuple[List[dict], dict]:
    """Load 5-seed Triple-NeuroCLIP (`ansc`, `pow75`, `cm`) across ALL 8 folds (2-DOF + Affine6 on triggered folds!).

    Also computes `B_nc_vis`, `Z_nc`, `Z_nc_up`, and prints standalone + TrueUnitSG summary.
    """
    aff_cache_dir = V10_CV_DIR / "nc_aff6_cache"
    aff_cache_dir.mkdir(parents=True, exist_ok=True)
    nc_recs: List[dict] = []

    raw_by_tf = {
        tf: {m: load_mouse_train_tensors(m, rep_name="rc12", transform=tf) for m in ("mice1", "mice2")}
        for tf in ("anscombe", "pow75")
    }
    aux_z_by_m = {m: [zscore_session(load_mouse_fine_train(m)[1][s])[0] for s in range(4)] for m in ("mice1", "mice2")}

    for mouse in ("mice1", "mice2"):
        for val_s in range(4):
            fold_id = f"{mouse}_s{val_s+1}"
            aff_rec = affine_info["cv_folds"].get(fold_id, {"trig": False, "used_cfg": [1.0, 0.0, 0.0]})
            aff_trig = bool(aff_rec["trig"])
            aff_cfg = tuple(float(x) for x in aff_rec["used_cfg"])

            rec = {
                "mouse": mouse, "val_s": val_s, "fold_id": fold_id,
                "aff_trig": aff_trig, "aff_cfg": aff_cfg,
                "ll_2dof": {k: {} for k in ("tta9", "mg49_t05", "mg49_t10")},
                "ll_aff6": {k: {} for k in ("tta9", "mg49_t05", "mg49_t10")},
                "ll_up": {k: {} for k in ("tta9", "mg49_t05", "mg49_t10")},
            }
            zv_2dof_l, zv_aff6_l, zn4_l, zn4_up_l = [], [], [], []

            for fam in NC_FAMS:
                ddir = NC_DIRS[fam]
                for k in ("tta9", "mg49_t05", "mg49_t10"):
                    rec["ll_2dof"][k][fam] = np.load(ddir / f"oof_T2_{mouse}_s{val_s+1}_{k}.npy").astype(np.float32)
                    rec["ll_up"][k][fam] = np.load(ddir / f"oof_T2_{mouse}_s{val_s+1}_up_{k}.npy").astype(np.float32)
                with np.load(ddir / f"oof_T2_{mouse}_s{val_s+1}_embs.npz", allow_pickle=False) as ze:
                    zv_2 = ze["zv_seeds"].astype(np.float32)
                    zn4_r = ze["zn4_seeds"].astype(np.float32)
                    zn4_u = ze["zn4_up_seeds"].astype(np.float32)
                    val_sh = tuple(float(x) for x in ze["val_shift"])
                zv_2dof_l.append(zv_2)
                zn4_l.append(zn4_r)
                zn4_up_l.append(zn4_u)

                if aff_trig:
                    ac_p = aff_cache_dir / f"{fam}_{fold_id}_aff6.npz"
                    if ac_p.exists():
                        with np.load(ac_p, allow_pickle=False) as za:
                            for k in ("tta9", "mg49_t05", "mg49_t10"):
                                rec["ll_aff6"][k][fam] = za[k].astype(np.float32)
                            zv_aff6_l.append(za["zv_seeds"].astype(np.float32))
                    else:
                        print(f"  [NC-Aff6] Computing single-pass Affine6 {aff_cfg} for {fam} {fold_id} ({n_seeds} seeds)...", flush=True)
                        tf = "pow75" if fam == "pow75" else "anscombe"
                        ev_r, pre_r, U = raw_by_tf[tf][mouse]
                        B = ev_r.shape[-1]
                        tr_ss = [os for os in range(4) if os != val_s]
                        Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                        W_u = fit_unit_spatial_whitener(Y_tr, alpha=0.45)
                        X_val = make_dual_channel_neural(Y_val, W_u)
                        Aux_val = aux_z_by_m[mouse][val_s]
                        ms = []
                        for sd in range(n_seeds):
                            if fam == "cm":
                                ck = torch.load(ddir / f"nc_cm_t2_joint_s{val_s+1}_sd{sd}.pt", map_location="cpu", weights_only=False)
                                mc = NeuroCLIPCrossMouseNet(ck["mouse_specs"], in_ch_vis=fe_dog.out_ch).to(device)
                            elif fam == "pow75":
                                ck = torch.load(ddir / f"nc_pow75_t2_{mouse}_s{val_s+1}_sd{sd}.pt", map_location="cpu", weights_only=False)
                                mc = NeuroCLIPPow75Net(U, B, 3, in_ch_vis=fe_dog.out_ch).to(device)
                            else:
                                ck = torch.load(ddir / f"nc_ansc_t2_{mouse}_s{val_s+1}_sd{sd}.pt", map_location="cpu", weights_only=False)
                                mc = NeuroCLIPNet(U, B, 3, in_ch_vis=fe_dog.out_ch).to(device)
                            mc.load_state_dict(ck["state_dict"]); mc.eval()
                            ms.append(mc)
                        d_aff, emb_aff = score_neuroclip_microgaze_affine6_gpu(
                            ms, raw_1ch, fe_dog, X_val, Aux_val, val_sh[0], val_sh[1],
                            aff_cfg=aff_cfg, sess_idx=None, mouse=(mouse if fam == "cm" else None),
                            mg_configs=MG_CFGS_PROD, return_embs=True, device=device,
                        )
                        for mc in ms:
                            del mc
                        torch.cuda.empty_cache()
                        np.savez_compressed(
                            ac_p,
                            tta9=d_aff["tta9"], mg49_t05=d_aff["mg49_t05"], mg49_t10=d_aff["mg49_t10"],
                            zv_seeds=emb_aff["zv_seeds"],
                        )
                        for k in ("tta9", "mg49_t05", "mg49_t10"):
                            rec["ll_aff6"][k][fam] = d_aff[k].astype(np.float32)
                        zv_aff6_l.append(emb_aff["zv_seeds"].astype(np.float32))
                else:
                    for k in ("tta9", "mg49_t05", "mg49_t10"):
                        rec["ll_aff6"][k][fam] = rec["ll_2dof"][k][fam]
                    zv_aff6_l.append(zv_2)

            rec["B_nc_vis_2dof"] = build_nc_vis_basis(zv_2dof_l, max_rank=160, device=device).cpu()
            rec["B_nc_vis_aff6"] = build_nc_vis_basis(zv_aff6_l, max_rank=160, device=device).cpu() if aff_trig else rec["B_nc_vis_2dof"]
            Z4_nc, Zm_nc, ww_nc = build_nc_neural_subspace_4rep(zn4_l, proj_dim=384, alpha=0.45, max_rank=160, device=device)
            Z4_nc_up, Zm_nc_up, ww_nc_up = build_nc_neural_subspace_4rep(zn4_up_l, proj_dim=384, alpha=0.45, max_rank=160, device=device)
            rec["Z4_nc"] = Z4_nc.cpu(); rec["Zm_nc"] = Zm_nc.cpu(); rec["ww_nc"] = ww_nc.cpu()
            rec["Z4_nc_up"] = Z4_nc_up.cpu(); rec["Zm_nc_up"] = Zm_nc_up.cpu(); rec["ww_nc_up"] = ww_nc_up.cpu()
            del Z4_nc, Zm_nc, ww_nc, Z4_nc_up, Zm_nc_up, ww_nc_up
            torch.cuda.empty_cache()
            nc_recs.append(rec)

    # Precompute per-fold NLL temperatures for every (mode, key, fam)
    nc_ts = {}
    for mode in ("ll_2dof", "ll_aff6"):
        nc_ts[mode] = {}
        for k in ("tta9", "mg49_t05", "mg49_t10"):
            nc_ts[mode][k] = {
                fam: [fit_global_temp_nll(r[mode][k][fam], all_chars, device=device) for r in nc_recs]
                for fam in NC_FAMS
            }
    return nc_recs, nc_ts


def build_triple_nc_for_folds(
    nc_recs: List[dict],
    nc_ts: dict,
    mode: str,   # "ll_2dof" or "ll_aff6"
    mg_key: str, # "tta9", "mg49_t05", or "mg49_t10"
    fams: Tuple[str, ...] = NC_FAMS,
    cal_override: Optional[Dict[int, List[int]]] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Fuse NeuroCLIP families with equal weights using strictly LOFO family temperatures (`cal_override` for inner CV!)."""
    w_eq = [1.0 / float(len(fams))] * len(fams)
    out_r, out_up = [], []
    for fi, r in enumerate(nc_recs):
        bm = 0 if fi < 4 else 4
        cjs = cal_override[fi] if (cal_override is not None and fi in cal_override) else [j for j in range(bm, bm + 4) if j != fi]
        ts_f = [float(np.mean([nc_ts[mode][mg_key][fam][j] for j in cjs])) for fam in fams]
        lls_r = [r[mode][mg_key][fam] for fam in fams]
        lls_u = [r["ll_up"][mg_key][fam] for fam in fams]
        out_r.append(fuse_calibrated_lls(lls_r, w_eq, ts_f) if len(fams) > 1 else lls_r[0])
        out_up.append(fuse_calibrated_lls(lls_u, w_eq, ts_f) if len(fams) > 1 else lls_u[0])
    return out_r, out_up


def print_standalone_neuroclip_table(
    nc_recs: List[dict],
    nc_ts: dict,
    O_dir: np.ndarray,
    all_chars: np.ndarray,
    device: str = "cuda:0",
) -> dict:
    print("\n" + "=" * 124)
    print("STAGE 0: 5-SEED TRIPLE-NEUROCLIP STANDALONE BENCHMARK (ALL-8 T2 LOSO + TRUE UNIT-PERM SG)")
    print("=" * 124, flush=True)
    out = {}
    specs = [
        ("nc_ansc_5sd_tta9",      "ll_2dof", "tta9",     ("ansc",)),
        ("nc_ansc_5sd_mg49_t05",  "ll_2dof", "mg49_t05", ("ansc",)),
        ("nc_pow75_5sd_mg49_t05", "ll_2dof", "mg49_t05", ("pow75",)),
        ("nc_cm_5sd_mg49_t05",    "ll_2dof", "mg49_t05", ("cm",)),
        ("triple_5sd_tta9",       "ll_2dof", "tta9",     NC_FAMS),
        ("triple_5sd_mg49_t05",   "ll_2dof", "mg49_t05", NC_FAMS),
        ("triple_5sd_mg49_t10",   "ll_2dof", "mg49_t10", NC_FAMS),
        ("triple_5sd_mg49_t05_A6","ll_aff6", "mg49_t05", NC_FAMS),
        ("triple_5sd_mg49_t10_A6","ll_aff6", "mg49_t10", NC_FAMS),
    ]
    for nm, mode, mk, fams in specs:
        lls, ups = build_triple_nc_for_folds(nc_recs, nc_ts, mode, mk, fams=fams)
        ts = [fit_global_temp_nll(ll, all_chars, device=device) for ll in lls]
        ocfs, dsgs, mis, t1s, up_ocfs, up_t1s = [], [], [], [], [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            tc = float(np.mean([ts[j] for j in cjs]))
            ev = eval_ll_exact_analytical(lls[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            eu = eval_ll_exact_analytical(ups[fi], all_chars, O_dir, sink_temp=tc * 0.65, device=device)
            ocfs.append(ev["OCF"]); dsgs.append(ev["ex_dSG"]); mis.append(ev["MI"]); t1s.append(ev["Top1"])
            up_ocfs.append(eu["OCF"]); up_t1s.append(eu["Top1"])
        out[nm] = {
            "ALL8": round(float(np.mean(ocfs)), 4), "ex_dSG": round(float(np.mean(dsgs)), 4),
            "MI": round(float(np.mean(mis)), 4), "Top1": round(float(np.mean(t1s)), 2),
            "m1": round(float(np.mean(ocfs[:4])), 3), "m2": round(float(np.mean(ocfs[4:])), 3),
            "folds": [round(x, 2) for x in ocfs],
            "TrueUnitSG": round(float(np.mean(up_ocfs)), 2), "TrueUnitSG_maxT1": round(float(np.max(up_t1s)), 2),
        }
        print(
            f"  [{nm:24s}] ALL8={np.mean(ocfs):6.3f} ex_dSG={np.mean(dsgs):+6.3f} MI={np.mean(mis):.3f}b T1={np.mean(t1s):5.2f}% "
            f"| m1={np.mean(ocfs[:4]):5.2f} m2={np.mean(ocfs[4:]):5.2f} {[round(x,2) for x in ocfs]} "
            f"| TrueUnitSG={np.mean(up_ocfs):5.2f}({np.max(up_t1s):.2f}%)",
            flush=True,
        )
    return out


# =============================================================================
# 3. STRICT 100% ZERO-LEAKAGE PRE-POSTGW + POST-EM EVALUATOR (1D/2D NESTED + 8/8 3-WAY TRUE-UC SG)
# =============================================================================
def _run_post_gw_dispatch(
    ll_u: np.ndarray,
    t_u: float,
    Z_pairs: list,
    B_t: torch.Tensor,
    K_vis: Optional[torch.Tensor],
    Kev: Optional[Tuple[torch.Tensor, torch.Tensor]],
    gw_mode: str,  # "loo_r20", "par_krr_w0.15_rk4", "par_krr_w0.20_rk8", "joint_krr_g0.30_r20"
    lam_gw: float,
    device: str = "cuda:0",
) -> np.ndarray:
    if lam_gw <= 0.0:
        L_u = torch.as_tensor(ll_u, dtype=torch.float32, device=device)
        return ((L_u - L_u.mean(dim=1, keepdim=True)) / max(float(t_u), 1e-6)).cpu().numpy().astype(np.float32)
    if gw_mode == "loo_r20":
        return run_post_em_dual_gw(
            ll_u, t_u, Z_pairs, B_t, lam_gw=float(lam_gw), ridge=20.0, n_steps=8, eta=0.45,
            use_ptgain=True, loo_ridge=True, sink_mult=0.65, device=device,
        )
    if gw_mode == "par_krr_w0.15_rk4":
        return run_post_em_parallel_loo_krr_gw(
            ll_u, t_u, Z_pairs, B_t, Kev, w_krr=0.15, lam_gw=float(lam_gw), ridge_lin=20.0, ridge_krr=4.0,
            n_steps=8, eta=0.45, use_ptgain=True, sink_mult=0.65, device=device,
        )
    if gw_mode == "par_krr_w0.20_rk8":
        return run_post_em_parallel_loo_krr_gw(
            ll_u, t_u, Z_pairs, B_t, Kev, w_krr=0.20, lam_gw=float(lam_gw), ridge_lin=20.0, ridge_krr=8.0,
            n_steps=8, eta=0.45, use_ptgain=True, sink_mult=0.65, device=device,
        )
    if gw_mode == "joint_krr_g0.30_r20":
        return run_post_em_joint_kernel_gw(
            ll_u, t_u, Z_pairs, B_t, K_vis=K_vis, gamma_k=0.30, lam_gw=float(lam_gw), ridge=20.0,
            n_steps=8, eta=0.45, use_ptgain=True, sink_mult=0.65, device=device,
        )
    raise ValueError(f"Unknown gw_mode: {gw_mode}")


def eval_pregw_nc_strict_nested(
    tag: str,
    em_recs: List[dict],       # len 8: ll_base, ll_base_sg, B_em, B_em_sg, Z4_a/p, Z4_a/p_up, K_vis, ev_k, V_k, perm_sg, perm_c
    nc_recs: List[dict],
    nc_ts: dict,
    nc_mode: str,              # "ll_2dof" or "ll_aff6"
    mg_key: str,               # "tta9", "mg49_t05", "mg49_t10"
    O_dir: np.ndarray,
    all_chars: np.ndarray,
    w_grid: Tuple[float, ...] = (0.0, 0.24, 0.28, 0.32, 0.36, 0.40, 0.44),
    lam_grid: Tuple[float, ...] = (1.5,),
    w_b_nc: float = 0.0,
    use_z_nc: bool = False,
    gw_mode: str = "loo_r20",
    run_sg: bool = True,
    device: str = "cuda:0",
) -> dict:
    """100% Zero-Leakage Strict LOFO Fixed-Grid + Strict 1D/2D Nested-LOFO + FULL 8/8 3-Way TRUE Unit-Perm SwapGuard!

    For EVERY outer fold `fi`:
      - Inner CV over `cjs = [j != fi]` uses ONLY `in_cal = [k in cjs if k != cj]` for:
        * 3 NeuroCLIP family temperatures -> inner `Triple_NC[cj]`
        * `t_base_in`, `t_nc_in` -> inner pre-PostGW fusion `ll_u_in[cj]`
        * `tc_u_in` -> inner `PostGW(ll_u_in[cj])` -> `ll_pg_in[cj]`
        * `tc_pg_in` -> inner OCF selection of `(w*, lam*)`
      - Outer fold `fi` NEVER touches `fi` for ANY temperature or hyperparameter!
    """
    ts_base_all = [fit_global_temp_nll(r["ll_base"], all_chars, device=device) for r in em_recs]
    b_nc_key = "B_nc_vis_aff6" if nc_mode == "ll_aff6" else "B_nc_vis_2dof"

    # Helper: build Z_pairs (real, row-perm, true-unit-perm) and augmented B_src on GPU for fold fi
    def _get_z_b(fi: int):
        er = em_recs[fi]
        nr = nc_recs[fi]
        Z_real = [(er["Z4_a"].to(device), er["Zm_a"].to(device), er["ww_a"].to(device)), (er["Z4_p"].to(device), er["Zm_p"].to(device), er["ww_p"].to(device))]
        if use_z_nc:
            Z_real.append((nr["Z4_nc"].to(device), nr["Zm_nc"].to(device), nr["ww_nc"].to(device)))
        B_nc = nr[b_nc_key].to(device)
        B_real = augment_b_with_nc(er["B_em"].to(device), B_nc, w_b_nc)
        Kv = er["K_vis"].to(device) if gw_mode == "joint_krr_g0.30_r20" else None
        Kev = (er["ev_k"].to(device), er["V_k"].to(device)) if gw_mode.startswith("par_krr") else None
        return Z_real, B_real, Kv, Kev

    # ---- 1) Build Outer-LOFO Triple_NC (each fold fi uses family temps strictly from cjs = [j != fi]) ----
    nc_lofo, nc_up_lofo = build_triple_nc_for_folds(nc_recs, nc_ts, nc_mode, mg_key, fams=NC_FAMS)
    nc_2d_lofo, nc_2d_up_lofo = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_2dof", mg_key, fams=NC_FAMS)
    ts_nc_lofo = [fit_global_temp_nll(ll, all_chars, device=device) for ll in nc_lofo]

    # ---- 2) Fixed (w, lam) Strict LOFO Evaluation (and exact 4-session OOF calibration temps for prod parity!) ----
    fixed_table = {}
    outer_pg_cache = {}  # (w, lam) -> (ll_pg_list, t_pg_list, ts_u_list)
    best_fix_key, best_fix_ocf = None, -1e9

    for w in w_grid:
        ll_u_all, ts_u_all = [], []
        for fi in range(8):
            bm = 0 if fi < 4 else 4
            cjs = [j for j in range(bm, bm + 4) if j != fi]
            tb = float(np.mean([ts_base_all[j] for j in cjs]))
            tn = float(np.mean([ts_nc_lofo[j] for j in cjs]))
            lu = em_recs[fi]["ll_base"] if w == 0.0 else fuse_calibrated_lls([em_recs[fi]["ll_base"], nc_lofo[fi]], [1.0 - w, w], [tb, tn])
            ll_u_all.append(lu)
            ts_u_all.append(fit_global_temp_nll(lu, all_chars, device=device))

        for lam in lam_grid:
            ll_pg_all, t_pg_all = [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                cjs = [j for j in range(bm, bm + 4) if j != fi]
                tc_u = float(np.mean([ts_u_all[j] for j in cjs]))
                Z_r, B_r, Kv, Kev = _get_z_b(fi)
                lp = _run_post_gw_dispatch(ll_u_all[fi], tc_u, Z_r, B_r, Kv, Kev, gw_mode, lam, device=device)
                ll_pg_all.append(lp)
                t_pg_all.append(fit_global_temp_nll(lp, all_chars, device=device))
                del Z_r, B_r, Kv, Kev
            torch.cuda.empty_cache()
            outer_pg_cache[(w, lam)] = (ll_pg_all, t_pg_all, ts_u_all)

            ocfs, dsgs, mis, t1s = [], [], [], []
            for fi in range(8):
                bm = 0 if fi < 4 else 4
                cjs = [j for j in range(bm, bm + 4) if j != fi]
                tc_o = float(np.mean([t_pg_all[j] for j in cjs]))
                ev = eval_ll_exact_analytical(ll_pg_all[fi], all_chars, O_dir, sink_temp=tc_o * 0.65, device=device)
                ocfs.append(ev["OCF"]); dsgs.append(ev["ex_dSG"]); mis.append(ev["MI"]); t1s.append(ev["Top1"])
            mo = float(np.mean(ocfs))
            fkey = f"w{w:.2f}_l{lam:.2f}"
            fixed_table[fkey] = {
                "w": w, "lam": lam, "ALL8": round(mo, 4), "d_vs_v81": round(mo - 50.755, 4),
                "d_vs_poc": round(mo - 52.394, 4), "ex_dSG": round(float(np.mean(dsgs)), 4),
                "MI": round(float(np.mean(mis)), 4), "Top1": round(float(np.mean(t1s)), 2),
                "m1": round(float(np.mean(ocfs[:4])), 3), "m2": round(float(np.mean(ocfs[4:])), 3),
                "folds": [round(x, 2) for x in ocfs],
                "oof_T_base_m1": round(float(np.mean(ts_base_all[:4])), 5),
                "oof_T_base_m2": round(float(np.mean(ts_base_all[4:])), 5),
                "oof_T_nc_fams_m1": {fam: round(float(np.mean(nc_ts["ll_2dof"][mg_key][fam][:4])), 5) for fam in NC_FAMS},
                "oof_T_nc_fams_m2": {fam: round(float(np.mean(nc_ts["ll_2dof"][mg_key][fam][4:])), 5) for fam in NC_FAMS},
                "oof_T_nc_m1": round(float(np.mean(ts_nc_lofo[:4])), 5),
                "oof_T_nc_m2": round(float(np.mean(ts_nc_lofo[4:])), 5),
                "oof_T_unary_m1": round(float(np.mean(ts_u_all[:4])), 5),
                "oof_T_unary_m2": round(float(np.mean(ts_u_all[4:])), 5),
                "oof_T_dec_m1": round(float(np.mean(t_pg_all[:4])), 5),
                "oof_T_dec_m2": round(float(np.mean(t_pg_all[4:])), 5),
            }
            if mo > best_fix_ocf:
                best_fix_ocf = mo
                best_fix_key = fkey

    # ---- 3) 100% STRICT NESTED-LOFO (outer fold fi NEVER touched in inner family temps, t_u, selection, or t_pg!) ----
    no_l, nd_l, nm_l, nt1_l, chosen_pairs = [], [], [], [], []
    cp_l, e2e_l, e2e_t1, uc_l, uc_t1 = [], [], [], [], []

    for fi in range(8):
        bm = 0 if fi < 4 else 4
        cjs = [j for j in range(bm, bm + 4) if j != fi]
        # Build strictly inner-only Triple_NC for each cj in cjs (family temps ONLY from in_cal = [k in cjs if k != cj]!)
        in_cal_map = {cj: [k for k in cjs if k != cj] for cj in cjs}
        nc_in_all, _ = build_triple_nc_for_folds(nc_recs, nc_ts, nc_mode, mg_key, fams=NC_FAMS, cal_override=in_cal_map)
        t_nc_in_map = {cj: fit_global_temp_nll(nc_in_all[cj], all_chars, device=device) for cj in cjs}

        # Precompute inner Z_pairs and B_src once per cj
        inner_zb = {cj: _get_z_b(cj) for cj in cjs}

        best_pair, best_in_sc = (0.0, lam_grid[0]), -1e9
        best_in_tu_mean, best_in_tpg_mean = None, None

        for w in w_grid:
            in_u, in_tu = {}, {}
            for cj in cjs:
                in_cal = in_cal_map[cj]
                tb_in = float(np.mean([ts_base_all[k] for k in in_cal]))
                tn_in = float(np.mean([t_nc_in_map[k] for k in in_cal]))
                lu = em_recs[cj]["ll_base"] if w == 0.0 else fuse_calibrated_lls([em_recs[cj]["ll_base"], nc_in_all[cj]], [1.0 - w, w], [tb_in, tn_in])
                in_u[cj] = lu
                in_tu[cj] = fit_global_temp_nll(lu, all_chars, device=device)
            for lam in lam_grid:
                in_pg, in_tpg = {}, {}
                for cj in cjs:
                    in_cal = in_cal_map[cj]
                    tc_u_in = float(np.mean([in_tu[k] for k in in_cal]))
                    Z_c, B_c, Kv_c, Kev_c = inner_zb[cj]
                    lp = _run_post_gw_dispatch(in_u[cj], tc_u_in, Z_c, B_c, Kv_c, Kev_c, gw_mode, lam, device=device)
                    in_pg[cj] = lp
                    in_tpg[cj] = fit_global_temp_nll(lp, all_chars, device=device)
                sc_wl = [
                    eval_ll_exact_analytical(
                        in_pg[cj], all_chars, O_dir,
                        sink_temp=float(np.mean([in_tpg[k] for k in cjs if k != cj])) * 0.65,
                        device=device,
                    )["OCF"]
                    for cj in cjs
                ]
                m_sc = float(np.mean(sc_wl))
                if m_sc > best_in_sc:
                    best_in_sc = m_sc
                    best_pair = (w, lam)
                    best_in_tu_mean = float(np.mean([in_tu[cj] for cj in cjs]))
                    best_in_tpg_mean = float(np.mean([in_tpg[cj] for cj in cjs]))

        for cj in cjs:
            del inner_zb[cj]
        torch.cuda.empty_cache()

        bw, blam = best_pair
        chosen_pairs.append([bw, blam])

        # Outer evaluation on fi using strictly inner-derived temperatures (ZERO touch of fi!)
        tb_out = float(np.mean([ts_base_all[j] for j in cjs]))
        tn_out = float(np.mean([t_nc_in_map[j] for j in cjs]))
        lu_out = em_recs[fi]["ll_base"] if bw == 0.0 else fuse_calibrated_lls([em_recs[fi]["ll_base"], nc_lofo[fi]], [1.0 - bw, bw], [tb_out, tn_out])
        Z_r, B_r, Kv, Kev = _get_z_b(fi)
        lp_out = _run_post_gw_dispatch(lu_out, best_in_tu_mean, Z_r, B_r, Kv, Kev, gw_mode, blam, device=device)
        ev = eval_ll_exact_analytical(lp_out, all_chars, O_dir, sink_temp=best_in_tpg_mean * 0.65, device=device)
        no_l.append(ev["OCF"]); nd_l.append(ev["ex_dSG"]); nm_l.append(ev["MI"]); nt1_l.append(ev["Top1"])

        # ---- 4) FULL 8/8 3-WAY TRUE NEURAL-UNIT-PERMUTATION SWAPGUARD AT (bw, blam)! ----
        if run_sg:
            er = em_recs[fi]
            nr = nc_recs[fi]
            perm_sg = er["perm_sg"]
            perm_c = er["perm_c"]
            sp_t = torch.as_tensor(perm_sg, dtype=torch.long, device=device)
            pc_t = torch.as_tensor(perm_c, dtype=torch.long, device=device)

            # For null/SG folds, 6-DOF affine NEVER triggers (0/8 null FP) -> use 2-DOF NeuroCLIP & B_nc_vis!
            ll_nc_sg = nc_2d_lofo[fi][perm_sg]
            ll_nc_cp = nc_lofo[fi][:, perm_c]
            ll_nc_uc = nc_2d_up_lofo[fi][:, perm_c]  # TRUE neural-unit-permuted + column-permuted!

            B_nc_2d = nr["B_nc_vis_2dof"].to(device)
            B_em_sg_aug = augment_b_with_nc(er["B_em_sg"].to(device), B_nc_2d, w_b_nc)
            B_cp = B_r[pc_t]
            B_uc = B_em_sg_aug[pc_t]

            Kv_cp = Kv[pc_t][:, pc_t] if Kv is not None else None
            Kev_cp = (Kev[0], Kev[1][pc_t]) if Kev is not None else None

            # (a) ColPermAbl: REAL ll_base + col-permuted NeuroCLIP + REAL Z_pairs + col-permuted B_src & K_vis
            lu_cp = er["ll_base"] if bw == 0.0 else fuse_calibrated_lls([er["ll_base"], ll_nc_cp], [1.0 - bw, bw], [tb_out, tn_out])
            lp_cp = _run_post_gw_dispatch(lu_cp, best_in_tu_mean, Z_r, B_cp, Kv_cp, Kev_cp, gw_mode, blam, device=device)
            cp_l.append(eval_ll_exact_analytical(lp_cp, all_chars, O_dir, sink_temp=best_in_tpg_mean * 0.65, device=device)["OCF"])

            # (b) E2E_SG: row-permuted EM + row-permuted NeuroCLIP + row-permuted Z_pairs + B_em_sg
            Z_rp = [(er["Z4_a"].to(device)[sp_t], er["Zm_a"].to(device)[sp_t], er["ww_a"].to(device)), (er["Z4_p"].to(device)[sp_t], er["Zm_p"].to(device)[sp_t], er["ww_p"].to(device))]
            if use_z_nc:
                Z_rp.append((nr["Z4_nc"].to(device)[sp_t], nr["Zm_nc"].to(device)[sp_t], nr["ww_nc"].to(device)))
            lu_sg = er["ll_base_sg"] if bw == 0.0 else fuse_calibrated_lls([er["ll_base_sg"], ll_nc_sg], [1.0 - bw, bw], [tb_out, tn_out])
            lp_sg = _run_post_gw_dispatch(lu_sg, best_in_tu_mean, Z_rp, B_em_sg_aug, Kv, Kev, gw_mode, blam, device=device)
            re = eval_ll_exact_analytical(lp_sg, all_chars, O_dir, sink_temp=best_in_tpg_mean * 0.65, device=device)
            e2e_l.append(re["OCF"]); e2e_t1.append(re["Top1"])

            # (c) TrueUC_SG: TRUE neural-unit-permuted Z_up + TRUE unit-permuted & col-permuted NeuroCLIP + B_em_sg[perm_c] + K_vis_cp
            Z_up = [(er["Z4_a_up"].to(device), er["Zm_a_up"].to(device), er["ww_a_up"].to(device)), (er["Z4_p_up"].to(device), er["Zm_p_up"].to(device), er["ww_p_up"].to(device))]
            if use_z_nc:
                Z_up.append((nr["Z4_nc_up"].to(device), nr["Zm_nc_up"].to(device), nr["ww_nc_up"].to(device)))
            lu_uc = er["ll_base_sg"] if bw == 0.0 else fuse_calibrated_lls([er["ll_base_sg"], ll_nc_uc], [1.0 - bw, bw], [tb_out, tn_out])
            lp_uc = _run_post_gw_dispatch(lu_uc, best_in_tu_mean, Z_up, B_uc, Kv_cp, Kev_cp, gw_mode, blam, device=device)
            ru = eval_ll_exact_analytical(lp_uc, all_chars, O_dir, sink_temp=best_in_tpg_mean * 0.65, device=device)
            uc_l.append(ru["OCF"]); uc_t1.append(ru["Top1"])
            del Z_rp, Z_up, B_nc_2d, B_em_sg_aug, B_cp, B_uc, Kv_cp, Kev_cp

        del Z_r, B_r, Kv, Kev
    torch.cuda.empty_cache()

    nested_rec = {
        "ALL8": round(float(np.mean(no_l)), 4),
        "d_vs_v61": round(float(np.mean(no_l)) - 50.179, 4),
        "d_vs_v81_nested": round(float(np.mean(no_l)) - 50.697, 4),
        "d_vs_poc_nested": round(float(np.mean(no_l)) - 52.394, 4),
        "ex_dSG": round(float(np.mean(nd_l)), 4),
        "MI": round(float(np.mean(nm_l)), 4),
        "Top1": round(float(np.mean(nt1_l)), 2),
        "m1": round(float(np.mean(no_l[:4])), 3),
        "m2": round(float(np.mean(no_l[4:])), 3),
        "folds": [round(x, 2) for x in no_l],
        "chosen_w_lam": chosen_pairs,
    }
    if run_sg:
        nested_rec.update({
            "ColPermAbl": round(float(np.mean(cp_l)), 3),
            "causal_colperm": round(float(np.mean(no_l)) - float(np.mean(cp_l)), 3),
            "E2E_SG": round(float(np.mean(e2e_l)), 2),
            "E2E_SG_maxT1": round(float(np.max(e2e_t1)), 2),
            "TrueUC_SG": round(float(np.mean(uc_l)), 2),
            "TrueUC_SG_maxT1": round(float(np.max(uc_t1)), 2),
        })

    bf = fixed_table[best_fix_key]
    sg_str = (
        f" | ColPerm={nested_rec['ColPermAbl']:6.3f} (+{nested_rec['causal_colperm']:.2f}) "
        f"| E2E_SG={nested_rec['E2E_SG']:5.2f}({nested_rec['E2E_SG_maxT1']:.2f}%) "
        f"TrueUC_SG={nested_rec['TrueUC_SG']:5.2f}({nested_rec['TrueUC_SG_maxT1']:.2f}%)"
        if run_sg else ""
    )
    print(
        f"  [{tag:36s}] Fix({best_fix_key})={bf['ALL8']:6.3f} (MI={bf['MI']:.3f}b) "
        f"| NESTED={nested_rec['ALL8']:6.3f} (vs POC:{nested_rec['d_vs_poc_nested']:+6.3f}, dSG={nested_rec['ex_dSG']:+6.3f}, MI={nested_rec['MI']:.3f}b, "
        f"m1={nested_rec['m1']:5.2f} m2={nested_rec['m2']:5.2f}){sg_str}",
        flush=True,
    )
    return {"best_fixed_key": best_fix_key, "best_fixed": bf, "fixed_table": fixed_table, "nested": nested_rec}


# =============================================================================
# 4. BUILD SHARED FOLD GEOMETRY (Z_a, Z_p, Z_up, K_vis, ev_k, V_k, B_emp12, B_vis)
# =============================================================================
def build_shared_fold_geometry(raw_1ch: np.ndarray, ref_stats: dict, device: str = "cuda:0") -> List[dict]:
    """Compute target-day unsupervised subspaces (real & TRUE unit-permuted) + K_vis + B_emp12 + B_vis once per fold."""
    geom = []
    for mouse in ("mice1", "mice2"):
        ev_a, pre_a, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
        ev_p, pre_p, _ = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_a.shape[-1]; D = U * B
        for val_s in range(4):
            fi = (0 if mouse == "mice1" else 4) + val_s
            tr_ss = [os for os in range(4) if os != val_s]
            Y_tr_a, Y_val_a = preprocess_train_and_test_cross_day([ev_a[os] for os in tr_ss], [pre_a[os] for os in tr_ss], ev_a[val_s], pre_a[val_s])
            _, Y_val_p = preprocess_train_and_test_cross_day([ev_p[os] for os in tr_ss], [pre_p[os] for os in tr_ss], ev_p[val_s], pre_p[val_s])
            Y_val_4a = Y_val_a.reshape(N_CHARS_TRAIN, 4, D)
            Y_val_4p = Y_val_p.reshape(N_CHARS_TRAIN, 4, D)
            Y_tr_12a = np.concatenate([y.reshape(N_CHARS_TRAIN, 4, D) for y in Y_tr_a], axis=1)

            Z4_a, Zm_a, ww_a = build_unsupervised_signal_subspace_4rep(Y_val_4a, alpha=0.45, max_rank=160, device=device)
            Z4_p, Zm_p, ww_p = build_unsupervised_signal_subspace_4rep(Y_val_4p, alpha=0.45, max_rank=160, device=device)
            # Exact SAME `pu` seed as `prod_train_v10.py` so NeuroCLIP & Z_up share identical unit permutation!
            pu = np.random.default_rng(9940 + val_s + (0 if mouse == "mice1" else 50)).permutation(U)
            Ya_up = Y_val_a[:, :, pu, :].reshape(N_CHARS_TRAIN, 4, D)
            Yp_up = Y_val_p[:, :, pu, :].reshape(N_CHARS_TRAIN, 4, D)
            Z4_a_up, Zm_a_up, ww_a_up = build_unsupervised_signal_subspace_4rep(Ya_up, alpha=0.45, max_rank=160, device=device)
            Z4_p_up, Zm_p_up, ww_p_up = build_unsupervised_signal_subspace_4rep(Yp_up, alpha=0.45, max_rank=160, device=device)

            B_emp12, _ = build_unsupervised_signal_embedding(Y_tr_12a, alpha=0.45, max_rank=128, device=device)
            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as za1:
                a1_sh = tuple(float(x) for x in za1["val_shift"])
            X_vis, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, a1_sh[0], a1_sh[1], ref_stats=ref_stats, device=device)
            K_vis_np = build_mixed_kernel(X_vis, X_vis, sigma_rbf=ref_stats["s_rbf"], sigma_lap=ref_stats["s_lap"], device=device)[0]
            K_vis_t = torch.as_tensor(K_vis_np, dtype=torch.float32, device=device)
            ev_k, V_k = torch.linalg.eigh(K_vis_t)
            ev_k = ev_k.clamp_min(0.0)
            ord_k = torch.argsort(ev_k, descending=True)[:160]
            B_vis = V_k[:, ord_k] * torch.sqrt(ev_k[ord_k])[None, :]
            B_vis = B_vis - B_vis.mean(dim=0, keepdim=True)
            B_vis = B_vis / B_vis.norm(dim=1, keepdim=True).clamp_min(1e-6)

            perm_sg = np.random.default_rng(9850 + val_s + (0 if mouse == "mice1" else 50)).permutation(N_CHARS_TRAIN)
            perm_c = np.random.default_rng(9980 + fi).permutation(N_CHARS_TRAIN)
            geom.append({
                "mouse": mouse, "val_s": val_s, "fold_id": f"{mouse}_s{val_s+1}",
                "U": U, "B": B, "D": D, "a1_sh": a1_sh, "pu": pu, "perm_sg": perm_sg, "perm_c": perm_c,
                "Z4_a": Z4_a.cpu(), "Zm_a": Zm_a.cpu(), "ww_a": ww_a.cpu(),
                "Z4_p": Z4_p.cpu(), "Zm_p": Zm_p.cpu(), "ww_p": ww_p.cpu(),
                "Z4_a_up": Z4_a_up.cpu(), "Zm_a_up": Zm_a_up.cpu(), "ww_a_up": ww_a_up.cpu(),
                "Z4_p_up": Z4_p_up.cpu(), "Zm_p_up": Zm_p_up.cpu(), "ww_p_up": ww_p_up.cpu(),
                "B_emp12": B_emp12.cpu(), "B_vis": B_vis.cpu(),
                "K_vis": K_vis_t.cpu(), "ev_k": ev_k.cpu(), "V_k": V_k.cpu(),
            })
            del Z4_a, Zm_a, ww_a, Z4_p, Zm_p, ww_p, Z4_a_up, Zm_a_up, ww_a_up, Z4_p_up, Zm_p_up, ww_p_up, B_emp12, B_vis, K_vis_t, ev_k, V_k
            torch.cuda.empty_cache()
    return geom


def load_cached_v8_em_records(geom: List[dict]) -> List[dict]:
    v8_cdir = PROD_V8_DIR / "t2_v8_cv"
    recs = []
    for g in geom:
        with np.load(v8_cdir / f"{g['fold_id']}.npz", allow_pickle=False) as zc:
            recs.append({
                **g,
                "ll_base": zc["ll_in_gw"].astype(np.float32),
                "ll_base_sg": zc["ll_in_gw_sg"].astype(np.float32),
                "B_em": torch.as_tensor(zc["B_all_em_gw"].astype(np.float32)),
                "B_em_sg": torch.as_tensor(zc["B_all_em_gw_sg"].astype(np.float32)),
            })
    return recs


def load_cached_supem_r9_records(geom: List[dict], affine_info: dict, use_aff6: bool = True) -> List[dict]:
    cdir = SUP_R9_DIR / "super_em_cache"
    recs = []
    for g in geom:
        aff_trig = bool(affine_info["cv_folds"].get(g["fold_id"], {}).get("trig", False))
        with np.load(cdir / f"{g['fold_id']}_2dof.npz", allow_pickle=False) as z2:
            ll_sg = z2["ll_sup_sg"].astype(np.float32)
            B_sg = torch.as_tensor(z2["B_em_sup_sg"].astype(np.float32))
            ll_r = z2["ll_sup"].astype(np.float32)
            B_r = torch.as_tensor(z2["B_em_sup"].astype(np.float32))
        if use_aff6 and aff_trig:
            with np.load(cdir / f"{g['fold_id']}_aff6.npz", allow_pickle=False) as za:
                ll_r = za["ll_sup"].astype(np.float32)
                B_r = torch.as_tensor(za["B_em_sup"].astype(np.float32))
        recs.append({**g, "ll_base": ll_r, "ll_base_sg": ll_sg, "B_em": B_r, "B_em_sg": B_sg})
    return recs


# =============================================================================
# 5. STAGE 1: FAST PRE-POSTGW ABLATION ON CACHED V8.1 & CACHED SUPEM_AFF6
# =============================================================================
def run_stage1_fast_ablations(
    geom: List[dict],
    nc_recs: List[dict],
    nc_ts: dict,
    affine_info: dict,
    O_dir: np.ndarray,
    all_chars: np.ndarray,
    device: str = "cuda:0",
) -> dict:
    print("\n" + "=" * 124)
    print("STAGE 1: FAST PRE-POSTGW ABLATION ON CACHED V8.1 & CACHED SUPEM_AFF6 (5-sd Triple-NC + B_nc_vis + Z_nc + LOO-KRR)")
    print("=" * 124, flush=True)
    out = {}
    w_grid = (0.0, 0.24, 0.28, 0.32, 0.36, 0.40, 0.44)

    v8_recs = load_cached_v8_em_records(geom)
    sup_aff6_recs = load_cached_supem_r9_records(geom, affine_info, use_aff6=True)

    # A) 5-seed vs 3-seed POC (`52.394`) directly on cached `v8.1`
    for mk in ("tta9", "mg49_t05", "mg49_t10"):
        out[f"v81_preGW_5sd_{mk}"] = eval_pregw_nc_strict_nested(
            f"v81 + 5sd TripleNC({mk})", v8_recs, nc_recs, nc_ts, "ll_2dof", mk,
            O_dir, all_chars, w_grid=w_grid, lam_grid=(1.5,), w_b_nc=0.0, use_z_nc=False, gw_mode="loo_r20", run_sg=True, device=device,
        )

    # B) 5-seed Triple-NC onto cached `SupEM_Aff6` + Post-EM GW feature & kernel ablations!
    ablations = [
        ("supAff6_mg49_t05_baseB",          "ll_aff6", "mg49_t05", 0.00, False, "loo_r20"),
        ("supAff6_mg49_t10_baseB",          "ll_aff6", "mg49_t10", 0.00, False, "loo_r20"),
        ("supAff6_mg49_t05_Bnc0.55",        "ll_aff6", "mg49_t05", 0.55, False, "loo_r20"),
        ("supAff6_mg49_t05_Bnc0.80",        "ll_aff6", "mg49_t05", 0.80, False, "loo_r20"),
        ("supAff6_mg49_t05_Bnc0.55_Znc",    "ll_aff6", "mg49_t05", 0.55, True,  "loo_r20"),
        ("supAff6_mg49_t05_baseB_Znc",      "ll_aff6", "mg49_t05", 0.00, True,  "loo_r20"),
        ("supAff6_mg49_t05_Bnc0.55_par15",  "ll_aff6", "mg49_t05", 0.55, False, "par_krr_w0.15_rk4"),
        ("supAff6_mg49_t05_Bnc0.55_par20",  "ll_aff6", "mg49_t05", 0.55, False, "par_krr_w0.20_rk8"),
        ("supAff6_mg49_t05_Bnc0.55_jkrr30", "ll_aff6", "mg49_t05", 0.55, False, "joint_krr_g0.30_r20"),
    ]
    for nm, ncm, mk, wbnc, uznc, gwm in ablations:
        out[nm] = eval_pregw_nc_strict_nested(
            nm, sup_aff6_recs, nc_recs, nc_ts, ncm, mk,
            O_dir, all_chars, w_grid=w_grid, lam_grid=(1.5,), w_b_nc=wbnc, use_z_nc=uznc, gw_mode=gwm, run_sg=True, device=device,
        )
    return out


# =============================================================================
# 6. STAGE 2: FULL ALL-8 V10 SUPER-EM (ENTERING EM DIRECTLY WITH TRIPLE-NC + OPTIONAL V8C!)
# =============================================================================
def run_stage2_v10_super_em(
    variant_name: str,         # "inEM_nc" (10v + In-EM NC) or "inEM_nc_v8c" (11v + V8C + In-EM NC)
    use_v8c: bool,
    geom: List[dict],
    nc_recs: List[dict],
    nc_ts: dict,
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    g_map: dict,
    fe_dog: DifferentiableGaborDoG,
    ref_stats: dict,
    affine_info: dict,
    w_nc_em: float = 0.25,
    in_em_lam: float = 1.25,
    in_em_w_b_nc: float = 0.55,
    mg_key: str = "mg49_t05",
    device: str = "cuda:0",
) -> Tuple[List[dict], List[dict], list]:
    """Run FULL ALL-8 `SupEM_Aff6` with 5-seed zero-shot Triple-`NeuroCLIP` (`MG49`) entering Round 0..5 EM directly!

    Returns `(recs_2dof, recs_aff6, sg_logs)`. Caches every fold cleanly under `V10_CV_DIR / variant_name`.
    """
    print("\n" + "=" * 124)
    print(
        f"STAGE 2 ({variant_name}): FULL ALL-8 V10 SUPER-EM (use_v8c={use_v8c}, w_nc_em={w_nc_em}, "
        f"in_em_lam={in_em_lam}, in_em_bnc={in_em_w_b_nc}, mg={mg_key}, Aff6 z=2.5 + 8/8 E2E_SG)"
    )
    print("=" * 124, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    cache_dir = V10_CV_DIR / variant_name
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_49 = list(range(len(GRID_49_3PX)))
    mg_configs = [("mg49_au_t065_p15", idx_49, 0.65, 0.15)]
    m5 = (2.2, 1.7, 1.35, 1.10, 0.90)

    specs = CNN_V10_SPECS if use_v8c else CNN_V8_SPECS
    w_map = W_V10_T2 if use_v8c else W_V8_T2
    all_cnns = [s["key"] for s in specs]
    act_cnns = [vk for vk in all_cnns if w_map[vk] > 0.0]

    # Build strictly LOFO Triple-NC LLs (2-DOF and Aff6) and their per-fold NLL temps
    nc_2d_all, _ = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_2dof", mg_key, fams=NC_FAMS)
    nc_a6_all, _ = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_aff6", mg_key, fams=NC_FAMS)
    ts_nc_2d = [fit_global_temp_nll(ll, all_chars, device=device) for ll in nc_2d_all]

    recs_2dof, recs_aff6, sg_logs = [], [], []

    for mouse in ("mice1", "mice2"):
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        raw_tensors = {(s["rep"], s["tf"]): load_mouse_train_tensors(mouse, rep_name=s["rep"], transform=s["tf"]) for s in specs}
        b24_raw, aux_raw, _ = load_mouse_fine_train(mouse)
        b24_z = [zscore_session(b24_raw[s])[0] for s in range(4)]
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]
        ev_raw_a2 = raw_tensors[("rc12", "raw")][0]
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"

        qp_oof = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))

        cnn_oof_t, cnn_oof_tg = {}, {}
        for spec in specs:
            vk = spec["key"]; vd = _view_dir_v10(spec, mouse)
            cnn_oof_t[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}.npy"), all_chars, device=device) for s in range(4)]
            cnn_oof_tg[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}_ptgain.npy"), all_chars, device=device) for s in range(4)]

        for val_s in range(4):
            fi = (0 if mouse == "mice1" else 4) + val_s
            bm = 0 if fi < 4 else 4
            g = geom[fi]
            nr = nc_recs[fi]
            tr_ss = [s for s in range(4) if s != val_s]
            cal_ss = tr_ss
            fold_id = g["fold_id"]
            aff_rec = affine_info["cv_folds"].get(fold_id, {"trig": False, "used_cfg": [1.0, 0.0, 0.0]})
            aff_trig = bool(aff_rec["trig"])
            aff_cfg = tuple(float(x) for x in aff_rec["used_cfg"])

            def _run_or_load_fold(mode_tag: str, use_aff: Tuple[float, float, float]) -> dict:
                cf = cache_dir / f"{fold_id}_{mode_tag}.npz"
                if cf.exists():
                    with np.load(cf, allow_pickle=False) as zc:
                        return {
                            "ll_base": zc["ll_base"].astype(np.float32),
                            "ll_base_sg": zc["ll_base_sg"].astype(np.float32),
                            "B_em": torch.as_tensor(zc["B_em"].astype(np.float32)),
                            "B_em_sg": torch.as_tensor(zc["B_em_sg"].astype(np.float32)),
                            "t_base_r0_oof": float(zc["t_base_r0_oof"]),
                            "t_ens_r0_oof": float(zc["t_ens_r0_oof"]),
                        }

                t_f = time.time()
                is_aff = (use_aff != (1.0, 0.0, 0.0))
                ll_nc_real = nc_a6_all[fi] if is_aff else nc_2d_all[fi]
                ll_nc_2d_fold = nc_2d_all[fi]
                B_nc_pre = (nr["B_nc_vis_aff6"] if is_aff else nr["B_nc_vis_2dof"]).to(device)

                consensus_sh, best_g = (0.0, 0.0), 0.0
                for cname in ("A1_v6_eocf", "A5_v6_eocf"):
                    with np.load(PROD_V6_DIR / mouse / cname / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zcs:
                        cg = float(zcs["shift_gain"]) if "shift_gain" in zcs else 0.0
                        if cg > best_g:
                            best_g = cg; consensus_sh = tuple(float(x) for x in zcs["val_shift"])

                views_state = {}
                for spec in specs:
                    vk = spec["key"]; vd = _view_dir_v10(spec, mouse)
                    sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
                    with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
                        val_sh = tuple(float(x) for x in z["val_shift"])
                        sh_g_v = float(z["shift_gain"]) if "shift_gain" in z else (1.0 if val_sh != (0.0, 0.0) else 0.0)
                        w0_prox = z["w0_prox"].astype(np.float32)
                        tr_sh_v = z["tr_shifts"].astype(np.float32) if "tr_shifts" in z else None
                    ev_r, pre_r, U_v = raw_tensors[(spec["rep"], spec["tf"])]
                    B_v = ev_r.shape[-1]; D_v = U_v * B_v
                    Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
                    Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D_v).astype(np.float32) for Y in Y_tr]
                    if sh_g_v == 0.0 and best_g > 0.0 and val_sh == (0.0, 0.0):
                        val_sh = consensus_sh
                        if tr_sh_v is not None:
                            w0_rate = compute_rate_sim_session_weights([ev_r[os] for os in tr_ss], ev_r[val_s], tau=0.60)
                            w0_prox = compute_shift_prox_weights(w0_rate, tr_sh_v, val_sh, sigma_px=2.5)
                    wait_for_free_vram(1.6)
                    if spec["kind"] == "v1pro":
                        ms = [load_v5_v1_checkpoint(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    elif spec["kind"] == "pyramid":
                        ms = [load_v5_pyramid_checkpoint(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    elif spec["kind"] == "crossmouse":
                        ms = [load_v6_crossmouse_ckpt(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                    elif spec["kind"] == "v7cm":
                        ms = [load_v7cm_ckpt(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), in_ch=fe_dog.out_ch, device=device)[0] for sd in range(spec["n_t2"])]
                    else:  # v8c
                        ms = [load_v8c_ckpt(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), in_ch=fe_dog.out_ch, device=device)[0] for sd in range(spec["n_t2"])]

                    spec_eff = {**spec, "kind": "v7cm"} if spec["kind"] == "v8c" else spec
                    pred0, extra_f = extract_cnn_feats_affine6_tta(spec_eff, ms, mouse, raw_1ch, g_map, fe_dog, val_sh, use_aff, device=device)
                    Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D_v).astype(np.float32)
                    W_inv = np.linalg.inv(sc_f.W)
                    mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
                    views_state[vk] = {
                        "kind": spec_eff["kind"], "gabor_scales": spec["gabor_scales"], "val_sh": val_sh,
                        "U": U_v, "B": B_v, "D": D_v, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"], "W_full": ex_f["W_full_fold"],
                        "t_opt": float(np.mean([cnn_oof_t[vk][cs] for cs in cal_ss])),
                        "t_opt_g": float(np.mean([cnn_oof_tg[vk][cs] for cs in cal_ss])),
                        "w0_prox": w0_prox, "Y_val_trials": Y_val.reshape(N_CHARS_TRAIN, 4, D_v), "Y_val_4d": Y_val,
                        "Y_emp_sessions": Y_emp_s, "Y_emp0": Y_emp0, "pred0": pred0, "mu0": mu0,
                        "models_cpu": [m.cpu() for m in ms], **extra_f,
                    }
                    torch.cuda.empty_cache()

                if is_aff:
                    raw_g_a = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
                    raw_aff_aux = warp_raw_affine6_bicubic(raw_g_a, 0.0, 0.0, use_aff[0], use_aff[1], use_aff[2]).cpu().numpy().astype(np.float32)
                    del raw_g_a
                else:
                    raw_aff_aux = raw_1ch

                sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
                W_inv_k = np.linalg.inv(sc_k.W)
                pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
                t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
                t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))

                ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
                cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
                cm.load_state_dict(ck_c["state_dict"]); cm.eval()
                zv_c, zn_c, sc_c = extract_contrastive_embeddings_warped([cm], raw_aff_aux, g_map[2], b24_z[val_s], aux_z[val_s], dy=g["a1_sh"][0], dx=g["a1_sh"][1], sess_idx=None, device=device)
                del cm; torch.cuda.empty_cache()
                t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))

                dw_ms, P_y_dw, P_a_dw = [], None, None
                for sd in range(5):
                    d_ck = torch.load(dw_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", map_location="cpu", weights_only=False)
                    if P_y_dw is None:
                        P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
                    dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
                    dm.load_state_dict(d_ck["state_dict"]); dm.eval(); dw_ms.append(dm)
                V_dw_val, _ = extract_v1_pyramid_features_warped(raw_aff_aux, raw_aff_aux, g["a1_sh"][0], g["a1_sh"][1], ref_stats=ref_stats, device=device)
                X_dw_val = project_dwhite_features(views_state["A1_v6_eocf"]["Y_val_4d"], aux_z[val_s], P_y_dw, P_a_dw)
                _, zv_dw, zn_dw, sc_dw = score_dwhite_models(dw_ms, X_dw_val, sess_idx=None, V_query=V_dw_val, return_embs=True, device=device)
                for dm in dw_ms:
                    del dm
                torch.cuda.empty_cache()
                t_dw = float(np.mean([fit_global_temp_nll(np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
                t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))

                # Strict LOFO Round-0 temperatures (base AND base+NC -> ZERO touch of val_s, exact T_ratio==1.000 parity!)
                t_base_r0_list, t_ens_r0_list = [], []
                in_cal_s2 = {bm + cs: [bm + k for k in cal_ss if k != cs] for cs in cal_ss}
                nc_in_s2, _ = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_2dof", mg_key, fams=NC_FAMS, cal_override=in_cal_s2)
                t_nc_oof = float(np.mean([fit_global_temp_nll(nc_in_s2[bm + cs], all_chars, device=device) for cs in cal_ss]))
                for cs in cal_ss:
                    lls_c = [np.load(_view_dir_v10(spec, mouse) / f"oof_T2_s{cs+1}.npy") for spec in specs if w_map[spec["key"]] > 0]
                    lls_c += [np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), np.load(c_dir / f"oof_T2_s{cs+1}.npy"), np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), qp_oof[cs]]
                    ws_c = [w_map[vk] * 0.92 for vk in act_cnns] + [w_map["KRR_v5"] * 0.92, w_map["C_v5"] * 0.92, w_map["D_white_gated_v6"] * 0.92, 0.08]
                    ts_c = [views_state[vk]["t_opt"] for vk in act_cnns] + [t_krr, t_c, t_dw, t_qp]
                    ll_b_cs = fuse_calibrated_lls(lls_c, ws_c, ts_c)
                    t_b_cs = fit_global_temp_nll(ll_b_cs, all_chars, device=device)
                    t_base_r0_list.append(t_b_cs)
                t_base_r0_oof = float(np.mean(t_base_r0_list))

                if w_nc_em > 0.0:
                    for cs in cal_ss:
                        lls_c = [np.load(_view_dir_v10(spec, mouse) / f"oof_T2_s{cs+1}.npy") for spec in specs if w_map[spec["key"]] > 0]
                        lls_c += [np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), np.load(c_dir / f"oof_T2_s{cs+1}.npy"), np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), qp_oof[cs]]
                        ws_c = [w_map[vk] * 0.92 for vk in act_cnns] + [w_map["KRR_v5"] * 0.92, w_map["C_v5"] * 0.92, w_map["D_white_gated_v6"] * 0.92, 0.08]
                        ts_c = [views_state[vk]["t_opt"] for vk in act_cnns] + [t_krr, t_c, t_dw, t_qp]
                        ll_b_cs = fuse_calibrated_lls(lls_c, ws_c, ts_c)
                        ll_e_cs = fuse_calibrated_lls([ll_b_cs, nc_in_s2[bm + cs]], [1.0 - w_nc_em, w_nc_em], [t_base_r0_oof, t_nc_oof])
                        t_ens_r0_list.append(fit_global_temp_nll(ll_e_cs, all_chars, device=device))
                    t_ens_r0_oof = float(np.mean(t_ens_r0_list))
                else:
                    t_ens_r0_oof = t_base_r0_oof

                ev_tr_a2 = [ev_raw_a2[os] for os in tr_ss]
                B_emp12_g, B_vis_g = g["B_emp12"].to(device), g["B_vis"].to(device)
                B_all_pre_base = build_rich_b_all([views_state[vk]["pred0"] for vk in act_cnns], [views_state[vk]["sc"].W for vk in act_cnns], B_emp12_g, B_vis_g, device=device)
                B_all_pre = augment_b_with_nc(B_all_pre_base, B_nc_pre, in_em_w_b_nc)
                BtB_pre = B_all_pre.T @ B_all_pre + 20.0 * torch.eye(B_all_pre.shape[1], device=device, dtype=torch.float32)
                chol_pre = torch.linalg.cholesky(BtB_pre)
                h_diag_pre = (B_all_pre.T * torch.cholesky_solve(B_all_pre.T, chol_pre)).sum(dim=0).clamp(max=0.95)

                Z4_a_g, Zm_a_g, ww_a_g = g["Z4_a"].to(device), g["Zm_a"].to(device), g["ww_a"].to(device)
                Z4_p_g, Zm_p_g, ww_p_g = g["Z4_p"].to(device), g["Zm_p"].to(device), g["ww_p"].to(device)

                def _run_em(shuffle_perm=None):
                    st = {}
                    for vk in all_cnns:
                        v = views_state[vk]
                        Y_tr = v["Y_val_trials"][shuffle_perm] if shuffle_perm is not None else v["Y_val_trials"]
                        Y_m = Y_tr.mean(1)
                        V_blk = v["sc"].estimate_trial_var_from_block(Y_tr)
                        ll0 = v["sc"].score_ll(Y_m, v["mu0"], V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                        st[vk] = {**v, "Y_tr": Y_tr, "Y_m": Y_m, "V_blk": V_blk, "Y_emp_cur": v["Y_emp0"].copy(), "pred_cur": v["pred0"].copy(), "em_states": [None] * len(v["models_cpu"]), "ll_cur": ll0, "W_u_cur": v["w0_prox"].copy(), "mu_al_cur": None, "A_U_cur": None}
                    sa1 = st["A1_v6_eocf"]
                    V_blk_k = sc_k.estimate_trial_var_from_block(sa1["Y_tr"])
                    mu_k0 = apply_eb_weights(sc_k.W, ex_k["W_eb"], [pred_k0, sa1["Y_emp0"]], W_inv=W_inv_k)
                    ll_krr = sc_k.score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
                    ll_krr_g = sum(sc_k.score_ll(sa1["Y_tr"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
                    zn_c_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_c]
                    zn_dw_u = [z[shuffle_perm] if shuffle_perm is not None else z for z in zn_dw]
                    ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_u, sc_c, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
                    ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_u, sc_dw, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")
                    ev_tg = ev_raw_a2[val_s][shuffle_perm] if shuffle_perm is not None else ev_raw_a2[val_s]
                    ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, st["A2_v5"]["w0_prox"], pred_a2_raw_z=st["A2_v5"]["pred0"])
                    ll_nc_u = ll_nc_2d_fold[shuffle_perm] if shuffle_perm is not None else ll_nc_real

                    if shuffle_perm is not None:
                        sp_t = torch.as_tensor(shuffle_perm, dtype=torch.long, device=device)
                        Z_pairs_u = [(Z4_a_g[sp_t], Zm_a_g[sp_t], ww_a_g), (Z4_p_g[sp_t], Zm_p_g[sp_t], ww_p_g)]
                    else:
                        Z_pairs_u = [(Z4_a_g, Zm_a_g, ww_a_g), (Z4_p_g, Zm_p_g, ww_p_g)]

                    def fuse_base(key="ll_cur", k_ll=ll_krr, use_tg=False):
                        lls = [st[vk][key] for vk in act_cnns] + [k_ll, ll_c, ll_dw, ll_qp]
                        ws = [w_map[vk] * 0.92 for vk in act_cnns] + [w_map["KRR_v5"] * 0.92, w_map["C_v5"] * 0.92, w_map["D_white_gated_v6"] * 0.92, 0.08]
                        ts = [st[vk]["t_opt_g" if use_tg else "t_opt"] for vk in act_cnns] + [t_krr_g if use_tg else t_krr, t_c, t_dw, t_qp]
                        return fuse_calibrated_lls(lls, ws, ts)

                    def fuse_with_nc(ll_b):
                        if w_nc_em <= 0.0:
                            return ll_b
                        return fuse_calibrated_lls([ll_b, ll_nc_u], [1.0 - w_nc_em, w_nc_em], [t_base_r0_oof, t_nc_oof])

                    ll_ens = fuse_with_nc(fuse_base("ll_cur", ll_krr, False))
                    for r_idx, mult in enumerate(m5, start=1):
                        if in_em_lam > 0.0 and r_idx >= 2:
                            L_t = torch.as_tensor(ll_ens, dtype=torch.float32, device=device)
                            L_t = (L_t - L_t.mean(dim=1, keepdim=True)) / max(t_ens_r0_oof, 1e-6)
                            P_pre = sinkhorn_gpu_t(L_t, temp=float(mult), n_iters=35)
                            Q_gw = compute_dual_subspace_gw_potential(P_pre, Z_pairs_u, B_all_pre, chol_pre, use_ptgain=True, h_diag=h_diag_pre)
                            P_ens = sinkhorn_gpu_t(L_t + float(in_em_lam) * Q_gw, temp=float(mult), n_iters=35).cpu().numpy().astype(np.float32)
                            del L_t, P_pre, Q_gw
                        else:
                            P_ens = sinkhorn_log(ll_ens, temp=t_ens_r0_oof * float(mult), n_iters=35, device=device)

                        for vk in all_cnns:
                            vs = st[vk]
                            pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                            if vs["kind"] == "v1pro":
                                for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                                    mg = m_c.to(device); cg = cf_c.to(device)
                                    p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                    pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del cg
                            elif vs["kind"] == "pyramid":
                                for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                                    mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                                    p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                    pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del hfg, f16g
                            elif vs["kind"] == "crossmouse":
                                for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                                    mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                                    p_i, vs["em_states"][i] = fit_v6_gaussian_slot_c1b_em(mg, mouse, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                    pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del hfg, f16g
                            else:  # v7cm or v8c
                                for i, (m_c, f_c) in enumerate(zip(vs["models_cpu"], vs["v7_feats_cpu"])):
                                    mg = m_c.to(device)
                                    fg = {k: (v.to(device) if v is not None else None) for k, v in f_c.items()}
                                    p_i, vs["em_states"][i] = fit_v7_slot_c1b_em(mg, mouse, fg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                                    pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del fg
                            torch.cuda.empty_cache()

                            Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                            vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                            if w_map[vk] > 0.0:
                                mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                                mw = mu_eb.astype(np.float64) @ vs["sc"].W
                                mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                                mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u)
                                vs["mu_al_cur"] = mu_al; vs["A_U_cur"] = A_U
                                vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
                                if r_idx == 5:
                                    gmod = g_map[vs["gabor_scales"]] if vs["kind"] in ("v1pro", "pyramid") else None
                                    pg = compute_em_shift_preds_affine6_gpu(vs["kind"], vs["models_cpu"], vs["em_states"], mouse, raw_1ch, gmod, fe_dog, vs["val_sh"], use_aff, GRID_49_3PX, batch_size=256, device=device)
                                    mres = score_post_em_microgaze_multi_gpu(pg, GRID_49_3PX, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"], configs=mg_configs, A_U=A_U, kappa=0.30, gain_sigma=0.20, device=device)
                                    vs["ll_mg49"] = mres["mg49_au_t065_p15"]
                                    del pg
                        ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_u, sc_c, P_ens, mode="procrustes", lam=150.0)
                        ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_u, sc_dw, P_ens, mode="procrustes", lam=150.0)
                        sa2 = st["A2_v5"]
                        ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
                        ll_ens = fuse_with_nc(fuse_base("ll_cur", ll_krr, False))

                    B_all_em = build_rich_b_all([st[vk]["pred_cur"] for vk in act_cnns], [st[vk]["sc"].W for vk in act_cnns], B_emp12_g, B_vis_g, device=device)
                    return fuse_base("ll_mg49", ll_krr_g, True), B_all_em.cpu().numpy().astype(np.float32)

                ll_base, B_em = _run_em(None)
                if mode_tag == "2dof":
                    ll_base_sg, B_em_sg = _run_em(g["perm_sg"])
                else:
                    # Null folds never trigger 6-DOF affine (0/8 FP) -> reuse 2-DOF SG directly!
                    with np.load(cache_dir / f"{fold_id}_2dof.npz", allow_pickle=False) as z2:
                        ll_base_sg = z2["ll_base_sg"].astype(np.float32)
                        B_em_sg = z2["B_em_sg"].astype(np.float32)

                r_b = eval_ll_exact_analytical(ll_base, all_chars, O_dir, sink_temp=t_base_r0_oof * 0.65, device=device)
                r_sg = eval_ll_exact_analytical(ll_base_sg, all_chars, O_dir, sink_temp=t_base_r0_oof * 0.65, device=device)
                sg_logs.append({"fold": f"{fold_id}_{mode_tag}", "OCF_base_em": round(r_b["OCF"], 2), "MI_base_em": round(r_b["MI"], 3), "E2E_EM_SG": round(r_sg["OCF"], 2), "E2E_EM_SG_T1": round(r_sg["Top1"], 2)})
                print(
                    f"  [{variant_name} {fold_id} {mode_tag:4s}] ({(time.time()-t_f)/60.0:.1f}m) "
                    f"base_em={r_b['OCF']:5.2f} (MI={r_b['MI']:.3f}b, T1={r_b['Top1']:5.2f}%) "
                    f"| E2E_EM_SG={r_sg['OCF']:5.2f} (T1={r_sg['Top1']:.2f}%)",
                    flush=True,
                )
                np.savez(
                    cf, ll_base=ll_base, ll_base_sg=ll_base_sg, B_em=B_em, B_em_sg=B_em_sg,
                    t_base_r0_oof=np.array(t_base_r0_oof, dtype=np.float64),
                    t_ens_r0_oof=np.array(t_ens_r0_oof, dtype=np.float64),
                )
                del views_state, B_emp12_g, B_vis_g, B_nc_pre, B_all_pre_base, B_all_pre, BtB_pre, chol_pre, h_diag_pre, Z4_a_g, Zm_a_g, ww_a_g, Z4_p_g, Zm_p_g, ww_p_g
                torch.cuda.empty_cache()
                return {
                    "ll_base": ll_base, "ll_base_sg": ll_base_sg,
                    "B_em": torch.as_tensor(B_em), "B_em_sg": torch.as_tensor(B_em_sg),
                    "t_base_r0_oof": t_base_r0_oof, "t_ens_r0_oof": t_ens_r0_oof,
                }

            r_2d = _run_or_load_fold("2dof", (1.0, 0.0, 0.0))
            recs_2dof.append({**g, **r_2d})
            if aff_trig:
                r_a6 = _run_or_load_fold("aff6", aff_cfg)
                recs_aff6.append({**g, **r_a6})
            else:
                recs_aff6.append({**g, **r_2d})

    return recs_2dof, recs_aff6, sg_logs


# =============================================================================
# 7. STAGE 4: ADVERSARIAL FULL 8/8 END-TO-END TRUE UNIT-PERMUTATION EM SWAPGUARD
# =============================================================================
def run_stage4_full_true_up_em(
    use_v8c: bool,
    w_nc_final: float,
    lam_gw: float,
    w_b_nc: float,
    use_z_nc: bool,
    gw_mode: str,
    geom: List[dict],
    nc_recs: List[dict],
    nc_ts: dict,
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    g_map: dict,
    fe_dog: DifferentiableGaborDoG,
    ref_stats: dict,
    oof_t_info: dict,
    w_nc_em: float = 0.25,
    in_em_lam: float = 1.25,
    in_em_w_b_nc: float = 0.55,
    mg_key: str = "mg49_t05",
    device: str = "cuda:0",
) -> dict:
    """Adversarial FULL 8/8 end-to-end 5-round EM + PostGW on TRUE unit-permuted neural data (`Y_val[:, :, pu, :]`)!

    Permutes actual `U` neural units BEFORE preprocessing/whitening/CNN/KRR/C/D_white/NeuroCLIP/Subspace SVD and runs
    the ENTIRE 5-round EM + PostGW pipeline from scratch across ALL 8 folds. Must collapse to chance (`~11.8-12.0`, `T1<=0.15%`).
    """
    print("\n" + "=" * 124)
    print(f"STAGE 4: ADVERSARIAL FULL 8/8 END-TO-END TRUE NEURAL-UNIT-PERMUTATION EM + POSTGW SWAPGUARD (use_v8c={use_v8c})")
    print("=" * 124, flush=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    specs = CNN_V10_SPECS if use_v8c else CNN_V8_SPECS
    w_map = W_V10_T2 if use_v8c else W_V8_T2
    all_cnns = [s["key"] for s in specs]
    act_cnns = [vk for vk in all_cnns if w_map[vk] > 0.0]
    idx_49 = list(range(len(GRID_49_3PX)))
    mg_configs = [("mg49_au_t065_p15", idx_49, 0.65, 0.15)]
    m5 = (2.2, 1.7, 1.35, 1.10, 0.90)

    _, nc_2d_up_all = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_2dof", mg_key, fams=NC_FAMS)
    nc_2d_all, _ = build_triple_nc_for_folds(nc_recs, nc_ts, "ll_2dof", mg_key, fams=NC_FAMS)
    ts_nc_2d = [fit_global_temp_nll(ll, all_chars, device=device) for ll in nc_2d_all]

    fold_res = []
    for mouse in ("mice1", "mice2"):
        lam_u = 2500.0 if mouse == "mice1" else 3500.0
        raw_tensors = {(s["rep"], s["tf"]): load_mouse_train_tensors(mouse, rep_name=s["rep"], transform=s["tf"]) for s in specs}
        b24_raw, aux_raw, _ = load_mouse_fine_train(mouse)
        ev_raw_a2 = raw_tensors[("rc12", "raw")][0]
        a2_dir = PROD_V5_DIR / mouse / "A2_v1pro_rc12_raw"
        krr_dir = PROD_V5_DIR / mouse / "KRR_v5"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"

        qp_oof = {}
        for s in range(4):
            tr_ss = [os for os in range(4) if os != s]
            with np.load(a2_dir / f"loso_t2_meta_s{s+1}.npz", allow_pickle=False) as z:
                qp_oof[s] = compute_t2_fano_qp_ll([ev_raw_a2[os] for os in tr_ss], ev_raw_a2[s], z["w0_prox"].astype(np.float32), pred_a2_raw_z=z["pred_al"].astype(np.float32))
        cnn_oof_t, cnn_oof_tg = {}, {}
        for spec in specs:
            vk = spec["key"]; vd = _view_dir_v10(spec, mouse)
            cnn_oof_t[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}.npy"), all_chars, device=device) for s in range(4)]
            cnn_oof_tg[vk] = [fit_global_temp_nll(np.load(vd / f"oof_T2_s{s+1}_ptgain.npy"), all_chars, device=device) for s in range(4)]

        for val_s in range(4):
            fi = (0 if mouse == "mice1" else 4) + val_s
            bm = 0 if fi < 4 else 4
            g = geom[fi]
            nr = nc_recs[fi]
            pu = g["pu"]
            tr_ss = [s for s in range(4) if s != val_s]
            cal_ss = tr_ss

            # Permute ALL target-day neural units by `pu` BEFORE preprocessing!
            b24_val_up_z = zscore_session(b24_raw[val_s][:, :, pu, :])[0]
            aux_val_up_z = zscore_session(aux_raw[val_s][:, :, pu, :])[0]

            views_state = {}
            for spec in specs:
                vk = spec["key"]; vd = _view_dir_v10(spec, mouse)
                sc_f, ex_f = load_scorer(vd / f"loso_t2_calib_s{val_s+1}.npz")
                with np.load(vd / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as z:
                    val_sh = tuple(float(x) for x in z["val_shift"])
                    w0_prox = z["w0_prox"].astype(np.float32)
                ev_r, pre_r, U_v = raw_tensors[(spec["rep"], spec["tf"])]
                B_v = ev_r.shape[-1]; D_v = U_v * B_v
                # Permute actual U units of ev_r[val_s] & pre_r[val_s] BEFORE cross-day preprocessing!
                Y_tr, Y_val_up = preprocess_train_and_test_cross_day(
                    [ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss],
                    ev_r[val_s][:, :, pu, :], pre_r[val_s][:, :, pu, :],
                )
                Y_emp_s = [Y.mean(1).reshape(N_CHARS_TRAIN, D_v).astype(np.float32) for Y in Y_tr]
                if spec["kind"] == "v1pro":
                    ms = [load_v5_v1_checkpoint(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                elif spec["kind"] == "pyramid":
                    ms = [load_v5_pyramid_checkpoint(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                elif spec["kind"] == "crossmouse":
                    ms = [load_v6_crossmouse_ckpt(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), device=device)[0] for sd in range(spec["n_t2"])]
                elif spec["kind"] == "v7cm":
                    ms = [load_v7cm_ckpt(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), in_ch=fe_dog.out_ch, device=device)[0] for sd in range(spec["n_t2"])]
                else:
                    ms = [load_v8c_ckpt(_ckpt_path_v10(spec, mouse, f"loso_t2_s{val_s+1}_seed_{sd}.pt"), in_ch=fe_dog.out_ch, device=device)[0] for sd in range(spec["n_t2"])]
                spec_eff = {**spec, "kind": "v7cm"} if spec["kind"] == "v8c" else spec
                pred0, extra_f = extract_cnn_feats_affine6_tta(spec_eff, ms, mouse, raw_1ch, g_map, fe_dog, val_sh, (1.0, 0.0, 0.0), device=device)
                Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D_v).astype(np.float32)
                W_inv = np.linalg.inv(sc_f.W)
                mu0 = apply_eb_weights(sc_f.W, ex_f["W_eb"], [pred0, Y_emp0], W_inv=W_inv)
                Y_tr_up = Y_val_up.reshape(N_CHARS_TRAIN, 4, D_v)
                Y_m_up = Y_tr_up.mean(1)
                V_blk = sc_f.estimate_trial_var_from_block(Y_tr_up)
                ll0 = sc_f.score_ll(Y_m_up, mu0, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
                views_state[vk] = {
                    "kind": spec_eff["kind"], "gabor_scales": spec["gabor_scales"], "val_sh": val_sh,
                    "U": U_v, "B": B_v, "D": D_v, "sc": sc_f, "W_inv": W_inv, "W_eb": ex_f["W_eb"], "W_full": ex_f["W_full_fold"],
                    "t_opt": float(np.mean([cnn_oof_t[vk][cs] for cs in cal_ss])),
                    "t_opt_g": float(np.mean([cnn_oof_tg[vk][cs] for cs in cal_ss])),
                    "w0_prox": w0_prox, "W_u_cur": w0_prox.copy(),
                    "Y_tr": Y_tr_up, "Y_m": Y_m_up, "Y_val_4d": Y_val_up, "V_blk": V_blk,
                    "Y_emp_sessions": Y_emp_s, "Y_emp0": Y_emp0, "Y_emp_cur": Y_emp0.copy(),
                    "pred0": pred0, "pred_cur": pred0.copy(), "ll_cur": ll0,
                    "models_cpu": [m.cpu() for m in ms], "em_states": [None] * len(ms), **extra_f,
                }
                torch.cuda.empty_cache()

            sc_k, ex_k = load_scorer(krr_dir / f"loso_t2_calib_s{val_s+1}.npz")
            W_inv_k = np.linalg.inv(sc_k.W)
            pred_k0 = np.load(krr_dir / f"pred_krr_T2_s{val_s+1}.npy")
            t_krr = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            t_krr_g = float(np.mean([fit_global_temp_nll(np.load(krr_dir / f"oof_T2_s{cs+1}_ptgain.npy"), all_chars, device=device) for cs in cal_ss]))
            sa1 = views_state["A1_v6_eocf"]
            V_blk_k = sc_k.estimate_trial_var_from_block(sa1["Y_tr"])
            mu_k0 = apply_eb_weights(sc_k.W, ex_k["W_eb"], [pred_k0, sa1["Y_emp0"]], W_inv=W_inv_k)
            ll_krr = sc_k.score_ll(sa1["Y_m"], mu_k0, V_query=V_blk_k, n_trials=4.0, kappa=0.30, use_calibration=True)
            ll_krr_g = sum(sc_k.score_ll(sa1["Y_tr"][:, k], mu_k0, V_query=V_blk_k, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))

            ck_c = torch.load(c_dir / f"loso_t2_s{val_s+1}_seed_0.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck_c["n_units"], n_sessions=ck_c["n_sessions"], emb_dim=ck_c["emb_dim"], in_ch=ck_c["in_ch"]).to(device)
            cm.load_state_dict(ck_c["state_dict"]); cm.eval()
            zv_c, zn_c_up, sc_c = extract_contrastive_embeddings_warped([cm], raw_1ch, g_map[2], b24_val_up_z, aux_val_up_z, dy=g["a1_sh"][0], dx=g["a1_sh"][1], sess_idx=None, device=device)
            del cm; torch.cuda.empty_cache()
            t_c = float(np.mean([fit_global_temp_nll(np.load(c_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_up, sc_c, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")

            dw_ms, P_y_dw, P_a_dw = [], None, None
            for sd in range(5):
                d_ck = torch.load(dw_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt", map_location="cpu", weights_only=False)
                if P_y_dw is None:
                    P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
                dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
                dm.load_state_dict(d_ck["state_dict"]); dm.eval(); dw_ms.append(dm)
            V_dw_val, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, g["a1_sh"][0], g["a1_sh"][1], ref_stats=ref_stats, device=device)
            X_dw_up = project_dwhite_features(sa1["Y_val_4d"], aux_val_up_z, P_y_dw, P_a_dw)
            _, zv_dw, zn_dw_up, sc_dw = score_dwhite_models(dw_ms, X_dw_up, sess_idx=None, V_query=V_dw_val, return_embs=True, device=device)
            for dm in dw_ms:
                del dm
            torch.cuda.empty_cache()
            t_dw = float(np.mean([fit_global_temp_nll(np.load(dw_dir / f"oof_T2_s{cs+1}.npy"), all_chars, device=device) for cs in cal_ss]))
            ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_up, sc_dw, np.eye(N_CHARS_TRAIN, dtype=np.float32), mode="none")

            t_qp = float(np.mean([fit_global_temp_nll(qp_oof[cs], all_chars, device=device) for cs in cal_ss]))
            ev_tr_a2 = [ev_raw_a2[os] for os in tr_ss]
            ev_tg_up = ev_raw_a2[val_s][:, :, pu, :]
            ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg_up, views_state["A2_v5"]["w0_prox"], pred_a2_raw_z=views_state["A2_v5"]["pred0"])

            t_nc_oof = float(np.mean([ts_nc_2d[bm + cs] for cs in cal_ss]))
            t_base_r0 = float(oof_t_info["t_base_r0"][fi])
            t_ens_r0 = float(oof_t_info["t_ens_r0"][fi])
            ll_nc_up = nc_2d_up_all[fi]

            B_emp12_g, B_vis_g = g["B_emp12"].to(device), g["B_vis"].to(device)
            B_nc_2d = nr["B_nc_vis_2dof"].to(device)
            B_all_pre = augment_b_with_nc(
                build_rich_b_all([views_state[vk]["pred0"] for vk in act_cnns], [views_state[vk]["sc"].W for vk in act_cnns], B_emp12_g, B_vis_g, device=device),
                B_nc_2d, in_em_w_b_nc,
            )
            BtB_pre = B_all_pre.T @ B_all_pre + 20.0 * torch.eye(B_all_pre.shape[1], device=device, dtype=torch.float32)
            chol_pre = torch.linalg.cholesky(BtB_pre)
            h_diag_pre = (B_all_pre.T * torch.cholesky_solve(B_all_pre.T, chol_pre)).sum(dim=0).clamp(max=0.95)
            Z_up = [(g["Z4_a_up"].to(device), g["Zm_a_up"].to(device), g["ww_a_up"].to(device)), (g["Z4_p_up"].to(device), g["Zm_p_up"].to(device), g["ww_p_up"].to(device))]

            def fuse_base(key="ll_cur", k_ll=ll_krr, use_tg=False):
                lls = [views_state[vk][key] for vk in act_cnns] + [k_ll, ll_c, ll_dw, ll_qp]
                ws = [w_map[vk] * 0.92 for vk in act_cnns] + [w_map["KRR_v5"] * 0.92, w_map["C_v5"] * 0.92, w_map["D_white_gated_v6"] * 0.92, 0.08]
                ts = [views_state[vk]["t_opt_g" if use_tg else "t_opt"] for vk in act_cnns] + [t_krr_g if use_tg else t_krr, t_c, t_dw, t_qp]
                return fuse_calibrated_lls(lls, ws, ts)

            def fuse_with_nc(ll_b):
                return ll_b if w_nc_em <= 0.0 else fuse_calibrated_lls([ll_b, ll_nc_up], [1.0 - w_nc_em, w_nc_em], [t_base_r0, t_nc_oof])

            ll_ens = fuse_with_nc(fuse_base("ll_cur", ll_krr, False))
            for r_idx, mult in enumerate(m5, start=1):
                if in_em_lam > 0.0 and r_idx >= 2:
                    L_t = torch.as_tensor(ll_ens, dtype=torch.float32, device=device)
                    L_t = (L_t - L_t.mean(dim=1, keepdim=True)) / max(t_ens_r0, 1e-6)
                    P_pre = sinkhorn_gpu_t(L_t, temp=float(mult), n_iters=35)
                    Q_gw = compute_dual_subspace_gw_potential(P_pre, Z_up, B_all_pre, chol_pre, use_ptgain=True, h_diag=h_diag_pre)
                    P_ens = sinkhorn_gpu_t(L_t + float(in_em_lam) * Q_gw, temp=float(mult), n_iters=35).cpu().numpy().astype(np.float32)
                    del L_t, P_pre, Q_gw
                else:
                    P_ens = sinkhorn_log(ll_ens, temp=t_ens_r0 * float(mult), n_iters=35, device=device)

                for vk in all_cnns:
                    vs = views_state[vk]
                    pred_rd = np.zeros((N_CHARS_TRAIN, vs["D"]), dtype=np.float32)
                    if vs["kind"] == "v1pro":
                        for i, (m_c, cf_c) in enumerate(zip(vs["models_cpu"], vs["core_list_cpu"])):
                            mg = m_c.to(device); cg = cf_c.to(device)
                            p_i, vs["em_states"][i] = fit_v1pro_slot_c1b_em(mg, cg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                            pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del cg
                    elif vs["kind"] == "pyramid":
                        for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                            mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                            p_i, vs["em_states"][i] = fit_pyramid_slot_c1b_em(mg, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, unfreeze_temp=True, use_rf_shift=True, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                            pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del hfg, f16g
                    elif vs["kind"] == "crossmouse":
                        for i, (m_c, hf_c, f16_c) in enumerate(zip(vs["models_cpu"], vs["hf_list_cpu"], vs["f16_list_cpu"])):
                            mg = m_c.to(device); hfg = hf_c.to(device); f16g = f16_c.to(device)
                            p_i, vs["em_states"][i] = fit_v6_gaussian_slot_c1b_em(mg, mouse, hfg, f16g, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                            pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del hfg, f16g
                    else:
                        for i, (m_c, f_c) in enumerate(zip(vs["models_cpu"], vs["v7_feats_cpu"])):
                            mg = m_c.to(device)
                            fg = {k: (v.to(device) if v is not None else None) for k, v in f_c.items()}
                            p_i, vs["em_states"][i] = fit_v7_slot_c1b_em(mg, mouse, fg, vs["Y_m"], P_ens, vs["W_full"], l2_pull=5.0, steps=70, lr=2e-2, init_state=vs["em_states"][i], device=device)
                            pred_rd += p_i / len(vs["models_cpu"]); mg.cpu(); del fg
                    torch.cuda.empty_cache()

                    Y_emp_rd, W_u = _fit_per_unit_session_weights(vs["Y_emp_sessions"], vs["Y_m"], P_ens, vs["U"], vs["B"], ridge_w=500.0, prior_w=vs["w0_prox"])
                    vs["Y_emp_cur"] = Y_emp_rd; vs["pred_cur"] = pred_rd; vs["W_u_cur"] = W_u
                    if w_map[vk] > 0.0:
                        mu_eb = apply_eb_weights(vs["sc"].W, vs["W_eb"], [pred_rd, Y_emp_rd], W_inv=vs["W_inv"])
                        mw = mu_eb.astype(np.float64) @ vs["sc"].W
                        mu_cal0 = ((vs["sc"].a[None] + vs["sc"].b[None] * mw) @ vs["W_inv"]).astype(np.float32)
                        mu_al, A_U = fit_bilinear_with_A_U(mu_cal0, vs["Y_m"], P_ens, vs["U"], vs["B"], lam_u=lam_u)
                        vs["ll_cur"] = _score_calibrated_mu_direct(vs["sc"], vs["Y_m"], mu_al, vs["V_blk"], n_trials=4.0, kappa=0.30)
                        if r_idx == 5:
                            gmod = g_map[vs["gabor_scales"]] if vs["kind"] in ("v1pro", "pyramid") else None
                            pg = compute_em_shift_preds_affine6_gpu(vs["kind"], vs["models_cpu"], vs["em_states"], mouse, raw_1ch, gmod, fe_dog, vs["val_sh"], (1.0, 0.0, 0.0), GRID_49_3PX, batch_size=256, device=device)
                            mres = score_post_em_microgaze_multi_gpu(pg, GRID_49_3PX, mu_al, vs["Y_tr"], vs["sc"], vs["W_eb"], vs["V_blk"], configs=mg_configs, A_U=A_U, kappa=0.30, gain_sigma=0.20, device=device)
                            vs["ll_mg49"] = mres["mg49_au_t065_p15"]
                            del pg
                ll_c = adapt_contrastive_embeddings_from_posterior(zv_c, zn_c_up, sc_c, P_ens, mode="procrustes", lam=150.0)
                ll_dw = adapt_contrastive_embeddings_from_posterior(zv_dw, zn_dw_up, sc_dw, P_ens, mode="procrustes", lam=150.0)
                sa2 = views_state["A2_v5"]
                ll_qp = compute_t2_fano_qp_ll(ev_tr_a2, ev_tg_up, sa2["W_u_cur"], pred_a2_raw_z=sa2["pred_cur"])
                ll_ens = fuse_with_nc(fuse_base("ll_cur", ll_krr, False))

            ll_base_up = fuse_base("ll_mg49", ll_krr_g, True)
            B_em_up = augment_b_with_nc(
                build_rich_b_all([views_state[vk]["pred_cur"] for vk in act_cnns], [views_state[vk]["sc"].W for vk in act_cnns], B_emp12_g, B_vis_g, device=device),
                B_nc_2d, w_b_nc,
            )
            # Final pre-PostGW fusion + PostGW on TRUE unit-permuted EM outputs!
            t_b_o = oof_t_info["t_base_m1"] if mouse == "mice1" else oof_t_info["t_base_m2"]
            t_n_o = oof_t_info["t_nc_m1"] if mouse == "mice1" else oof_t_info["t_nc_m2"]
            t_u_o = oof_t_info["t_unary_m1"] if mouse == "mice1" else oof_t_info["t_unary_m2"]
            t_d_o = oof_t_info["t_dec_m1"] if mouse == "mice1" else oof_t_info["t_dec_m2"]
            ll_u_up = fuse_calibrated_lls([ll_base_up, ll_nc_up], [1.0 - w_nc_final, w_nc_final], [t_b_o, t_n_o]) if w_nc_final > 0 else ll_base_up
            Z_up_post = list(Z_up)
            if use_z_nc:
                Z_up_post.append((nr["Z4_nc_up"].to(device), nr["Zm_nc_up"].to(device), nr["ww_nc_up"].to(device)))
            Kv = g["K_vis"].to(device) if gw_mode == "joint_krr_g0.30_r20" else None
            Kev = (g["ev_k"].to(device), g["V_k"].to(device)) if gw_mode.startswith("par_krr") else None
            ll_pg_up = _run_post_gw_dispatch(ll_u_up, t_u_o, Z_up_post, B_em_up, Kv, Kev, gw_mode, lam_gw, device=device)
            ev = eval_ll_exact_analytical(ll_pg_up, all_chars, O_dir, sink_temp=t_d_o * 0.65, device=device)
            rec = {"fold": g["fold_id"], "OCF": round(ev["OCF"], 2), "ex_dSG": round(ev["ex_dSG"], 3), "MI": round(ev["MI"], 3), "Top1": round(ev["Top1"], 2)}
            fold_res.append(rec)
            print(f"  [Full-EM TrueUnitPerm {g['fold_id']}] OCF={rec['OCF']:5.2f} ex_dSG={rec['ex_dSG']:+6.3f} MI={rec['MI']:+6.3f}b T1={rec['Top1']:5.2f}%", flush=True)
            del views_state, B_emp12_g, B_vis_g, B_nc_2d, B_all_pre, BtB_pre, chol_pre, h_diag_pre, Z_up, Z_up_post, B_em_up, Kv, Kev
            torch.cuda.empty_cache()

    out = {
        "ALL8_mean_OCF": round(float(np.mean([r["OCF"] for r in fold_res])), 2),
        "max_Top1": round(float(np.max([r["Top1"] for r in fold_res])), 2),
        "mean_MI": round(float(np.mean([r["MI"] for r in fold_res])), 3),
        "folds": fold_res,
    }
    print(f"  >>> [STAGE 4 FULL-EM TRUE-UNIT-PERM SG SUMMARY] ALL-8={out['ALL8_mean_OCF']:.2f}, max_Top1={out['max_Top1']:.2f}%, MI={out['mean_MI']:+.3f}b <<<", flush=True)
    return out


# =============================================================================
# 8. MAIN ORCHESTRATOR
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="stage1,stage2_nc,stage2_v8c,stage3_eval")
    ap.add_argument("--w-nc-em", type=float, default=0.25)
    ap.add_argument("--in-em-lam", type=float, default=1.25)
    ap.add_argument("--in-em-bnc", type=float, default=0.55)
    ap.add_argument("--mg-key", type=str, default="mg49_t05")
    ap.add_argument("--stage4-win-cfg", type=str, default="", help="Optional JSON string overriding Stage-4 winning config")
    args = ap.parse_args()
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]

    t0 = time.time()
    V10_CV_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(2.5)

    unit_test_joint_kernel_loo(device=device)

    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    all_chars = np.arange(N_CHARS_TRAIN)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    r9_sup_p = SUP_R9_DIR / "r9_t2_super_em_summary.json"
    assert r9_sup_p.exists(), f"Missing {r9_sup_p}"
    affine_info = json.loads(r9_sup_p.read_text(encoding="utf-8"))["affine6_diag"]
    n_null_fp = sum(1 for v in affine_info["cv_folds"].values() if v.get("null_fp", False))
    assert n_null_fp == 0, f"Affine6 null FP={n_null_fp} != 0!"
    print(f"[AFFINE6 GATE VERIFIED] CV triggers={sum(1 for v in affine_info['cv_folds'].values() if v['trig'])}/8, null_FP={n_null_fp}/8, blind_s5={ {m: (d['z_real'], d['trig']) for m, d in affine_info['blind_s5_diag'].items()} }", flush=True)

    sum_p = PROD_V10_DIR / "t2_v10_all8_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {
        "baselines": {"v61_live": 50.179, "v81_nested": 50.697, "r10_1b_poc_nested": 52.394}
    }

    summary["t_ratio_parity"] = verify_t_ratio_parity(all_chars, device=device)
    summary["affine6_diag"] = affine_info
    nc_recs, nc_ts = load_all8_neuroclip_bundle(raw_1ch, fe_dog, affine_info, all_chars, n_seeds=5, device=device)
    summary["stage0_nc_standalone"] = print_standalone_neuroclip_table(nc_recs, nc_ts, O_dir, all_chars, device=device)
    geom = build_shared_fold_geometry(raw_1ch, ref_stats, device=device)
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "stage1" in parts:
        summary["stage1_fast_ablations"] = run_stage1_fast_ablations(geom, nc_recs, nc_ts, affine_info, O_dir, all_chars, device=device)
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    recs_nc_2d, recs_nc_a6 = None, None
    recs_v8c_2d, recs_v8c_a6 = None, None

    if "stage2_nc" in parts:
        recs_nc_2d, recs_nc_a6, sg_nc = run_stage2_v10_super_em(
            "inEM_nc", False, geom, nc_recs, nc_ts, raw_1ch, O_dir, g_map, fe_dog, ref_stats, affine_info,
            w_nc_em=args.w_nc_em, in_em_lam=args.in_em_lam, in_em_w_b_nc=args.in_em_bnc, mg_key=args.mg_key, device=device,
        )
        summary["stage2_inEM_nc_sg_logs"] = sg_nc
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "stage2_v8c" in parts:
        recs_v8c_2d, recs_v8c_a6, sg_v8c = run_stage2_v10_super_em(
            "inEM_nc_v8c", True, geom, nc_recs, nc_ts, raw_1ch, O_dir, g_map, fe_dog, ref_stats, affine_info,
            w_nc_em=args.w_nc_em, in_em_lam=args.in_em_lam, in_em_w_b_nc=args.in_em_bnc, mg_key=args.mg_key, device=device,
        )
        summary["stage2_inEM_nc_v8c_sg_logs"] = sg_v8c
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "stage3_eval" in parts:
        print("\n" + "=" * 124)
        print("STAGE 3: UNIFIED ALL-8 HEAD-TO-HEAD STRICT NESTED-LOFO (1D & 2D) + FULL 8/8 3-WAY TRUE-UC SWAPGUARD")
        print("=" * 124, flush=True)
        # Load cached Stage 2 records if not already in memory
        def _load_s2(vname: str):
            cdir = V10_CV_DIR / vname
            r2, ra = [], []
            for g in geom:
                aff_trig = bool(affine_info["cv_folds"].get(g["fold_id"], {}).get("trig", False))
                with np.load(cdir / f"{g['fold_id']}_2dof.npz", allow_pickle=False) as z2:
                    d2 = {
                        **g,
                        "ll_base": z2["ll_base"].astype(np.float32), "ll_base_sg": z2["ll_base_sg"].astype(np.float32),
                        "B_em": torch.as_tensor(z2["B_em"].astype(np.float32)), "B_em_sg": torch.as_tensor(z2["B_em_sg"].astype(np.float32)),
                        "t_base_r0_oof": float(z2["t_base_r0_oof"]), "t_ens_r0_oof": float(z2["t_ens_r0_oof"]),
                    }
                r2.append(d2)
                if aff_trig and (cdir / f"{g['fold_id']}_aff6.npz").exists():
                    with np.load(cdir / f"{g['fold_id']}_aff6.npz", allow_pickle=False) as za:
                        da = {
                            **g,
                            "ll_base": za["ll_base"].astype(np.float32), "ll_base_sg": d2["ll_base_sg"],
                            "B_em": torch.as_tensor(za["B_em"].astype(np.float32)), "B_em_sg": d2["B_em_sg"],
                            "t_base_r0_oof": float(za["t_base_r0_oof"]), "t_ens_r0_oof": float(za["t_ens_r0_oof"]),
                        }
                    ra.append(da)
                else:
                    ra.append(d2)
            return r2, ra

        if recs_nc_2d is None and (V10_CV_DIR / "inEM_nc" / "mice1_s1_2dof.npz").exists():
            recs_nc_2d, recs_nc_a6 = _load_s2("inEM_nc")
        if recs_v8c_2d is None and (V10_CV_DIR / "inEM_nc_v8c" / "mice1_s1_2dof.npz").exists():
            recs_v8c_2d, recs_v8c_a6 = _load_s2("inEM_nc_v8c")

        w_grid = (0.0, 0.24, 0.28, 0.32, 0.36, 0.40, 0.44)
        lam_grid_2d = (1.0, 1.25, 1.5, 1.75, 2.0)
        s3 = {}

        # Compare both Stage 2 EM runs cleanly (2-DOF and Aff6, with & without B_nc_vis, Z_nc, and KRR!)
        eval_list = []
        if recs_nc_2d is not None:
            eval_list += [
                ("inEM_nc_2DOF_baseB",         recs_nc_2d,  "ll_2dof", args.mg_key, 0.00, False, "loo_r20",           (1.5,)),
                ("inEM_nc_2DOF_baseB_Znc",     recs_nc_2d,  "ll_2dof", args.mg_key, 0.00, True,  "loo_r20",           (1.5,)),
                ("inEM_nc_2DOF_Bnc0.55",       recs_nc_2d,  "ll_2dof", args.mg_key, 0.55, False, "loo_r20",           (1.5,)),
                ("inEM_nc_Aff6_baseB",         recs_nc_a6,  "ll_aff6", args.mg_key, 0.00, False, "loo_r20",           (1.5,)),
                ("inEM_nc_Aff6_baseB_Znc",     recs_nc_a6,  "ll_aff6", args.mg_key, 0.00, True,  "loo_r20",           (1.5,)),
                ("inEM_nc_Aff6_baseB_Znc_par15",recs_nc_a6, "ll_aff6", args.mg_key, 0.00, True,  "par_krr_w0.15_rk4", (1.5,)),
                ("inEM_nc_Aff6_baseB_Znc_jkrr30",recs_nc_a6,"ll_aff6", args.mg_key, 0.00, True,  "joint_krr_g0.30_r20",(1.5,)),
                ("inEM_nc_Aff6_Bnc0.55",       recs_nc_a6,  "ll_aff6", args.mg_key, 0.55, False, "loo_r20",           (1.5,)),
                ("inEM_nc_Aff6_Bnc0.80",       recs_nc_a6,  "ll_aff6", args.mg_key, 0.80, False, "loo_r20",           (1.5,)),
                ("inEM_nc_Aff6_Bnc0.55_Znc",   recs_nc_a6,  "ll_aff6", args.mg_key, 0.55, True,  "loo_r20",           (1.5,)),
                ("inEM_nc_Aff6_Bnc0.55_par15", recs_nc_a6,  "ll_aff6", args.mg_key, 0.55, False, "par_krr_w0.15_rk4", (1.5,)),
                ("inEM_nc_Aff6_Bnc0.55_jkrr30",recs_nc_a6,  "ll_aff6", args.mg_key, 0.55, False, "joint_krr_g0.30_r20",(1.5,)),
                ("inEM_nc_Aff6_Bnc0.55_2D",    recs_nc_a6,  "ll_aff6", args.mg_key, 0.55, False, "loo_r20",           lam_grid_2d),
            ]
        if recs_v8c_2d is not None:
            eval_list += [
                ("inEM_nc_v8c_2DOF_baseB",         recs_v8c_2d, "ll_2dof", args.mg_key, 0.00, False, "loo_r20",           (1.5,)),
                ("inEM_nc_v8c_2DOF_baseB_Znc",     recs_v8c_2d, "ll_2dof", args.mg_key, 0.00, True,  "loo_r20",           (1.5,)),
                ("inEM_nc_v8c_2DOF_Bnc0.55",       recs_v8c_2d, "ll_2dof", args.mg_key, 0.55, False, "loo_r20",           (1.5,)),
                ("inEM_nc_v8c_Aff6_baseB",         recs_v8c_a6, "ll_aff6", args.mg_key, 0.00, False, "loo_r20",           (1.5,)),
                ("inEM_nc_v8c_Aff6_baseB_Znc",     recs_v8c_a6, "ll_aff6", args.mg_key, 0.00, True,  "loo_r20",           (1.5,)),
                ("inEM_nc_v8c_Aff6_baseB_Znc_par15",recs_v8c_a6,"ll_aff6", args.mg_key, 0.00, True,  "par_krr_w0.15_rk4", (1.5,)),
                ("inEM_nc_v8c_Aff6_baseB_Znc_jkrr30",recs_v8c_a6,"ll_aff6",args.mg_key, 0.00, True,  "joint_krr_g0.30_r20",(1.5,)),
                ("inEM_nc_v8c_Aff6_Bnc0.55",       recs_v8c_a6, "ll_aff6", args.mg_key, 0.55, False, "loo_r20",           (1.5,)),
                ("inEM_nc_v8c_Aff6_Bnc0.80",       recs_v8c_a6, "ll_aff6", args.mg_key, 0.80, False, "loo_r20",           (1.5,)),
                ("inEM_nc_v8c_Aff6_Bnc0.55_Znc",   recs_v8c_a6, "ll_aff6", args.mg_key, 0.55, True,  "loo_r20",           (1.5,)),
                ("inEM_nc_v8c_Aff6_Bnc0.55_par15", recs_v8c_a6, "ll_aff6", args.mg_key, 0.55, False, "par_krr_w0.15_rk4", (1.5,)),
                ("inEM_nc_v8c_Aff6_Bnc0.55_par20", recs_v8c_a6, "ll_aff6", args.mg_key, 0.55, False, "par_krr_w0.20_rk8", (1.5,)),
                ("inEM_nc_v8c_Aff6_Bnc0.55_jkrr30",recs_v8c_a6, "ll_aff6", args.mg_key, 0.55, False, "joint_krr_g0.30_r20",(1.5,)),
                ("inEM_nc_v8c_Aff6_baseB_Znc_2D",  recs_v8c_a6, "ll_aff6", args.mg_key, 0.00, True,  "loo_r20",           lam_grid_2d),
                ("inEM_nc_v8c_Aff6_Bnc0.55_2D",    recs_v8c_a6, "ll_aff6", args.mg_key, 0.55, False, "loo_r20",           lam_grid_2d),
                ("inEM_nc_v8c_2DOF_Bnc0.55_2D",    recs_v8c_2d, "ll_2dof", args.mg_key, 0.55, False, "loo_r20",           lam_grid_2d),
            ]
        for nm, recs_u, ncm, mk, wbnc, uznc, gwm, lgrid in eval_list:
            s3[nm] = eval_pregw_nc_strict_nested(
                nm, recs_u, nc_recs, nc_ts, ncm, mk,
                O_dir, all_chars, w_grid=w_grid, lam_grid=lgrid, w_b_nc=wbnc, use_z_nc=uznc, gw_mode=gwm, run_sg=True, device=device,
            )
        summary["stage3_eval"] = s3
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if "stage4_true_up_em" in parts:
        # Pick winning config from CLI override or best Stage-3 nested OCF!
        if args.stage4_win_cfg:
            wcfg = json.loads(args.stage4_win_cfg)
        else:
            s3 = summary.get("stage3_eval", {})
            best_nm = max([k for k in s3 if "Aff6" in k and not k.endswith("_2D")], key=lambda k: s3[k]["nested"]["ALL8"])
            bf = s3[best_nm]["best_fixed"]
            wcfg = {
                "name": best_nm,
                "use_v8c": ("v8c" in best_nm),
                "w_nc_final": float(bf["w"]),
                "lam_gw": float(bf["lam"]),
                "w_b_nc": 0.80 if "Bnc0.80" in best_nm else (0.55 if "Bnc0.55" in best_nm else 0.0),
                "use_z_nc": ("_Znc" in best_nm),
                "gw_mode": "par_krr_w0.15_rk4" if "par15" in best_nm else ("par_krr_w0.20_rk8" if "par20" in best_nm else ("joint_krr_g0.30_r20" if "jkrr30" in best_nm else "loo_r20")),
                "t_base_m1": float(bf["oof_T_base_m1"]), "t_base_m2": float(bf["oof_T_base_m2"]),
                "t_nc_m1": float(bf["oof_T_nc_m1"]), "t_nc_m2": float(bf["oof_T_nc_m2"]),
                "t_unary_m1": float(bf["oof_T_unary_m1"]), "t_unary_m2": float(bf["oof_T_unary_m2"]),
                "t_dec_m1": float(bf["oof_T_dec_m1"]), "t_dec_m2": float(bf["oof_T_dec_m2"]),
            }
        vdir_win = V10_CV_DIR / ("inEM_nc_v8c" if wcfg["use_v8c"] else "inEM_nc")
        t_b_r0, t_e_r0 = [], []
        for g in geom:
            with np.load(vdir_win / f"{g['fold_id']}_2dof.npz", allow_pickle=False) as z2:
                t_b_r0.append(float(z2["t_base_r0_oof"]))
                t_e_r0.append(float(z2["t_ens_r0_oof"]))
        wcfg["t_base_r0"] = t_b_r0
        wcfg["t_ens_r0"] = t_e_r0
        summary["stage4_full_true_up_em"] = run_stage4_full_true_up_em(
            use_v8c=wcfg["use_v8c"], w_nc_final=wcfg["w_nc_final"], lam_gw=wcfg["lam_gw"],
            w_b_nc=wcfg["w_b_nc"], use_z_nc=wcfg["use_z_nc"], gw_mode=wcfg["gw_mode"],
            geom=geom, nc_recs=nc_recs, nc_ts=nc_ts, raw_1ch=raw_1ch, O_dir=O_dir,
            g_map=g_map, fe_dog=fe_dog, ref_stats=ref_stats, oof_t_info=wcfg,
            w_nc_em=args.w_nc_em, in_em_lam=args.in_em_lam, in_em_w_b_nc=args.in_em_bnc,
            mg_key=args.mg_key, device=device,
        )
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> VERIFY V10 T2 ALL-8 COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {sum_p} <<<", flush=True)


if __name__ == "__main__":
    main()
