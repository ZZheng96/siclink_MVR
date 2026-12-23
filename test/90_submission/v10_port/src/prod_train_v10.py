"""Production v10 Multi-Seed Training & Zero-Leakage Calibration Suite (`/data/siclink/work/prod_v10/`).

Leaves `prod_v1/`..`prod_v9/`, `best_tasks/`, and all prior submission zips 100% UNTOUCHED!
Trains & calibrates all clean Round-10 production components (100% `apply_aug=False` BN refresh,
strict `rep 0..2`-only T3 calibration, strict 2-pass OOF T2 calibration, zero leakage):
  - `--parts nc_ansc`  : 5-seed `NeuroCLIP_Anscombe` (4-fold T2 LOSO + 5-seed full 4-session + `rep 0..2` T3 cal,
                         reusing verified `prod_v9/neuroclip_audit/nc_t3_strict_*` for T3 `sd=0..2`)
  - `--parts nc_pow75` : 5-seed `NeuroCLIP_Pow75` (reusing Track 10.1B `sd=0..2`, adding `sd=3,4` + 5-seed full 4-session)
  - `--parts nc_cm`    : 5-seed `NeuroCLIP_CrossMouse` (reusing Track 10.1B `sd=0..2`, adding `sd=3,4` + 5-seed full 4-session)
  - `--parts v8c_t2`   : 2-seed `v8c_a5core_hires4` ALL-4 Joint LOSO (reusing verified Round-9 `seed_0`!) + 2-pass OOF T2 calib
  - `--parts v8c_full` : 4-seed `v8c_a5core_hires4` full 4-session production checkpoints!

100% restartable per checkpoint. Co-tenant safe (`<= 2.5 GB` peak VRAM).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from exp_r6_track1_t2_upgrades import PROD_V6_DIR
from exp_r7_fk3_encoder_poc import find_day_shift_v7, predict_v7_grid
from exp_r9_neuroclip_audit import AUD_DIR as NC_AUD_DIR
from exp_r9_neuroclip_poc import (
    NeuroCLIPNet,
    fit_unit_spatial_whitener,
    make_dual_channel_neural,
)
from exp_r9_v8c_t1_t2_eval import (
    OUT_DIR as V8C_R9_DIR,
    build_v8c_model,
    train_v8c_cross_mouse,
)
from exp_r10_neuroclip_v2_poc import (
    CM_DIR,
    POW75_DIR,
    PROD_V10_DIR,
    NeuroCLIPCrossMouseNet,
    NeuroCLIPPow75Net,
    extract_neuroclip_embs_generic_tta,
    score_neuroclip_microgaze_multi_gpu,
    train_neuroclip_crossmouse,
    train_neuroclip_generic,
)
from neural_decoder import load_mouse_fine_train
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    save_scorer,
)
from prod_task3_v5_p1 import GRID_9_1PX
from prod_train_v8 import predict_v7cm_tta
from session_adapt import compute_rate_sim_session_weights, detect_train_sess_unit_mask
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_train_tensors,
    load_train_pictures,
    zscore_session,
)
from stn_v5 import (
    PROD_V5_DIR,
    compute_shift_prox_weights,
    load_v5_v1_checkpoint,
    wait_for_free_vram,
)
from v1_encoder import compute_whitener
from v6_cross_mouse import DifferentiableGaborDoG

ANSC_DIR = PROD_V10_DIR / "neuroclip_anscombe"
V8C_DIR = PROD_V10_DIR / "V8C_A5Core_HiRes4"

MG_CFGS_PROD = [
    ("mg49_t05", "mg49", 0.5, 0.15, "per_rep"),
    ("mg49_t10", "mg49", 1.0, 0.15, "per_rep"),
]


def save_v8c_ckpt(path: Path, model, shifts_by_mouse: Dict[str, np.ndarray]):
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "mouse_specs": model.mouse_specs,
        "shifts_by_mouse": {m: np.asarray(sh, dtype=np.float32) for m, sh in shifts_by_mouse.items()},
        "arch": "v8c_a5core_hires4",
    }, path)


def load_v8c_ckpt(path: Path, in_ch: int = 13, device: str = "cuda:0"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build_v8c_model(ck["mouse_specs"], in_ch=in_ch, device=device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck["shifts_by_mouse"]


@torch.inference_mode()
def extract_neuroclip_embs_with_4rep_tta(
    models: list,
    raw_1ch: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    X_eval: np.ndarray,
    Aux_eval: np.ndarray,
    dy: float,
    dx: float,
    sess_idx: Optional[int] = None,
    mouse: Optional[str] = None,
    device: str = "cuda:0",
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[float]]:
    """Extract per-seed 9-shift TTA visual embeddings `zv`, repeat-mean `zn`, AND per-repeat `zn_4rep` `(N, R, D)`."""
    from stn_v5 import warp_raw_bicubic

    N, R = X_eval.shape[:2]
    M_cand = len(raw_1ch)
    raw_gpu = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)
    X_g = torch.as_tensor(X_eval, dtype=torch.float32, device=device)
    A_g = torch.as_tensor(Aux_eval, dtype=torch.float32, device=device)

    zv_list, zn_list, zn4_list, sc_list = [], [], [], []
    for m in models:
        m.eval()
        zv_sum = torch.zeros((M_cand, m.emb_dim), dtype=torch.float32, device=device)
        for oy, ox in GRID_9_1PX:
            dy_t = torch.tensor(float(dy + oy), dtype=torch.float32, device=device)
            dx_t = torch.tensor(float(dx + ox), dtype=torch.float32, device=device)
            for st in range(0, M_cand, 256):
                rb = raw_gpu[st : st + 256]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    xb = fe_dog(warp_raw_bicubic(rb, dy_t, dx_t))
                    zv_b = m.encode_visual(xb, mouse=mouse) if mouse is not None else m.encode_visual(xb)
                zv_sum[st : st + 256] += zv_b.float()
        zv = F.normalize(zv_sum, dim=-1)

        zn_4 = torch.empty((N, R, m.emb_dim), dtype=torch.float32, device=device)
        if mouse is not None and hasattr(m, "logit_scales"):
            sc = float(m.logit_scales[mouse].exp().clamp(max=50.0).item())
        else:
            sc = float(m.logit_scale.exp().clamp(max=50.0).item())
        for r in range(R):
            for st in range(0, N, 256):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if mouse is not None:
                        zn_b = m.encode_neural(X_g[st : st + 256, r], A_g[st : st + 256, r], mouse=mouse, sess_idx=sess_idx)
                    else:
                        zn_b = m.encode_neural(X_g[st : st + 256, r], A_g[st : st + 256, r], sess_idx=sess_idx)
                zn_4[st : st + 256, r] = zn_b.float()
        zn = F.normalize(zn_4.mean(dim=1), dim=-1)
        zv_list.append(zv.cpu().numpy().astype(np.float32))
        zn_list.append(zn.cpu().numpy().astype(np.float32))
        zn4_list.append(zn_4.cpu().numpy().astype(np.float32))
        sc_list.append(sc)
    del raw_gpu, X_g, A_g
    return zv_list, zn_list, zn4_list, sc_list


# =============================================================================
# 1. SINGLE-MOUSE NEUROCLIP PRODUCTION SCALING (`nc_ansc` & `nc_pow75`, 5 SEEDS)
# =============================================================================
def train_and_calibrate_single_neuroclip(
    family: str,  # "anscombe" or "pow75"
    out_dir: Path,
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    n_seeds: int = 5,
    device: str = "cuda:0",
):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    is_pow75 = (family == "pow75")
    pfx = "nc_pow75" if is_pow75 else "nc_ansc"
    seed_base_t3 = 10100 if is_pow75 else 10700
    seed_base_t2 = 10300 if is_pow75 else 10800
    seed_base_full = 10400 if is_pow75 else 10900

    def _build_net(U: int, B: int, S: int):
        if is_pow75:
            return NeuroCLIPPow75Net(U, B, S, in_ch_vis=fe_dog.out_ch)
        return NeuroCLIPNet(U, B, S, in_ch_vis=fe_dog.out_ch)

    print(f"\n{'='*110}\nPROD V10: 5-SEED NeuroCLIP_{family.upper()} (T2 LOSO + Full 4-Session + Strict rep0..2 T3 Cal)\n{'='*110}", flush=True)

    calib_t2 = {"family": family, "n_seeds": n_seeds, "mice": {}}
    calib_t3 = {"family": family, "n_seeds": n_seeds, "mice": {}}

    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=family)
        B = ev_r.shape[-1]
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]

        # ---- A) 4-Fold T2 LOSO (5 seeds, clean apply_aug=False BN refresh!) ----
        t2_temps = {"tta9": [], "mg49_t05": [], "mg49_t10": []}
        for val_s in range(4):
            tr_ss = [os for os in range(4) if os != val_s]
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
            W_u = fit_unit_spatial_whitener(Y_tr, alpha=0.45)
            X_tr = [make_dual_channel_neural(y, W_u) for y in Y_tr]
            X_val = make_dual_channel_neural(Y_val, W_u)
            Aux_tr = [aux_z[os] for os in tr_ss]
            Aux_val = aux_z[val_s]
            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                tr_sh = zm["tr_shifts"].astype(np.float32)
                val_sh = tuple(float(x) for x in zm["val_shift"])

            ms = []
            for sd in range(n_seeds):
                ck_p = out_dir / f"{pfx}_t2_{mouse}_s{val_s+1}_sd{sd}.pt"
                if ck_p.exists():
                    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                    mc = _build_net(U, B, 3).to(device)
                    mc.load_state_dict(ck["state_dict"]); mc.eval()
                else:
                    ts = time.time()
                    wait_for_free_vram(2.2)
                    mc = _build_net(U, B, 3)
                    mc = train_neuroclip_generic(
                        mc, raw_1ch, fe_dog, X_tr, Aux_tr, tr_sh, O_dir,
                        epochs=100, batch_size=256, lr=2.0e-3,
                        seed=seed_base_t2 + val_s * 50 + sd * 13 + (0 if mouse == "mice1" else 500),
                        device=device,
                    )
                    torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}, "W_u": W_u}, ck_p)
                    print(f"  [{pfx}_t2 {mouse} s{val_s+1} sd{sd}] trained in {(time.time()-ts)/60.0:.2f}m", flush=True)
                ms.append(mc)

            # Cache OOF T2 LLs (tta9, mg49_t05, mg49_t10), TRUE Unit-Perm SG LLs, & 5-seed embeddings!
            oof_tag = out_dir / f"oof_T2_{mouse}_s{val_s+1}_mg49_t10.npy"
            embs_p = out_dir / f"oof_T2_{mouse}_s{val_s+1}_embs.npz"
            if not (oof_tag.exists() and embs_p.exists()):
                d_r = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, X_val, Aux_val, val_sh[0], val_sh[1], sess_idx=None, mg_configs=MG_CFGS_PROD, device=device)
                pu = np.random.default_rng(9940 + val_s + (0 if mouse == "mice1" else 50)).permutation(U)
                X_up = make_dual_channel_neural(Y_val[:, :, pu, :], W_u)
                A_up = Aux_val[:, :, pu, :]
                d_u = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, X_up, A_up, val_sh[0], val_sh[1], sess_idx=None, mg_configs=MG_CFGS_PROD, device=device)
                zv_l, zn_l, zn4_l, sc_l = extract_neuroclip_embs_with_4rep_tta(ms, raw_1ch, fe_dog, X_val, Aux_val, val_sh[0], val_sh[1], sess_idx=None, device=device)
                _, _, zn4_up_l, _ = extract_neuroclip_embs_with_4rep_tta(ms, raw_1ch, fe_dog, X_up, A_up, val_sh[0], val_sh[1], sess_idx=None, device=device)
                for k in ("tta9", "mg49_t05", "mg49_t10"):
                    np.save(out_dir / f"oof_T2_{mouse}_s{val_s+1}_{k}.npy", d_r[k])
                    np.save(out_dir / f"oof_T2_{mouse}_s{val_s+1}_up_{k}.npy", d_u[k])
                np.savez_compressed(
                    embs_p,
                    zv_seeds=np.stack(zv_l, axis=0).astype(np.float16),
                    zn_seeds=np.stack(zn_l, axis=0).astype(np.float16),
                    zn4_seeds=np.stack(zn4_l, axis=0).astype(np.float16),
                    zn4_up_seeds=np.stack(zn4_up_l, axis=0).astype(np.float16),
                    scales=np.array(sc_l, dtype=np.float32),
                    val_shift=np.array(val_sh, dtype=np.float32),
                )
            for k in ("tta9", "mg49_t05", "mg49_t10"):
                t2_temps[k].append(fit_global_temp_nll(np.load(out_dir / f"oof_T2_{mouse}_s{val_s+1}_{k}.npy"), all_chars, device=device))
            for mc in ms:
                del mc
            torch.cuda.empty_cache()
        calib_t2["mice"][mouse] = {
            k: {"folds": [round(float(x), 5) for x in v], "mean": round(float(np.mean(v)), 5)}
            for k, v in t2_temps.items()
        }
        print(f"  [{pfx}_t2 {mouse}] 5-sd OOF temps: tta9={np.mean(t2_temps['tta9']):.4f} mg49_t05={np.mean(t2_temps['mg49_t05']):.4f} mg49_t10={np.mean(t2_temps['mg49_t10']):.4f}", flush=True)

        # ---- B) Full 4-Session Production Checkpoints (5 seeds!) ----
        Y_full = [preprocess_train_and_test_same_session(ev_r[s], pre_r[s], ev_r[s, :1], pre_r[s, :1])[0] for s in range(4)]
        W_u_full = fit_unit_spatial_whitener(Y_full, alpha=0.45)
        np.save(out_dir / f"whitener_full_{mouse}.npy", W_u_full)
        X_full = [make_dual_channel_neural(y, W_u_full) for y in Y_full]
        sh_full = np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / "full_shifts.npy").astype(np.float32)
        for sd in range(n_seeds):
            ck_p = out_dir / f"{pfx}_full_{mouse}_sd{sd}.pt"
            if ck_p.exists():
                continue
            ts = time.time()
            wait_for_free_vram(2.2)
            mc = _build_net(U, B, 4)
            mc = train_neuroclip_generic(
                mc, raw_1ch, fe_dog, X_full, aux_z, sh_full, O_dir,
                epochs=100, batch_size=256, lr=2.0e-3,
                seed=seed_base_full + sd * 29 + (0 if mouse == "mice1" else 500),
                device=device,
            )
            torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}, "W_u": W_u_full, "shifts": sh_full}, ck_p)
            del mc
            torch.cuda.empty_cache()
            print(f"  [{pfx}_full {mouse} sd{sd}] trained in {(time.time()-ts)/60.0:.2f}m", flush=True)

        # ---- C) Strict `rep 0..2`-Only T3 Calibration (5 seeds!) ----
        sh_t3 = np.mean([load_v5_v1_checkpoint(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"t3_cal_seed_{sd}.pt", device="cpu")[1] for sd in range(2)], axis=0).astype(np.float32)
        Y_tr_3, Y_val_3, Aux_tr_3, Aux_val_3 = [], [], [], []
        for s in range(4):
            yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
            Y_tr_3.append(yt); Y_val_3.append(yv)
            at, _, _ = zscore_session(aux_raw[s, :, :3], ref=aux_raw[s, :, :3])
            av, _, _ = zscore_session(aux_raw[s, :, 3:4], ref=aux_raw[s, :, :3])
            Aux_tr_3.append(at); Aux_val_3.append(av)
        W_u_3 = fit_unit_spatial_whitener(Y_tr_3, alpha=0.45)
        X_tr_3 = [make_dual_channel_neural(y, W_u_3) for y in Y_tr_3]
        X_val_3 = [make_dual_channel_neural(y, W_u_3) for y in Y_val_3]

        ms3 = []
        for sd in range(n_seeds):
            ck_p = out_dir / f"{pfx}_t3_{mouse}_sd{sd}.pt"
            if not ck_p.exists() and (not is_pow75) and sd < 3:
                src_aud = NC_AUD_DIR / f"nc_t3_strict_{mouse}_sd{sd}.pt"
                if src_aud.exists():
                    shutil.copy2(src_aud, ck_p)
                    print(f"  [{pfx}_t3 {mouse} sd{sd}] copied verified strict purity ckpt from prod_v9/neuroclip_audit!", flush=True)
            if ck_p.exists():
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                mc = _build_net(U, B, 4).to(device)
                mc.load_state_dict(ck["state_dict"]); mc.eval()
            else:
                ts = time.time()
                wait_for_free_vram(2.2)
                mc = _build_net(U, B, 4)
                mc = train_neuroclip_generic(
                    mc, raw_1ch, fe_dog, X_tr_3, Aux_tr_3, sh_t3, O_dir,
                    epochs=100, batch_size=256, lr=2.0e-3,
                    seed=seed_base_t3 + sd * 31 + (0 if mouse == "mice1" else 500),
                    device=device,
                )
                torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}, "W_u": W_u_3}, ck_p)
                print(f"  [{pfx}_t3 {mouse} sd{sd}] trained in {(time.time()-ts)/60.0:.2f}m", flush=True)
            ms3.append(mc)

        t3_temps = {"tta9": [], "mg49_t05": [], "mg49_t10": []}
        for s in range(4):
            oof_tag = out_dir / f"oof_T3_{mouse}_s{s+1}_mg49_t10.npy"
            if not oof_tag.exists():
                d_r = score_neuroclip_microgaze_multi_gpu(ms3, raw_1ch, fe_dog, X_val_3[s], Aux_val_3[s], float(sh_t3[s, 0]), float(sh_t3[s, 1]), sess_idx=s, mg_configs=MG_CFGS_PROD, device=device)
                pu = np.random.default_rng(9460 + s + (0 if mouse == "mice1" else 50)).permutation(U)
                X_up = make_dual_channel_neural(Y_val_3[s][:, :, pu, :], W_u_3)
                d_u = score_neuroclip_microgaze_multi_gpu(ms3, raw_1ch, fe_dog, X_up, Aux_val_3[s][:, :, pu, :], float(sh_t3[s, 0]), float(sh_t3[s, 1]), sess_idx=s, mg_configs=MG_CFGS_PROD, device=device)
                for k in ("tta9", "mg49_t05", "mg49_t10"):
                    np.save(out_dir / f"oof_T3_{mouse}_s{s+1}_{k}.npy", d_r[k])
                    np.save(out_dir / f"oof_T3_{mouse}_s{s+1}_up_{k}.npy", d_u[k])
            for k in ("tta9", "mg49_t05", "mg49_t10"):
                t3_temps[k].append(fit_global_temp_nll(np.load(out_dir / f"oof_T3_{mouse}_s{s+1}_{k}.npy"), all_chars, device=device))
        for mc in ms3:
            del mc
        torch.cuda.empty_cache()
        calib_t3["mice"][mouse] = {
            k: {"folds": [round(float(x), 5) for x in v], "mean": round(float(np.mean(v)), 5)}
            for k, v in t3_temps.items()
        }
        print(f"  [{pfx}_t3 {mouse}] 5-sd OOF temps: tta9={np.mean(t3_temps['tta9']):.4f} mg49_t05={np.mean(t3_temps['mg49_t05']):.4f} mg49_t10={np.mean(t3_temps['mg49_t10']):.4f}", flush=True)

    (out_dir / "calib_t2.json").write_text(json.dumps(calib_t2, indent=2), encoding="utf-8")
    (out_dir / "calib_t3.json").write_text(json.dumps(calib_t3, indent=2), encoding="utf-8")
    print(f"  >>> NeuroCLIP_{family.upper()} 5-seed complete in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


# =============================================================================
# 2. CROSS-MOUSE NEUROCLIP PRODUCTION SCALING (`nc_cm`, 5 SEEDS)
# =============================================================================
def train_and_calibrate_crossmouse_neuroclip(
    out_dir: Path,
    raw_1ch: np.ndarray,
    O_dir: np.ndarray,
    fe_dog: DifferentiableGaborDoG,
    n_seeds: int = 5,
    device: str = "cuda:0",
):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_chars = np.arange(N_CHARS_TRAIN)
    print(f"\n{'='*110}\nPROD V10: 5-SEED NeuroCLIP_CROSSMOUSE (T2 LOSO + Full 4-Session + Strict rep0..2 T3 Cal)\n{'='*110}", flush=True)

    raw_by_m = {m: load_mouse_train_tensors(m, rep_name="rc12", transform="anscombe") for m in ("mice1", "mice2")}
    aux_raw_by_m = {m: load_mouse_fine_train(m)[1] for m in ("mice1", "mice2")}
    aux_z_by_m = {m: [zscore_session(aux_raw_by_m[m][s])[0] for s in range(4)] for m in ("mice1", "mice2")}

    # ---- A) 4-Fold Joint T2 LOSO (5 seeds) ----
    t2_temps = {m: {"tta9": [], "mg49_t05": [], "mg49_t10": []} for m in ("mice1", "mice2")}
    for val_s in range(4):
        tr_ss = [os for os in range(4) if os != val_s]
        fold_packs = {}
        for mouse in ("mice1", "mice2"):
            ev_r, pre_r, U = raw_by_m[mouse]
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
            W_u = fit_unit_spatial_whitener(Y_tr, alpha=0.45)
            with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                tr_sh = zm["tr_shifts"].astype(np.float32)
                val_sh = tuple(float(x) for x in zm["val_shift"])
            fold_packs[mouse] = {
                "U": U, "B": ev_r.shape[-1], "W_u": W_u, "Y_val": Y_val,
                "X_tr": [make_dual_channel_neural(y, W_u) for y in Y_tr],
                "X_val": make_dual_channel_neural(Y_val, W_u),
                "Aux_tr": [aux_z_by_m[mouse][os] for os in tr_ss],
                "Aux_val": aux_z_by_m[mouse][val_s],
                "shifts": tr_sh, "val_sh": val_sh,
            }

        ms = []
        for sd in range(n_seeds):
            ck_p = out_dir / f"nc_cm_t2_joint_s{val_s+1}_sd{sd}.pt"
            if ck_p.exists():
                ck = torch.load(ck_p, map_location="cpu", weights_only=False)
                mc = NeuroCLIPCrossMouseNet(ck["mouse_specs"], in_ch_vis=fe_dog.out_ch).to(device)
                mc.load_state_dict(ck["state_dict"]); mc.eval()
            else:
                ts = time.time()
                wait_for_free_vram(2.5)
                mc = train_neuroclip_crossmouse(raw_1ch, fe_dog, fold_packs, O_dir, epochs=100, batch_size=256, lr=2.0e-3, seed=10500 + val_s * 50 + sd * 17, device=device)
                torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}, "mouse_specs": mc.mouse_specs}, ck_p)
                print(f"  [nc_cm_t2 joint s{val_s+1} sd{sd}] trained in {(time.time()-ts)/60.0:.2f}m", flush=True)
            ms.append(mc)

        for mouse in ("mice1", "mice2"):
            dm = fold_packs[mouse]
            oof_tag = out_dir / f"oof_T2_{mouse}_s{val_s+1}_mg49_t10.npy"
            embs_p = out_dir / f"oof_T2_{mouse}_s{val_s+1}_embs.npz"
            if not (oof_tag.exists() and embs_p.exists()):
                d_r = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, dm["X_val"], dm["Aux_val"], dm["val_sh"][0], dm["val_sh"][1], sess_idx=None, mouse=mouse, mg_configs=MG_CFGS_PROD, device=device)
                pu = np.random.default_rng(9940 + val_s + (0 if mouse == "mice1" else 50)).permutation(dm["U"])
                X_up = make_dual_channel_neural(dm["Y_val"][:, :, pu, :], dm["W_u"])
                d_u = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, X_up, dm["Aux_val"][:, :, pu, :], dm["val_sh"][0], dm["val_sh"][1], sess_idx=None, mouse=mouse, mg_configs=MG_CFGS_PROD, device=device)
                zv_l, zn_l, zn4_l, sc_l = extract_neuroclip_embs_with_4rep_tta(ms, raw_1ch, fe_dog, dm["X_val"], dm["Aux_val"], dm["val_sh"][0], dm["val_sh"][1], sess_idx=None, mouse=mouse, device=device)
                _, _, zn4_up_l, _ = extract_neuroclip_embs_with_4rep_tta(ms, raw_1ch, fe_dog, X_up, dm["Aux_val"][:, :, pu, :], dm["val_sh"][0], dm["val_sh"][1], sess_idx=None, mouse=mouse, device=device)
                for k in ("tta9", "mg49_t05", "mg49_t10"):
                    np.save(out_dir / f"oof_T2_{mouse}_s{val_s+1}_{k}.npy", d_r[k])
                    np.save(out_dir / f"oof_T2_{mouse}_s{val_s+1}_up_{k}.npy", d_u[k])
                np.savez_compressed(
                    embs_p,
                    zv_seeds=np.stack(zv_l, axis=0).astype(np.float16),
                    zn_seeds=np.stack(zn_l, axis=0).astype(np.float16),
                    zn4_seeds=np.stack(zn4_l, axis=0).astype(np.float16),
                    zn4_up_seeds=np.stack(zn4_up_l, axis=0).astype(np.float16),
                    scales=np.array(sc_l, dtype=np.float32),
                    val_shift=np.array(dm["val_sh"], dtype=np.float32),
                )
            for k in ("tta9", "mg49_t05", "mg49_t10"):
                t2_temps[mouse][k].append(fit_global_temp_nll(np.load(out_dir / f"oof_T2_{mouse}_s{val_s+1}_{k}.npy"), all_chars, device=device))
        for mc in ms:
            del mc
        torch.cuda.empty_cache()

    calib_t2 = {
        "family": "crossmouse", "n_seeds": n_seeds,
        "mice": {m: {k: {"folds": [round(float(x), 5) for x in v], "mean": round(float(np.mean(v)), 5)} for k, v in t2_temps[m].items()} for m in ("mice1", "mice2")},
    }
    (out_dir / "calib_t2.json").write_text(json.dumps(calib_t2, indent=2), encoding="utf-8")

    # ---- B) Full 4-Session Joint Checkpoints (5 seeds) ----
    full_packs = {}
    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = raw_by_m[mouse]
        Y_full = [preprocess_train_and_test_same_session(ev_r[s], pre_r[s], ev_r[s, :1], pre_r[s, :1])[0] for s in range(4)]
        W_u_full = fit_unit_spatial_whitener(Y_full, alpha=0.45)
        np.save(out_dir / f"whitener_full_{mouse}.npy", W_u_full)
        sh_full = np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / "full_shifts.npy").astype(np.float32)
        full_packs[mouse] = {"X_tr": [make_dual_channel_neural(y, W_u_full) for y in Y_full], "Aux_tr": aux_z_by_m[mouse], "shifts": sh_full}
    for sd in range(n_seeds):
        ck_p = out_dir / f"nc_cm_full_joint_sd{sd}.pt"
        if ck_p.exists():
            continue
        ts = time.time()
        wait_for_free_vram(2.5)
        mc = train_neuroclip_crossmouse(raw_1ch, fe_dog, full_packs, O_dir, epochs=100, batch_size=256, lr=2.0e-3, seed=10600 + sd * 37, device=device)
        torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}, "mouse_specs": mc.mouse_specs}, ck_p)
        del mc
        torch.cuda.empty_cache()
        print(f"  [nc_cm_full joint sd{sd}] trained in {(time.time()-ts)/60.0:.2f}m", flush=True)

    # ---- C) Strict `rep 0..2`-Only T3 Calibration (5 seeds) ----
    t3_packs = {}
    for mouse in ("mice1", "mice2"):
        ev_r, pre_r, U = raw_by_m[mouse]
        sh_t3 = np.mean([load_v5_v1_checkpoint(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"t3_cal_seed_{sd}.pt", device="cpu")[1] for sd in range(2)], axis=0).astype(np.float32)
        Y_tr_3, Y_val_3, Aux_tr_3, Aux_val_3 = [], [], [], []
        for s in range(4):
            yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
            Y_tr_3.append(yt); Y_val_3.append(yv)
            at, _, _ = zscore_session(aux_raw_by_m[mouse][s, :, :3], ref=aux_raw_by_m[mouse][s, :, :3])
            av, _, _ = zscore_session(aux_raw_by_m[mouse][s, :, 3:4], ref=aux_raw_by_m[mouse][s, :, :3])
            Aux_tr_3.append(at); Aux_val_3.append(av)
        W_u_3 = fit_unit_spatial_whitener(Y_tr_3, alpha=0.45)
        t3_packs[mouse] = {
            "U": U, "W_u": W_u_3, "Y_val_l": Y_val_3,
            "X_tr": [make_dual_channel_neural(y, W_u_3) for y in Y_tr_3],
            "X_val": [make_dual_channel_neural(y, W_u_3) for y in Y_val_3],
            "Aux_tr": Aux_tr_3, "Aux_val": Aux_val_3, "shifts": sh_t3,
        }
    ms3 = []
    for sd in range(n_seeds):
        ck_p = out_dir / f"nc_cm_t3_joint_sd{sd}.pt"
        if ck_p.exists():
            ck = torch.load(ck_p, map_location="cpu", weights_only=False)
            mc = NeuroCLIPCrossMouseNet(ck["mouse_specs"], in_ch_vis=fe_dog.out_ch).to(device)
            mc.load_state_dict(ck["state_dict"]); mc.eval()
        else:
            ts = time.time()
            wait_for_free_vram(2.5)
            mc = train_neuroclip_crossmouse(raw_1ch, fe_dog, t3_packs, O_dir, epochs=100, batch_size=256, lr=2.0e-3, seed=10200 + sd * 37, device=device)
            torch.save({"state_dict": {k: v.cpu() for k, v in mc.state_dict().items()}, "mouse_specs": mc.mouse_specs}, ck_p)
            print(f"  [nc_cm_t3 joint sd{sd}] trained in {(time.time()-ts)/60.0:.2f}m", flush=True)
        ms3.append(mc)

    t3_temps = {m: {"tta9": [], "mg49_t05": [], "mg49_t10": []} for m in ("mice1", "mice2")}
    for mouse in ("mice1", "mice2"):
        dm = t3_packs[mouse]
        for s in range(4):
            oof_tag = out_dir / f"oof_T3_{mouse}_s{s+1}_mg49_t10.npy"
            if not oof_tag.exists():
                d_r = score_neuroclip_microgaze_multi_gpu(ms3, raw_1ch, fe_dog, dm["X_val"][s], dm["Aux_val"][s], float(dm["shifts"][s, 0]), float(dm["shifts"][s, 1]), sess_idx=s, mouse=mouse, mg_configs=MG_CFGS_PROD, device=device)
                pu = np.random.default_rng(9460 + s + (0 if mouse == "mice1" else 50)).permutation(dm["U"])
                X_up = make_dual_channel_neural(dm["Y_val_l"][s][:, :, pu, :], dm["W_u"])
                d_u = score_neuroclip_microgaze_multi_gpu(ms3, raw_1ch, fe_dog, X_up, dm["Aux_val"][s][:, :, pu, :], float(dm["shifts"][s, 0]), float(dm["shifts"][s, 1]), sess_idx=s, mouse=mouse, mg_configs=MG_CFGS_PROD, device=device)
                for k in ("tta9", "mg49_t05", "mg49_t10"):
                    np.save(out_dir / f"oof_T3_{mouse}_s{s+1}_{k}.npy", d_r[k])
                    np.save(out_dir / f"oof_T3_{mouse}_s{s+1}_up_{k}.npy", d_u[k])
            for k in ("tta9", "mg49_t05", "mg49_t10"):
                t3_temps[mouse][k].append(fit_global_temp_nll(np.load(out_dir / f"oof_T3_{mouse}_s{s+1}_{k}.npy"), all_chars, device=device))
    for mc in ms3:
        del mc
    torch.cuda.empty_cache()
    calib_t3 = {
        "family": "crossmouse", "n_seeds": n_seeds,
        "mice": {m: {k: {"folds": [round(float(x), 5) for x in v], "mean": round(float(np.mean(v)), 5)} for k, v in t3_temps[m].items()} for m in ("mice1", "mice2")},
    }
    (out_dir / "calib_t3.json").write_text(json.dumps(calib_t3, indent=2), encoding="utf-8")
    print(f"  >>> NeuroCLIP_CROSSMOUSE 5-seed complete in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


# =============================================================================
# 3. `v8c_a5core_hires4` PRODUCTION SCALING (2-SEED T2 LOSO + 4-SEED FULL)
# =============================================================================
def _prep_pow75_raw_v8c():
    raw_by_m, res_full_m, packs_full = {}, {}, {}
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="pow75")
        B = ev_raw.shape[-1]; D = U * B
        raw_by_m[mouse] = (ev_raw, pre_raw, U, B, D)
        Y_full = [preprocess_train_and_test_same_session(ev_raw[s], pre_raw[s], ev_raw[s, :1], pre_raw[s, :1])[0] for s in range(4)]
        res_f = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_full], axis=0) * np.sqrt(4.0 / 3.0)
        W_f = compute_whitener(res_f, alpha=0.60)
        su_f = detect_train_sess_unit_mask([ev_raw[s] for s in range(4)], ratio_thresh=4.0)
        init_f = np.load(PROD_V5_DIR / mouse / "init_shifts" / "init_full.npy")
        res_full_m[mouse] = res_f
        packs_full[mouse] = {"Y_list": Y_full, "W": W_f, "init_shifts": init_f, "su_mask": su_f, "U": U, "B": B}
        (V8C_DIR / mouse).mkdir(parents=True, exist_ok=True)
        np.save(V8C_DIR / mouse / "whitener_full.npy", W_f)
    return raw_by_m, res_full_m, packs_full


def train_v8c_t2(raw_1ch, O_dir, fe_dog, raw_by_m, res_full_m, n_t2: int = 2, device: str = "cuda:0"):
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    print(f"\n{'='*110}\nPROD V10: v8c_a5core_hires4 T2 ALL-4 JOINT LOSO ({n_t2} seeds, reuses Round-9 seed_0) + 2-PASS OOF CALIB\n{'='*110}", flush=True)

    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        packs_f = {}
        for m in ("mice1", "mice2"):
            ev_r, pre_r, U, B, D = raw_by_m[m]
            Y_tr, _ = preprocess_train_and_test_cross_day([ev_r[os] for os in tr_ss], [pre_r[os] for os in tr_ss], ev_r[val_s], pre_r[val_s])
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            su_2 = detect_train_sess_unit_mask([ev_r[os] for os in tr_ss], ratio_thresh=4.0)
            init_2 = np.load(PROD_V5_DIR / m / "init_shifts" / f"init_t2_s{val_s+1}.npy")
            packs_f[m] = {"Y_list": Y_tr, "W": W_2, "init_shifts": init_2, "su_mask": su_2, "U": U, "B": B}

        for sd in range(n_t2):
            ck = V8C_DIR / f"loso_t2_s{val_s+1}_seed_{sd}.pt"
            if ck.exists():
                continue
            src_s0 = V8C_R9_DIR / "t2_loso_ckpts" / f"v8c_loso_s{val_s+1}.pt"
            if sd == 0 and src_s0.exists():
                shutil.copy2(src_s0, ck)
                print(f"  [V8C_T2] s{val_s+1} seed_0 copied from verified Round-9 v8c_eval!", flush=True)
                continue
            wait_for_free_vram(1.8)
            ts = time.time()
            mj, sh_map = train_v8c_cross_mouse(
                raw_1ch, packs_f, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
                epochs=90, batch_size=64, lr=2.5e-3, seed=10850 + val_s * 30 + sd * 13, device=device,
            )
            save_v8c_ckpt(ck, mj, sh_map)
            del mj; torch.cuda.empty_cache()
            print(f"  [V8C_T2] s{val_s+1} seed_{sd} trained in {(time.time()-ts)/60.0:.2f}m", flush=True)

    # Exact 2-pass zero-leakage T2 calibration (100% matched to train_v7cm_t2!)
    for mouse in ("mice1", "mice2"):
        ev_raw, pre_raw, U, B, D = raw_by_m[mouse]
        mdir = V8C_DIR / mouse
        t2_folds = []
        for val_s in range(4):
            tr_ss = [s for s in range(4) if s != val_s]
            Y_tr, Y_val = preprocess_train_and_test_cross_day([ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss], ev_raw[val_s], pre_raw[val_s])
            res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
            W_2 = compute_whitener(res_2, alpha=0.60)
            ms, shs = [], []
            for sd in range(n_t2):
                mj, sh_map = load_v8c_ckpt(V8C_DIR / f"loso_t2_s{val_s+1}_seed_{sd}.pt", in_ch=fe_dog.out_ch, device=device)
                ms.append(mj); shs.append(sh_map[mouse])
            sh_tr = np.mean(shs, axis=0).astype(np.float32)
            Y_val_tr = Y_val.reshape(N_CHARS_TRAIN, 4, D)
            Y_val_m = Y_val_tr.mean(1)
            p0_tmp = predict_v7_grid(ms[0], mouse, raw_1ch, fe_dog, (0.0, 0.0), [(0.0, 0.0)], sess_idx=None, device=device)[0]
            sc_tmp = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_2, p0_tmp)
            V_tmp = sc_tmp.estimate_trial_var_from_block(Y_val_tr)
            isd_tmp = 1.0 / np.sqrt(np.maximum(V_tmp / 4.0, 1e-5))
            vy, vx, sh_g, sh_z = find_day_shift_v7(ms[0], mouse, raw_1ch, fe_dog, Y_val_m, sc_tmp.W, isd_tmp, max_shift=7, device=device, return_z=True)
            val_sh = (float(vy), float(vx))
            if sh_g == 0.0:
                with np.load(PROD_V6_DIR / mouse / "A1_v6_eocf" / f"loso_t2_meta_s{val_s+1}.npz", allow_pickle=False) as zm:
                    cg = float(zm["shift_gain"]) if "shift_gain" in zm else 0.0
                    if cg > 0.0:
                        val_sh = tuple(float(x) for x in zm["val_shift"])
                        sh_g = cg
            print(f"    [V8C_T2 {mouse} s{val_s+1}] shift=({val_sh[0]:+.1f},{val_sh[1]:+.1f}) g={sh_g:.5f} z={sh_z:.2f}", flush=True)
            w0_rate = compute_rate_sim_session_weights([ev_raw[os] for os in tr_ss], ev_raw[val_s], tau=0.60)
            w0_prox = compute_shift_prox_weights(w0_rate, sh_tr, val_sh, sigma_px=2.5)
            pred_al = predict_v7cm_tta(ms, mouse, raw_1ch, fe_dog, val_sh[0], val_sh[1], sess_idx=None, tta=True, device=device)
            np.savez(mdir / f"loso_t2_meta_s{val_s+1}.npz", val_shift=np.array(val_sh, dtype=np.float32), shift_gain=np.array(sh_g, dtype=np.float32), shift_z=np.array(sh_z, dtype=np.float32), w0_prox=w0_prox, pred_al=pred_al, tr_shifts=sh_tr)
            Y_emp0 = np.einsum("mubs,us->mub", np.stack([Y.mean(1) for Y in Y_tr], axis=-1), w0_prox).reshape(N_CHARS_TRAIN, D).astype(np.float32)
            t2_folds.append({"val_s": val_s, "res_2": res_2, "W_2": W_2, "pred_al": pred_al, "Y_emp0": Y_emp0, "Y_val_m": Y_val_m, "Y_val_tr": Y_val_tr})
            for m in ms:
                del m
            torch.cuda.empty_cache()

        t2_ts, t2_ts_g, fold_cal_objs = [], [], {}
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            fp = t2_folds[val_s]
            sc_f = CalibratedWhitenedScorer(alpha=0.45).fit_basis(fp["res_2"], fp["pred_al"])
            W_inv = np.linalg.inv(sc_f.W)
            Yc = np.concatenate([t2_folds[cs]["Y_val_m"] for cs in cal_ss], 0)
            Pc = np.concatenate([t2_folds[cs]["pred_al"] for cs in cal_ss], 0)
            Ec = np.concatenate([t2_folds[cs]["Y_emp0"] for cs in cal_ss], 0)
            Vc = np.mean([sc_f.estimate_trial_var_from_block(t2_folds[cs]["Y_val_tr"]) for cs in cal_ss], 0)
            W_eb = fit_eb_weights(sc_f.W, Yc, [Pc, Ec], ridge_w=50.0)
            sc_f.fit_calibration(Yc, apply_eb_weights(sc_f.W, W_eb, [Pc, Ec], W_inv=W_inv), V_cal=Vc, n_trials=4.0)
            V_blk = sc_f.estimate_trial_var_from_block(fp["Y_val_tr"])
            mu_v = apply_eb_weights(sc_f.W, W_eb, [fp["pred_al"], fp["Y_emp0"]], W_inv=W_inv)
            ll_v = sc_f.score_ll(fp["Y_val_m"], mu_v, V_query=V_blk, n_trials=4.0, kappa=0.30, use_calibration=True)
            ll_v_g = sum(sc_f.score_ll(fp["Y_val_tr"][:, k], mu_v, V_query=V_blk, n_trials=1.0, kappa=0.30, gain_sigma=0.20) for k in range(4))
            np.save(mdir / f"oof_T2_s{val_s+1}.npy", ll_v)
            np.save(mdir / f"oof_T2_s{val_s+1}_ptgain.npy", ll_v_g)
            t2_ts.append(fit_global_temp_nll(ll_v, all_chars, device=device))
            t2_ts_g.append(fit_global_temp_nll(ll_v_g, all_chars, device=device))
            fold_cal_objs[val_s] = (sc_f, W_eb, fp["W_2"])

        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_f, W_eb, W_2_f = fold_cal_objs[val_s]
            save_scorer(mdir / f"loso_t2_calib_s{val_s+1}.npz", sc_f, extra={
                "W_eb": W_eb, "W_full_fold": W_2_f,
                "T_opt_cal": np.array(float(np.mean([t2_ts[cs] for cs in cal_ss])), dtype=np.float64),
                "T_opt_ptgain_cal": np.array(float(np.mean([t2_ts_g[cs] for cs in cal_ss])), dtype=np.float64),
            })

        sc_t2 = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_full_m[mouse], np.mean([fp["pred_al"] for fp in t2_folds], axis=0))
        W_inv_t2 = np.linalg.inv(sc_t2.W)
        Yc_all = np.concatenate([fp["Y_val_m"] for fp in t2_folds], 0)
        Pc_all = np.concatenate([fp["pred_al"] for fp in t2_folds], 0)
        Ec_all = np.concatenate([fp["Y_emp0"] for fp in t2_folds], 0)
        Vc_all = np.mean([sc_t2.estimate_trial_var_from_block(fp["Y_val_tr"]) for fp in t2_folds], 0)
        W_eb_t2 = fit_eb_weights(sc_t2.W, Yc_all, [Pc_all, Ec_all], ridge_w=50.0)
        sc_t2.fit_calibration(Yc_all, apply_eb_weights(sc_t2.W, W_eb_t2, [Pc_all, Ec_all], W_inv=W_inv_t2), V_cal=Vc_all, n_trials=4.0)
        save_scorer(mdir / "calib_t2.npz", sc_t2, extra={
            "W_eb": W_eb_t2, "T_opt": np.array(float(np.mean(t2_ts)), dtype=np.float64),
            "T_opt_ptgain": np.array(float(np.mean(t2_ts_g)), dtype=np.float64),
        })
        print(f"  [V8C_T2/{mouse}] calibrated (T_opt={np.mean(t2_ts):.3f}, T_g={np.mean(t2_ts_g):.3f})", flush=True)
    print(f"  >>> V8C_T2 complete in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


def train_v8c_full(raw_1ch, O_dir, fe_dog, packs_full, n_full: int = 4, device: str = "cuda:0"):
    t0 = time.time()
    all_chars = np.arange(N_CHARS_TRAIN)
    print(f"\n{'='*110}\nPROD V10: v8c_a5core_hires4 FULL 4-SESSION ({n_full} seeds)\n{'='*110}", flush=True)
    full_shs = {"mice1": [], "mice2": []}
    for sd in range(n_full):
        ck = V8C_DIR / f"full_joint_seed_{sd}.pt"
        if ck.exists():
            sh_map = torch.load(ck, map_location="cpu", weights_only=False)["shifts_by_mouse"]
        else:
            wait_for_free_vram(1.8)
            ts = time.time()
            mj, sh_map = train_v8c_cross_mouse(
                raw_1ch, packs_full, all_chars, fe_dog, O_dir=O_dir, lam_aux=50.0,
                epochs=90, batch_size=64, lr=2.5e-3, seed=10750 + sd * 17, device=device,
            )
            save_v8c_ckpt(ck, mj, sh_map)
            del mj; torch.cuda.empty_cache()
            print(f"  [V8C_FULL] seed_{sd} trained in {(time.time()-ts)/60.0:.2f}m", flush=True)
        for m in ("mice1", "mice2"):
            full_shs[m].append(sh_map[m])
    for m in ("mice1", "mice2"):
        np.save(V8C_DIR / m / "full_shifts.npy", np.mean(full_shs[m], axis=0).astype(np.float32))
    print(f"  >>> V8C_FULL complete in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=str, default="nc_ansc,nc_pow75,v8c_t2,v8c_full")
    ap.add_argument("--n-nc-seeds", type=int, default=5)
    args = ap.parse_args()
    parts = [p.strip() for p in args.parts.split(",") if p.strip()]

    t0 = time.time()
    PROD_V10_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)

    if "nc_ansc" in parts:
        train_and_calibrate_single_neuroclip("anscombe", ANSC_DIR, raw_1ch, O_dir, fe_dog, n_seeds=args.n_nc_seeds, device=device)
    if "nc_pow75" in parts:
        train_and_calibrate_single_neuroclip("pow75", POW75_DIR, raw_1ch, O_dir, fe_dog, n_seeds=args.n_nc_seeds, device=device)
    if "nc_cm" in parts:
        train_and_calibrate_crossmouse_neuroclip(CM_DIR, raw_1ch, O_dir, fe_dog, n_seeds=args.n_nc_seeds, device=device)
    if "v8c_t2" in parts or "v8c_full" in parts:
        V8C_DIR.mkdir(parents=True, exist_ok=True)
        raw_by_m, res_full_m, packs_full = _prep_pow75_raw_v8c()
        if "v8c_t2" in parts:
            train_v8c_t2(raw_1ch, O_dir, fe_dog, raw_by_m, res_full_m, n_t2=2, device=device)
        if "v8c_full" in parts:
            train_v8c_full(raw_1ch, O_dir, fe_dog, packs_full, n_full=4, device=device)

    print(f"\n>>> PROD TRAIN V10 COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)


if __name__ == "__main__":
    main()
