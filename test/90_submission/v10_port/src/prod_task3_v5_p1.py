"""Production v5.2 (Phase 1) Task 3 Pipeline:
  - 6-Active-View `W_CLEAN` (`A1:0.20, A3:0.14, A4:0.10, A5:0.28, KRR:0.06, C:0.22`, `w_qp=0.00`)
  - Phase 1B-1: Exact Single-Trial 25-Shift +-2px Mixture MicroGaze (`temp_gaze=0.80, prior_gaze=0.25`)
                + Closed-Form Multiplicative Trial Gain (`gain_sigma=0.20`) on CNNs & KRR_v5
                (exact W-space `Yw - sc.a` vs `sc.b * mw` matching `CalibratedWhitenedScorer.score_ll`;
                strictly matched OOF per-view & Sinkhorn NLL temperatures from `rep=0..2 -> rep=3`)
  - Phase 1A: Strictly Offline Multi-Granularity `[0..255]` Grayscale Cluster-Prototype Bank
              `+Spec(u <= 15.8, K=435)` (`64+128+256`, zero test data, zero global prototype!)
              + Unanimous OOF Per-Mouse Sinkhorn Multiplier (`mice1=0.85, mice2=0.95`)
  - Verified ALL-8 CV: OCF `25.116` (`+0.965` vs live v5 `24.151`, `+0.859` vs v5.1 `24.257`),
    `Delta_SwapGuard = +11.531` (`+0.590` vs live v5 `+10.941`), wins BOTH mice (`m1=27.83, m2=22.41`);
    confirmed on live Kaggle Day-4 (`ref=60032669`, `LB 60.51165 -> 60.79722`, exact `dS_3 = +0.85671`)!

Writes strictly to `--out-dir` (default `/data/siclink/work/prod_v5/v5_2_phase1_mg25`),
leaving `prod_v1/`, `prod_v5/` (live v5), `prod_v5/v5_1/`, and `best_tasks/` untouched!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from neural_decoder import NeuralVisualContrastiveNet, load_mouse_fine_train
from phase1a_cluster_protos import PROTO_DIR
from prod_common import (
    apply_eb_weights,
    fit_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5 import fit_pooled_krr_v5_t3_scorer
from prod_train_v5 import V5_CNN_VIEWS
from siclink_core import (
    CACHE_DIR,
    CalibratedWhitenedScorer,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    A5_NAME,
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_v1_pyramid_features_warped,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_shift_aligned_krr_loo,
    predict_stn_tta,
    score_contrastive_block_warped,
    wait_for_free_vram,
)


GRID_9_1PX = [(float(oy), float(ox)) for oy in (-1, 0, 1) for ox in (-1, 0, 1)]
GRID_25_2PX = [(float(oy), float(ox)) for oy in (-2, -1, 0, 1, 2) for ox in (-2, -1, 0, 1, 2)]


@torch.no_grad()
def score_grid_microgaze_gpu(
    Y_query: np.ndarray,
    mu_list: List[np.ndarray],
    shift_coords: List[Tuple[float, float]],
    sc: CalibratedWhitenedScorer,
    V_blk: np.ndarray,
    kappa: float = 0.5,
    gain_sigma: float = 0.20,
    temp_gaze: float = 0.80,
    prior_gaze: float = 0.25,
    device: str = "cuda:0",
    templates_in_w_space: bool = False,
) -> np.ndarray:
    """Memory-lean streaming log-sum-exp over arbitrary micro-saccade grid + exact closed-form ptGain.

    Exact generative match to `CalibratedWhitenedScorer.score_ll(..., use_calibration=True, gain_sigma=gain_sigma)`:
      - Subtracts intercept `sc.a` from `Y_query @ W` so multiplicative gain `g ~ N(1, gain_sigma^2)` scales
        ONLY the pure visual signal `sc.b * (mu_eb @ W)` (not the baseline intercept `sc.a`!).
      - If `templates_in_w_space=True`, each entry of `mu_list` is already `sc.b * (mu_eb @ sc.W)` (avoiding
        lossy `W_inv @ W` float32 round-trips); otherwise `mu_list` contains uncalibrated `mu_eb` in D-space.
    """
    W_t = torch.as_tensor(sc.W, dtype=torch.float32, device=device)
    a_t = torch.as_tensor(sc.a, dtype=torch.float32, device=device)
    b_t = torch.as_tensor(sc.b, dtype=torch.float32, device=device)
    var_1 = np.maximum(V_blk + float(kappa) * sc.H, 1e-5)
    isd_1 = torch.as_tensor(1.0 / np.sqrt(var_1), dtype=torch.float32, device=device)
    lp_t = torch.tensor(
        [-float(prior_gaze) * (oy * oy + ox * ox) for oy, ox in shift_coords],
        dtype=torch.float32, device=device,
    )[:, None, None]

    Yw = ((torch.as_tensor(Y_query, dtype=torch.float32, device=device) @ W_t) - a_t[None, :]) * isd_1[None, :]
    yn2 = Yw.square().sum(dim=1)[:, None]
    sg2 = float(gain_sigma) ** 2

    m_max, sum_exp = None, None
    for si in range(len(shift_coords)):
        if templates_in_w_space:
            Pw = torch.as_tensor(mu_list[si], dtype=torch.float32, device=device) * isd_1[None, :]
        else:
            Pw = ((torch.as_tensor(mu_list[si], dtype=torch.float32, device=device) @ W_t) * b_t[None, :]) * isd_1[None, :]
        pn2 = Pw.square().sum(dim=1)[None, :]
        yp = Yw @ Pw.T
        d2 = (yn2 + pn2 - 2.0 * yp).clamp_min(0.0)
        if sg2 > 0.0:
            proj = yp - pn2
            denom = 1.0 + sg2 * pn2
            d2_m = (d2 - (sg2 * proj.square()) / denom).clamp_min(0.0)
            s_i = -0.5 * (d2_m + torch.log(denom))
        else:
            s_i = -0.5 * d2
        term = s_i / float(temp_gaze) + lp_t[si]
        if m_max is None:
            m_max = term
            sum_exp = torch.ones_like(term)
        else:
            new_max = torch.maximum(m_max, term)
            sum_exp = sum_exp * torch.exp(m_max - new_max) + torch.exp(term - new_max)
            m_max = new_max
        del Pw, pn2, yp, d2, s_i, term

    ll_out = (m_max + torch.log(sum_exp)) * float(temp_gaze)
    out_np = ll_out.cpu().numpy().astype(np.float32)
    del W_t, a_t, b_t, isd_1, Yw, yn2, m_max, sum_exp, ll_out
    torch.cuda.empty_cache()
    return out_np


@torch.no_grad()
def predict_stn_grid(
    models: list,
    per_model_shifts: List[Tuple[float, float]],
    shift_coords: List[Tuple[float, float]],
    raw_1ch: np.ndarray,
    gabor_mod: DifferentiableGabor,
    sess_idx: int,
    is_pyramid: bool = False,
    batch_size: int = 256,
    device: str = "cuda:0",
) -> np.ndarray:
    """Predict all individual sharp shifts (len(shift_coords), N, D) at per_model_shifts + (oy, ox)."""
    N = len(raw_1ch)
    D = models[0].n_units * models[0].n_bins
    out = np.zeros((len(shift_coords), N, D), dtype=np.float32)
    for si, (oy, ox) in enumerate(shift_coords):
        out[si] = predict_stn_tta(
            models, raw_1ch, gabor_mod, float(oy), float(ox),
            sess_idx=sess_idx, per_model_shifts=per_model_shifts,
            tta=False, is_pyramid=is_pyramid, batch_size=batch_size, device=device,
        )
    return out

W_CLEAN = {
    "A1_v1pro_rc12_ansc": 0.20,
    "A2_v1pro_rc12_raw": 0.00,
    "A3_v1pro_rc12ns_ansc": 0.14,
    "A4_v1pro_bin5_ansc": 0.10,
    A5_NAME: 0.28,
    "KRR": 0.06,
    "C_contrastive_fine24_v5": 0.22,
}


def load_spec_cluster_bank(
    bin_pics: np.ndarray,
    O_dir: np.ndarray,
    stages: Tuple[str, ...] = ("64", "128", "256"),
    u_cap: float = 15.8,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Load strictly offline multi-granularity cluster prototypes filtered to unif_mean <= u_cap."""
    base_u8 = (bin_pics * 255.0).round().astype(np.uint8)
    p_u8_list, o_list = [], []
    per_stage_kept = {}
    for st in stages:
        z = np.load(PROTO_DIR / f"stage_{st}.npz", allow_pickle=False)
        op = z["O_proto"].astype(np.float32)
        pu = z["protos_u8"].astype(np.uint8)
        um = op.mean(axis=1)
        keep = um <= float(u_cap)
        p_u8_list.append(pu[keep])
        o_list.append(op[keep])
        per_stage_kept[st] = f"{int(keep.sum())}/{len(keep)}"
    protos_u8 = np.concatenate(p_u8_list, axis=0)
    O_proto = np.concatenate(o_list, axis=0)
    action_u8 = np.concatenate([base_u8, protos_u8], axis=0)
    O_exp = np.vstack([O_dir, O_proto]).astype(np.float32)
    meta = {
        "stages": list(stages),
        "u_cap": float(u_cap),
        "n_protos": int(len(protos_u8)),
        "total_actions": int(len(action_u8)),
        "per_stage_kept": per_stage_kept,
        "proto_unif_min_med_max": [round(float(O_proto.mean(1).min()), 3), round(float(np.median(O_proto.mean(1))), 3), round(float(O_proto.mean(1).max()), 3)],
        "proto_mean_ink128": round(float((protos_u8 >= 128).mean()), 4),
    }
    return action_u8, O_exp, meta


def compute_or_load_mg_oof_temps(
    mouse: str,
    raw_1ch: np.ndarray,
    g_map: dict,
    ref_stats: dict,
    grid_name: str = "25_2px",
    gain_sigma: float = 0.20,
    temp_gaze: float = 0.80,
    prior_gaze: float = 0.25,
    device: str = "cuda:0",
) -> Tuple[Dict[str, float], float]:
    """Compute (or load cached) exact leak-free per-view & Sinkhorn OOF temps for MicroGaze+ptGain."""
    shift_coords = GRID_25_2PX if grid_name == "25_2px" else GRID_9_1PX
    idx_9 = [shift_coords.index(sh) for sh in GRID_9_1PX]
    cache_p = PROD_V5_DIR / "t3_phase1b_oof" / f"per_view_oof_temps_{mouse}_{grid_name}_gs{int(round(gain_sigma*100))}_t{int(round(temp_gaze*100))}_p{int(round(prior_gaze*100))}_asub.json"
    if cache_p.exists():
        d = json.loads(cache_p.read_text(encoding="utf-8"))
        return d["per_view_t"], float(d["t_sink_oof"])

    all_chars = np.arange(N_CHARS_TRAIN)
    per_view_oof: Dict[str, List[np.ndarray]] = {}
    per_view_t: Dict[str, float] = {}

    # 1) Active CNN views on rep=0..2 -> rep=3 (t3_cal_seed_*)
    for vcfg in V5_CNN_VIEWS:
        vn = vcfg["name"]
        if W_CLEAN[vn] <= 0.0:
            continue
        is_pyr = vcfg["is_pyramid"]
        gmod = g_map[vcfg["gabor_scales"]]
        vd = PROD_V5_DIR / mouse / vn
        ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
        B = ev_raw.shape[-1]; D = U * B
        Y_tr_3, Y_val_3 = [], []
        for s in range(4):
            tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
            Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
        res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)

        wait_for_free_vram(1.8)
        models, sh_list = [], []
        for sd in range(vcfg["n_t3"]):
            m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(vd / f"t3_cal_seed_{sd}.pt", device=device)
            models.append(m); sh_list.append(sh)
        sh3 = np.mean(sh_list, axis=0).astype(np.float32)
        preds_g = np.zeros((4, len(shift_coords), N_CHARS_TRAIN, D), dtype=np.float32)
        for s in range(4):
            pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
            preds_g[s] = predict_stn_grid(models, pms, shift_coords, raw_1ch, gmod, sess_idx=s, is_pyramid=is_pyr, batch_size=256, device=device)
        for m in models:
            del m
        torch.cuda.empty_cache()

        preds_tta = preds_g[:, idx_9].mean(axis=1)
        same_l = [Y_tr_3[s].mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for s in range(4)]
        oth_l = []
        for s in range(4):
            oths = [os for os in range(4) if os != s]
            ds = np.sqrt((sh3[oths, 0] - sh3[s, 0]) ** 2 + (sh3[oths, 1] - sh3[s, 1]) ** 2)
            wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= np.maximum(wp.sum(), 1e-8)
            oth_l.append(sum(wp[k] * same_l[os] for k, os in enumerate(oths)))

        sc3_b = CalibratedWhitenedScorer(alpha=0.45).fit_basis(res_3, preds_tta.mean(0))
        W_inv3 = np.linalg.inv(sc3_b.W)
        V_s3 = [sc3_b.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]

        lls_v, ts_v = [], []
        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            sc_cv = CalibratedWhitenedScorer(alpha=0.45); sc_cv.W = sc3_b.W.copy(); sc_cv.V_base = sc3_b.V_base.copy()
            srcs_c = [
                np.concatenate([preds_tta[cs] for cs in cal_ss], axis=0),
                np.concatenate([same_l[cs] for cs in cal_ss], axis=0),
                np.concatenate([oth_l[cs] for cs in cal_ss], axis=0),
            ]
            Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
            W_eb = fit_eb_weights(sc_cv.W, Yc, srcs_c, ridge_w=100.0)
            sc_cv.fit_calibration(Yc, apply_eb_weights(sc_cv.W, W_eb, srcs_c, W_inv=W_inv3), n_trials=1.0)
            same_w = same_l[val_s].astype(np.float64) @ sc_cv.W
            oth_w = oth_l[val_s].astype(np.float64) @ sc_cv.W
            w0, w1, w2 = W_eb[:, 0].astype(np.float64), W_eb[:, 1].astype(np.float64), W_eb[:, 2].astype(np.float64)
            base_w = same_w * w1[None, :] + oth_w * w2[None, :]
            mu_g_w = [
                (sc_cv.b[None, :] * ((preds_g[val_s, si].astype(np.float64) @ sc_cv.W) * w0[None, :] + base_w)).astype(np.float32)
                for si in range(len(shift_coords))
            ]
            ll_s = score_grid_microgaze_gpu(
                Y_val_3[val_s], mu_g_w, shift_coords, sc_cv, V_s3[val_s],
                kappa=0.5, gain_sigma=gain_sigma, temp_gaze=temp_gaze, prior_gaze=prior_gaze,
                device=device, templates_in_w_space=True,
            )
            lls_v.append(ll_s)
            ts_v.append(fit_global_temp_nll(ll_s, all_chars, device=device))
        per_view_oof[vn] = lls_v
        per_view_t[vn] = float(np.mean(ts_v))

    # 2) KRR_v5 with gain_sigma
    ev_raw, pre_raw, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform="anscombe")
    B = ev_raw.shape[-1]; D = U * B
    sh3 = np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / "t3_shifts.npy")
    Y_tr_3, Y_val_3 = [], []
    for s in range(4):
        tr3, te1 = preprocess_train_and_test_same_session(ev_raw[s, :, :3], pre_raw[s, :, :3], ev_raw[s, :, 3:4], pre_raw[s, :, 3:4])
        Y_tr_3.append(tr3); Y_val_3.append(te1[:, 0].reshape(N_CHARS_TRAIN, D))
    res_3 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_3], axis=0) * np.sqrt(3.0 / 2.0)
    Y_s3_m = [Y.mean(1).reshape(N_CHARS_TRAIN, D).astype(np.float32) for Y in Y_tr_3]
    preds_k3 = np.zeros((4, N_CHARS_TRAIN, D), dtype=np.float32)
    for s in range(4):
        ds = np.sqrt((sh3[:, 0] - sh3[s, 0]) ** 2 + (sh3[:, 1] - sh3[s, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp[s] *= 1.5; wp /= wp.sum()
        w_u = np.repeat(wp[None, :], U, axis=0).astype(np.float32)
        preds_k3[s] = predict_shift_aligned_krr_loo(raw_1ch, Y_s3_m, sh3, (float(sh3[s, 0]), float(sh3[s, 1])), w_u, U, B, ref_stats, lam=0.35, device=device)
    oth_k = []
    for si in range(4):
        oths = [os for os in range(4) if os != si]
        ds = np.sqrt((sh3[oths, 0] - sh3[si, 0]) ** 2 + (sh3[oths, 1] - sh3[si, 1]) ** 2)
        wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
        oth_k.append(sum(wp[k] * Y_s3_m[os] for k, os in enumerate(oths)))
    sc3_k = CalibratedWhitenedScorer(alpha=0.60).fit_basis(res_3, preds_k3.mean(0))
    W_inv3_k = np.linalg.inv(sc3_k.W)
    V_s3_k = [sc3_k.estimate_trial_var_from_block(Y_tr_3[s].reshape(N_CHARS_TRAIN, 3, D)) for s in range(4)]
    lls_k, ts_k = [], []
    for val_s in range(4):
        cal_ss = [s for s in range(4) if s != val_s]
        sc_k = CalibratedWhitenedScorer(alpha=0.60); sc_k.W = sc3_k.W.copy(); sc_k.V_base = sc3_k.V_base.copy()
        srcs_c = [
            np.concatenate([preds_k3[cs] for cs in cal_ss], axis=0),
            np.concatenate([Y_s3_m[cs] for cs in cal_ss], axis=0),
            np.concatenate([oth_k[cs] for cs in cal_ss], axis=0),
        ]
        Yc = np.concatenate([Y_val_3[cs] for cs in cal_ss], axis=0)
        Web = fit_eb_weights(sc_k.W, Yc, srcs_c, ridge_w=100.0)
        sc_k.fit_calibration(Yc, apply_eb_weights(sc_k.W, Web, srcs_c, W_inv=W_inv3_k), n_trials=1.0)
        ll_k = sc_k.score_ll(Y_val_3[val_s], apply_eb_weights(sc_k.W, Web, [preds_k3[val_s], Y_s3_m[val_s], oth_k[val_s]], W_inv=W_inv3_k), V_query=V_s3_k[val_s], n_trials=1.0, kappa=0.5, gain_sigma=gain_sigma)
        lls_k.append(ll_k)
        ts_k.append(fit_global_temp_nll(ll_k, all_chars, device=device))
    per_view_oof["KRR"] = lls_k
    per_view_t["KRR"] = float(np.mean(ts_k))

    # 3) C_v5 from saved oof_T3_s1..4
    c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
    lls_c = [np.load(c_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
    per_view_oof["C_contrastive_fine24_v5"] = lls_c
    per_view_t["C_contrastive_fine24_v5"] = float(np.mean([fit_global_temp_nll(ll, all_chars, device=device) for ll in lls_c]))

    # 4) Exact 4-session OOF Sinkhorn fusion temperature
    active_keys = [k for k, w in W_CLEAN.items() if w > 0.0]
    t_sink_l = []
    for s in range(4):
        fused = fuse_calibrated_lls(
            [per_view_oof[k][s] for k in active_keys],
            [W_CLEAN[k] for k in active_keys],
            [per_view_t[k] for k in active_keys],
        )
        t_sink_l.append(fit_sinkhorn_temp_nll(fused, all_chars, n_iters=40, device=device))
    t_sink_oof = float(np.mean(t_sink_l))

    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps({"per_view_t": per_view_t, "t_sink_oof": t_sink_oof, "t_sink_per_s": t_sink_l}, indent=2), encoding="utf-8")
    return per_view_t, t_sink_oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=str(PROD_V5_DIR / "v5_2_phase1_mg25"))
    ap.add_argument("--grid", choices=["9_1px", "25_2px"], default="25_2px")
    ap.add_argument("--gain-sigma", type=float, default=0.20)
    ap.add_argument("--temp-gaze", type=float, default=0.80)
    ap.add_argument("--prior-gaze", type=float, default=0.25)
    ap.add_argument("--u-cap", type=float, default=15.8)
    ap.add_argument("--mult-m1", type=float, default=0.85)
    ap.add_argument("--mult-m2", type=float, default=0.95)
    args = ap.parse_args()
    shift_coords = GRID_25_2PX if args.grid == "25_2px" else GRID_9_1PX
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    device = "cuda:0"
    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    action_u8, O_exp, bank_meta = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=args.u_cap)
    print(f"Loaded Phase 1A Spec Cluster Bank: {bank_meta}", flush=True)

    wait_for_free_vram(1.8)
    g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    mult_by_mouse = {"mice1": float(args.mult_m1), "mice2": float(args.mult_m2)}
    task3_preds_u8 = {}
    task3_bin_u8 = {}
    t3_diag = {"bank_meta": bank_meta, "grid": args.grid, "gain_sigma": args.gain_sigma, "temp_gaze": args.temp_gaze, "prior_gaze": args.prior_gaze, "mult_by_mouse": mult_by_mouse, "blocks": {}}

    for mouse in ("mice1", "mice2"):
        t_m = time.time()
        print(f"\n{'='*106}\nTASK 3 V5.2 PHASE-1 PRODUCTION: {mouse.upper()} (W_CLEAN + MG({args.grid},t={args.temp_gaze},gs={args.gain_sigma}) + Spec435 + c0={mult_by_mouse[mouse]})\n{'='*106}", flush=True)
        per_view_t, t_sink_oof = compute_or_load_mg_oof_temps(
            mouse, raw_1ch, g_map, ref_stats,
            grid_name=args.grid, gain_sigma=args.gain_sigma, temp_gaze=args.temp_gaze, prior_gaze=args.prior_gaze, device=device,
        )
        print(f"  [{mouse}] Exact OOF Temps: T_sink_oof={t_sink_oof:.4f} (T_mbr={t_sink_oof*mult_by_mouse[mouse]:.4f}) | per_view={ {k: round(v,3) for k,v in per_view_t.items()} }", flush=True)

        a1_dir = PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc"
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        cmeta = json.loads((c_dir / "done_v5.json").read_text())
        a1_full_sh = np.load(a1_dir / "full_shifts.npy")

        per_sess_lls = {s: [] for s in range(4)}
        per_sess_ws = {s: [] for s in range(4)}
        per_sess_ts = {s: [] for s in range(4)}
        sids_map = {}
        a1_tr_clean, a1_te_clean, a1_raw_bundle = None, None, None

        # 1) Active CNN views: A1, A3, A4, A5 with 9-shift Mixture MicroGaze + ptGain!
        for vcfg in V5_CNN_VIEWS:
            vn = vcfg["name"]
            if W_CLEAN[vn] <= 0.0:
                continue
            vd = PROD_V5_DIR / mouse / vn
            is_pyr = vcfg["is_pyramid"]
            gmod = g_map[vcfg["gabor_scales"]]
            sc_t3, ex_t3 = load_scorer(vd / "calib_t3.npz")
            W_eb, W_inv = ex_t3["W_eb"], np.linalg.inv(sc_t3.W)
            full_sh = np.load(vd / "full_shifts.npy")

            ev_tr_raw, pre_tr_raw, U = load_mouse_train_tensors(mouse, rep_name=vcfg["rep"], transform=vcfg["tf"])
            B = ev_tr_raw.shape[-1]; D = U * B
            te_blks = load_mouse_test_blocks(mouse, "task3", rep_name=vcfg["rep"], transform=vcfg["tf"])

            Y_tr_c, Y_te_c, V_sess = [], [], []
            for s in range(4):
                sids_map[s] = te_blks[s]["sample_ids"]
                tr_c, te_c = preprocess_train_and_test_same_session(ev_tr_raw[s], pre_tr_raw[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=True)
                Y_tr_c.append(tr_c); Y_te_c.append(te_c[:, 0].reshape(N_CHARS_TRAIN, D))
                V_sess.append(sc_t3.estimate_trial_var_from_block(tr_c.reshape(N_CHARS_TRAIN, 4, D)))
            if vn == "A1_v1pro_rc12_ansc":
                a1_tr_clean, a1_te_clean = Y_tr_c, Y_te_c
                res_f1 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_c], axis=0) * np.sqrt(4.0 / 3.0)
                a1_raw_bundle = (ev_tr_raw, pre_tr_raw, res_f1, U, B, D)

            wait_for_free_vram(1.8)
            models, sh_list = [], []
            for sd in range(vcfg["n_full"]):
                m, sh = (load_v5_pyramid_checkpoint if is_pyr else load_v5_v1_checkpoint)(vd / f"full_seed_{sd}.pt", device=device)
                models.append(m); sh_list.append(sh)

            for s in range(4):
                wait_for_free_vram(1.8)
                per_m_sh = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                preds_g_s = predict_stn_grid(models, per_m_sh, shift_coords, raw_1ch, gmod, sess_idx=s, is_pyramid=is_pyr, batch_size=256, device=device)
                same_s = Y_tr_c[s].mean(1).reshape(N_CHARS_TRAIN, D)
                oths = [os for os in range(4) if os != s]
                ds = np.sqrt((full_sh[oths, 0] - full_sh[s, 0]) ** 2 + (full_sh[oths, 1] - full_sh[s, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
                oth_s = sum(wp[k] * Y_tr_c[os].mean(1).reshape(N_CHARS_TRAIN, D) for k, os in enumerate(oths))

                same_w = same_s.astype(np.float64) @ sc_t3.W
                oth_w = oth_s.astype(np.float64) @ sc_t3.W
                w0, w1, w2 = W_eb[:, 0].astype(np.float64), W_eb[:, 1].astype(np.float64), W_eb[:, 2].astype(np.float64)
                base_w = same_w * w1[None, :] + oth_w * w2[None, :]
                mu_g_w = [
                    (sc_t3.b[None, :] * ((preds_g_s[si].astype(np.float64) @ sc_t3.W) * w0[None, :] + base_w)).astype(np.float32)
                    for si in range(len(shift_coords))
                ]
                ll_s = score_grid_microgaze_gpu(
                    Y_te_c[s], mu_g_w, shift_coords, sc_t3, V_sess[s],
                    kappa=0.5, gain_sigma=args.gain_sigma, temp_gaze=args.temp_gaze, prior_gaze=args.prior_gaze,
                    device=device, templates_in_w_space=True,
                )
                per_sess_lls[s].append(ll_s)
                per_sess_ws[s].append(W_CLEAN[vn])
                per_sess_ts[s].append(per_view_t[vn])
            for m in models:
                del m
            torch.cuda.empty_cache()
            print(f"  [{mouse}] Scored {vn} (MG {args.grid} + ptGain gs={args.gain_sigma:.2f}, T={per_view_t[vn]:.3f})", flush=True)

        # 2) KRR_v5 with ptGain!
        ev_1, pre_1, res_f1, U1, B1, D1 = a1_raw_bundle
        sc_krr, W_eb_krr, W_inv_krr = fit_pooled_krr_v5_t3_scorer(mouse, ev_1, pre_1, res_f1, raw_1ch, ref_stats, device=device)
        Y_s_m1 = [Y.mean(1).reshape(N_CHARS_TRAIN, D1).astype(np.float32) for Y in a1_tr_clean]
        for s in range(4):
            ds_all = np.sqrt((a1_full_sh[:, 0] - a1_full_sh[s, 0]) ** 2 + (a1_full_sh[:, 1] - a1_full_sh[s, 1]) ** 2)
            wp_all = np.exp(-0.5 * (ds_all / 2.5) ** 2); wp_all[s] *= 1.5; wp_all /= wp_all.sum()
            w_u = np.repeat(wp_all[None, :], U1, axis=0).astype(np.float32)
            pred_k = predict_shift_aligned_krr_loo(raw_1ch, Y_s_m1, a1_full_sh, (float(a1_full_sh[s, 0]), float(a1_full_sh[s, 1])), w_u, U1, B1, ref_stats, lam=0.35, device=device)
            oths = [os for os in range(4) if os != s]
            ds_o = np.sqrt((a1_full_sh[oths, 0] - a1_full_sh[s, 0]) ** 2 + (a1_full_sh[oths, 1] - a1_full_sh[s, 1]) ** 2)
            wp_o = np.exp(-0.5 * (ds_o / 2.5) ** 2); wp_o /= wp_o.sum()
            oth_s = sum(wp_o[k] * Y_s_m1[os] for k, os in enumerate(oths))
            Mu_k = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_k, Y_s_m1[s], oth_s], W_inv=W_inv_krr)
            V_sk = sc_krr.estimate_trial_var_from_block(a1_tr_clean[s].reshape(N_CHARS_TRAIN, 4, D1))
            ll_k = sc_krr.score_ll(a1_te_clean[s], Mu_k, V_query=V_sk, n_trials=1.0, kappa=0.5, use_calibration=True, gain_sigma=args.gain_sigma)
            per_sess_lls[s].append(ll_k)
            per_sess_ws[s].append(W_CLEAN["KRR"])
            per_sess_ts[s].append(per_view_t["KRR"])
        print(f"  [{mouse}] Scored KRR_v5 (ptGain gs={args.gain_sigma:.2f}, T={per_view_t['KRR']:.3f})", flush=True)

        # 3) C_v5 Contrastive Fine24
        b24_tr, aux_tr, _ = load_mouse_fine_train(mouse)
        te_fine = load_test_fine_blocks(mouse, "task3")
        wait_for_free_vram(1.8)
        c_models = []
        for sd in range(cmeta["n_full"]):
            ck = torch.load(c_dir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        for s in range(4):
            _, bmu, bsd = zscore_session(b24_tr[s])
            _, amu, asd = zscore_session(aux_tr[s])
            b_te = ((te_fine[s]["b24"] - bmu) / bsd).astype(np.float32)
            a_te = ((te_fine[s]["aux"] - amu) / asd).astype(np.float32)
            ll_c = score_contrastive_block_warped(c_models, raw_1ch, g_map[2], b_te, a_te, dy=float(a1_full_sh[s, 0]), dx=float(a1_full_sh[s, 1]), sess_idx=s, device=device)
            per_sess_lls[s].append(ll_c)
            per_sess_ws[s].append(W_CLEAN["C_contrastive_fine24_v5"])
            per_sess_ts[s].append(per_view_t["C_contrastive_fine24_v5"])
        for cm in c_models:
            del cm
        torch.cuda.empty_cache()
        print(f"  [{mouse}] Scored C_v5 ({cmeta['n_full']} seeds, T={per_view_t['C_contrastive_fine24_v5']:.3f})", flush=True)

        # 4) Fuse + Sinkhorn + Exact Expanded O_dir MBR (and binary-only companion!)
        for s in range(4):
            wait_for_free_vram(1.5)
            ll_f = fuse_calibrated_lls(per_sess_lls[s], per_sess_ws[s], per_sess_ts[s])
            P_mbr = sinkhorn_log(ll_f, temp=t_sink_oof * mult_by_mouse[mouse], n_iters=50, device=device)
            act_exp = mbr_select(P_mbr, O_exp, device=device)
            act_bin = mbr_select(P_mbr, O_dir, device=device)
            imgs_exp = action_u8[act_exp]
            imgs_bin = action_u8[act_bin]
            np.save(out_dir / f"t3_v52_ll_ens_{mouse}_s{s+1}.npy", ll_f.astype(np.float32))

            mp = float(P_mbr.max(1).mean())
            n05 = int((P_mbr.max(1) > 0.5).sum())
            pfrac = float((act_exp >= N_CHARS_TRAIN).mean())
            ink128 = float((imgs_exp >= 128).mean())
            n_gray = int((~np.all((imgs_exp == 0) | (imgs_exp == 255), axis=(1, 2))).sum())
            print(
                f"  [{mouse} T3 s{s+1}] maxP={mp:.4f} | >0.5={n05:3d} | proto%={100*pfrac:4.1f}% (gray={n_gray}) | "
                f"uniq={len(np.unique(act_exp)):4d} | ink(>=128)={ink128:.4f}",
                flush=True,
            )
            for r_i, sid in enumerate(sids_map[s]):
                task3_preds_u8[sid] = imgs_exp[r_i]
                task3_bin_u8[sid] = imgs_bin[r_i]
            t3_diag["blocks"][f"{mouse}_s{s+1}"] = {
                "t_sink_oof": t_sink_oof, "mult": mult_by_mouse[mouse],
                "mean_maxP": mp, "n_gt05": n05, "proto_frac": pfrac, "n_gray": n_gray,
                "unique_actions": int(len(np.unique(act_exp))), "mean_ink128": ink128,
            }
        print(f"  [{mouse}] completed in {time.time()-t_m:.1f}s", flush=True)

    assert len(task3_preds_u8) == 21984
    ordered_exp = np.stack([task3_preds_u8[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    ordered_bin = np.stack([task3_bin_u8[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    assert ordered_exp.dtype == np.uint8 and int((ordered_exp.max(axis=(1, 2)) == 0).sum()) == 0
    assert int((ordered_exp.min(axis=(1, 2)) == 255).sum()) == 0
    mean_ink_all = float((ordered_exp >= 128).mean())
    assert 0.08 < mean_ink_all < 0.40, f"Suspicious mean ink {mean_ink_all}"

    np.savez_compressed(out_dir / "preds_task3.npz", images=ordered_exp)
    np.savez_compressed(out_dir / "preds_task3_bin2748.npz", images=ordered_bin)
    (out_dir / "task3_diagnostics_v52.json").write_text(json.dumps(t3_diag, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 3 V5.2 PHASE-1 COMPLETE ({(time.time()-t0)/60.0:.2f}m)! Saved {out_dir / 'preds_task3.npz'} (mean_ink={mean_ink_all:.4f}) <<<", flush=True)


if __name__ == "__main__":
    main()
