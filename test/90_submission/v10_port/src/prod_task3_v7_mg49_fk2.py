"""Production v7 (Upgraded Day-6 Task-3-Only Candidate) Verifier & Inference Pipeline (`prod_task3_v7_mg49_fk2.py`).

Stacks BOTH Round-7 Task-3-proven zero-retrain breakthroughs cleanly on top of v6.1 (`25.327`):
  1. Fast-Knife 1.1: `MG49 (+-3px, temp_gaze=0.65, prior_gaze=0.15)` across all 7 CNN views of `W_V6_T3` 10-view
     (`25.327 -> 25.434 [+0.106 OCF, ex_dSG +11.952 (+0.117), MI +0.023b]`, wins BOTH mice!).
  2. Fast-Knife 2: `<36k`-param Translation-Equivariant Pure-Spatial Posterior-to-Aligned-OCF Synthesizer (`fcn19_b00`)
     + Exact Paired Bank-vs-Synth Selection Gate (strictly nested-LOFO margin & maxP cap, verified via 100% unmodified
     official `src.ocf.score` + 4-perm paired SwapGuard + strict `unseen_340` character-disjoint check!).

Modes:
  --mode verify : Verifies Stacked `MG49 + FK2` on ALL-8 `21,984` OOF rows via exact official `src.ocf.score`
                  + 4-perm paired SwapGuard; saves exact `MG49` OOF temps & nested-LOFO gate config!
  --mode infer  : Full 4-session `MG49` inference on blind `test/task3` (21,984 imgs) + 4-fold bagged `fcn19_b00`
                  Spatial OCF Synthesizer + verified Bank-vs-Synth Gate -> `prod_v7/t3_day6_v7/preds_task3.npz`.
                  Leaves `prod_v1/`, `prod_v5/`, `prod_v6/v6_1_fixed/`, and `best_tasks/` 100% untouched!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.score import score as official_ocf_score

from exp_r6_track1_t2_upgrades import PROD_V6_DIR
from exp_r6_track1a_mg25_au_sweep import GRID_49_3PX
from exp_r6_track3a_dwhite_gated import WhitenedSwiGLUDecoder, score_dwhite_models
from exp_r7_fk1a_t3_mg49_and_rankr import FK1_DIR
from exp_r7_fk2_spatial_ocf_synth import (
    FK2_DIR,
    SpatialGlyphBasis,
    SpatialOCFSynthesizer,
    eval_official_ocf_and_swapguard,
    synthesize_and_score_gate,
)
from neural_decoder import NeuralVisualContrastiveNet, load_mouse_fine_train
from prod_common import (
    apply_eb_weights,
    fit_global_temp_nll,
    fit_sinkhorn_temp_nll,
    fuse_calibrated_lls,
    load_scorer,
    load_test_fine_blocks,
    preprocess_train_and_test_same_session,
)
from prod_task3_v5 import fit_pooled_krr_v5_t3_scorer
from prod_task3_v5_p1 import (
    load_spec_cluster_bank,
    predict_stn_grid,
    score_grid_microgaze_gpu,
)
from prod_task3_v6 import (
    CNN_T3_V6_SPECS,
    W_V6_T3,
    _ckpath,
    _vdir,
    compute_krr_t3_ptgain_oof,
    predict_v6_grid,
)
from prod_train_v6 import project_dwhite_features
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_mouse_train_tensors,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
    zscore_session,
)
from stn_v5 import (
    PROD_V5_DIR,
    DifferentiableGabor,
    extract_v1_pyramid_features_warped,
    load_v5_pyramid_checkpoint,
    load_v5_v1_checkpoint,
    predict_shift_aligned_krr_loo,
    score_contrastive_block_warped,
    wait_for_free_vram,
)
from v6_cross_mouse import DifferentiableGaborDoG, load_v6_crossmouse_ckpt

T3_V7_DIR = Path("/data/siclink/work/prod_v7/t3_day6_v7")


def load_mg49_t3_oof_posteriors_and_temps(raw_1ch, ref_stats, cfg_key: str = "mg49_t065_p15", device: str = "cuda:0") -> Tuple[Dict[Tuple[str, int], np.ndarray], dict]:
    """Reconstruct exact strictly-nested-LOFO `MG49` 10-view Task 3 posteriors from cached `t3_mg49_oof_cache`."""
    all_chars = np.arange(N_CHARS_TRAIN)
    keys = [k for k, w in W_V6_T3.items() if w > 0]
    ws = [W_V6_T3[k] for k in keys]
    post_map = {}
    oof_temps_out = {}

    for mouse in ("mice1", "mice2"):
        mult = 0.85 if mouse == "mice1" else 0.95
        cdir_mg49 = FK1_DIR / "t3_mg49_oof_cache" / mouse
        oof_lls, oof_ts = {}, {}
        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            with np.load(cdir_mg49 / f"{vk}_mg49_multi.npz", allow_pickle=False) as z:
                oof_lls[vk] = [z[f"{cfg_key}_s{s+1}"].astype(np.float32) for s in range(4)]
            oof_ts[vk] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls[vk]]

        oof_lls["KRR_v5"] = compute_krr_t3_ptgain_oof(mouse, raw_1ch, ref_stats, device=device)
        oof_ts["KRR_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["KRR_v5"]]
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        oof_lls["C_v5"] = [np.load(c_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["C_v5"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["C_v5"]]
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        oof_lls["D_white_gated_v6"] = [np.load(dw_dir / f"oof_T3_s{s+1}.npy") for s in range(4)]
        oof_ts["D_white_gated_v6"] = [fit_global_temp_nll(ll, all_chars, device=device) for ll in oof_lls["D_white_gated_v6"]]

        fused_s, ts_s = [], []
        for s in range(4):
            cal_ss = [cs for cs in range(4) if cs != s]
            t_cal_v = [float(np.mean([oof_ts[k][cs] for cs in cal_ss])) for k in keys]
            ll_f = fuse_calibrated_lls([oof_lls[k][s] for k in keys], ws, t_cal_v)
            fused_s.append(ll_f)
            ts_s.append(fit_sinkhorn_temp_nll(ll_f, all_chars, n_iters=40, device=device))

        for val_s in range(4):
            cal_ss = [cs for cs in range(4) if cs != val_s]
            t_sink_cv = float(np.mean([ts_s[cs] for cs in cal_ss]))
            post_map[(mouse, val_s)] = sinkhorn_log(fused_s[val_s], temp=t_sink_cv * mult, n_iters=50, device=device).astype(np.float32)

        oof_temps_out[mouse] = {
            "per_view_t": {k: float(np.mean(oof_ts[k])) for k in keys},
            "t_sink_oof": float(np.mean(ts_s)),
            "t_sink_per_s": [float(x) for x in ts_s],
        }
    return post_map, oof_temps_out


def run_verify(raw_1ch, bin_pics, O_dir, ref_stats, vname: str = "fcn19_b00", device: str = "cuda:0") -> dict:
    t0 = time.time()
    T3_V7_DIR.mkdir(parents=True, exist_ok=True)
    action_u8, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)

    print("=" * 124)
    print(f"TASK 3 V7 STACKED VERIFICATION: MG49(t=0.65,p=0.15) + FK2 `{vname}` (ALL-8 21,984 OOF OFFICIAL `src.ocf.score` + 4-PERM SG)")
    print("=" * 124, flush=True)

    wait_for_free_vram(2.0)
    basis = SpatialGlyphBasis(bin_pics, pad_total=16, max_shift=2, device=device)
    post_map, oof_temps = load_mg49_t3_oof_posteriors_and_temps(raw_1ch, ref_stats, cfg_key="mg49_t065_p15", device=device)
    (T3_V7_DIR / "t3_v7_mg49_oof_temps.json").write_text(json.dumps(oof_temps, indent=2), encoding="utf-8")

    bank_u8_map, bank_eval_map = {}, {}
    synth_u8_map, e_synth_map, e_bank_map, synth_off_map = {}, {}, {}, {}

    for val_s in range(4):
        ck = torch.load(FK2_DIR / f"{vname}_loso_s{val_s+1}.pt", map_location="cpu", weights_only=False)
        model = SpatialOCFSynthesizer(in_ch=ck["in_ch"], hid=ck["hid"]).to(device)
        model.load_state_dict(ck["state_dict"]); model.eval()
        use_amp = (ck["in_ch"] == 19)

        for mouse in ("mice1", "mice2"):
            P_ms = post_map[(mouse, val_s)]
            act_exp = mbr_select(P_ms, O_exp, device=device)
            b_u8 = action_u8[act_exp]
            bank_u8_map[(mouse, val_s)] = b_u8
            ocf_row = O_exp[act_exp, np.arange(N_CHARS_TRAIN)].astype(np.float32)
            ex_null = float(O_exp[act_exp].mean())
            bank_eval_map[(mouse, val_s)] = {"OCF": float(ocf_row.mean()), "ex_null": ex_null, "ex_dSG": float(ocf_row.mean()) - ex_null, "per_row_ocf": ocf_row}

            s_u8, es, eb = synthesize_and_score_gate([model], basis, P_ms, b_u8, use_edge_amp=use_amp, gate_k=64, batch_size=4, device=device)
            ev_s = eval_official_ocf_and_swapguard(s_u8, bin_pics, n_sg_perms=4, seed=7900 + val_s + (0 if mouse == "mice1" else 50), device=device)
            synth_u8_map[(mouse, val_s)] = s_u8
            e_synth_map[(mouse, val_s)] = es
            e_bank_map[(mouse, val_s)] = eb
            synth_off_map[(mouse, val_s)] = ev_s
        del model
        torch.cuda.empty_cache()

    mg49_bank_all8 = float(np.mean([bank_eval_map[(m, s)]["OCF"] for m in ("mice1", "mice2") for s in range(4)]))
    mg49_bank_dsg = float(np.mean([bank_eval_map[(m, s)]["ex_dSG"] for m in ("mice1", "mice2") for s in range(4)]))
    mg49_bank_m1 = float(np.mean([bank_eval_map[("mice1", s)]["OCF"] for s in range(4)]))
    mg49_bank_m2 = float(np.mean([bank_eval_map[("mice2", s)]["OCF"] for s in range(4)]))
    print(f"  [MG49 + Spec435 Bank] ALL-8={mg49_bank_all8:6.3f} (+{mg49_bank_all8-25.327:.3f} vs v6.1) | ex_dSG={mg49_bank_dsg:+6.3f} | m1={mg49_bank_m1:5.2f} m2={mg49_bank_m2:5.2f}", flush=True)

    # Strict Nested-LOFO evaluation of Gate configs: (margin, maxp_cap)
    # Comparing:
    #   (A) Pure margin gate (maxp_cap=1.0, exact FK2 gate)
    #   (B) Joint (margin, maxp_cap in {1.0, 0.12, 0.08, 0.06}) strictly nested-LOFO!
    margins = (0.00, 0.25, 0.50, 0.75, 1.00)
    gate_modes = {
        "margin_only": [(mg, 1.01) for mg in margins],
        "margin_and_maxp": [(mg, cap) for mg in margins for cap in (1.01, 0.12, 0.08, 0.06)],
    }
    summary = {
        "v61_ref_all8": 25.327,
        "v52_live_all8": 25.076,
        "mg49_bank": {"ALL8": mg49_bank_all8, "ex_dSG": mg49_bank_dsg, "m1": mg49_bank_m1, "m2": mg49_bank_m2},
        "gated_modes": {},
    }

    for gname, grid in gate_modes.items():
        n_ocfs, n_nulls, n_sfracs, n_m1, n_m2, chosen = [], [], [], [], [], []
        b_bank = {"<0.05": [], "0.05-0.15": [], "0.15-0.40": [], ">0.40": []}
        b_gate = {"<0.05": [], "0.05-0.15": [], "0.15-0.40": [], ">0.40": []}

        for val_s in range(4):
            cal_ss = [s for s in range(4) if s != val_s]
            best_cfg, best_sc = grid[0], -1e9
            for mg, cap in grid:
                sc_l = []
                for m in ("mice1", "mice2"):
                    for cs in cal_ss:
                        mp = post_map[(m, cs)].max(axis=1)
                        s_u8 = synth_u8_map[(m, cs)]
                        use_s = ((e_synth_map[(m, cs)] - e_bank_map[(m, cs)]) > mg) & (mp < cap) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                        sc_l.append(float(np.where(use_s, synth_off_map[(m, cs)]["per_row_ocf"], bank_eval_map[(m, cs)]["per_row_ocf"]).mean()))
                mc = float(np.mean(sc_l))
                if mc > best_sc:
                    best_sc, best_cfg = mc, (mg, cap)
            chosen.append(list(best_cfg))
            mg_u, cap_u = best_cfg

            for mouse in ("mice1", "mice2"):
                mp = post_map[(mouse, val_s)].max(axis=1)
                s_u8 = synth_u8_map[(mouse, val_s)]
                b_u8 = bank_u8_map[(mouse, val_s)]
                use_s = ((e_synth_map[(mouse, val_s)] - e_bank_map[(mouse, val_s)]) > mg_u) & (mp < cap_u) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                comb_u8 = np.where(use_s[:, None, None], s_u8, b_u8)
                ev_c = eval_official_ocf_and_swapguard(comb_u8, bin_pics, n_sg_perms=4, seed=8900 + val_s + (0 if mouse == "mice1" else 50), device=device)
                n_ocfs.append(ev_c["OCF"]); n_nulls.append(ev_c["OCF_null"]); n_sfracs.append(float(use_s.mean() * 100.0))
                (n_m1 if mouse == "mice1" else n_m2).append(ev_c["OCF"])
                for bnm, lo, hi in (("<0.05", 0.0, 0.05), ("0.05-0.15", 0.05, 0.15), ("0.15-0.40", 0.15, 0.40), (">0.40", 0.40, 1.01)):
                    msk = (mp >= lo) & (mp < hi)
                    if msk.any():
                        b_gate[bnm].append(float(ev_c["per_row_ocf"][msk].mean()))
                        b_bank[bnm].append(float(bank_eval_map[(mouse, val_s)]["per_row_ocf"][msk].mean()))

        all8 = float(np.mean(n_ocfs)); null8 = float(np.mean(n_nulls)); dsg8 = all8 - null8
        summary["gated_modes"][gname] = {
            "ALL8": all8, "delta_vs_v61": all8 - 25.327, "delta_vs_v52": all8 - 25.076, "delta_vs_mg49_bank": all8 - mg49_bank_all8,
            "null": null8, "dSG": dsg8, "dSG_delta_vs_v61": dsg8 - 11.835,
            "m1": float(np.mean(n_m1)), "m2": float(np.mean(n_m2)),
            "synth_pct": float(np.mean(n_sfracs)), "lofo_chosen": chosen,
            "folds_m1": [round(x, 3) for x in n_m1], "folds_m2": [round(x, 3) for x in n_m2],
            "buckets": {k: {"mg49_bank": round(float(np.mean(b_bank[k])), 3), "gated": round(float(np.mean(b_gate[k])), 3)} for k in b_bank if b_bank[k]},
        }
        print(
            f"  [STACKED {gname:16s}] ALL-8={all8:6.3f} (vs v6.1 {all8-25.327:+6.3f}, vs live v5.2 {all8-25.076:+6.3f}) "
            f"| null={null8:5.2f} dSG={dsg8:+6.3f} ({dsg8-11.835:+6.3f} vs v6.1) "
            f"| m1={np.mean(n_m1):5.2f} m2={np.mean(n_m2):5.2f} | synth%={np.mean(n_sfracs):4.1f}% | chosen={chosen}",
            flush=True,
        )
        b_str = " | ".join(f"{k}: {np.mean(b_bank[k]):.2f}->{np.mean(b_gate[k]):.2f} ({np.mean(b_gate[k])-np.mean(b_bank[k]):+.2f})" for k in b_bank if b_bank[k])
        print(f"      [maxP Buckets] {b_str}", flush=True)

    (T3_V7_DIR / "t3_v7_stacked_verify.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 3 V7 STACKED VERIFY COMPLETE in {(time.time()-t0)/60.0:.2f}m! <<<", flush=True)
    return summary


def run_infer(
    raw_1ch,
    bin_pics,
    O_dir,
    g_map,
    fe_dog,
    ref_stats,
    vname: str = "fcn19_b00",
    margin: float = 0.50,
    maxp_cap: float = 1.01,
    ensemble_mode: str = "crisp_select",
    pad_total: int = 24,
    out_dir: Path = T3_V7_DIR,
    device: str = "cuda:0",
):
    t0 = time.time()
    T3_V7_DIR.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_p = T3_V7_DIR / "t3_v7_mg49_oof_temps.json"
    assert oof_p.exists(), f"Missing {oof_p}; run --mode verify first!"
    oof_temps = json.loads(oof_p.read_text(encoding="utf-8"))
    action_u8, O_exp, bank_meta = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)

    # Load 4-fold LOSO SpatialOCFSynthesizer models (strictly crisp_select avoids pixel-avg phase blurring!)
    synth_models = []
    use_amp = True
    for s_i in range(1, 5):
        ck = torch.load(FK2_DIR / f"{vname}_loso_s{s_i}.pt", map_location="cpu", weights_only=False)
        m = SpatialOCFSynthesizer(in_ch=ck["in_ch"], hid=ck["hid"]).to(device)
        m.load_state_dict(ck["state_dict"]); m.eval()
        use_amp = (ck["in_ch"] == 19)
        synth_models.append(m)

    mult_by_mouse = {"mice1": 0.85, "mice2": 0.95}
    task3_v7_u8, task3_bank_u8 = {}, {}
    diag = {
        "vname": vname, "margin": margin, "maxp_cap": maxp_cap,
        "ensemble_mode": ensemble_mode, "pad_total": pad_total,
        "mg_grid": "49_3px", "temp_gaze": 0.65, "prior_gaze": 0.15, "blocks": {},
    }

    # Stage 1: Compute MG49 10-view LLs for all 8 blind test/task3 blocks (or reuse if cached in T3_V7_DIR!)
    ll_ens_map = {}
    sids_by_ms = {}
    for mouse in ("mice1", "mice2"):
        per_view_t = oof_temps[mouse]["per_view_t"]
        t_sink_oof = float(oof_temps[mouse]["t_sink_oof"])
        te_blks_a1 = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="anscombe")
        for s in range(4):
            sids_by_ms[(mouse, s)] = te_blks_a1[s]["sample_ids"]

        cached_ok = all((T3_V7_DIR / f"t3_v7_mg49_ll_ens_{mouse}_s{s+1}.npy").exists() for s in range(4))
        if cached_ok:
            for s in range(4):
                ll_ens_map[(mouse, s)] = np.load(T3_V7_DIR / f"t3_v7_mg49_ll_ens_{mouse}_s{s+1}.npy")
            print(f"  [{mouse}] Loaded cached MG49 test LLs!", flush=True)
            continue

        print(f"\n{'='*110}\nTASK 3 V7 PRODUCTION INFERENCE (MG49 + 4-Fold Bagged FK2 Synth): {mouse.upper()} (T_sink={t_sink_oof:.4f})\n{'='*110}", flush=True)
        a1_v5_full_sh = np.load(PROD_V5_DIR / mouse / "A1_v1pro_rc12_ansc" / "full_shifts.npy")
        c_dir = PROD_V5_DIR / mouse / "C_contrastive_fine24_v5"
        dw_dir = PROD_V6_DIR / mouse / "D_white_gated_v6"
        cmeta = json.loads((c_dir / "done_v5.json").read_text())
        dwmeta = json.loads((dw_dir / "done_v6.json").read_text())

        per_sess_lls = {s: [] for s in range(4)}
        per_sess_ws = {s: [] for s in range(4)}
        per_sess_ts = {s: [] for s in range(4)}
        a1_tr_clean, a1_te_clean, a1_te_4d, a1_raw_bundle = None, None, None, None

        for spec in CNN_T3_V6_SPECS:
            vk = spec["key"]
            vd = _vdir(spec, mouse)
            sc_t3, ex_t3 = load_scorer(vd / "calib_t3.npz")
            W_eb = ex_t3["W_eb"]
            full_sh = np.load(vd / "full_shifts.npy")
            ev_tr_raw, pre_tr_raw, U = load_mouse_train_tensors(mouse, rep_name=spec["rep"], transform=spec["tf"])
            B = ev_tr_raw.shape[-1]; D = U * B
            te_blks = load_mouse_test_blocks(mouse, "task3", rep_name=spec["rep"], transform=spec["tf"])

            Y_tr_c, Y_te_c, Y_te_4d, V_sess = [], [], [], []
            for s in range(4):
                tr_c, te_c = preprocess_train_and_test_same_session(ev_tr_raw[s], pre_tr_raw[s], te_blks[s]["ev"], te_blks[s]["pre"], zscore_test_by_train=True)
                Y_tr_c.append(tr_c); Y_te_4d.append(te_c); Y_te_c.append(te_c[:, 0].reshape(N_CHARS_TRAIN, D))
                V_sess.append(sc_t3.estimate_trial_var_from_block(tr_c.reshape(N_CHARS_TRAIN, 4, D)))
            if vk == "A1_v6_eocf":
                a1_tr_clean, a1_te_clean, a1_te_4d = Y_tr_c, Y_te_c, Y_te_4d
                res_f1 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr_c], axis=0) * np.sqrt(4.0 / 3.0)
                a1_raw_bundle = (ev_tr_raw, pre_tr_raw, res_f1, U, B, D)

            wait_for_free_vram(1.6)
            models, sh_list = [], []
            for sd in range(spec["n_full"]):
                if spec["kind"] == "crossmouse":
                    m, sh_map, _ = load_v6_crossmouse_ckpt(_ckpath(spec, mouse, f"full_seed_{sd}.pt"), device=device)
                    sh = sh_map[mouse]
                elif spec["kind"] == "pyramid":
                    m, sh = load_v5_pyramid_checkpoint(_ckpath(spec, mouse, f"full_seed_{sd}.pt"), device=device)
                else:
                    m, sh = load_v5_v1_checkpoint(_ckpath(spec, mouse, f"full_seed_{sd}.pt"), device=device)
                models.append(m); sh_list.append(sh)

            W_gpu = torch.as_tensor(sc_t3.W, dtype=torch.float32, device=device)
            b_gpu = torch.as_tensor(sc_t3.b, dtype=torch.float32, device=device)
            w0_g = torch.as_tensor(W_eb[:, 0], dtype=torch.float32, device=device)
            w1_g = torch.as_tensor(W_eb[:, 1], dtype=torch.float32, device=device)
            w2_g = torch.as_tensor(W_eb[:, 2], dtype=torch.float32, device=device)

            for s in range(4):
                pms = [(float(sh[s, 0]), float(sh[s, 1])) for sh in sh_list]
                if spec["kind"] == "crossmouse":
                    preds_g_s = predict_v6_grid(models, mouse, pms, GRID_49_3PX, raw_1ch, fe_dog, sess_idx=s, batch_size=256, device=device)
                else:
                    preds_g_s = predict_stn_grid(models, pms, GRID_49_3PX, raw_1ch, g_map[spec["gabor_scales"]], sess_idx=s, is_pyramid=(spec["kind"] == "pyramid"), batch_size=256, device=device)
                same_s = Y_tr_c[s].mean(1).reshape(N_CHARS_TRAIN, D)
                oths = [os for os in range(4) if os != s]
                ds = np.sqrt((full_sh[oths, 0] - full_sh[s, 0]) ** 2 + (full_sh[oths, 1] - full_sh[s, 1]) ** 2)
                wp = np.exp(-0.5 * (ds / 2.5) ** 2); wp /= wp.sum()
                oth_s = sum(wp[k] * Y_tr_c[os].mean(1).reshape(N_CHARS_TRAIN, D) for k, os in enumerate(oths))
                base_w_g = (torch.as_tensor(same_s, dtype=torch.float32, device=device) @ W_gpu) * w1_g[None, :] + (torch.as_tensor(oth_s, dtype=torch.float32, device=device) @ W_gpu) * w2_g[None, :]
                mu_g_w = [
                    (b_gpu[None, :] * ((torch.as_tensor(preds_g_s[si], dtype=torch.float32, device=device) @ W_gpu) * w0_g[None, :] + base_w_g)).cpu().numpy().astype(np.float32)
                    for si in range(len(GRID_49_3PX))
                ]
                ll_s = score_grid_microgaze_gpu(
                    Y_te_c[s], mu_g_w, GRID_49_3PX, sc_t3, V_sess[s],
                    kappa=0.5, gain_sigma=0.20, temp_gaze=0.65, prior_gaze=0.15,
                    device=device, templates_in_w_space=True,
                )
                per_sess_lls[s].append(ll_s); per_sess_ws[s].append(W_V6_T3[vk]); per_sess_ts[s].append(per_view_t[vk])
            del W_gpu, b_gpu, w0_g, w1_g, w2_g
            for m in models:
                del m
            torch.cuda.empty_cache()
            print(f"  [{mouse}] Scored {vk:15s} (MG49 t=0.65 p=0.15, T={per_view_t[vk]:.3f})", flush=True)

        # KRR_v5
        ev_1, pre_1, res_f1, U1, B1, D1 = a1_raw_bundle
        sc_krr, W_eb_krr, W_inv_krr = fit_pooled_krr_v5_t3_scorer(mouse, ev_1, pre_1, res_f1, raw_1ch, ref_stats, device=device)
        Y_s_m1 = [Y.mean(1).reshape(N_CHARS_TRAIN, D1).astype(np.float32) for Y in a1_tr_clean]
        for s in range(4):
            ds_all = np.sqrt((a1_v5_full_sh[:, 0] - a1_v5_full_sh[s, 0]) ** 2 + (a1_v5_full_sh[:, 1] - a1_v5_full_sh[s, 1]) ** 2)
            wp_all = np.exp(-0.5 * (ds_all / 2.5) ** 2); wp_all[s] *= 1.5; wp_all /= wp_all.sum()
            w_u = np.repeat(wp_all[None, :], U1, axis=0).astype(np.float32)
            pred_k = predict_shift_aligned_krr_loo(raw_1ch, Y_s_m1, a1_v5_full_sh, (float(a1_v5_full_sh[s, 0]), float(a1_v5_full_sh[s, 1])), w_u, U1, B1, ref_stats, lam=0.35, device=device)
            oths = [os for os in range(4) if os != s]
            ds_o = np.sqrt((a1_v5_full_sh[oths, 0] - a1_v5_full_sh[s, 0]) ** 2 + (a1_v5_full_sh[oths, 1] - a1_v5_full_sh[s, 1]) ** 2)
            wp_o = np.exp(-0.5 * (ds_o / 2.5) ** 2); wp_o /= wp_o.sum()
            oth_s = sum(wp_o[k] * Y_s_m1[os] for k, os in enumerate(oths))
            Mu_k = apply_eb_weights(sc_krr.W, W_eb_krr, [pred_k, Y_s_m1[s], oth_s], W_inv=W_inv_krr)
            V_sk = sc_krr.estimate_trial_var_from_block(a1_tr_clean[s].reshape(N_CHARS_TRAIN, 4, D1))
            ll_k = sc_krr.score_ll(a1_te_clean[s], Mu_k, V_query=V_sk, n_trials=1.0, kappa=0.5, use_calibration=True, gain_sigma=0.20)
            per_sess_lls[s].append(ll_k); per_sess_ws[s].append(W_V6_T3["KRR_v5"]); per_sess_ts[s].append(per_view_t["KRR_v5"])

        # C_v5 & D_white_gated_v6
        b24_tr, aux_tr, _ = load_mouse_fine_train(mouse)
        te_fine = load_test_fine_blocks(mouse, "task3")
        wait_for_free_vram(1.6)
        c_models = []
        for sd in range(cmeta["n_full"]):
            ck = torch.load(c_dir / f"full_seed_{sd}.pt", map_location="cpu", weights_only=False)
            cm = NeuralVisualContrastiveNet(n_units=ck["n_units"], n_sessions=ck["n_sessions"], emb_dim=ck["emb_dim"], in_ch=ck["in_ch"]).to(device)
            cm.load_state_dict(ck["state_dict"]); cm.eval(); c_models.append(cm)
        dw_models = []
        P_y_dw, P_a_dw = None, None
        for sd in range(int(dwmeta["n_seeds"])):
            d_ck = torch.load(dw_dir / f"full_t3_seed_{sd}.pt", map_location="cpu", weights_only=False)
            if P_y_dw is None:
                P_y_dw, P_a_dw = d_ck["proj_y"], d_ck["proj_a"]
            dm = WhitenedSwiGLUDecoder(d_ck["in_dim"], d_ck["n_sessions"], d_ck["head_mode"], d_ck["vis_in_dim"], emb_dim=d_ck["emb_dim"]).to(device)
            dm.load_state_dict(d_ck["state_dict"]); dm.eval(); dw_models.append(dm)

        for s in range(4):
            _, bmu, bsd = zscore_session(b24_tr[s])
            _, amu, asd = zscore_session(aux_tr[s])
            b_te = ((te_fine[s]["b24"] - bmu) / bsd).astype(np.float32)
            a_te = ((te_fine[s]["aux"] - amu) / asd).astype(np.float32)
            ll_c = score_contrastive_block_warped(c_models, raw_1ch, g_map[2], b_te, a_te, dy=float(a1_v5_full_sh[s, 0]), dx=float(a1_v5_full_sh[s, 1]), sess_idx=s, device=device)
            per_sess_lls[s].append(ll_c); per_sess_ws[s].append(W_V6_T3["C_v5"]); per_sess_ts[s].append(per_view_t["C_v5"])

            V_dw_s, _ = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, float(a1_v5_full_sh[s, 0]), float(a1_v5_full_sh[s, 1]), ref_stats=ref_stats, device=device)
            X_dw_te = project_dwhite_features(a1_te_4d[s], a_te, P_y_dw, P_a_dw)
            ll_dw = score_dwhite_models(dw_models, X_dw_te, sess_idx=s, V_query=V_dw_s, device=device)
            per_sess_lls[s].append(ll_dw); per_sess_ws[s].append(W_V6_T3["D_white_gated_v6"]); per_sess_ts[s].append(per_view_t["D_white_gated_v6"])

        for m in c_models + dw_models:
            del m
        torch.cuda.empty_cache()

        for s in range(4):
            ll_f = fuse_calibrated_lls(per_sess_lls[s], per_sess_ws[s], per_sess_ts[s])
            np.save(T3_V7_DIR / f"t3_v7_mg49_ll_ens_{mouse}_s{s+1}.npy", ll_f.astype(np.float32))
            ll_ens_map[(mouse, s)] = ll_f

    # Stage 2: Apply 4-fold Crisp Best-of-4 SpatialOCFSynthesizer + Verified Bank-vs-Synth Gate!
    wait_for_free_vram(2.2)
    basis = SpatialGlyphBasis(bin_pics, pad_total=pad_total, max_shift=2, device=device)
    for mouse in ("mice1", "mice2"):
        t_sink_oof = float(oof_temps[mouse]["t_sink_oof"])
        mult = mult_by_mouse[mouse]
        for s in range(4):
            ll_f = ll_ens_map[(mouse, s)]
            P_mbr = sinkhorn_log(ll_f, temp=t_sink_oof * mult, n_iters=50, device=device)
            act_exp = mbr_select(P_mbr, O_exp, device=device)
            b_u8 = action_u8[act_exp]
            s_u8, es, eb = synthesize_and_score_gate(
                synth_models, basis, P_mbr, b_u8, use_edge_amp=use_amp,
                gate_k=64, batch_size=4, ensemble_mode=ensemble_mode, device=device,
            )
            mp = P_mbr.max(axis=1)
            use_s = ((es - eb) > float(margin)) & (mp < float(maxp_cap)) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
            comb_u8 = np.where(use_s[:, None, None], s_u8, b_u8)
            for ri, sid in enumerate(sids_by_ms[(mouse, s)]):
                task3_v7_u8[sid] = comb_u8[ri]
                task3_bank_u8[sid] = b_u8[ri]
            n_gt05 = int((mp > 0.5).sum())
            ink = float((comb_u8 >= 128).mean())
            diag["blocks"][f"{mouse}_s{s+1}"] = {
                "mean_maxP": round(float(mp.mean()), 4), "n_gt05": n_gt05,
                "synth_pct": round(float(use_s.mean() * 100.0), 2),
                "proto_bank_pct": round(float(((~use_s) & (act_exp >= N_CHARS_TRAIN)).mean() * 100.0), 2),
                "mean_ink128": round(ink, 4),
            }
            print(f"  [Test {mouse} s{s+1}] >0.5={n_gt05:3d} | synth%={100*use_s.mean():4.1f}% | ink={ink:.4f}", flush=True)

    assert len(task3_v7_u8) == 21984
    ordered_v7 = np.stack([task3_v7_u8[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    ordered_bk = np.stack([task3_bank_u8[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    assert ordered_v7.dtype == np.uint8 and ordered_v7.shape == (21984, 64, 64)
    assert int((ordered_v7.max(axis=(1, 2)) == 0).sum()) == 0
    assert int((ordered_v7.min(axis=(1, 2)) == 255).sum()) == 0
    mean_ink = float((ordered_v7 >= 128).mean())
    assert 0.08 < mean_ink < 0.40
    np.savez_compressed(out_dir / "preds_task3.npz", images=ordered_v7)
    np.savez_compressed(out_dir / "preds_task3_mg49_spec435_bank.npz", images=ordered_bk)
    (out_dir / "task3_v7_infer_diag.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(f"\n>>> TASK 3 V7 (MG49 + FK2 {ensemble_mode}) INFER COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_dir / 'preds_task3.npz'} (ink={mean_ink:.4f}) <<<", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "infer"], required=True)
    ap.add_argument("--vname", type=str, default="fcn19_b00")
    ap.add_argument("--margin", type=float, default=0.50)
    ap.add_argument("--maxp-cap", type=float, default=1.01)
    ap.add_argument("--ensemble-mode", choices=["crisp_select", "pixel_avg"], default="crisp_select")
    ap.add_argument("--pad-total", type=int, default=24)
    ap.add_argument("--out-dir", type=str, default=str(T3_V7_DIR))
    args = ap.parse_args()
    device = "cuda:0"

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    if args.mode == "verify":
        run_verify(raw_1ch, bin_pics, O_dir, ref_stats, vname=args.vname, device=device)
    else:
        g_map = {1: DifferentiableGabor(1).to(device), 2: DifferentiableGabor(2).to(device)}
        fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
        run_infer(
            raw_1ch, bin_pics, O_dir, g_map, fe_dog, ref_stats,
            vname=args.vname, margin=args.margin, maxp_cap=args.maxp_cap,
            ensemble_mode=args.ensemble_mode, pad_total=args.pad_total,
            out_dir=Path(args.out_dir), device=device,
        )


if __name__ == "__main__":
    main()
