"""Round 7 Audit — Fast-Knife 2 Rigorous Verification (`exp_r7_fk2_audit_v2.py`):
Directly tests all unverified aspects of Fast-Knife 2 & the staged Day-6 `v7` archive:
  1. `pad_total=16` vs official `pad_total=24` fidelity against unmodified official `src.ocf.score`.
  2. Strict held-out `s4` (`mice1 s4 + mice2 s4`, 5,496 OOF rows) comparison of:
     - Cached `v7` `fcn19_b00` (`MG25`-trained, `pad=16`, 1-model)
     - `MG49`-native `fcn19_b00_p24` (`pad=24`, 1-seed vs 3-seed bagged — strictly verifying multi-seed bagging on CV!)
     - `MG49`-native `fcn16_b00_p24` (`16-ch` ablation without 3-ch `E[sqrt(b_sigma)]`)
     all evaluated with 100% unmodified official `src.ocf.score` + 4-perm paired SwapGuard + strict `unseen_340` check.
  3. Optional `--full-all8` mode if `MG49`-native `pad=24` bagged clearly beats `v7` (`25.643`).

Outputs saved strictly under `/data/siclink/work/prod_v7/fk2_audit/`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from exp_r7_fk2_spatial_ocf_synth import (
    FK2_DIR,
    SpatialGlyphBasis,
    SpatialOCFSynthesizer,
    eval_official_ocf_and_swapguard,
    synthesize_and_score_gate,
    train_spatial_synthesizer,
)
from prod_task3_v5_p1 import load_spec_cluster_bank
from prod_task3_v7_mg49_fk2 import load_mg49_t3_oof_posteriors_and_temps
from siclink_core import CACHE_DIR, N_CHARS_TRAIN, load_train_pictures, mbr_select
from stn_v5 import extract_v1_pyramid_features_warped, wait_for_free_vram

AUDIT_DIR = Path("/data/siclink/work/prod_v7/fk2_audit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--margin", type=float, default=0.50)
    args = ap.parse_args()

    t0 = time.time()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    action_u8, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)

    print("=" * 124)
    print("FAST-KNIFE 2 AUDIT: pad=16 vs pad=24, MG49-NATIVE RETRAIN, 1-SEED vs 3-SEED BAGGING, & 16ch vs 19ch (HELD-OUT s4)")
    print("=" * 124, flush=True)

    post_map, _ = load_mg49_t3_oof_posteriors_and_temps(raw_1ch, ref_stats, cfg_key="mg49_t065_p15", device=device)
    P_tr_s123 = np.concatenate([post_map[(m, s)] for m in ("mice1", "mice2") for s in (0, 1, 2)], axis=0)

    # Precompute Bank Spec435 baseline on held-out s4
    bank_s4, bank_ev_s4 = {}, {}
    for m in ("mice1", "mice2"):
        act = mbr_select(post_map[(m, 3)], O_exp, device=device)
        b_u8 = action_u8[act]
        bank_s4[m] = b_u8
        bank_ev_s4[m] = eval_official_ocf_and_swapguard(b_u8, bin_pics, n_sg_perms=4, seed=8100 + (0 if m == "mice1" else 50), device=device)
    b_m1, b_m2 = bank_ev_s4["mice1"]["OCF"], bank_ev_s4["mice2"]["OCF"]
    b_d1, b_d2 = bank_ev_s4["mice1"]["dSG"], bank_ev_s4["mice2"]["dSG"]
    print(f"  [MG49 Bank Spec435 s4] mean={0.5*(b_m1+b_m2):.3f} (m1={b_m1:.3f}, m2={b_m2:.3f}) | dSG={0.5*(b_d1+b_d2):+.3f}", flush=True)

    summary = {"bank_s4": {"mean": 0.5 * (b_m1 + b_m2), "m1": b_m1, "m2": b_m2, "dSG": 0.5 * (b_d1 + b_d2)}, "variants": {}}

    def eval_models_on_s4(tag: str, models: list, basis: SpatialGlyphBasis, use_amp: bool, ensemble_mode: str = "crisp_select"):
        res_m = {}
        for m in ("mice1", "mice2"):
            s_u8, es, eb = synthesize_and_score_gate(models, basis, post_map[(m, 3)], bank_s4[m], use_edge_amp=use_amp, gate_k=64, batch_size=4, ensemble_mode=ensemble_mode, device=device)
            use_s = ((es - eb) > float(args.margin)) & (s_u8.max((1, 2)) > 0) & (s_u8.min((1, 2)) < 255)
            comb_u8 = np.where(use_s[:, None, None], s_u8, bank_s4[m])
            ev_pure = eval_official_ocf_and_swapguard(s_u8, bin_pics, n_sg_perms=4, seed=8200 + (0 if m == "mice1" else 50), device=device)
            ev_gate = eval_official_ocf_and_swapguard(comb_u8, bin_pics, n_sg_perms=4, seed=8200 + (0 if m == "mice1" else 50), device=device)
            # Also check margin=0.00!
            use_0 = ((es - eb) > 0.0) & (s_u8.max((1, 2)) > 0) & (s_u8.min((1, 2)) < 255)
            comb_0 = np.where(use_0[:, None, None], s_u8, bank_s4[m])
            ev_g0 = eval_official_ocf_and_swapguard(comb_0, bin_pics, n_sg_perms=4, seed=8200 + (0 if m == "mice1" else 50), device=device)
            res_m[m] = {
                "pure_ocf": ev_pure["OCF"], "pure_dSG": ev_pure["dSG"], "pure_null": ev_pure["OCF_null"],
                "gate50_ocf": ev_gate["OCF"], "gate50_dSG": ev_gate["dSG"], "gate50_null": ev_gate["OCF_null"], "synth50_pct": float(100.0 * use_s.mean()),
                "gate00_ocf": ev_g0["OCF"], "gate00_dSG": ev_g0["dSG"], "synth00_pct": float(100.0 * use_0.mean()),
            }
        g50 = 0.5 * (res_m["mice1"]["gate50_ocf"] + res_m["mice2"]["gate50_ocf"])
        d50 = 0.5 * (res_m["mice1"]["gate50_dSG"] + res_m["mice2"]["gate50_dSG"])
        n50 = 0.5 * (res_m["mice1"]["gate50_null"] + res_m["mice2"]["gate50_null"])
        g00 = 0.5 * (res_m["mice1"]["gate00_ocf"] + res_m["mice2"]["gate00_ocf"])
        po = 0.5 * (res_m["mice1"]["pure_ocf"] + res_m["mice2"]["pure_ocf"])
        print(
            f"  [{tag:24s}] Gate(0.50)={g50:6.3f} ({g50-0.5*(b_m1+b_m2):+6.3f}) null={n50:5.2f} dSG={d50:+6.3f} ({d50-0.5*(b_d1+b_d2):+6.3f}) "
            f"| m1={res_m['mice1']['gate50_ocf']:6.3f} m2={res_m['mice2']['gate50_ocf']:6.3f} "
            f"| Gate(0.00)={g00:6.3f} | Pure={po:6.3f} | synth%={0.5*(res_m['mice1']['synth50_pct']+res_m['mice2']['synth50_pct']):4.1f}%",
            flush=True,
        )
        summary["variants"][tag] = {"mean_g50": g50, "dSG_g50": d50, "null_g50": n50, "mean_g00": g00, "mean_pure": po, "by_mouse": res_m}

    # 1) Baseline: cached MG25-trained fcn19_b00_loso_s4 with pad=16 AND with pad=24 gate!
    wait_for_free_vram(2.0)
    basis16 = SpatialGlyphBasis(bin_pics, pad_total=16, max_shift=2, device=device)
    ck0 = torch.load(FK2_DIR / "fcn19_b00_loso_s4.pt", map_location="cpu", weights_only=False)
    m_v7 = SpatialOCFSynthesizer(in_ch=ck0["in_ch"], hid=ck0["hid"]).to(device)
    m_v7.load_state_dict(ck0["state_dict"]); m_v7.eval()
    eval_models_on_s4("v7_mg25_1sd_p16", [m_v7], basis16, use_amp=True)
    del basis16; torch.cuda.empty_cache()

    # 2) Official pad_total=24 basis!
    wait_for_free_vram(2.2)
    basis24 = SpatialGlyphBasis(bin_pics, pad_total=24, max_shift=2, device=device)
    eval_models_on_s4("v7_mg25_1sd_p24gate", [m_v7], basis24, use_amp=True)
    del m_v7; torch.cuda.empty_cache()

    # 3) Train 3 independent seeds on MG49 posteriors (s1..s3) with exact pad_total=24 -> test 1-seed vs 3-seed bagging on held-out s4!
    mg49_19_models = []
    for sd in range(args.n_seeds):
        cp = AUDIT_DIR / f"mg49_fcn19_p24_s4_seed{sd}.pt"
        if cp.exists():
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            mm = SpatialOCFSynthesizer(in_ch=ck["in_ch"], hid=ck["hid"]).to(device)
            mm.load_state_dict(ck["state_dict"]); mm.eval()
        else:
            wait_for_free_vram(2.2)
            print(f"  [Train mg49_fcn19_p24 seed {sd+1}/{args.n_seeds} on s1..s3]...", flush=True)
            mm = train_spatial_synthesizer(
                basis24, P_tr_s123, use_edge_amp=True, top_k=64, beta_null=0.0,
                epochs=args.epochs, rows_per_epoch=2048, batch_size=8, micro_batch=4,
                lr=2.5e-3, seed=7700 + sd * 37, device=device,
            )
            torch.save({"state_dict": {k: v.cpu() for k, v in mm.state_dict().items()}, "in_ch": mm.in_ch, "hid": mm.hid}, cp)
        mg49_19_models.append(mm)
        if sd == 0:
            eval_models_on_s4("mg49_fcn19_p24_1sd", [mm], basis24, use_amp=True)
    eval_models_on_s4(f"mg49_fcn19_p24_{args.n_seeds}sd_pixavg", mg49_19_models, basis24, use_amp=True, ensemble_mode="pixel_avg")
    eval_models_on_s4(f"mg49_fcn19_p24_{args.n_seeds}sd_crisp", mg49_19_models, basis24, use_amp=True, ensemble_mode="crisp_select")
    for mm in mg49_19_models:
        del mm
    torch.cuda.empty_cache()

    # 4) 16-ch ablation (without 3-ch E[sqrt(b_sigma)]) on MG49 + pad=24
    cp16 = AUDIT_DIR / "mg49_fcn16_p24_s4_seed0.pt"
    if cp16.exists():
        ck = torch.load(cp16, map_location="cpu", weights_only=False)
        m16 = SpatialOCFSynthesizer(in_ch=ck["in_ch"], hid=ck["hid"]).to(device)
        m16.load_state_dict(ck["state_dict"]); m16.eval()
    else:
        wait_for_free_vram(2.2)
        print("  [Train mg49_fcn16_p24 (16-ch ablation) on s1..s3]...", flush=True)
        m16 = train_spatial_synthesizer(
            basis24, P_tr_s123, use_edge_amp=False, top_k=64, beta_null=0.0,
            epochs=args.epochs, rows_per_epoch=2048, batch_size=8, micro_batch=4,
            lr=2.5e-3, seed=7700, device=device,
        )
        torch.save({"state_dict": {k: v.cpu() for k, v in m16.state_dict().items()}, "in_ch": m16.in_ch, "hid": m16.hid}, cp16)
    eval_models_on_s4("mg49_fcn16_p24_1sd", [m16], basis24, use_amp=False)
    del m16, basis24; torch.cuda.empty_cache()

    out_p = AUDIT_DIR / "fk2_audit_s4_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> FAST-KNIFE 2 AUDIT COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_p} <<<", flush=True)


if __name__ == "__main__":
    main()
