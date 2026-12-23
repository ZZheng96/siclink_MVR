"""Round 9 — Track 9.4: Clean Day-8 Task 3 Null-Controlled Audit (`UNet25Rot` `sd1` + `margin` Sweep) (`exp_r9_t3_unet_audit.py`).

1. Trains `sd1` of `UNet25Rot` across all 4 LOSO folds (`unet25_rot_loso_s{1..4}_sd1.pt` saved strictly under
   `/data/siclink/work/prod_v9/t3_unet_sd1/`, leaving `prod_v8/t3_unet/` 100% read-only!).
2. Runs **strict OOF ALL-8 (21,984 rows, unmodified official `src.ocf.score` + 4-perm paired SwapGuard)** comparing:
     - `MG49 + Spec435 Bank` (`25.434`)
     - `UNet25Rot` Crisp Best-of-2 (`sd0 + sd1`)
     - **`UNet25Rot (2sd) + FCN` Crisp Best-of-3** across `margin in {0.00, 0.25, 0.50, 0.75, 1.00}`!
3. Audits blind `test/task3` (21,984 rows) using Crisp Best-of-12 (`8 UNet [4 folds x 2 seeds] + 4 FCN`) across
   `margin in {0.25, 0.50, 0.75}`, verifying **`blind_2k_official_null <= 13.70`** (fixing `day8_t3_v8_unet_crisp8_m025`'s
   `13.801` null inflation!) and peak causal `dSG`, and saves audited predictions strictly under:
     `/data/siclink/work/prod_v9/day8_t3_v9_unet_audited/preds_task3.npz`
   (Does NOT package a Day-8 zip or modify `best_tasks/` or `prod_v8/`!)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.score import score as official_ocf_score

from exp_r7_fk2_spatial_ocf_synth import (
    FK2_DIR,
    SpatialOCFSynthesizer,
    eval_official_ocf_and_swapguard,
)
from exp_r8_t3_unet_spatial_synth import (
    UNET_DIR,
    RotationAwareSpatialBasis,
    SpatialOCFUNet,
    synthesize_crisp_best_of_k,
    train_spatial_unet,
)
from prod_task3_v5_p1 import load_spec_cluster_bank
from prod_task3_v7_mg49_fk2 import T3_V7_DIR, load_mg49_t3_oof_posteriors_and_temps
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
)
from stn_v5 import extract_v1_pyramid_features_warped, wait_for_free_vram

SD1_DIR = Path("/data/siclink/work/prod_v9/t3_unet_sd1")
AUD_OUT_DIR = Path("/data/siclink/work/prod_v9/day8_t3_v9_unet_audited")


def main():
    t0 = time.time()
    SD1_DIR.mkdir(parents=True, exist_ok=True)
    AUD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wait_for_free_vram(3.0)

    pics_u8, bin_pics = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    _, ref_stats = extract_v1_pyramid_features_warped(raw_1ch, raw_1ch, 0.0, 0.0, ref_stats=None, device=device)
    action_u8, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    basis = RotationAwareSpatialBasis(bin_pics, pad_total=24, max_shift=2, angles=(0, -6, 6, -10, 10), device=device)
    post_map, _ = load_mg49_t3_oof_posteriors_and_temps(raw_1ch, ref_stats, cfg_key="mg49_t065_p15", device=device)

    bank_u8_map, bank_eval_map = {}, {}
    for m in ("mice1", "mice2"):
        for s in range(4):
            P_ms = post_map[(m, s)]
            act = mbr_select(P_ms, O_exp, device=device)
            bank_u8_map[(m, s)] = action_u8[act]
            row_o = O_exp[act, np.arange(N_CHARS_TRAIN)].astype(np.float32)
            ex_n = float(O_exp[act].mean())
            bank_eval_map[(m, s)] = {"OCF": float(row_o.mean()), "ex_null": ex_n, "ex_dSG": float(row_o.mean()) - ex_n, "per_row_ocf": row_o}
    bank_all8 = float(np.mean([bank_eval_map[(m, s)]["OCF"] for m in ("mice1", "mice2") for s in range(4)]))

    print("=" * 124)
    print(f"TRACK 9.4: DAY-8 TASK 3 NULL-CONTROLLED AUDIT (`UNet25Rot` sd1 x 4 LOSO + Crisp Best-of-3 `margin` Sweep + Blind 2k Null <= 13.70)")
    print(f"  [MG49 + Spec435 Bank Ref] ALL-8={bank_all8:6.3f} | v7.0 FCN ref=25.643 (dSG +12.136) | v8 1sd UNet+FCN m=0.25=25.805 (null 13.583, dSG +12.222)")
    print("=" * 124, flush=True)

    # 1) Train sd1 across all 4 LOSO folds (saving strictly to prod_v9/t3_unet_sd1/) and synthesize ALL-8 OOF!
    u2_u8, u2_es, u2_eb = {}, {}, {}
    u2f_u8, u2f_es, u2f_eb = {}, {}, {}

    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        P_tr = [post_map[(m, s)] for m in ("mice1", "mice2") for s in tr_ss]
        B_tr = [bank_u8_map[(m, s)] for m in ("mice1", "mice2") for s in tr_ss]

        # Load read-only sd0 from prod_v8/t3_unet/
        ck0 = torch.load(UNET_DIR / f"unet25_rot_loso_s{val_s+1}_sd0.pt", map_location="cpu", weights_only=False)
        um0 = SpatialOCFUNet(**ck0["cfg"]).to(device)
        um0.load_state_dict(ck0["state_dict"]); um0.eval()

        # Train or load sd1 in prod_v9/t3_unet_sd1/
        ck1_p = SD1_DIR / f"unet25_rot_loso_s{val_s+1}_sd1.pt"
        if ck1_p.exists():
            ck1 = torch.load(ck1_p, map_location="cpu", weights_only=False)
            um1 = SpatialOCFUNet(**ck1["cfg"]).to(device)
            um1.load_state_dict(ck1["state_dict"]); um1.eval()
        else:
            t_f = time.time()
            wait_for_free_vram(3.0)
            um1 = train_spatial_unet(
                basis, P_tr, B_tr, use_rot_loss=True, in_ch=25,
                epochs=20, batch_size=8, grad_accum=2, top_k=64, lr=2.0e-3,
                seed=8300 + val_s * 10 + 1, device=device,
            )
            torch.save({"state_dict": {k: v.cpu() for k, v in um1.state_dict().items()}, "cfg": um1.cfg}, ck1_p)
            print(f"  [Trained UNet25Rot LOSO s{val_s+1} sd1] in {(time.time()-t_f)/60.0:.2f}m -> {ck1_p.name}", flush=True)

        # Load paired read-only FCN LOSO checkpoint from prod_v7/fk2/
        ck_f = torch.load(FK2_DIR / f"fcn19_b00_loso_s{val_s+1}.pt", map_location="cpu", weights_only=False)
        fm = SpatialOCFSynthesizer(in_ch=ck_f["in_ch"], hid=ck_f["hid"]).to(device)
        fm.load_state_dict(ck_f["state_dict"]); fm.eval()

        for m in ("mice1", "mice2"):
            P_ms = post_map[(m, val_s)]; b_u8 = bank_u8_map[(m, val_s)]
            s2, es2, eb2 = synthesize_crisp_best_of_k([um0, um1], [], basis, P_ms, b_u8, use_rot_gate=True, gate_k=64, batch_size=8, device=device)
            u2_u8[(m, val_s)] = s2; u2_es[(m, val_s)] = es2; u2_eb[(m, val_s)] = eb2

            s3, es3, eb3 = synthesize_crisp_best_of_k([um0, um1], [fm], basis, P_ms, b_u8, use_rot_gate=True, gate_k=64, batch_size=8, device=device)
            u2f_u8[(m, val_s)] = s3; u2f_es[(m, val_s)] = es3; u2f_eb[(m, val_s)] = eb3
            print(f"    [OOF Synth s{val_s+1} {m}] Crisp2 mean_dE={(es2-eb2).mean():+.3f} | Crisp3 mean_dE={(es3-eb3).mean():+.3f}", flush=True)

        del um0, um1, fm
        torch.cuda.empty_cache()

    # 2) Full ALL-8 (21,984 rows) Official `src.ocf.score` + 4-Perm Paired SG Margin Sweep!
    print("\n--- FULL ALL-8 (21,984 OOF) OFFICIAL `src.ocf.score` + 4-PERM SG MARGIN SWEEP ---", flush=True)
    margins = (0.00, 0.25, 0.50, 0.75, 1.00)
    summary = {"bank_all8": bank_all8, "v7_fcn_ref": {"ALL8": 25.643, "null": 13.507, "dSG": 12.136}, "oof_sweep": {}, "blind_audit": {}}

    best_c3_m, best_c3_dsg = 0.50, -1e9
    for mode_nm, su_map, es_map, eb_map in (
        ("unet25_2sd_crisp2", u2_u8, u2_es, u2_eb),
        ("unet25_2sd_plus_fcn_crisp3", u2f_u8, u2f_es, u2f_eb),
    ):
        summary["oof_sweep"][mode_nm] = {}
        for mg in margins:
            ocfs, nulls, sfs, m1_l, m2_l = [], [], [], [], []
            for val_s in range(4):
                for m in ("mice1", "mice2"):
                    s_u8 = su_map[(m, val_s)]; b_u8 = bank_u8_map[(m, val_s)]
                    use_s = ((es_map[(m, val_s)] - eb_map[(m, val_s)]) > mg) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
                    comb = np.where(use_s[:, None, None], s_u8, b_u8)
                    ev = eval_official_ocf_and_swapguard(comb, bin_pics, n_sg_perms=4, seed=9400 + val_s + (0 if m == "mice1" else 50), device=device, batch_size=128)
                    ocfs.append(ev["OCF"]); nulls.append(ev["OCF_null"]); sfs.append(float(use_s.mean() * 100.0))
                    (m1_l if m == "mice1" else m2_l).append(ev["OCF"])
            a8 = float(np.mean(ocfs)); n8 = float(np.mean(nulls)); d8 = a8 - n8
            rec = {
                "ALL8": round(a8, 4), "null": round(n8, 4), "dSG": round(d8, 4),
                "d_vs_v7": round(a8 - 25.643, 4), "dSG_vs_v7": round(d8 - 12.136, 4),
                "m1": round(float(np.mean(m1_l)), 3), "m2": round(float(np.mean(m2_l)), 3),
                "folds_m1": [round(x, 2) for x in m1_l], "folds_m2": [round(x, 2) for x in m2_l],
                "synth_pct": round(float(np.mean(sfs)), 2),
            }
            summary["oof_sweep"][mode_nm][f"m{mg:.2f}"] = rec
            print(
                f"  [{mode_nm:26s} m={mg:4.2f}] ALL-8={a8:6.3f} (vs v7 {a8-25.643:+5.3f}) "
                f"| null={n8:6.3f} dSG={d8:+6.3f} (vs v7 {d8-12.136:+5.3f}) "
                f"| m1={np.mean(m1_l):5.2f} m2={np.mean(m2_l):5.2f} | synth%={np.mean(sfs):4.1f}%",
                flush=True,
            )
            if mode_nm == "unet25_2sd_plus_fcn_crisp3" and mg in (0.25, 0.50, 0.75) and d8 > best_c3_dsg:
                best_c3_dsg = d8
                best_c3_m = mg

    # 3) Blind `test/task3` (21,984 imgs) Null-Controlled Audit with Crisp Best-of-12 (`8 UNet + 4 FCN`)!
    print("\n--- BLIND `test/task3` (21,984 imgs) NULL-CONTROLLED AUDIT: CRISP BEST-OF-12 (8 UNet + 4 FCN) ---", flush=True)
    oof_temps = json.loads((T3_V7_DIR / "t3_v7_mg49_oof_temps.json").read_text(encoding="utf-8"))
    unet_all, fcn_all = [], []
    for s in range(4):
        for pth in (UNET_DIR / f"unet25_rot_loso_s{s+1}_sd0.pt", SD1_DIR / f"unet25_rot_loso_s{s+1}_sd1.pt"):
            ck = torch.load(pth, map_location="cpu", weights_only=False)
            um = SpatialOCFUNet(**ck["cfg"]).to(device)
            um.load_state_dict(ck["state_dict"]); um.eval()
            unet_all.append(um)
        ck_f = torch.load(FK2_DIR / f"fcn19_b00_loso_s{s+1}.pt", map_location="cpu", weights_only=False)
        fm = SpatialOCFSynthesizer(in_ch=ck_f["in_ch"], hid=ck_f["hid"]).to(device)
        fm.load_state_dict(ck_f["state_dict"]); fm.eval()
        fcn_all.append(fm)

    mult_by_mouse = {"mice1": 0.85, "mice2": 0.95}
    raw_test_s, raw_test_b, raw_test_de, sid_order = {}, {}, {}, {}
    for mouse in ("mice1", "mice2"):
        te_blks = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="anscombe")
        t_sink_oof = float(oof_temps[mouse]["t_sink_oof"])
        mult = mult_by_mouse[mouse]
        for s in range(4):
            ll_f = np.load(T3_V7_DIR / f"t3_v7_mg49_ll_ens_{mouse}_s{s+1}.npy").astype(np.float32)
            P_mbr = sinkhorn_log(ll_f, temp=t_sink_oof * mult, n_iters=50, device=device)
            act_exp = mbr_select(P_mbr, O_exp, device=device)
            b_u8 = action_u8[act_exp]
            s_u8, es, eb = synthesize_crisp_best_of_k(unet_all, fcn_all, basis, P_mbr, b_u8, use_rot_gate=True, gate_k=64, batch_size=8, device=device)
            key = f"{mouse}_s{s+1}"
            raw_test_s[key] = s_u8
            raw_test_b[key] = b_u8
            raw_test_de[key] = (es - eb).astype(np.float32)
            sid_order[key] = te_blks[s]["sample_ids"]
            print(f"  [Test Crisp-12 {key}] computed 2,748 rows (mean_dE={(es-eb).mean():+.3f})", flush=True)

    for um in unet_all:
        del um
    for fm in fcn_all:
        del fm
    torch.cuda.empty_cache()

    # Sweep margin in {0.25, 0.50, 0.75} on blind 2,000-row official src.ocf.score random-target NULL!
    rng_null = np.random.default_rng(8801)
    idx_2k = rng_null.choice(21984, size=2000, replace=False)
    gt_rand = bin_pics[rng_null.integers(0, N_CHARS_TRAIN, size=2000)]

    chosen_mg, chosen_arr = None, None
    c3_sweep = summary["oof_sweep"]["unet25_2sd_plus_fcn_crisp3"]
    # Rank candidate margins in {0.25, 0.50, 0.75} strictly by OOF causal dSG, then pick highest OOF dSG with blind_2k_null <= 13.70!
    cand_margins = (0.25, 0.50, 0.75, 1.00)
    blind_by_m = {}
    for mg in cand_margins:
        pred_map = {}
        blk_synth = {}
        for key in sorted(raw_test_s.keys()):
            s_u8 = raw_test_s[key]; b_u8 = raw_test_b[key]; dE = raw_test_de[key]
            use_s = (dE > mg) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
            comb = np.where(use_s[:, None, None], s_u8, b_u8)
            blk_synth[key] = round(float(use_s.mean() * 100.0), 2)
            for ri, sid in enumerate(sid_order[key]):
                pred_map[sid] = comb[ri]
        ordered = np.stack([pred_map[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
        assert ordered.dtype == np.uint8 and ordered.shape == (21984, 64, 64)
        assert int((ordered.max(axis=(1, 2)) == 0).sum()) == 0
        assert int((ordered.min(axis=(1, 2)) == 255).sum()) == 0
        ink = float((ordered >= 128).mean())
        n_gray = int((~np.all((ordered == 0) | (ordered == 255), axis=(1, 2))).sum())
        sc_null = float(official_ocf_score(ordered[idx_2k].astype(np.float32) / 255.0, gt_rand, device=device, batch_size=128).mean())
        blind_by_m[f"m{mg:.2f}"] = {
            "margin": mg, "blind_2k_official_null": round(sc_null, 3),
            "passes_null_le_13.70": bool(sc_null <= 13.70),
            "mean_ink128": round(ink, 4), "n_gray": n_gray,
            "mean_synth_pct": round(float(np.mean(list(blk_synth.values()))), 2),
            "blocks_synth_pct": blk_synth,
            "oof_crisp3_ALL8": c3_sweep[f"m{mg:.2f}"]["ALL8"],
            "oof_crisp3_dSG": c3_sweep[f"m{mg:.2f}"]["dSG"],
        }
        print(
            f"  [BLIND Crisp-12 m={mg:4.2f}] blind_2k_null={sc_null:6.3f} (<=13.70: {str(sc_null<=13.70):5s}) "
            f"| ink={ink:.4f} gray={n_gray:5d} synth%={np.mean(list(blk_synth.values())):4.1f}% "
            f"| OOF Crisp3 ALL-8={c3_sweep[f'm{mg:.2f}']['ALL8']:6.3f} dSG={c3_sweep[f'm{mg:.2f}']['dSG']:+6.3f}",
            flush=True,
        )
        # Select highest OOF dSG among margins passing blind_2k_official_null <= 13.70!
        if sc_null <= 13.70:
            if chosen_mg is None or c3_sweep[f"m{mg:.2f}"]["dSG"] > c3_sweep[f"m{chosen_mg:.2f}"]["dSG"]:
                chosen_mg = mg
                chosen_arr = ordered

    if chosen_arr is None:
        # Fallback to strictest margin 1.00 if all exceeded 13.70 (should never happen!)
        chosen_mg = 1.00
        chosen_arr = ordered

    np.savez_compressed(AUD_OUT_DIR / "preds_task3.npz", images=chosen_arr)
    summary["blind_audit"] = blind_by_m
    summary["selected_margin"] = chosen_mg
    summary["selected_stats"] = blind_by_m[f"m{chosen_mg:.2f}"]
    summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    (AUD_OUT_DIR / "r9_t3_unet_audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n>>> TRACK 9.4 DAY-8 TASK 3 AUDIT COMPLETE in {(time.time()-t0)/60.0:.2f}m! "
        f"Selected margin={chosen_mg:.2f} (blind_2k_null={blind_by_m[f'm{chosen_mg:.2f}']['blind_2k_official_null']:.3f}, "
        f"OOF Crisp3 dSG={blind_by_m[f'm{chosen_mg:.2f}']['oof_crisp3_dSG']:+.3f}) -> {AUD_OUT_DIR / 'preds_task3.npz'} <<<",
        flush=True,
    )


if __name__ == "__main__":
    main()
