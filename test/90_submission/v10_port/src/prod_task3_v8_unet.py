"""Production v8 Task 3 Multi-Scale Residual UNet Spatial OCF Synthesizer Inference (`prod_task3_v8_unet.py`).

Reuses the verified 10-view `MG49 (+-3px, t=0.65, p=0.15)` blind `test/task3` log-likelihoods & OOF temps
from `/data/siclink/work/prod_v7/t3_day6_v7/` (100% read-only!) and upgrades the spatial OCF
synthesizer from Day-6 `v7.1` `<36k` 3-layer FCN (`25.643`) to Round-8 `269k` Multi-Scale Residual UNet
(`SpatialOCFUNet`, `25ch` Bank+Top1+Top2 pure-spatial inputs, `±6°/±10°` rotation + `±2px` shift-aligned
OCF loss, `ALL-8 = 25.842` 1-seed / `8/8` folds / `+0.452` Char-Disjoint `unseen_340`!) using **Crisp
Best-of-4** selection across all 4 LOSO UNet checkpoints (`unet25_rot_loso_s{1..4}_sd0.pt`) — ZERO pixel
averaging!

Writes strictly to `--out-dir` (default `/data/siclink/work/prod_v8/t3_v8_unet/`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.score import score as official_ocf_score

from exp_r7_fk2_spatial_ocf_synth import FK2_DIR, SpatialOCFSynthesizer
from exp_r8_t3_unet_spatial_synth import (
    UNET_DIR,
    RotationAwareSpatialBasis,
    SpatialOCFUNet,
    synthesize_crisp_best_of_k,
)
from prod_task3_v5_p1 import load_spec_cluster_bank
from prod_task3_v7_mg49_fk2 import T3_V7_DIR
from prod_train_v8 import PROD_V8_DIR
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_mouse_test_blocks,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
)
from stn_v5 import wait_for_free_vram


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=0.25)
    ap.add_argument("--include-fcn", action="store_true")
    ap.add_argument("--out-dir", type=str, default=str(PROD_V8_DIR / "day8_t3_v8_unet_crisp8_m025"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    wait_for_free_vram(2.5)

    pics_u8, bin_pics = load_train_pictures()
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)
    action_u8, O_exp, _ = load_spec_cluster_bank(bin_pics, O_dir, stages=("64", "128", "256"), u_cap=15.8)
    oof_temps = json.loads((T3_V7_DIR / "t3_v7_mg49_oof_temps.json").read_text(encoding="utf-8"))

    unet_models = []
    for s in range(4):
        ck = torch.load(UNET_DIR / f"unet25_rot_loso_s{s+1}_sd0.pt", map_location="cpu", weights_only=False)
        um = SpatialOCFUNet(**ck["cfg"]).to(device)
        um.load_state_dict(ck["state_dict"]); um.eval()
        unet_models.append(um)

    fcn_models = []
    if args.include_fcn:
        for s in range(4):
            ck = torch.load(FK2_DIR / f"fcn19_b00_loso_s{s+1}.pt", map_location="cpu", weights_only=False)
            fm = SpatialOCFSynthesizer(in_ch=ck["in_ch"], hid=ck["hid"]).to(device)
            fm.load_state_dict(ck["state_dict"]); fm.eval()
            fcn_models.append(fm)

    basis = RotationAwareSpatialBasis(bin_pics, pad_total=24, max_shift=2, angles=(0, -6, 6, -10, 10), device=device)
    mult_by_mouse = {"mice1": 0.85, "mice2": 0.95}

    print("=" * 120)
    print(f"TASK 3 V8 PRODUCTION INFER: MG49(10v) + Crisp Best-of-{len(unet_models)} UNet25Rot (+{len(fcn_models)} FCN) | margin={args.margin}")
    print("=" * 120, flush=True)

    task3_v8_u8 = {}
    diag = {"margin": args.margin, "n_unet": len(unet_models), "n_fcn": len(fcn_models), "blocks": {}}

    for mouse in ("mice1", "mice2"):
        te_blks = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform="anscombe")
        t_sink_oof = float(oof_temps[mouse]["t_sink_oof"])
        mult = mult_by_mouse[mouse]
        for s in range(4):
            ll_f = np.load(T3_V7_DIR / f"t3_v7_mg49_ll_ens_{mouse}_s{s+1}.npy").astype(np.float32)
            P_mbr = sinkhorn_log(ll_f, temp=t_sink_oof * mult, n_iters=50, device=device)
            act_exp = mbr_select(P_mbr, O_exp, device=device)
            b_u8 = action_u8[act_exp]
            s_u8, es, eb = synthesize_crisp_best_of_k(
                unet_models, fcn_models, basis, P_mbr, b_u8,
                use_rot_gate=True, gate_k=64, batch_size=8, device=device,
            )
            use_s = ((es - eb) > float(args.margin)) & (s_u8.max(axis=(1, 2)) > 0) & (s_u8.min(axis=(1, 2)) < 255)
            comb_u8 = np.where(use_s[:, None, None], s_u8, b_u8)
            for ri, sid in enumerate(te_blks[s]["sample_ids"]):
                task3_v8_u8[sid] = comb_u8[ri]
            mp = P_mbr.max(axis=1)
            ink = float((comb_u8 >= 128).mean())
            diag["blocks"][f"{mouse}_s{s+1}"] = {
                "mean_maxP": round(float(mp.mean()), 4), "n_gt05": int((mp > 0.5).sum()),
                "synth_pct": round(float(use_s.mean() * 100.0), 2), "mean_ink128": round(ink, 4),
            }
            print(f"  [Test {mouse} s{s+1}] >0.5={(mp>0.5).sum():3d} | synth%={100*use_s.mean():4.1f}% | ink={ink:.4f}", flush=True)

    assert len(task3_v8_u8) == 21984
    ordered = np.stack([task3_v8_u8[f"test_task3_pic{i}"] for i in range(21984)], axis=0)
    assert ordered.dtype == np.uint8 and ordered.shape == (21984, 64, 64)
    assert int((ordered.max(axis=(1, 2)) == 0).sum()) == 0
    assert int((ordered.min(axis=(1, 2)) == 255).sum()) == 0
    mean_ink = float((ordered >= 128).mean())
    assert 0.08 < mean_ink < 0.40
    n_gray = int((~np.all((ordered == 0) | (ordered == 255), axis=(1, 2))).sum())

    # Blind 2,000-row official src.ocf.score random-target NULL sanity check (zero hack inflation check!)
    rng = np.random.default_rng(8801)
    idx_2k = rng.choice(21984, size=2000, replace=False)
    gt_rand = bin_pics[rng.integers(0, N_CHARS_TRAIN, size=2000)]
    sc_null = official_ocf_score(ordered[idx_2k].astype(np.float32) / 255.0, gt_rand, device=device, batch_size=128)
    diag["mean_ink128"] = round(mean_ink, 4)
    diag["n_gray"] = n_gray
    diag["blind_2k_official_null"] = round(float(sc_null.mean()), 3)
    diag["elapsed_sec"] = round(time.time() - t0, 1)

    np.savez_compressed(out_dir / "preds_task3.npz", images=ordered)
    (out_dir / "task3_v8_unet_diag.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(
        f"\n>>> TASK 3 V8 UNET25ROT INFER COMPLETE in {(time.time()-t0)/60.0:.2f}m! "
        f"ink={mean_ink:.4f} gray={n_gray} blind_2k_null={float(sc_null.mean()):.3f} | Saved {out_dir / 'preds_task3.npz'} <<<",
        flush=True,
    )


if __name__ == "__main__":
    main()
