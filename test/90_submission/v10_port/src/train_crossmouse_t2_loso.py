"""Train the 2x4 joint cross-mouse LOSO T2 checkpoints expected by prod_train_v6.train_crossmouse_v6.

train_crossmouse_v6 only copies loso_t2_s{1..4}_seed_{0,1}.pt from PROD_V6_DIR/track2b_bench/ and never
trains them itself; locally track2b_bench does not exist yet, so we build those checkpoints here using
the exact pack construction, seeds and hyperparameters of exp_r6_track2b_cross_mouse.run_t2_crossmouse
(defaults overridden via CLI for laptop budget: --epochs 50 --batch-size 96).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from exp_r6_track1_t2_upgrades import PROD_V6_DIR
from prod_common import (
    load_o_dir_matrix,
    preprocess_train_and_test_cross_day,
)
from session_adapt import detect_train_sess_unit_mask
from siclink_core import load_mouse_train_tensors, load_train_pictures
from stn_v5 import wait_for_free_vram
from v1_encoder import compute_whitener
from v6_cross_mouse import (
    DifferentiableGaborDoG,
    load_v6_crossmouse_ckpt,
    save_v6_crossmouse_ckpt,
    train_v6_cross_mouse,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lam-aux", type=float, default=50.0)
    args = ap.parse_args()

    device = "cuda:0"
    out_dir = PROD_V6_DIR / "track2b_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_p = out_dir / "done_loso_t2.json"

    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = load_o_dir_matrix()
    fe = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device)
    all_chars = np.arange(len(raw_1ch))
    raw_by_m = {m: load_mouse_train_tensors(m, rep_name="rc12", transform="pow75") for m in ("mice1", "mice2")}

    t0 = time.time()
    for val_s in range(4):
        tr_ss = [s for s in range(4) if s != val_s]
        for sd in range(2):
            ck_p = out_dir / f"loso_t2_s{val_s+1}_seed_{sd}.pt"
            if ck_p.exists():
                print(f"  [SKIP] {ck_p.name} exists", flush=True)
                continue
            packs_f = {}
            for mouse in ("mice1", "mice2"):
                ev_raw, pre_raw, U = raw_by_m[mouse]
                B = ev_raw.shape[-1]; D = U * B
                Y_tr, _ = preprocess_train_and_test_cross_day(
                    [ev_raw[s] for s in tr_ss], [pre_raw[s] for s in tr_ss],
                    ev_raw[val_s], pre_raw[val_s],
                )
                res_2 = np.concatenate([(Y - Y.mean(1, keepdims=True)).reshape(-1, D) for Y in Y_tr], axis=0) * np.sqrt(4.0 / 3.0)
                W_2 = compute_whitener(res_2, alpha=0.60)
                su_2 = detect_train_sess_unit_mask([ev_raw[s] for s in tr_ss], ratio_thresh=4.0)
                init_sh2 = np.load(PROD_V6_DIR.parent / "prod_v5" / mouse / "init_shifts" / f"init_t2_s{val_s+1}.npy")
                packs_f[mouse] = {"Y_list": Y_tr, "W": W_2, "init_shifts": init_sh2, "su_mask": su_2, "U": U, "B": B}

            wait_for_free_vram(1.4)
            tj = time.time()
            mj, shj = train_v6_cross_mouse(
                raw_1ch, packs_f, all_chars, fe, O_dir=O_dir, lam_aux=args.lam_aux, tau_m=6.0,
                epochs=args.epochs, batch_size=args.batch_size, lr=2.5e-3, seed=8400 + val_s * 30 + sd * 11, device=device,
            )
            save_v6_crossmouse_ckpt(ck_p, mj, shj, use_dog=True)
            del mj
            torch.cuda.empty_cache()
            print(f"  [trained] {ck_p.name} in {(time.time()-tj)/60.0:.2f}m | total {(time.time()-t0)/60.0:.1f}m", flush=True)

    done_p.write_text(json.dumps({"n_ckpts": 8, "epochs": args.epochs, "batch_size": args.batch_size, "lam_aux": args.lam_aux, "elapsed_s": time.time() - t0}, indent=2), encoding="utf-8")
    print(f">>> CROSSMOUSE T2 LOSO 8/8 DONE in {(time.time()-t0)/60.0:.2f}m <<<", flush=True)


if __name__ == "__main__":
    main()
