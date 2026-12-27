"""Build pooled (train 10992 + T3 2748 = 13740) spike cache on E: and aligned image LL caches.

Pool layout for recording (m, s):
  pool indices 0..10991     -> train rows 0..10991 in original npz order (labels tg_pool[:10992] = target)
  pool indices 10992..13739 -> T3 rows 0..2747 in official T3 npz row order (labels unknown)
Image LL:
  ll_oof_char[m,s]: (2748, 2748) from blend_oof; row c corresponds to train trial at
                    original train row ord_tr[4*c+3] where ord_tr = argsort(target, kind='stable').
  ll_blind_t3[m,s]: (2748, 2748) from blend_blind; row r corresponds to pool row 10992 + r
                    (assert T3 npz sample_ids == t3_boost_lib sids_target order).
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(r"E:\siclink_work\order_recon")
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset")
CACHE = Path(r"D:\data\siclink\work\order_recon")
G = 2748

sys.path.insert(0, r"D:\data\siclink\work")
sys.path.insert(0, r"D:\WORK\siclink")


def load_pooled_spikes(m, s):
    cf = OUT / f"pool_x_{m}_s{s}.npz"
    if cf.exists():
        z = np.load(cf)
        return z["x"], z["tg_tr"]
    ztr = np.load(CACHE / f"counts5ms_{m}_s{s}.npz")
    xtr, tg = ztr["x"], ztr["tg"]
    zte = np.load(DATA / "test" / "task3" / m / f"session{s}.npz", allow_pickle=False)
    tp = zte["trial_ptr"].astype(np.int64)
    sp = zte["spike_samples"].astype(np.int64)
    ui = zte["unit_index"].astype(np.int64)
    n_te = len(tp) - 1
    assert n_te == G
    U = xtr.shape[1]
    assert int(ui.max()) < U, f"{m} s{s} T3 unit max {ui.max()} >= {U}"
    tri = np.repeat(np.arange(n_te, dtype=np.int64), np.diff(tp))
    b = sp // 150
    v = (b >= 0) & (b < 50)
    c = np.bincount((tri[v] * U + ui[v]) * 50 + b[v], minlength=n_te * U * 50).reshape(n_te, U, 50).astype(np.float32)
    xte = np.sqrt(c + 0.375).astype(np.float32)
    x = np.concatenate([xtr, xte], axis=0)
    np.savez(cf, x=x, tg_tr=tg)
    return x, tg


def main():
    subprocess.run(["nvidia-smi", "-lgc", "1200,1200"], capture_output=True)
    t0 = time.time()
    try:
        for m in ("mice1", "mice2"):
            for s in (1, 2, 3, 4):
                x, tg = load_pooled_spikes(m, s)
                print(f"pool {m} s{s}: x={x.shape}, tg={tg.shape}, t={time.time()-t0:.0f}s", flush=True)

        import t3_boost_lib as L
        raw, sids_target = L.load_raw_sources()
        print(f"loaded raw sources t={time.time()-t0:.0f}s", flush=True)
        cal, _ = L.calibrate_sources(raw)
        print(f"calibrated t={time.time()-t0:.0f}s", flush=True)
        spec = json.load(open(r"D:\data\siclink\work\t3_boost_extra\final_spec_v3.json"))

        from src.ocf.score import score as ocf_score
        BIN = ((L.BIN_TR_U8 >= 128).astype(np.float32) / 255.0)
        # Verify official OCF self score ~100
        s_self = ocf_score(BIN[:16] * 1.0, (L.BIN_TR_U8[:16] >= 128).astype(np.int32), device="cuda:0", batch_size=8)
        print("official OCF self check mean:", s_self.mean(), flush=True)

        for m in ("mice1", "mice2"):
            for s in (1, 2, 3, 4):
                z = np.load(DATA / "test" / "task3" / m / f"session{s}.npz", allow_pickle=False)
                sids_npz = [str(v) for v in z["sample_ids"]]
                assert sids_npz == list(sids_target[(m, s)]), f"T3 sids mismatch {m} s{s}"

                ll_oof = L.blend_oof(cal, spec["w"][m], m, s).astype(np.float32)  # (G,G), row c = char c rep3
                ll_b = L.blend_blind(cal, spec["w"][m], m, s).astype(np.float32)  # (G,G), row = T3 npz row
                np.save(OUT / f"ll_oof_char_{m}_s{s}.npy", ll_oof)
                np.save(OUT / f"ll_blind_t3_{m}_s{s}.npy", ll_b)

                _, tg = load_pooled_spikes(m, s)
                ord_tr = np.argsort(tg, kind="stable")
                rep3_rows = ord_tr[4 * np.arange(G) + 3]
                # Verify rep3 correspondence: use raw feature match to ll_oof? Check via linear discriminant on rep3:
                # Simple check: argmax accuracy of ll_oof on hidden rep3 labels = c (GT = arange(G))
                top1 = (ll_oof.argmax(1) == np.arange(G)).mean()
                dec = L.Decoder()
                pred_mbrsk = dec.decode_list([ll_oof], "mbrsk_t0.65")[0]
                sc = ocf_score(BIN[pred_mbrsk], (L.BIN_TR_U8 >= 128).astype(np.int32)[np.arange(G)] if False else (L.BIN_TR_U8[np.arange(G)] >= 128).astype(np.int32), device="cuda:0", batch_size=16)
                pred_t3 = L.blend_blind(cal, spec["w"][m], m, s).argmax(1)
                print(f"{m} s{s}: OOF rep3 argmax acc={top1:.4f}, OOF mbrsk_t0.65 OCF={sc.mean():.4f}, t={time.time()-t0:.0f}s", flush=True)
                del dec
        print("CACHE BUILD DONE", flush=True)
    finally:
        subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


if __name__ == "__main__":
    main()
