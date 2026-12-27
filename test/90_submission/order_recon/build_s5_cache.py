"""CPU-only cache prep:
1) Save pool spike features as uncompressed .npy on E: for fast mmap loading (pool_x_fast_{m}_s{s}.npy and tg_tr_{m}_s{s}.npy).
2) Build session5 (T2) 5ms sqrt(c+0.375) spike features s5_x_{m}.npy (10992, U, 50) + group sample_ids s5_sids_{m}.npy.
3) Save T2 calibrated LL ll_s5_{m}.npy (aligned to official session5 sample_ids order, verified row match).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

OUT = Path(r"E:\siclink_work\order_recon")
DATA = Path(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset")


def main():
    t0 = time.time()
    for m in ("mice1", "mice2"):
        for s in (1, 2, 3, 4):
            dst = OUT / f"pool_x_fast_{m}_s{s}.npy"
            if not dst.exists():
                z = np.load(OUT / f"pool_x_{m}_s{s}.npz")
                np.save(dst, z["x"])
                np.save(OUT / f"tg_tr_{m}_s{s}.npy", z["tg_tr"])
            print(f"uncompressed pool {m} s{s} done t={time.time()-t0:.0f}s", flush=True)

        # Session5 (T2)
        dst_s5 = OUT / f"s5_x_{m}.npy"
        zte = np.load(DATA / "test" / "task2" / m / "session5.npz", allow_pickle=False)
        sids = np.array([str(v) for v in zte["sample_ids"]])
        np.save(OUT / f"s5_sids_{m}.npy", sids)
        assert len(sids) == 2748 and np.all(np.diff(zte["group_ptr"]) == 4)
        if not dst_s5.exists():
            U = np.load(OUT / f"pool_x_{m}_s1.npz")["x"].shape[1]
            tp = zte["trial_ptr"].astype(np.int64)
            sp = zte["spike_samples"].astype(np.int64)
            ui = zte["unit_index"].astype(np.int64)
            n_tr = len(tp) - 1
            assert n_tr == 10992 and int(ui.max()) < U
            tri = np.repeat(np.arange(n_tr, dtype=np.int64), np.diff(tp))
            b = sp // 150
            v = (b >= 0) & (b < 50)
            c = np.bincount((tri[v] * U + ui[v]) * 50 + b[v], minlength=n_tr * U * 50).reshape(n_tr, U, 50).astype(np.float32)
            x = np.sqrt(c + 0.375).astype(np.float32)
            np.save(dst_s5, x)
            print(f"built s5_x {m} shape={x.shape} t={time.time()-t0:.0f}s", flush=True)

        # T2 calibrated LL from prod_v6_blind_full8 (row r corresponds to official sample_ids[r] per prod_task2_v6.py)
        ll_src = np.load(rf"D:\data\siclink\work\prod_v6_blind_full8\t2_v6_ll_ens_{m}.npy")
        # Also verify blind_t2 sample_ids exact match with official sids
        zb = np.load(rf"D:\data\siclink\work\lean_run\A1\{m}\blind_t2.npz")
        b_sids = zb["sample_ids"]
        print(f"{m} blind_t2 sample_ids equal official order: {np.array_equal(b_sids, sids)} (first blind id={b_sids[0]} official={sids[0]})", flush=True)
        np.save(OUT / f"s5_ll_v6_{m}.npy", ll_src.astype(np.float32))
        # Row-standardize? Keep raw LL (solver subtracts row mean)
        print(f"saved s5_ll_v6 {m} std={ll_src.std():.3f}", flush=True)
    print("S5 CACHE PREP DONE", flush=True)


if __name__ == "__main__":
    main()
