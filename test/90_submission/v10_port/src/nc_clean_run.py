"""Clean-room independent NeuroCLIP training + zero-shot microgaze inference + strict LOSO CV.

Recipe follows AlexBingo's open-source Apache-2.0 NeuroCLIP family (exp_r9_neuroclip_poc.py,
exp_r10_neuroclip_v2_poc.py, prod_train_v10.py), trained independently from official spikes only:
- anscombe family: NeuroCLIPNet on Anscombe rc12 dual-channel (raw + unit-whitened) features.
- pow75 family: NeuroCLIPPow75Net on pow75 rc12 dual-channel features.
- Pure zero-shot inference (sess_idx=None) with MG49 marginalization for Task 2 (cross-day session5).
- T3 calibration on rep 0..2 with sess_idx=s microgaze inference on held-out rep 3 (CV) and test session s.
- Zero-leakage LOFO temperature scaling (fit T on other folds only) and exact official OCF scoring via SQLite cache.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from siclink_core import load_mouse_train_tensors, load_mouse_test_blocks, load_train_pictures, sinkhorn_log, zscore_session
from neural_decoder import load_mouse_fine_train
from prod_common import (
    load_test_fine_blocks,
    preprocess_train_and_test_cross_day,
    preprocess_train_and_test_same_session,
    fit_global_temp_nll,
)
from exp_r9_neuroclip_poc import NeuroCLIPNet, fit_unit_spatial_whitener, make_dual_channel_neural
from exp_r10_neuroclip_v2_poc import NeuroCLIPPow75Net, train_neuroclip_generic, score_neuroclip_microgaze_multi_gpu
from v6_cross_mouse import DifferentiableGaborDoG
from pair_ocf import score_pairs_exact, score_many

OUT_ROOT = Path(r"D:\data\siclink\work\nc_clean")
A1_ROOT = Path(r"D:\data\siclink\work\lean_run\A1")
O_PROXY_PATH = Path(r"D:\data\siclink\work\cache\ocf_fast_proxy_2748.npy")

MG_CFGS = [
    ("mg49_t05", "mg49", 0.5, 0.15, "per_rep"),
    ("mg49_t10", "mg49", 1.0, 0.15, "per_rep"),
]


def build_net(family: str, U: int, B: int, S: int, in_ch_vis: int):
    cls = NeuroCLIPPow75Net if family == "pow75" else NeuroCLIPNet
    return cls(U, B, S, in_ch_vis=in_ch_vis)


def load_or_train(model_factory, tag: str, ckpt_path: Path, raw_1ch, fe_dog, X_tr, Aux_tr, sh_tr, O_dir,
                  epochs: int, seed: int) -> torch.nn.Module:
    device = "cuda:0"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = model_factory().to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        print(f"  [cache] {ckpt_path.name}", flush=True)
        return m
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = model_factory()
    m = train_neuroclip_generic(m, raw_1ch, fe_dog, X_tr, Aux_tr, sh_tr, O_dir,
                                epochs=epochs, batch_size=256, lr=2.0e-3, seed=seed, device=device)
    torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}}, ckpt_path)
    print(f"  [trained] {ckpt_path.name} in {time.time() - t0:.1f}s", flush=True)
    m.eval()
    return m


@torch.inference_mode()
def quick_shift_search(models, raw_1ch, fe_dog, X_q, Aux_q, max_shift: int = 6) -> tuple[float, float]:
    """Label-free day-shift search maximizing mean top-1 cosine LL (coarse step-2 then fine step-1)."""
    device = "cuda:0"
    from stn_v5 import warp_raw_bicubic
    m = models[0]
    m.eval()
    X_q_t = torch.as_tensor(X_q, dtype=torch.float32, device=device)
    Aux_q_t = torch.as_tensor(Aux_q, dtype=torch.float32, device=device)
    N = X_q_t.shape[0]
    zn_sum = torch.zeros((N, m.emb_dim), dtype=torch.float32, device=device)
    for r in range(X_q_t.shape[1]):
        for st in range(0, N, 512):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                zn_b = m.encode_neural(X_q_t[st:st + 512, r], Aux_q_t[st:st + 512, r], sess_idx=None)
            zn_sum[st:st + 512] += zn_b.float() / float(X_q_t.shape[1])
    zn = torch.nn.functional.normalize(zn_sum, dim=-1)
    raw_t = torch.as_tensor(raw_1ch, dtype=torch.float32, device=device)

    def eval_grid(dys, dxs):
        best_s, best_sh = -1e9, (0.0, 0.0)
        for dy in dys:
            for dx in dxs:
                zv_sum = torch.zeros((len(raw_1ch), m.emb_dim), dtype=torch.float32, device=device)
                dy_t = torch.tensor(float(dy), device=device)
                dx_t = torch.tensor(float(dx), device=device)
                for st in range(0, len(raw_1ch), 512):
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        xb = fe_dog(warp_raw_bicubic(raw_t[st:st + 512], dy_t, dx_t))
                        zv_sum[st:st + 512] += m.encode_visual(xb).float()
                zv = torch.nn.functional.normalize(zv_sum, dim=-1)
                ll = zn @ zv.T
                s = float(ll.max(dim=1).values.mean().item())
                if s > best_s:
                    best_s, best_sh = s, (float(dy), float(dx))
        return best_s, best_sh

    _, best_coarse = eval_grid(range(-max_shift, max_shift + 1, 2), range(-max_shift, max_shift + 1, 2))
    dy0, dx0 = int(best_coarse[0]), int(best_coarse[1])
    _, best_sh = eval_grid(range(dy0 - 1, dy0 + 2), range(dx0 - 1, dx0 + 2))
    return best_sh


def get_a1_shift(mouse: str, val_s: int | None) -> tuple[float, float] | None:
    """Return A1's label-free estimated shift (possibly (0.0, 0.0)), or None if file/field missing."""
    if val_s is None:
        bt = A1_ROOT / mouse / "blind_t2.npz"
        if bt.exists():
            with np.load(bt) as d:
                if "dy5" in d.files and "dx5" in d.files:
                    return float(d["dy5"]), float(d["dx5"])
    else:
        fc = A1_ROOT / mouse / f"fold_t2_s{val_s + 1}_cache.npz"
        if fc.exists():
            with np.load(fc) as z:
                if "dy_v" in z.files and "dx_v" in z.files:
                    return float(z["dy_v"]), float(z["dx_v"])
    return None


def eval_cv_ll_batch(ll_sets: list[tuple[str, list[np.ndarray]]], tag_prefix: str) -> dict:
    """Strict CV for multiple LL configs, scoring all (config, mode) predictions in ONE score_many batch."""
    modes = ("argmax", "sk_t0.7", "sk_t1.0", "sk_t1.5", "sk_t2.0")
    meta = []
    pair_batch = []
    out = {}
    for key, ll_list in ll_sets:
        n_folds = len(ll_list)
        all_chars = np.arange(ll_list[0].shape[1])
        ts_self = [float(fit_global_temp_nll(ll, all_chars, device="cuda")) for ll in ll_list]
        if n_folds >= 2:
            ts_lofo = [float(np.mean([ts_self[j] for j in range(n_folds) if j != i])) for i in range(n_folds)]
        else:
            ts_lofo = ts_self
        out[key] = {"T_lofo": [round(t, 4) for t in ts_lofo], "T_self_mean": round(float(np.mean(ts_self)), 4)}
        for mode in modes:
            ps = []
            for ll, t in zip(ll_list, ts_lofo):
                z = ll / max(t, 1e-6)
                if mode == "argmax":
                    ps.append(z.argmax(1))
                else:
                    tau = float(mode.split("_t")[1])
                    ps.append(sinkhorn_log(z, temp=tau, n_iters=40).argmax(1))
            pred = np.concatenate(ps, 0)
            gt = np.tile(all_chars, n_folds)
            pair_batch.append((pred, gt))
            meta.append((key, mode))
    scores = score_many(pair_batch)
    for (key, mode), s in zip(meta, scores):
        out[key][mode] = round(float(s.mean()), 4)
    for key, _ in ll_sets:
        print(f"  [CV {tag_prefix} {key}] {out[key]}", flush=True)
    return out


def run_family(family: str, mice: list[str], tasks: list[str], n_loso_seeds: int, n_full_seeds: int, epochs: int):
    device = "cuda:0"
    pics_u8, _ = load_train_pictures()
    raw_1ch = (pics_u8.astype(np.float32) / 255.0)[:, None, :, :]
    O_dir = np.load(O_PROXY_PATH).astype(np.float32)
    fe_dog = DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(device).eval()
    N = len(raw_1ch)
    seed_off = 20000 if family == "pow75" else 10000
    summary = {"family": family, "t2": {}, "t3": {}}
    out_fam = OUT_ROOT / family
    out_fam.mkdir(parents=True, exist_ok=True)

    for mouse in mice:
        print(f"\n================ NeuroCLIP {family} / {mouse} ================", flush=True)
        mdir = out_fam / mouse
        mdir.mkdir(parents=True, exist_ok=True)
        ev_r, pre_r, U = load_mouse_train_tensors(mouse, rep_name="rc12", transform=family)
        ev_r = np.asarray(ev_r, dtype=np.float32)
        pre_r = np.asarray(pre_r, dtype=np.float32)
        B = ev_r.shape[-1]
        _, aux_raw, _ = load_mouse_fine_train(mouse)
        aux_z = [zscore_session(aux_raw[s])[0] for s in range(4)]

        if "T2" in tasks:
            # ---- LOSO folds s3 (val_s=2), s4 (val_s=3) ----
            oof_lls_t05, oof_lls_t10, oof_lls_tta = [], [], []
            for val_s in (2, 3):
                tr_ss = [s for s in range(4) if s != val_s]
                Y_tr, Y_val = preprocess_train_and_test_cross_day(
                    [ev_r[s] for s in tr_ss], [pre_r[s] for s in tr_ss], ev_r[val_s], pre_r[val_s]
                )
                Y_tr = [np.asarray(y, dtype=np.float32) for y in Y_tr]
                Y_val = np.asarray(Y_val, dtype=np.float32)
                W_u = fit_unit_spatial_whitener(Y_tr, alpha=0.45)
                X_tr = [make_dual_channel_neural(y, W_u) for y in Y_tr]
                X_val = make_dual_channel_neural(Y_val, W_u)
                Aux_tr = [aux_z[s] for s in tr_ss]
                Aux_val = aux_z[val_s]
                ck_a1 = torch.load(A1_ROOT / mouse / f"t2_loso_seed_0_s{val_s + 1}.pt", map_location="cpu", weights_only=False)
                tr_sh = np.asarray(ck_a1["sh"], dtype=np.float32)  # (3, 2)

                ms = []
                for sd in range(n_loso_seeds):
                    mf = lambda U=U, B=B, sd=sd: build_net(family, U, B, 3, fe_dog.out_ch)
                    mc = load_or_train(mf, f"t2_loso_s{val_s+1}_sd{sd}", mdir / f"t2_loso_s{val_s+1}_sd{sd}.pt",
                                       raw_1ch, fe_dog, X_tr, Aux_tr, tr_sh, O_dir, epochs,
                                       seed=seed_off + val_s * 50 + sd * 13 + (0 if mouse == "mice1" else 500))
                    ms.append(mc)

                val_sh = get_a1_shift(mouse, val_s)
                if val_sh is None:
                    val_sh = quick_shift_search(ms[:1], raw_1ch, fe_dog, X_val, Aux_val)
                print(f"  [T2 LOSO s{val_s+1}] val_sh={val_sh}", flush=True)
                d_r = score_neuroclip_microgaze_multi_gpu(ms, raw_1ch, fe_dog, X_val, Aux_val, val_sh[0], val_sh[1],
                                                         sess_idx=None, mg_configs=MG_CFGS, device=device)
                np.savez(mdir / f"oof_T2_s{val_s+1}_nc.npz", ll_t05=d_r["mg49_t05"].astype(np.float32),
                         ll_t10=d_r["mg49_t10"].astype(np.float32), ll_tta9=d_r["tta9"].astype(np.float32))
                oof_lls_t05.append(d_r["mg49_t05"])
                oof_lls_t10.append(d_r["mg49_t10"])
                oof_lls_tta.append(d_r["tta9"])
                for mc in ms:
                    mc.cpu()
                torch.cuda.empty_cache()

            summary["t2"][mouse] = eval_cv_ll_batch(
                [("mg49_t05", oof_lls_t05), ("mg49_t10", oof_lls_t10), ("tta9", oof_lls_tta)],
                f"{family}_{mouse}",
            )

            # ---- Full-fit models (4 sessions, 4 reps) for blind session5 ----
            Y_full = [preprocess_train_and_test_same_session(ev_r[s], pre_r[s], ev_r[s, :1], pre_r[s, :1])[0].astype(np.float32) for s in range(4)]
            W_u_full = fit_unit_spatial_whitener(Y_full, alpha=0.45)
            np.save(mdir / "W_u_full.npy", W_u_full)
            X_full = [make_dual_channel_neural(y, W_u_full) for y in Y_full]
            ck_full_a1 = torch.load(A1_ROOT / mouse / "full_seed_0.pt", map_location="cpu", weights_only=False)
            sh_full = np.asarray(ck_full_a1["sh"], dtype=np.float32)

            ms_full = []
            for sd in range(n_full_seeds):
                mf = lambda U=U, B=B, sd=sd: build_net(family, U, B, 4, fe_dog.out_ch)
                mc = load_or_train(mf, f"full_sd{sd}", mdir / f"full_sd{sd}.pt",
                                   raw_1ch, fe_dog, X_full, aux_z, sh_full, O_dir, epochs,
                                   seed=seed_off + 2000 + sd * 29 + (0 if mouse == "mice1" else 500))
                ms_full.append(mc)

            te5 = load_mouse_test_blocks(mouse, "task2", rep_name="rc12", transform=family)[0]
            s5_fine = load_test_fine_blocks(mouse, "task2")[0]
            _, Y_te5 = preprocess_train_and_test_cross_day([ev_r[s] for s in range(4)], [pre_r[s] for s in range(4)], te5["ev"], te5["pre"])
            Y_te5 = np.asarray(Y_te5, dtype=np.float32)
            X_te5 = make_dual_channel_neural(Y_te5, W_u_full)
            aux5_z = zscore_session(s5_fine["aux"])[0]
            sh5 = get_a1_shift(mouse, None)
            if sh5 is None:
                sh5 = quick_shift_search(ms_full[:1], raw_1ch, fe_dog, X_te5, aux5_z)
            print(f"  [blind T2] sh5={sh5}", flush=True)
            d5 = score_neuroclip_microgaze_multi_gpu(ms_full, raw_1ch, fe_dog, X_te5, aux5_z, sh5[0], sh5[1],
                                                     sess_idx=None, mg_configs=MG_CFGS, device=device)
            sids5 = np.array([str(s) for s in te5["sample_ids"]])
            np.savez(mdir / "blind_T2_nc.npz", ll_t05=d5["mg49_t05"].astype(np.float32),
                     ll_t10=d5["mg49_t10"].astype(np.float32), ll_tta9=d5["tta9"].astype(np.float32), sample_ids=sids5)
            for mc in ms_full:
                mc.cpu()
            torch.cuda.empty_cache()

        if "T3" in tasks:
            # ---- T3 strict rep 0..2 -> rep 3 OOF + blind test T3 ----
            Y_tr_3, Y_val_3, Aux_tr_3, Aux_val_3 = [], [], [], []
            for s in range(4):
                yt, yv = preprocess_train_and_test_same_session(ev_r[s, :, :3], pre_r[s, :, :3], ev_r[s, :, 3:4], pre_r[s, :, 3:4])
                Y_tr_3.append(np.asarray(yt, dtype=np.float32))
                Y_val_3.append(np.asarray(yv, dtype=np.float32))
                at, _, _ = zscore_session(aux_raw[s, :, :3], ref=aux_raw[s, :, :3])
                av, _, _ = zscore_session(aux_raw[s, :, 3:4], ref=aux_raw[s, :, :3])
                Aux_tr_3.append(at)
                Aux_val_3.append(av)
            W_u_3 = fit_unit_spatial_whitener(Y_tr_3, alpha=0.45)
            np.save(mdir / "W_u_3.npy", W_u_3)
            X_tr_3 = [make_dual_channel_neural(y, W_u_3) for y in Y_tr_3]
            X_val_3 = [make_dual_channel_neural(y, W_u_3) for y in Y_val_3]
            ck_t3_a1 = torch.load(A1_ROOT / mouse / "t3_cal_seed_0.pt", map_location="cpu", weights_only=False)
            sh_t3 = np.asarray(ck_t3_a1["sh"], dtype=np.float32)

            ms3 = []
            for sd in range(n_loso_seeds):
                mf = lambda U=U, B=B: build_net(family, U, B, 4, fe_dog.out_ch)
                mc = load_or_train(mf, f"t3_cal_sd{sd}", mdir / f"t3_cal_sd{sd}.pt",
                                   raw_1ch, fe_dog, X_tr_3, Aux_tr_3, sh_t3, O_dir, epochs,
                                   seed=seed_off + 3000 + sd * 31 + (0 if mouse == "mice1" else 500))
                ms3.append(mc)

            lls3_t05, lls3_t10, lls3_tta = [], [], []
            for s in range(4):
                d3 = score_neuroclip_microgaze_multi_gpu(ms3, raw_1ch, fe_dog, X_val_3[s], Aux_val_3[s],
                                                        float(sh_t3[s, 0]), float(sh_t3[s, 1]), sess_idx=s, mg_configs=MG_CFGS, device=device)
                np.savez(mdir / f"oof_T3_s{s+1}_nc.npz", ll_t05=d3["mg49_t05"].astype(np.float32),
                         ll_t10=d3["mg49_t10"].astype(np.float32), ll_tta9=d3["tta9"].astype(np.float32))
                lls3_t05.append(d3["mg49_t05"])
                lls3_t10.append(d3["mg49_t10"])
                lls3_tta.append(d3["tta9"])
            summary["t3"][mouse] = eval_cv_ll_batch(
                [("mg49_t05", lls3_t05), ("mg49_t10", lls3_t10), ("tta9", lls3_tta)],
                f"{family}_{mouse} T3",
            )

            # Blind T3 using ms3 (trained strictly on train reps 0..2, never touching test trials)
            te3_blocks = load_mouse_test_blocks(mouse, "task3", rep_name="rc12", transform=family)
            te3_fine = load_test_fine_blocks(mouse, "task3")
            for s in range(4):
                te_ev = te3_blocks[s]["ev"]
                te_pre = te3_blocks[s]["pre"]
                _, te1 = preprocess_train_and_test_same_session(ev_r[s], pre_r[s], te_ev, te_pre)
                X_q = make_dual_channel_neural(np.asarray(te1, dtype=np.float32), W_u_3)
                aux_q, _, _ = zscore_session(te3_fine[s]["aux"], ref=aux_raw[s, :, :3])
                d3b = score_neuroclip_microgaze_multi_gpu(ms3, raw_1ch, fe_dog, X_q, aux_q,
                                                         float(sh_t3[s, 0]), float(sh_t3[s, 1]), sess_idx=s, mg_configs=MG_CFGS, device=device)
                np.savez(mdir / f"blind_T3_s{s+1}_nc.npz", ll_t05=d3b["mg49_t05"].astype(np.float32),
                         ll_t10=d3b["mg49_t10"].astype(np.float32), ll_tta9=d3b["tta9"].astype(np.float32),
                         sample_ids=np.array(te3_blocks[s]["sample_ids"]))
            for mc in ms3:
                mc.cpu()
            torch.cuda.empty_cache()

        (out_fam / f"summary_{mouse}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_fam / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> NeuroCLIP {family} ALL DONE <<<", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="anscombe", choices=["anscombe", "pow75"])
    ap.add_argument("--mice", nargs="+", default=["mice1", "mice2"])
    ap.add_argument("--tasks", nargs="+", default=["T2"])
    ap.add_argument("--n-loso-seeds", type=int, default=2)
    ap.add_argument("--n-full-seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.22, device=0)
    run_family(args.family, args.mice, args.tasks, args.n_loso_seeds, args.n_full_seeds, args.epochs)
