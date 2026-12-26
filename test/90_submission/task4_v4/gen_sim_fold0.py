"""Stage A: Generate and cache fold0 posterior similarity matrices from diverse self-trained models.

Saved matrices are row-standardized cosine similarities (mean 0, std 1 across 18,860 bank glyphs),
shape (550, 18860) float16, in D:/data/siclink/work/t4_v4/sim_fold0/.

Models (all independent, trained from scratch on session6 training trials of tr_idx only):
- Ridge neural -> Phi_v1 on rc12+aux (alpha 1.5, 3, 6) and on b10 (alpha 3)
- Ridge neural -> Phi_ocf on rc12+aux (alpha 1.5, 3, 6)
- InfoNCE single-trial spike encoder -> 512d fixed PCA of Phi_v1, mean over test trials (5 trials)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_t4 import (
    WORK_DIR,
    fit_causal_pre_conditioner,
    apply_causal_pre_conditioner,
    gpu_clock_lock,
    load_pictures,
    load_session6_arrays,
    ocf_per_image,
)
from vis_features import build_v1_features, build_ocf_phi

OUT_DIR = WORK_DIR / "sim_fold0"


def row_std_sim(sim: torch.Tensor) -> np.ndarray:
    s = sim.float()
    s = (s - s.mean(dim=1, keepdim=True)) / (s.std(dim=1, keepdim=True) + 1e-8)
    return s.cpu().numpy().astype(np.float16)


def prep_evoked(arr, keys, tr_idx, te_idx, use_pc=True):
    ev_tr = np.concatenate([arr[k][tr_idx] for k in keys], axis=-1)
    ev_te = np.concatenate([arr[k][te_idx] for k in keys], axis=-1)
    pre_tr, pre_te = arr["tr_pre"][tr_idx], arr["tr_pre"][te_idx]
    mu = ev_tr.mean(axis=(0, 1), keepdims=True)
    sd = np.maximum(ev_tr.std(axis=(0, 1), keepdims=True), 1e-6)
    tr_z = ((ev_tr - mu) / sd).astype(np.float32)
    te_z = ((ev_te - mu) / sd).astype(np.float32)
    if use_pc:
        pmu = pre_tr.mean(axis=(0, 1), keepdims=True)
        psd = np.maximum(pre_tr.std(axis=(0, 1), keepdims=True), 1e-6)
        ptz = ((pre_tr - pmu) / psd).astype(np.float32)
        pez = ((pre_te - pmu) / psd).astype(np.float32)
        cond = fit_causal_pre_conditioner(tr_z, ptz, n_pop_pcs=8, ridge=300.0)
        tr_z = apply_causal_pre_conditioner(cond, tr_z, ptz)
        te_z = apply_causal_pre_conditioner(cond, te_z, pez)
    mu2 = tr_z.mean(axis=(0, 1), keepdims=True)
    sd2 = np.maximum(tr_z.std(axis=(0, 1), keepdims=True), 1e-6)
    return ((tr_z - mu2) / sd2).astype(np.float32), ((te_z - mu2) / sd2).astype(np.float32)


class SpikeEmbedder(nn.Module):
    def __init__(self, in_dim: int, hid: int = 1024, emb_dim: int = 512, drop: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hid, emb_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def ridge_predict_sim(tr_z, te_z, target_tr_t, bank_target_t, alpha):
    U, B = tr_z.shape[-2:]
    D = U * B
    N_tr = tr_z.shape[0]
    Xtr = torch.as_tensor(tr_z.mean(axis=1).reshape(N_tr, D), dtype=torch.float32, device="cuda")
    Xte = torch.as_tensor(te_z.mean(axis=1).reshape(te_z.shape[0], D), dtype=torch.float32, device="cuda")
    xm = Xtr.mean(0, keepdim=True)
    Xtr_c, Xte_c = Xtr - xm, Xte - xm
    C = (Xtr_c.T @ Xtr_c) / N_tr
    sc = float(torch.diagonal(C).mean().item())
    Cn = C / sc
    ym = target_tr_t.mean(0, keepdim=True)
    B_cross = (Xtr_c.T @ (target_tr_t - ym)) / (N_tr * sc)
    W = torch.cholesky_solve(B_cross, torch.linalg.cholesky(Cn + alpha * torch.eye(D, device="cuda")))
    Ph = F.normalize(Xte_c @ W + ym, dim=1)
    return Ph @ bank_target_t.T


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, bin_pics = load_pictures()
    bank_u8 = np.load(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz", allow_pickle=False)["images"]
    bank_bin = (bank_u8 >= 128).astype(np.float32)

    rng = np.random.default_rng(2026)
    perm = rng.permutation(2748)
    fold0 = perm[:550]
    tr_idx = perm[550:]
    gt_f = bin_pics[fold0]

    with gpu_clock_lock():
        # V1 & OCF Phi computed with ref = tr_idx images (strictly fold0 not used in feature scaling!)
        Phi_v1_tr, bank_Phi_v1 = build_v1_features(bin_pics[tr_idx], bin_pics[tr_idx], device="cuda:0")
        # compute all 2748 train Phi with stats fitted on tr_idx only:
        def project_v1(arr):
            with torch.inference_mode():
                from vis_features import v1_features_raw
                Fq = torch.cat([v1_features_raw(torch.as_tensor(arr[s:s+512], dtype=torch.float32, device="cuda"), "cuda") for s in range(0, len(arr), 512)], 0)
            # recompute mu,sd from tr_idx raw
            return Fq
        # cleaner: use build_v1_features(bin_pics[tr_idx], bin_pics[tr_idx]) and get raw stats for arbitrary queries
        from vis_features import v1_features_raw
        with torch.inference_mode():
            Ftr_ref = torch.cat([v1_features_raw(torch.as_tensor(bin_pics[tr_idx][s:s+512], dtype=torch.float32, device="cuda")) for s in range(0, len(tr_idx), 512)], 0)
            mu_v, sd_v = Ftr_ref.mean(0, keepdim=True), Ftr_ref.std(0, keepdim=True) + 1e-4
            def proj_v1(arr):
                Fq = torch.cat([v1_features_raw(torch.as_tensor(arr[s:s+512], dtype=torch.float32, device="cuda")) for s in range(0, len(arr), 512)], 0)
                return F.normalize((Fq - mu_v) / sd_v, dim=1)
            Phi_v1_all_t = proj_v1(bin_pics)  # (2748, F) L2-norm
            bank_Phi_v1_t = proj_v1(bank_bin)
            Phi_v1_tr_np = Phi_v1_all_t[tr_idx].cpu().numpy()
            bank_Phi_v1_np = bank_Phi_v1_t.cpu().numpy()

        # OCF Phi with ref = tr_idx
        Phi_ocf_tr_np, bank_Phi_ocf_np = build_ocf_phi(bin_pics[tr_idx], np.concatenate([bin_pics, bank_bin], 0), device="cuda:0")
        # NOTE: concatenate -> bank part starts at 2748
        Phi_ocf_all_np = Phi_ocf_tr_np[:0]  # build_ocf_phi returned only for first arg? No, second arg was concatenated -> Fq has len 2748+18860
        # fix: recompute cleanly
        Phi_ocf_ref_np, Phi_ocf_q_all_np = build_ocf_phi(bin_pics[tr_idx], np.concatenate([bin_pics, bank_bin], 0), device="cuda:0")
        Phi_ocf_all_np = Phi_ocf_q_all_np[:2748]
        bank_Phi_ocf_np = Phi_ocf_q_all_np[2748:]
        Phi_ocf_tr_np = Phi_ocf_all_np[tr_idx]
        # also save full-train and bank Phi_v1 for reuse (production uses all 2748 as ref -> recompute at production time)
        np.savez(WORK_DIR / "fold0_phi_cache.npz", phi_v1_tr_idx=Phi_v1_tr_np, bank_phi_v1=bank_Phi_v1_np, phi_ocf_all=Phi_ocf_all_np, bank_phi_ocf=bank_Phi_ocf_np)

        Phi_v1_tr_t = torch.as_tensor(Phi_v1_tr_np, device="cuda")
        bank_Phi_v1_t = torch.as_tensor(bank_Phi_v1_np, device="cuda")
        Phi_ocf_tr_t = torch.as_tensor(Phi_ocf_tr_np, device="cuda")
        bank_Phi_ocf_t = torch.as_tensor(bank_Phi_ocf_np, device="cuda")

        for mouse in ("mice1", "mice2"):
            print(f"================ {mouse} ================", flush=True)
            arr = load_session6_arrays(mouse)
            U = int(arr["n_units"])

            tr_ra, te_ra = prep_evoked(arr, ["tr_rc12", "tr_aux"], tr_idx, fold0, use_pc=True)
            tr_b10, te_b10 = prep_evoked(arr, ["tr_b10"], tr_idx, fold0, use_pc=True)

            jobs = [
                ("ridge_ra_v1_a1.5", tr_ra, te_ra, Phi_v1_tr_t, bank_Phi_v1_t, 1.5),
                ("ridge_ra_v1_a3", tr_ra, te_ra, Phi_v1_tr_t, bank_Phi_v1_t, 3.0),
                ("ridge_ra_v1_a6", tr_ra, te_ra, Phi_v1_tr_t, bank_Phi_v1_t, 6.0),
                ("ridge_b10_v1_a3", tr_b10, te_b10, Phi_v1_tr_t, bank_Phi_v1_t, 3.0),
                ("ridge_ra_ocf_a1.5", tr_ra, te_ra, Phi_ocf_tr_t, bank_Phi_ocf_t, 1.5),
                ("ridge_ra_ocf_a3", tr_ra, te_ra, Phi_ocf_tr_t, bank_Phi_ocf_t, 3.0),
            ]
            for name, trz, tez, ptr, pb, alpha in jobs:
                sim = ridge_predict_sim(trz, tez, ptr, pb, alpha)
                np.save(OUT_DIR / f"{mouse}_{name}.npy", row_std_sim(sim))
                top1 = sim.argmax(dim=1).cpu().numpy()
                sc_top1 = float(ocf_per_image(bank_bin[top1], gt_f, batch_size=512).mean())
                print(f"[{mouse} {name}] top1_f0 OCF={sc_top1:.2f} ({time.time()-t0:.0f}s)", flush=True)
                del sim
                torch.cuda.empty_cache()

            # InfoNCE single-trial encoder
            # features: rc12 + b10 + aux (12+22+2=36 per unit)
            tr_single, te_single = prep_evoked(arr, ["tr_rc12", "tr_b10", "tr_aux"], tr_idx, fold0, use_pc=True)
            Xtr_trial = torch.as_tensor(tr_single.reshape(-1, U * tr_single.shape[-1]), dtype=torch.float32, device="cuda")
            Xte_trial = torch.as_tensor(te_single.reshape(-1, U * te_single.shape[-1]), dtype=torch.float32, device="cuda")
            D_in = Xtr_trial.shape[1]
            # visual target PCA on tr_idx Phi_v1 (512d, wh_exp=0.25)
            mu_p = Phi_v1_tr_t.mean(0, keepdim=True)
            _, S_svd, Vt = torch.linalg.svd(Phi_v1_tr_t - mu_p, full_matrices=False)
            d_emb = 512
            Vp = Vt[:d_emb]
            scale_p = (S_svd[:d_emb] / math.sqrt(len(tr_idx))).clamp_min(1e-3) ** (-0.25)
            Y_tr_char = F.normalize(((torch.as_tensor(Phi_v1_tr_np, device="cuda") - mu_p) @ Vp.T) * scale_p[None, :], dim=1)
            Y_all_char = F.normalize(((torch.as_tensor(Phi_v1_all_t, device="cuda") - mu_p) @ Vp.T) * scale_p[None, :], dim=1)
            Y_bank = F.normalize(((torch.as_tensor(bank_Phi_v1_np, device="cuda") - mu_p) @ Vp.T) * scale_p[None, :], dim=1)
            Ytr_char_t = Y_tr_char
            gt_quick192 = bin_pics[fold0[:192]]

            # train 2 seeds and ensemble their normalized embeddings (average cosine sims)
            sim_nc_acc = torch.zeros((len(fold0), len(bank_bin)), dtype=torch.float32, device="cuda")
            for seed in (42, 1042):
                torch.manual_seed(seed)
                model = SpikeEmbedder(D_in, hid=1024, emb_dim=d_emb, drop=0.35).to("cuda")
                opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3e-2)
                epochs = 40
                bs = 256
                steps_per_ep = (len(Xtr_trial) + bs - 1) // bs
                sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.2e-3, epochs=epochs, steps_per_epoch=steps_per_ep, pct_start=0.15)
                logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device="cuda"))
                opt_l = torch.optim.AdamW([logit_scale], lr=1e-3, weight_decay=0.0)
                for ep in range(1, epochs + 1):
                    model.train()
                    perm_t = torch.randperm(len(Xtr_trial), device="cuda")
                    for s in range(0, len(Xtr_trial), bs):
                        idx = perm_t[s:s + bs]
                        xb = Xtr_trial[idx]
                        yb = Ytr_char_t[idx // 5]
                        opt.zero_grad(set_to_none=True)
                        opt_l.zero_grad(set_to_none=True)
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            ze = model(xb)
                            temp = logit_scale.exp().clamp(2.0, 50.0)
                            logits = (ze @ yb.T) * temp
                            lab = torch.arange(len(xb), device="cuda")
                            loss = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                        opt.step()
                        opt_l.step()
                        sched.step()
                model.eval()
                with torch.no_grad():
                    embs = torch.cat([model(Xte_trial[s:s+1024]).float() for s in range(0, len(Xte_trial), 1024)], 0).reshape(len(fold0), 5, -1).mean(1)
                    E_all = F.normalize(embs, dim=1)
                    sim_nc = E_all @ Y_bank.T
                    sim_nc_acc += sim_nc
                    s_nc_q = float(ocf_per_image(bank_bin[sim_nc.argmax(dim=1)[:192].cpu().numpy()], gt_quick192, batch_size=512).mean())
                    cos_gt = float((E_all * Y_all_char[fold0]).sum(1).mean().item())
                    print(f"[{mouse} InfoNCE seed{seed}] cosGT512={cos_gt:.4f}, top1bank_q192={s_nc_q:.2f} ({time.time()-t0:.0f}s)", flush=True)
                    del model, opt, opt_l, sched, embs, E_all, sim_nc
                    torch.cuda.empty_cache()
            sim_nc_ens = sim_nc_acc / 2.0
            np.save(OUT_DIR / f"{mouse}_infonce_ens.npy", row_std_sim(sim_nc_ens))
            top1_nc = sim_nc_ens.argmax(dim=1).cpu().numpy()
            sc_nc_full = float(ocf_per_image(bank_bin[top1_nc], gt_f, batch_size=512).mean())
            print(f"[{mouse} InfoNCE ensemble] top1_f0 full550 OCF={sc_nc_full:.2f} ({time.time()-t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()

    print(f"All sim matrices cached in {OUT_DIR} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
