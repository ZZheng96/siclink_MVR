"""Surgical 45-second test: Every-Step Exact Registration Expected-OCF + SwapGuard on 64 rows!"""
import time
from pathlib import Path
import numpy as np
import torch

from siclink_core import load_ocf_matrix, load_train_pictures, mbr_select, official_ocf_score, sinkhorn_log
from ocf_optimizer import diff_ocf_aligned_batch, exact_align_targets
from src.ocf.ocf_cuda import kernel_spectrum

OOF = Path("/data/siclink/work/oof_ll")
_, bin_pics = load_train_pictures()
O_mat = load_ocf_matrix()
tags = ["W1_E0_bin5_ansc_r3", "W1_E1_rc12_ansc_r6_put", "W1_E2_rc12_raw_r6_put", "W1_E4_rc12_pre_anom", "W1_E5_rc12_gabor_in"]
w_t3 = [0.15, 0.15, 0.15, 0.30, 0.25]
device = "cuda:0"
bin_t = torch.as_tensor(bin_pics, dtype=torch.float32, device=device)


def run_everystep_align(P_sl, mbr_sl, n_steps=30, mc_k=16, lr=0.25, mode="sigmoid", batch_rows=8, seed=42):
    B_tot, M = P_sl.shape
    out_u8 = (bin_pics[mbr_sl] * 255.0).round().astype(np.uint8)
    P_t = torch.as_tensor(P_sl, dtype=torch.float32, device=device).clamp_min(1e-12)
    P_t = P_t / P_t.sum(dim=1, keepdim=True)
    gen = torch.Generator(device=device).manual_seed(seed)
    kernel_spectrum.cache_clear()
    t0 = time.time()
    n_acc = 0
    for s in range(0, B_tot, batch_rows):
        e = min(B_tot, s + batch_rows)
        B_r = e - s
        Pb = P_t[s:e]
        init_bin = bin_t[mbr_sl[s:e]]
        if mode == "sigmoid":
            u = torch.where(init_bin > 0.5, torch.full_like(init_bin, 2.5), torch.full_like(init_bin, -2.5)).clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([u], lr=lr)
        else:
            u = init_bin.clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([u], lr=lr)
        for st in range(n_steps):
            opt.zero_grad(set_to_none=True)
            samp = torch.multinomial(Pb, num_samples=mc_k, replacement=True, generator=gen)
            P_cur = torch.sigmoid(u) if mode == "sigmoid" else u
            with torch.no_grad():
                P_rep = P_cur.detach()[:, None].expand(B_r, mc_k, 64, 64).reshape(B_r * mc_k, 64, 64)
                T_rep = bin_t[samp.reshape(-1)]
                al = exact_align_targets(P_rep, T_rep, pad_extra=12)
            ocf_rk = diff_ocf_aligned_batch(P_cur, al, mc_k, pad_total=20)
            loss = -ocf_rk.mean(dim=1).sum()
            loss.backward()
            opt.step()
            if mode != "sigmoid":
                with torch.no_grad():
                    u.clamp_(0.0, 1.0)
        # Independent 96-sample official-OCF gate
        with torch.no_grad():
            P_fin = torch.sigmoid(u).detach() if mode == "sigmoid" else u.detach()
            P_u8 = (P_fin.clamp(0, 1) * 255.0).round().to(torch.uint8)
            P_f = P_u8.float() / 255.0
            ev_s = torch.multinomial(Pb, num_samples=96, replacement=True, generator=gen)
            s_opt = official_ocf_score(P_f[:, None].expand(B_r, 96, 64, 64).reshape(-1, 64, 64).cpu().numpy(),
                                       bin_t[ev_s.reshape(-1)].cpu().numpy(), device=device, batch_size=512).reshape(B_r, 96).mean(1)
            s_mbr = official_ocf_score(init_bin[:, None].expand(B_r, 96, 64, 64).reshape(-1, 64, 64).cpu().numpy(),
                                       bin_t[ev_s.reshape(-1)].cpu().numpy(), device=device, batch_size=512).reshape(B_r, 96).mean(1)
            kernel_spectrum.cache_clear()
        P_np = P_u8.cpu().numpy()
        for i in range(B_r):
            if s_opt[i] > s_mbr[i] + 0.05:
                out_u8[s + i] = P_np[i]
                n_acc += 1
    return out_u8, n_acc / B_tot, time.time() - t0


for name, fn in [("T3 mice1 s4", "ll_T3_mice1_s4.npy"), ("T3 mice2 s3", "ll_T3_mice2_s3.npy")]:
    ll = sum(w * np.load(OOF / t / fn) for w, t in zip(w_t3, tags))
    P = sinkhorn_log(ll, temp=1.75, device=device)
    mbr = mbr_select(P, O_mat, device=device)
    rng = np.random.default_rng(77)
    sl = np.sort(rng.choice(len(ll), size=64, replace=False))
    gt = bin_pics[sl]
    perm = rng.permutation(len(ll))[sl]
    o_mbr = float(official_ocf_score(bin_pics[mbr[sl]], gt, device=device, batch_size=64).mean())
    o_mbr_sw = float(official_ocf_score(bin_pics[mbr[perm]], gt, device=device, batch_size=64).mean())
    print(f"\n=== [{name}] (N=64) Binary MBR: real={o_mbr:.2f} | swap={o_mbr_sw:.2f} | dSG={o_mbr-o_mbr_sw:+.2f} ===", flush=True)
    for lbl, mode, lr_v, st in [("EveryStepAlign(sig,lr=0.25,30st)", "sigmoid", 0.25, 30), ("EveryStepAlign(clamp,lr=0.10,30st)", "clamp", 0.10, 30)]:
        out_r, acc_r, dt = run_everystep_align(P[sl], mbr[sl], n_steps=st, mc_k=16, lr=lr_v, mode=mode, seed=42)
        out_s, acc_s, _ = run_everystep_align(P[perm], mbr[perm], n_steps=st, mc_k=16, lr=lr_v, mode=mode, seed=43)
        o_r = float(official_ocf_score(out_r.astype(np.float32) / 255.0, gt, device=device, batch_size=64).mean())
        o_s = float(official_ocf_score(out_s.astype(np.float32) / 255.0, gt, device=device, batch_size=64).mean())
        print(f"  {lbl:36s}: real={o_r:.2f} ({o_r-o_mbr:+.2f}) | swap={o_s:.2f} | dSG={o_r-o_s:+.2f} ({(o_r-o_s)-(o_mbr-o_mbr_sw):+.2f}) | acc={acc_r*100:.0f}% [{dt:.1f}s]", flush=True)
