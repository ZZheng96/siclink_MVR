"""Unified slot-level Sinkhorn solver over exact bijection between 13,740 slots (c, p) and 13,740 pool trials.

Variables per recording:
  P_slot: (S = G*5 = 13740, Npool = 13740) doubly stochastic with row index r = c*5 + p (slot (c, p)),
  column index i = pool trial index.
  Support mask M[c, p, i] = 1 iff (i is an unknown trial) OR (i is a known train trial with label tg[i] == c).
  This enforces exact joint consistency of:
    - every character c has one trial in every pass p (all G*5 slots filled),
    - every pool trial belongs to exactly one slot (bijection),
    - known train trials only occupy slots of their own known character tg[i],
    - char c has exactly m_c = 5 - K_c unknown trials (automatic by conservation of mass).

P_succ: (5, G, G) shared across all recordings; P_succ[p][c, b] = P(succ_p(c) = b).
Q_u for readout: Q_u[u, c] = sum_p P_slot[c*5+p, u_pool[u]] (already sums to 1 over c for each unknown trial u).

Memory-safe: P_slot stored on CPU float16 (8 * 377MB ~ 3GB RAM); only one recording's tensors on GPU at a time.
Must be instantiated and run inside caller's `with gpu_session():` block.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from rehearsal import RecData, score_rehearsal, load_bin_pics01, G

MICE = ("mice1", "mice2")
SESS = (1, 2, 3, 4)
RECS = [(m, s) for m in MICE for s in SESS]
OUT = Path(r"E:\siclink_work\order_recon")


def sk_sq(L: torch.Tensor, n_iters: int = 30, eye_mask: bool = False):
    Gg = L.shape[-1]
    Lb = L.clone()
    if eye_mask:
        Lb[..., torch.arange(Gg, device=L.device), torch.arange(Gg, device=L.device)] = -1e6
    for _ in range(n_iters):
        Lb = Lb - torch.logsumexp(Lb, dim=-1, keepdim=True)
        Lb = Lb - torch.logsumexp(Lb, dim=-2, keepdim=True)
    return Lb


def mask_sinkhorn(L, mask, n_iters=15):
    """Probability-space Sinkhorn on masked support. L: (R, C) logits; mask: (R, C) bool."""
    assert mask.shape == L.shape, f"mask shape {tuple(mask.shape)} != L shape {tuple(L.shape)}"
    Lm = torch.where(mask, L, torch.tensor(-1e6, device=L.device, dtype=L.dtype))
    Lm = Lm - Lm.max(dim=1, keepdim=True).values
    P = torch.exp(Lm) * mask.float()
    for _ in range(n_iters):
        P = P / P.sum(dim=1, keepdim=True).clamp(min=1e-20)
        P = P / P.sum(dim=0, keepdim=True).clamp(min=1e-20)
    # Final row normalize so rows sum 1 (used for U rows)
    P = P / P.sum(dim=1, keepdim=True).clamp(min=1e-20)
    return P


class UnifiedSolver:
    def __init__(self, fold=0, S_tag="v3", device="cuda", rec_subset=None):
        self.fold = fold
        self.S_tag = S_tag
        self.device = device
        self.keys = rec_subset if rec_subset is not None else RECS
        self.recs = {k: RecData(k[0], k[1], fold=fold, device="cpu") for k in self.keys}
        self.OCF_np = np.load(r"D:\data\siclink\work\cache\ocf_near_exact_2748.npy").astype(np.float32)
        self.S_cpu = {k: np.load(OUT / f"S_link_{S_tag}_{k[0]}_s{k[1]}.npy", mmap_mode="r") for k in self.keys}

        self.mask5 = {}
        self.ll5_unk = {}  # (G, 5, N_u) image LL repeated over passes, on GPU (5*G*N_u*4 ~ 180MB per rec -> keep on CPU or compute on fly)
        self.tg_pool = {}
        for k in self.keys:
            rec = self.recs[k]
            tg_pool = np.concatenate([rec.tg_tr, np.full(rec.Npool - 10992, -1, dtype=np.int64)], 0)
            is_unk = np.zeros(rec.Npool, dtype=bool)
            is_unk[rec.u_pool] = True
            tg_t = torch.as_tensor(tg_pool, dtype=torch.long, device=device)
            isu_t = torch.as_tensor(is_unk, dtype=torch.bool, device=device)
            m5 = (isu_t[None, None, :] | (tg_t[None, None, :] == torch.arange(G, device=device)[:, None, None])).expand(G, 5, Npool).contiguous()
            # Store mask5 on CPU bool (68MB per rec * 8 = 550MB RAM) -> move to GPU per rec per iter
            self.mask5[k] = m5.cpu().numpy()
            self.tg_pool[k] = tg_t
            del m5

    def compute_M_tr(self):
        Mt = torch.zeros((G, G), device=self.device, dtype=torch.float32)
        for k in self.keys:
            S = torch.from_numpy(np.array(self.S_cpu[k][:10992, :10992])).to(device=self.device, dtype=torch.float32)
            S.fill_diagonal_(0.0)
            tg = torch.as_tensor(self.recs[k].tg_tr, dtype=torch.long, device=self.device)
            ord_t = torch.argsort(tg, stable=True)
            blk = S[ord_t][:, ord_t].view(G, 4, G, 4).permute(0, 2, 1, 3).reshape(G, G, 16).mean(-1)
            for _ in range(2):
                blk = (blk - blk.mean(1, keepdim=True)) / blk.std(1, keepdim=True).clamp(min=1e-6)
                blk = (blk - blk.mean(0, keepdim=True)) / blk.std(0, keepdim=True).clamp(min=1e-6)
            Mt += blk
            del S, blk
        Mt /= len(self.keys)
        return Mt

    def init_state(self, M_tr=None, T_succ_init=0.5, T_ll_init=1.0):
        dev = self.device
        self.P_succ = torch.zeros((5, G, G), device=dev, dtype=torch.float32)
        if M_tr is not None:
            from scipy.optimize import linear_sum_assignment
            Mw = M_tr.detach().cpu().numpy().copy()
            np.fill_diagonal(Mw, -1e6)
            for p in range(5):
                Z = torch.as_tensor(Mw / T_succ_init, dtype=torch.float32, device=dev)
                logP = sk_sq(Z, n_iters=40, eye_mask=True)
                self.P_succ[p] = logP.exp()
                r, c = linear_sum_assignment(-logP.cpu().numpy())
                Mw[r, c] = -1e6
        else:
            self.P_succ[:] = 1.0 / G

        # Initialize P_slot per recording via masked Sinkhorn on pure image LL (ll on unknown cols, 0 on known train cols)
        self.P_cpu = {}
        for k in self.keys:
            rec = self.recs[k]
            Npool = rec.Npool
            ll_pool = torch.zeros((G, Npool), device=dev, dtype=torch.float32)
            u_t = torch.as_tensor(rec.u_pool, dtype=torch.long, device=dev)
            ll_pool[:, u_t] = torch.as_tensor(rec.ll_u.T, dtype=torch.float32, device=dev) / T_ll_init  # [c, u] = ll_u[u, c]
            m5 = torch.as_tensor(self.mask5[k], dtype=torch.bool, device=dev)
            L5 = ll_pool[:, None, :].expand(G, 5, Npool).contiguous().view(G * 5, Npool)
            P = mask_sinkhorn(L5, m5.view(G * 5, Npool), n_iters=20)
            self.P_cpu[k] = P.cpu().numpy().astype(np.float16)
            del P, L5, m5
        torch.cuda.empty_cache()

    def _read_Q_u(self, k, P_gpu):
        # P_gpu: (G*5, Npool) -> view (G, 5, Npool), take u_pool cols, sum over p
        rec = self.recs[k]
        u_t = torch.as_tensor(rec.u_pool, dtype=torch.long, device=self.device)
        Q_u = P_gpu.view(G, 5, -1)[:, :, u_t].sum(dim=1).t()  # (N_u, G)
        return Q_u

    @torch.no_grad()
    def decode(self, th=0.5, use_mbr=True):
        OCF_t = torch.as_tensor(self.OCF_np, dtype=torch.float32, device=self.device)
        preds = {}
        for k in self.keys:
            P = torch.from_numpy(self.P_cpu[k].astype(np.float32)).to(device=self.device)
            Q_u = self._read_Q_u(k, P)
            top = Q_u.argmax(1)
            if use_mbr:
                mx = Q_u.max(1).values
                mbr = (Q_u @ OCF_t).argmax(1)
                c = torch.where(mx > th, top, mbr).cpu().numpy()
            else:
                c = top.cpu().numpy()
            preds[k] = c
            del P, Q_u
        torch.cuda.empty_cache()
        return preds

    @torch.no_grad()
    def run(self, n_iters=12, w_pic=2.0, w_link=1.0, w_hop2=0.2, w_Mprior=0.0, w_rep=1.0,
            T_link=0.5, T_slot=1.0, damp_slot=0.5, damp_succ=0.5, n_sink=15, eye_pass=True,
            update_succ=True, M_tr=None, verbose=True):
        dev = self.device
        bin_pics01 = load_bin_pics01()
        OCF_t = torch.as_tensor(self.OCF_np, dtype=torch.float32, device=dev)
        Mt = M_tr.to(dev) if M_tr is not None else None
        hist = []

        best_track = {"acc": -1.0, "P_cpu": None, "it": -1, "ocf": None}
        ocf_every = 3

        def fast_top1():
            preds = self.decode(th=0.5, use_mbr=False)
            corr = 0
            tot = 0
            for k in self.keys:
                n = self.recs[k].n_scored
                corr += int((preds[k][:n] == self.recs[k].gt_u[:n]).sum())
                tot += n
            return corr / max(tot, 1)

        def evaluate(it, t_it, force_ocf=False):
            if self.fold is not None:
                acc_am = fast_top1()
                do_ocf = force_ocf or (it >= 0 and (it % ocf_every == 0 or it == n_iters - 1))
                entry = {"it": it, "acc_argmax": round(acc_am, 4), "t": round(t_it, 1)}
                if do_ocf:
                    preds = self.decode(th=0.5, use_mbr=True)
                    res = score_rehearsal(preds, self.recs, bin_pics01)
                    entry.update(res)
                qmax_l = []
                for k in self.keys:
                    P = torch.from_numpy(self.P_cpu[k].astype(np.float32)).to(device=dev)
                    Q_u = self._read_Q_u(k, P)
                    qmax_l.append(Q_u.max(1).values.mean().item())
                    del P, Q_u
                entry["qmax"] = round(float(np.mean(qmax_l)), 4)
                entry["smax"] = round(float(self.P_succ.max(2).values.mean().item()), 4)
                hist.append(entry)
                if acc_am > best_track["acc"]:
                    best_track["acc"] = acc_am
                    best_track["it"] = it
                    best_track["P_cpu"] = {k: self.P_cpu[k].copy() for k in self.keys}
                    best_track["P_succ"] = self.P_succ.detach().cpu().numpy().copy()
                    best_track["ocf"] = entry.get("ocf")
                msg = f"it {it:2d} (t={t_it:.1f}s): argmax_acc={acc_am:.4f}"
                if "ocf" in entry:
                    msg += f" OCF={entry['ocf']:.2f} (m1 {entry['ocf_m1']:.2f} m2 {entry['ocf_m2']:.2f}) mbr_acc={entry['top1']:.4f}"
                msg += f" | qmax={entry['qmax']:.3f} smax={entry['smax']:.3f}"
                if verbose:
                    print(msg, flush=True)

        evaluate(-1, 0.0, force_ocf=True)

        for it in range(n_iters):
            t0 = time.time()
            P_succ_prev = self.P_succ.clone()
            P_pred_prev = P_succ_prev.transpose(1, 2).contiguous()
            sum_succ = P_succ_prev.sum(0)
            L_p = torch.zeros((5, G, G), device=dev, dtype=torch.float32)
            new_P_cpu = {}

            for k in self.keys:
                st_rec = self.recs[k]
                Npool = st_rec.Npool
                S_r = torch.from_numpy(np.array(self.S_cpu[k])).to(device=dev, dtype=torch.float32)
                S_r.fill_diagonal_(0.0)
                P_prev = torch.from_numpy(self.P_cpu[k].astype(np.float32)).to(device=dev)  # (G*5, Npool)
                P5v = P_prev.view(G, 5, Npool)

                # Compute F_out and B_in per pass from U = P rows
                F_list, B_list = [], []
                for p in range(5):
                    Up = P5v[:, p, :].contiguous()
                    Fp = Up @ S_r  # [c, j]: score char c's pass-p trial -> trial j
                    Bp = Up @ S_r.T  # [b, i]: score trial i -> char b's pass-p trial
                    L_p[p] += Fp @ Up.T
                    F_list.append(Fp)
                    B_list.append(Bp)

                # Slot link logits L5[c, p, i]
                L5 = torch.empty((G, 5, Npool), device=dev, dtype=torch.float32)
                for p in range(5):
                    sc = P_pred_prev[p] @ F_list[p] + P_succ_prev[p] @ B_list[p]
                    if w_hop2 > 0:
                        Pp2 = P_pred_prev[p] @ P_pred_prev[p]
                        Ps2 = P_succ_prev[p] @ P_succ_prev[p]
                        sc = sc + w_hop2 * ((Pp2 @ F_list[p]) + (Ps2 @ B_list[p]))
                    L5[:, p, :] = sc
                # Standardize link logits globally (keep sample/slot relative confidence)
                L5 = (L5 - L5.mean()) / L5.std().clamp(min=1e-6)

                # Add image LL on unknown columns (broadcast over passes)
                ll_pool = torch.zeros((G, Npool), device=dev, dtype=torch.float32)
                u_t = torch.as_tensor(st_rec.u_pool, dtype=torch.long, device=dev)
                ll_pool[:, u_t] = torch.as_tensor(st_rec.ll_u.T, dtype=torch.float32, device=dev)
                L5 = w_link * L5 / T_slot + w_pic * ll_pool[:, None, :]
                del ll_pool, S_r, F_list, B_list, P5v, P_prev

                m5 = torch.as_tensor(self.mask5[k], dtype=torch.bool, device=dev)
                P_new = mask_sinkhorn(L5.view(G * 5, Npool), m5.view(G * 5, Npool), n_iters=n_sink)
                # Blend with previous P for damping (both doubly stochastic on masked support -> convex mix also row/col stochastic!)
                if damp_slot < 1.0:
                    P_prev2 = torch.from_numpy(self.P_cpu[k].astype(np.float32)).to(device=dev)
                    P_new = (1 - damp_slot) * P_prev2 + damp_slot * P_new
                    del P_prev2
                new_P_cpu[k] = P_new.cpu().numpy().astype(np.float16)
                del P_new, m5, L5
                torch.cuda.empty_cache()

            self.P_cpu = new_P_cpu

            if update_succ:
                new_Psucc = []
                for p in range(5):
                    other = sum_succ - P_succ_prev[p]
                    Lp = L_p[p]
                    for _ in range(2):
                        Lp = (Lp - Lp.mean(1, keepdim=True)) / Lp.std(1, keepdim=True).clamp(min=1e-6)
                        Lp = (Lp - Lp.mean(0, keepdim=True)) / Lp.std(0, keepdim=True).clamp(min=1e-6)
                    Zp = Lp / T_link - w_rep * other
                    if Mt is not None and w_Mprior > 0:
                        Zp = Zp + w_Mprior * Mt
                    logPp = sk_sq(Zp, n_iters=35, eye_mask=True)
                    Pp = logPp.exp()
                    new_Psucc.append((1 - damp_succ) * P_succ_prev[p] + damp_succ * Pp)
                self.P_succ = torch.stack(new_Psucc, 0)
            del L_p, P_succ_prev, P_pred_prev, sum_succ
            torch.cuda.empty_cache()
            evaluate(it, time.time() - t0, force_ocf=(it == n_iters - 1))
        # Save best-argmax snapshot to CPU attribute so runner can export it
        self.best_track = {k: v for k, v in best_track.items()}
        return hist
