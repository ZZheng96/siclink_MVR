"""Task 2 group-level order solver for a single recording with 2,748 groups x 4 trials (same char per group).

Each group g has 4 trials in pool rows [4g, 4g+1, 4g+2, 4g+3] (for session5 official npz order, group g rows are
exactly 4g..4g+3 per group_ptr step 4). For rehearsal on labeled s1-s4, caller passes group_rows (G, 4) of
the character's 4 train trials and ll_grp aligned to rows g (GT = arange(G) if groups ordered by character index).

Variables:
  Q_grp: (G, G) doubly stochastic, Q_grp[g, c] = P(group g is character c).
  P5_grp: (G, 5, 5) [g, s, p] doubly stochastic in (s, p); s=0..3 are the 4 group trials, s=4 is unreleased dummy slot.
All torch tensors created on `device` by caller inside `with gpu_session():`.
"""
from __future__ import annotations

import time
import numpy as np
import torch

G = 2748


def sk_sq(L: torch.Tensor, n_iters: int = 30):
    for _ in range(n_iters):
        L = L - torch.logsumexp(L, dim=-1, keepdim=True)
        L = L - torch.logsumexp(L, dim=-2, keepdim=True)
    return L.exp()


def sk_b5(L: torch.Tensor, n_iters: int = 25):
    # L: (B, 5, 5) doubly stochastic in last two dims
    for _ in range(n_iters):
        L = L - torch.logsumexp(L, dim=-1, keepdim=True)
        L = L - torch.logsumexp(L, dim=-2, keepdim=True)
    return L.exp()


class T2GroupSolver:
    def __init__(self, S_np, ll_np, group_rows, device="cuda"):
        self.device = device
        self.G = ll_np.shape[1]
        Gg = self.G
        self.group_rows = torch.as_tensor(np.asarray(group_rows), dtype=torch.long, device=device)  # (G, 4) pool indices
        self.S = torch.as_tensor(np.asarray(S_np), dtype=torch.float32, device=device)  # (Npool, Npool)
        self.S.fill_diagonal_(0.0)
        self.Npool = self.S.shape[0]
        ll = torch.as_tensor(np.asarray(ll_np), dtype=torch.float32, device=device)
        self.ll = ll - ll.mean(1, keepdim=True)  # (G, G) [g, c]
        self.s_mask = torch.zeros((5, Gg), device=device, dtype=torch.bool)
        self.s_mask[:4] = True

    def init_state(self, P_succ, T_ll=1.0):
        self.P_succ = P_succ.to(self.device).clone()  # (5, G, G)
        self.Q = sk_sq(self.ll / T_ll, n_iters=40)  # (G, G) [g, c]
        Z5 = torch.zeros((self.G, 5, 5), device=self.device)
        self.P5 = sk_b5(Z5, n_iters=25)

    def _build_U(self):
        """Returns U_char[p] (G_char, Npool) and q_miss (G, 5) over groups."""
        Gg = self.G
        U_grp = torch.zeros((5, Gg, self.Npool), device=self.device)
        # P5[:, s, p] for s=0..3 -> weight w_known[g, s, p] placed at pool row group_rows[g, s]
        wk = self.P5[:, :4, :]  # (G, 4, 5) [g, s, p]
        # Build U_grp[p, g, pool]: loop s in 0..3 (only 4 gathers, fast and unambiguous)
        for s in range(4):
            pool_s = self.group_rows[:, s]  # (G,)
            vals = wk[:, s, :]  # (G_g, 5_p)
            for p in range(5):
                U_grp[p, torch.arange(Gg, device=self.device), pool_s] = vals[:, p]
        q_miss = self.P5[:, 4, :]  # (G_g, 5_p) row sums 1 over p
        # U_char[p][c, i] = sum_g Q[g, c] * U_grp[p, g, i]
        U_char = torch.einsum("gc,pgi->pci", self.Q, U_grp)  # (5, G_c, Npool)
        return U_char, q_miss, U_grp

    def decode(self, OCF_t=None, th=0.5):
        with torch.no_grad():
            if OCF_t is not None:
                mx = self.Q.max(1).values
                top = self.Q.argmax(1)
                mbr = (self.Q @ OCF_t).argmax(1)
                c = torch.where(mx > th, top, mbr).cpu().numpy()
            else:
                c = self.Q.argmax(1).cpu().numpy()
        return c

    def run(self, n_iters=12, w_pic=1.0, w_link=2.0, T_q=0.7, T_p=1.0, damp_q=0.5, damp_p=0.3,
            w_hop2=0.2, w_rep=1.0, T_link=0.5, update_succ=False, M_tr=None, w_Mprior=0.3, callback=None):
        dev = self.device
        Gg = self.G
        arangeG = torch.arange(Gg, device=dev)
        hist = []
        for it in range(n_iters):
            t0 = time.time()
            P_succ_prev = self.P_succ.clone()
            P_pred_prev = P_succ_prev.transpose(1, 2).contiguous()
            sum_succ = P_succ_prev.sum(0)

            U_char, q_miss, U_grp = self._build_U()  # U_char (5, G_c, Npool), q_miss (G_g, 5_p)
            score_char_p = torch.zeros((5, Gg, self.Npool), device=dev, dtype=torch.float32)
            L_p = torch.zeros((5, Gg, Gg), device=dev, dtype=torch.float32) if update_succ else None
            for p in range(5):
                Uc = U_char[p]
                F_c = Uc @ self.S  # [c, j] char c pass-p trial -> trial j
                B_cT = Uc @ self.S.T  # [b, i] trial i -> char b pass-p trial
                if update_succ:
                    # char-level Uc row sums over pool ~ 0.8 -> L_p uses Uc normalized to sum 1 for scale consistency
                    Uc_n = Uc / Uc.sum(1, keepdim=True).clamp(min=1e-6)
                    L_p[p] += (Uc_n @ self.S) @ Uc_n.T
                sc = (P_pred_prev[p] @ F_c) + (P_succ_prev[p] @ B_cT)  # (G_c, Npool): [c, i] link compatibility of trial i in char c's pass-p slot
                if w_hop2 > 0:
                    Pp2 = P_pred_prev[p] @ P_pred_prev[p]
                    Ps2 = P_succ_prev[p] @ P_succ_prev[p]
                    sc = sc + w_hop2 * ((Pp2 @ F_c) + (Ps2 @ B_cT))
                score_char_p[p] = sc

            # Standardize score_char_p globally per recording
            score_char_p = (score_char_p - score_char_p.mean()) / score_char_p.std().clamp(min=1e-6)

            # Clean explicit group-level score aggregation per pass and slot
            Ltr5 = torch.zeros((Gg, 5, 5), device=dev)  # [g, s, p] for s<4
            Sc_Qgrp = torch.zeros((Gg, Gg), device=dev, dtype=torch.float32)  # [g, c]
            w_p = (1.0 - q_miss) / 4.0  # (G_g, 5_p) sums to 1 over p
            for p in range(5):
                mats = torch.stack([score_char_p[p][:, self.group_rows[:, s]].t().contiguous() for s in range(4)], dim=1)  # (G_g, 4, G_c)
                # Ltr5 for Ltr5 update (expected link score of group's s-th trial under pass-p character context)
                Ltr5[:, 0:4, p] = (self.Q.unsqueeze(1) * mats).sum(2)  # (G_g, 4)
                denom = (1.0 - q_miss[:, p]).clamp(min=1e-4).unsqueeze(1)
                sc_grp_p = torch.einsum("gs,gsc->gc", self.P5[:, :4, p], mats) / denom  # (G_g, G_c)
                Sc_Qgrp += w_p[:, p:p + 1] * sc_grp_p

            # Update P5 (soft pass assignment of group trials)
            Z5 = Ltr5 / T_p
            Z5[:, 4, :] = 0.0  # symmetric dummy row
            P5_new = sk_b5(Z5, n_iters=30)
            self.P5 = (1 - damp_p) * self.P5 + damp_p * P5_new

            # Update Q_grp (group -> character)
            Sc_Qn = (Sc_Qgrp - Sc_Qgrp.mean()) / Sc_Qgrp.std().clamp(min=1e-6)
            Zq = (w_pic * self.ll + w_link * Sc_Qn) / T_q
            Q_new = sk_sq(Zq, n_iters=40)
            self.Q = (1 - damp_q) * self.Q + damp_q * Q_new

            if update_succ and L_p is not None:
                new_Ps = []
                for p in range(5):
                    other = sum_succ - P_succ_prev[p]
                    Lp = L_p[p]
                    for _ in range(2):
                        Lp = (Lp - Lp.mean(1, keepdim=True)) / Lp.std(1, keepdim=True).clamp(min=1e-6)
                        Lp = (Lp - Lp.mean(0, keepdim=True)) / Lp.std(0, keepdim=True).clamp(min=1e-6)
                    Zp = Lp / T_link - w_rep * other
                    if M_tr is not None and w_Mprior > 0:
                        Zp = Zp + w_Mprior * M_tr.to(dev)
                    Pp = sk_sq(Zp, n_iters=35)
                    new_Ps.append((1 - 0.3) * P_succ_prev[p] + 0.3 * Pp)
                self.P_succ = torch.stack(new_Ps, 0)

            if callback is not None:
                cb_info = callback(it, self)
                hist.append(cb_info)
        return hist
