"""Feedback-free known-anchor context link scorer (Sc_Q) for T3 rehearsal and official test.

Legality: uses ONLY spike link matrices S_r and known train labels (plus image LL from spikes and public prior).
Never uses file row order, sample_id order, or unknown test labels. Anchor set starts as known train trials only
(rec.known_pool) and optional confident pseudo-label expansion uses ONLY model posteriors Q and image ll_u.

Shapes:
  A: (G, Npool) float32 anchor weights (nonzero only on anchor pool rows; rows of char c).
  S: (Npool, Npool) float32 link matrix (S[i, j] = evidence j follows i).
  F = (A @ S) / cnt: (G, Npool) [b, i] mean link from char b anchors to trial i.
  Bm = (A @ S.T) / cnt: (G, Npool) [b, i] mean link from trial i to char b anchors.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from rehearsal import RecData, G
from em_solver import sk_batched, sk_sq

OUT = Path(r"E:\siclink_work\order_recon")
KEYS = [(m, s) for m in ("mice1", "mice2") for s in (1, 2, 3, 4)]


def z2_rows_cols(M: torch.Tensor) -> torch.Tensor:
    for _ in range(2):
        M = (M - M.mean(1, keepdim=True)) / M.std(1, keepdim=True).clamp(min=1e-6)
        M = (M - M.mean(0, keepdim=True)) / M.std(0, keepdim=True).clamp(min=1e-6)
    return M


def build_A(rec: RecData, extra_A: np.ndarray | None = None, device="cuda") -> torch.Tensor:
    A = torch.zeros((G, rec.Npool), device=device, dtype=torch.float32)
    kl = torch.as_tensor(rec.known_labels, device=device, dtype=torch.long)
    kp = torch.as_tensor(rec.known_pool, device=device, dtype=torch.long)
    A[kl, kp] = 1.0
    if extra_A is not None:
        A += torch.as_tensor(extra_A, dtype=torch.float32, device=device)
    return A


def compute_Mtr_and_FB(rec: RecData, S: torch.Tensor, A: torch.Tensor):
    cnt = A.sum(1).clamp(min=1.0)
    F = (A @ S) / cnt[:, None]
    Bm = (A @ S.t()) / cnt[:, None]
    Mtr = F @ A.t()  # unnormalized over target anchors -> normalize by target cnt
    Mtr = Mtr / cnt[None, :]
    # zero diagonal then row/col z-score
    Mtr.fill_diagonal_(0.0)
    Mtr = z2_rows_cols(Mtr)
    return Mtr, F, Bm


def make_Pbar(Mtr: torch.Tensor, pmode: str = "peel", T_suc: float = 0.5):
    Gg = Mtr.shape[0]
    if pmode == "sink":
        return sk_sq(Mtr / T_suc, n_iters=40, eye_mask=True).exp()
    if pmode == "none":
        return torch.eye(Gg, device=Mtr.device)
    Mw = Mtr.detach().cpu().numpy().copy()
    np.fill_diagonal(Mw, -1e6)
    acc = torch.zeros((Gg, Gg), device=Mtr.device, dtype=torch.float32)
    for _ in range(5):
        logP = sk_sq(torch.as_tensor(Mw / T_suc, dtype=torch.float32, device=Mtr.device), n_iters=40, eye_mask=True)
        acc += logP.exp()
        r, c = linear_sum_assignment(-logP.cpu().numpy())
        Mw[r, c] = -1e6
    return acc / 5.0


class ScQSession:
    def __init__(self, fold: int | None = 0, device: str = "cuda"):
        self.fold = fold
        self.device = device
        self.recs = {k: RecData(k[0], k[1], fold=fold, device="cpu") for k in KEYS}
        self.ll_d, self.ll_raw, self.ones_u, self.m_c, self.Q_init, self.u_t, self.B0, self.cnt0 = {}, {}, {}, {}, {}, {}, {}, {}
        for k in KEYS:
            rec = self.recs[k]
            ll = rec.ll_u.astype(np.float32)
            self.ll_raw[k] = ll
            self.ll_d[k] = torch.as_tensor((ll - ll.mean(1, keepdims=True)) / (ll.std(1, keepdims=True) + 1e-6), device=device)
            self.u_t[k] = torch.as_tensor(rec.u_pool, dtype=torch.long, device=device)
            self.ones_u[k] = torch.ones(len(rec.u_pool), device=device)
            self.m_c[k] = torch.as_tensor((5 - rec.kmask.sum(1)).astype(np.float32), device=device)
            Zq = torch.as_tensor(ll, dtype=torch.float32, device=device)
            Zq = Zq - Zq.mean(1, keepdim=True)
            self.Q_init[k] = sk_batched(Zq, self.ones_u[k], self.m_c[k], n_iters=30).exp()
            self.B0[k] = build_A(rec, None, device=device)

    def compute_FB_for_S(self, S_np, pool_mode="mean", hub_sub=False, hub_sub_M=False, soft_temp=1.0, extra_A=None):
        """Returns Mtr (G,G), F_u per rec (G, N_u), B_u per rec (G, N_u)."""
        Mtr_tot = torch.zeros((G, G), device=self.device, dtype=torch.float32)
        F_u, B_u = {}, {}
        for k in KEYS:
            rec = self.recs[k]
            S = torch.from_numpy(np.array(S_np[k], dtype=np.float32)).to(device=self.device, dtype=torch.float32)
            S.fill_diagonal_(0.0)
            A = self.B0[k] if extra_A is None else build_A(rec, extra_A[k], device=self.device)
            cnt = A.sum(1).clamp(min=1.0)
            if hub_sub_M:
                Sm = S - S.mean(0, keepdim=True) - S.mean(1, keepdim=True) + S.mean()
                Mtr_k = (A @ Sm @ A.t()) / (cnt[:, None] * cnt[None, :])
                del Sm
            else:
                Mtr_k = (A @ S @ A.t()) / (cnt[:, None] * cnt[None, :])
            Mtr_k.fill_diagonal_(0.0)
            Mtr_k = z2_rows_cols(Mtr_k)
            Mtr_tot += Mtr_k

            if hub_sub:
                S = S - S.mean(0, keepdim=True) - S.mean(1, keepdim=True) + S.mean()

            u_t = self.u_t[k]
            # Gather S[kp, u] and S[u, kp] directly for mean/max/softmax pooling over original known anchors (plus extra if given)
            if extra_A is None and pool_mode in ("max", "softmax"):
                # Pool only over known train rows with mask
                kp = torch.as_tensor(rec.known_pool, dtype=torch.long, device=self.device)
                kl = rec.known_labels
                # Build list of anchor indices per char on pool
                krows = torch.zeros((G, 4), dtype=torch.long, device=self.device)
                kmask = torch.zeros((G, 4), dtype=torch.float32, device=self.device)
                for c in range(G):
                    rc = [int(r) for r in rec.tr_rows_of_char[c] if rec.pool_to_known[r] >= 0]
                    krows[c, :len(rc)] = torch.as_tensor(rc, dtype=torch.long, device=self.device)
                    kmask[c, :len(rc)] = 1.0
                Fu = torch.zeros((G, len(u_t)), device=self.device)
                Bu = torch.zeros((G, len(u_t)), device=self.device)
                for c0 in range(0, G, 128):
                    c1 = min(G, c0 + 128)
                    kr = krows[c0:c1]
                    mk = kmask[c0:c1]
                    Sku = S[kr[:, :, None], u_t[None, None, :]].masked_fill(mk[:, :, None] == 0, -1e9)
                    Suk = S[u_t[None, :, None], kr[:, None, :]].masked_fill(mk[:, None, :] == 0, -1e9)
                    if pool_mode == "max":
                        Fu[c0:c1] = Sku.max(1).values
                        Bu[c0:c1] = Suk.max(2).values
                    else:
                        wu = torch.softmax(Sku * soft_temp, dim=1)
                        wv = torch.softmax(Suk * soft_temp, dim=2)
                        Fu[c0:c1] = (wu * Sku).sum(1)
                        Bu[c0:c1] = (wv * Suk).sum(2)
            else:
                F = (A @ S) / cnt[:, None]
                Bm = (A @ S.t()) / cnt[:, None]
                Fu = F[:, u_t]
                Bu = Bm[:, u_t]
            F_u[k] = Fu
            B_u[k] = Bu
            del S, Mtr_k
        Mtr_tot /= len(KEYS)
        torch.cuda.empty_cache()
        return Mtr_tot, F_u, B_u

    def score_Q(self, Mtr, F_u, B_u, cfg: dict):
        """cfg keys: pmode, T_suc, w_hop2, wL, wR, w_l, w_pic, Tq, a."""
        Pbar = make_Pbar(Mtr, pmode=cfg.get("pmode", "peel"), T_suc=float(cfg.get("T_suc", 0.5)))
        Pbar_t = Pbar.t().contiguous()
        Pbar2 = (Pbar @ Pbar).contiguous()
        Pbar2_t = Pbar2.t().contiguous()
        hop2 = float(cfg.get("w_hop2", 0.3))
        wL, wR = float(cfg.get("wL", 1.0)), float(cfg.get("wR", 1.0))
        w_l, w_pic = float(cfg.get("w_l", 3.0)), float(cfg.get("w_pic", 1.0))
        Tq, a = float(cfg.get("Tq", 1.5)), float(cfg.get("a", 0.5))

        Q_out = {}
        norm_mode = cfg.get("norm_mode", "global")
        for k in KEYS:
            Fu, Bu = F_u[k], B_u[k]
            lp = Pbar_t @ Fu + hop2 * (Pbar2_t @ Fu)
            ls = Pbar @ Bu + hop2 * (Pbar2 @ Bu)
            if norm_mode == "row":
                lp = (lp - lp.mean(1, keepdim=True)) / lp.std(1, keepdim=True).clamp(min=1e-6)
                ls = (ls - ls.mean(1, keepdim=True)) / ls.std(1, keepdim=True).clamp(min=1e-6)
                lc = wL * lp + wR * ls
                lc = (lc - lc.mean()) / lc.std().clamp(min=1e-6)
            elif norm_mode == "rowF":
                Fn = (Fu - Fu.mean(1, keepdim=True)) / Fu.std(1, keepdim=True).clamp(min=1e-6)
                Bn = (Bu - Bu.mean(1, keepdim=True)) / Bu.std(1, keepdim=True).clamp(min=1e-6)
                lp = Pbar_t @ Fn + hop2 * (Pbar2_t @ Fn)
                ls = Pbar @ Bn + hop2 * (Pbar2 @ Bn)
                lp = (lp - lp.mean()) / lp.std().clamp(min=1e-6)
                ls = (ls - ls.mean()) / ls.std().clamp(min=1e-6)
                lc = wL * lp + wR * ls
                lc = (lc - lc.mean()) / lc.std().clamp(min=1e-6)
            else:  # global (exact ablate_scq: global std of sum before w_l)
                lc = wL * lp + wR * ls
                lc = (lc - lc.mean()) / lc.std().clamp(min=1e-6)
            lc = lc.t().contiguous()  # (N_u, G)
            Z = (w_l * lc + w_pic * self.ll_d[k]) / Tq
            Qn = sk_batched(Z, self.ones_u[k], self.m_c[k], n_iters=25).exp()
            Q_out[k] = (1 - a) * self.Q_init[k] + a * Qn
        return Q_out

    def preds_from_Q(self, Q_out, use_mbr=False):
        preds = {}
        for k in KEYS:
            preds[k] = Q_out[k][:self.recs[k].n_scored].argmax(1).cpu().numpy()
        return preds

    def cat_top1(self, preds):
        gt = np.concatenate([self.recs[k].gt_u[:self.recs[k].n_scored] for k in KEYS])
        pc = np.concatenate([preds[k] for k in KEYS])
        return float((pc == gt).mean())

    def cat_ocf(self, preds, B01):
        import sys
        if r"D:\WORK\siclink" not in sys.path:
            sys.path.insert(0, r"D:\WORK\siclink")
        import src.ocf.score as _ocs
        assert _ocs.__file__.startswith(r"D:\WORK\siclink\src")
        from src.ocf.score import score as ocf_score
        gt = np.concatenate([self.recs[k].gt_u[:self.recs[k].n_scored] for k in KEYS])
        pc = np.concatenate([preds[k] for k in KEYS])
        sc = []
        for st in range(0, len(pc), 2048):
            s = ocf_score(B01[pc[st:st + 2048]], B01[gt[st:st + 2048]], device="cuda:0", batch_size=128)
            sc.append(np.asarray(s).reshape(-1))
        return float(np.concatenate(sc).mean())

    def cleanup(self):
        for d in (self.ll_d, self.ones_u, self.m_c, self.Q_init, self.u_t, self.B0):
            d.clear()
        self.ll_raw.clear()
        torch.cuda.empty_cache()
