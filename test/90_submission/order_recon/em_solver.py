"""Joint soft-EM order solver across 8 recordings sharing 5 pass successor permutations.

Tensor conventions (explicit, consistent everywhere):
  P5[k]:    (G, 5, 5) indexed [c, s, p]. Slot s in 0..4: first K_c slots (K_c in {3,4}) are known train trials
            at pool rows st["k_rows5"][c, s]; remaining 5-K_c slots are missing-presentation slots.
            Doubly stochastic in (s, p) for each c.
  q_miss[k]:(G, 5) indexed [c, p] = sum_{s=K_c..4} P5[k][c, s, p].
  Q[k]:     (N_u, G) indexed [u, c]; row sums 1, col sums m_c = 5 - K_c.
  U[k]:     (5, G, Npool) indexed [p, c, pool_idx]; rows over pool sum to 1.
  P_succ:   (5, G, G) indexed [p, c, b] = P(succ_p(c) = b); doubly stochastic in (c, b).
  S_r:      (Npool, Npool) indexed [i, j] = evidence that trial j immediately follows trial i (i -> j).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from rehearsal import RecData, choose_mbr, score_rehearsal, load_bin_pics01, G

MICE = ("mice1", "mice2")
SESS = (1, 2, 3, 4)
RECS = [(m, s) for m in MICE for s in SESS]
OUT = Path(r"E:\siclink_work\order_recon")


def sk_batched(L: torch.Tensor, row_t: torch.Tensor, col_t: torch.Tensor, n_iters: int = 25):
    """Sinkhorn returning log P. L: (..., R, C). row_t/col_t: (R,)/(C,) shared or (B, R)/(B, C) batched."""
    lead = L.shape[:-2]
    R, C = L.shape[-2], L.shape[-1]
    Lb = L.reshape(-1, R, C)
    B = Lb.shape[0]
    if row_t.dim() == 1:
        rt = torch.log(row_t).view(1, R, 1).expand(B, R, 1)
    else:
        rt = torch.log(row_t).reshape(B, R, 1)
    if col_t.dim() == 1:
        ct = torch.log(col_t).view(1, 1, C).expand(B, 1, C)
    else:
        ct = torch.log(col_t).reshape(B, 1, C)
    lu = torch.zeros((B, R, 1), device=L.device, dtype=L.dtype)
    lv = torch.zeros((B, 1, C), device=L.device, dtype=L.dtype)
    for _ in range(n_iters):
        lu = rt - torch.logsumexp(Lb + lv, dim=2, keepdim=True)
        lv = ct - torch.logsumexp(Lb + lu, dim=1, keepdim=True)
    return (Lb + lu + lv).reshape(lead + (R, C))


def sk_sq(L: torch.Tensor, n_iters: int = 30, eye_mask: bool = False):
    Gg = L.shape[-1]
    Lb = L.clone()
    if eye_mask:
        Lb[..., torch.arange(Gg, device=L.device), torch.arange(Gg, device=L.device)] = -1e6
    for _ in range(n_iters):
        Lb = Lb - torch.logsumexp(Lb, dim=-1, keepdim=True)
        Lb = Lb - torch.logsumexp(Lb, dim=-2, keepdim=True)
    return Lb


class OrderEM:
    def __init__(
        self,
        fold: int | None = 0,
        device: str = "cuda",
        S_tag: str = "v1",
        OCF: np.ndarray | None = None,
        rec_subset: list | None = None,
    ):
        self.fold = fold
        self.device = device
        self.keys = rec_subset if rec_subset is not None else RECS
        self.recs = {k: RecData(k[0], k[1], fold=fold, device=device) for k in self.keys}
        self.S_cpu = {}
        for k in self.keys:
            m, s = k
            self.S_cpu[k] = np.load(OUT / f"S_link_{S_tag}_{m}_s{s}.npy", mmap_mode="r")
        if OCF is None:
            OCF = np.load(r"D:\data\siclink\work\cache\ocf_near_exact_2748.npy").astype(np.float32)
        self.OCF_np = OCF
        self._build_static_gpu()

    def _build_static_gpu(self):
        dev = self.device
        self.st = {}
        arange5 = torch.arange(5, device=dev)
        for k in self.keys:
            rec = self.recs[k]
            tr_pool = torch.as_tensor(rec.tr_rows_of_char, dtype=torch.long, device=dev)  # (G, 4)
            kmask = torch.as_tensor(rec.kmask, dtype=torch.bool, device=dev)  # (G, 4)
            K_c = kmask.sum(1).long()  # (G,)
            m_c = 5 - K_c
            # put known slots first (stable), keep original order among them
            perm = torch.argsort((~kmask).long(), dim=1, stable=True)
            tr_perm = torch.gather(tr_pool, 1, perm)  # (G, 4)
            k_rows5 = torch.zeros((G, 5), dtype=torch.long, device=dev)
            k_rows5[:, :4] = tr_perm
            k_rows5[:, 4] = tr_perm[:, 0]
            slot_valid = arange5[None, :] < K_c[:, None]  # (G, 5) [c, s]
            dummy_slot = ~slot_valid

            u_pool = torch.as_tensor(rec.u_pool, dtype=torch.long, device=dev)
            ll_u = torch.as_tensor(rec.ll_u, dtype=torch.float32, device=dev)
            ll_u = ll_u - ll_u.mean(1, keepdim=True)
            xm = torch.as_tensor(rec.x_np.mean(-1), dtype=torch.float32, device=dev)
            xm = (xm - xm.mean(0, keepdim=True)) / xm.std(0, keepdim=True).clamp(min=1e-5)

            self.st[k] = {
                "k_rows5": k_rows5,
                "slot_valid": slot_valid,
                "dummy_slot": dummy_slot,
                "K_c": K_c,
                "m_c": m_c.float(),
                "u_pool": u_pool,
                "ll_u": ll_u,
                "xm": torch.nn.functional.normalize(xm, dim=1),
                "Npool": rec.Npool,
                "N_u": len(rec.u_pool),
            }

    def compute_M_tr(self):
        """Train-only aggregate character link matrix from S_r and known train labels (for warm start)."""
        dev = self.device
        Mt = torch.zeros((G, G), device=dev, dtype=torch.float32)
        for k in self.keys:
            S = torch.from_numpy(np.array(self.S_cpu[k])).to(device=dev, dtype=torch.float32)
            S.fill_diagonal_(0.0)
            tg = torch.as_tensor(self.recs[k].tg_tr, dtype=torch.long, device=dev)
            ord_t = torch.argsort(tg, stable=True)
            Str = S.index_select(0, ord_t).index_select(1, ord_t)  # (10992, 10992)
            blk = Str.view(G, 4, G, 4).permute(0, 2, 1, 3).reshape(G, G, 16).mean(-1)
            blk = (blk - blk.mean(1, keepdim=True)) / blk.std(1, keepdim=True).clamp(min=1e-6)
            blk = (blk - blk.mean(0, keepdim=True)) / blk.std(0, keepdim=True).clamp(min=1e-6)
            Mt += blk
            del S, Str, blk
        Mt /= len(self.keys)
        Mt.clamp_(-4, 6)
        return Mt

    def init_state(self, init_mode="M_peel", T_succ_init=0.5, T_ll_init=1.0, M_tr=None):
        dev = self.device
        self.P_succ = torch.zeros((5, G, G), device=dev, dtype=torch.float32)
        if init_mode == "M_peel" and M_tr is not None:
            from scipy.optimize import linear_sum_assignment
            Mw = M_tr.detach().cpu().numpy().copy()
            np.fill_diagonal(Mw, -1e6)
            for p in range(5):
                Z = torch.as_tensor(Mw / T_succ_init, dtype=torch.float32, device=dev)
                logP = sk_sq(Z, n_iters=40, eye_mask=True)
                self.P_succ[p] = logP.exp()
                r, c = linear_sum_assignment(-logP.cpu().numpy())
                Mw[r, c] = -1e6  # remove assigned edges for next pass peeling
        else:
            self.P_succ[:] = 1.0 / G

        self.P5 = {}
        self.Q = {}
        for k in self.keys:
            st = self.st[k]
            Zq = st["ll_u"] / T_ll_init
            logPq = sk_batched(Zq, torch.ones(st["N_u"], device=dev), st["m_c"], n_iters=30)
            self.Q[k] = logPq.exp()
            Z5 = torch.zeros((G, 5, 5), device=dev, dtype=torch.float32)
            # tiny non-uniformity via link? start near-uniform so pass labels emerge symmetric-free via P_succ asymmetry
            P5 = sk_batched(Z5, torch.ones(G, 5, device=dev), torch.ones(5, device=dev), n_iters=20).exp()
            self.P5[k] = P5

    def _build_U_and_qmiss(self, k, P5k, Qk):
        """P5k: (G, 5, 5) [c, s, p]; Qk: (N_u, G) [u, c]. Returns U (5, G, Npool) [p, c, pool], q_miss (G, 5) [c, p]."""
        st = self.st[k]
        Npool = st["Npool"]
        U = torch.zeros((5, G, Npool), device=self.device, dtype=torch.float32)
        w_known = (P5k * st["slot_valid"][:, :, None].float()).permute(2, 0, 1)  # (5, G, 5) [p, c, s]
        p_idx = torch.arange(5, device=self.device)[:, None, None].expand(5, G, 5).reshape(-1)
        c_idx = torch.arange(G, device=self.device)[None, :, None].expand(5, G, 5).reshape(-1)
        s_idx = torch.arange(5, device=self.device)[None, None, :].expand(5, G, 5).reshape(-1)
        pool_idx = st["k_rows5"][c_idx, s_idx]  # (5*G*5,) pool rows
        flat_index = (p_idx * G + c_idx) * Npool + pool_idx
        U.reshape(-1).index_add_(0, flat_index, w_known.reshape(-1))

        q_miss = (P5k * st["dummy_slot"][:, :, None].float()).sum(dim=1)  # (G, 5) [c, p]
        u_part = Qk.t().unsqueeze(0) * (q_miss.t().unsqueeze(2) / st["m_c"].view(1, -1, 1))  # (5, G, N_u)
        U[:, :, st["u_pool"]] = u_part
        return U, q_miss

    def evaluate_current(self, bin_pics01, th=0.5):
        OCF_t = torch.as_tensor(self.OCF_np, dtype=torch.float32, device=self.device)
        preds = self.decode_t3(OCF_t, th)
        return score_rehearsal(preds, self.recs, bin_pics01), preds

    @torch.no_grad()
    def export_state(self):
        """Return CPU numpy copies of P_succ (5,G,G), P5 per key (G,5,5), Q per key (N_u,G)."""
        out = {"P_succ": self.P_succ.detach().cpu().numpy().copy(), "keys": list(self.keys), "fold": self.fold}
        for k in self.keys:
            tag = f"{k[0]}_s{k[1]}"
            out[f"P5_{tag}"] = self.P5[k].detach().cpu().numpy().copy()
            out[f"Q_{tag}"] = self.Q[k].detach().cpu().numpy().copy()
        return out

    @torch.no_grad()
    def decode_t3(self, OCF_T=None, th: float = 0.5):
        preds = {}
        for k in self.keys:
            Qk = self.Q[k]
            if OCF_T is not None:
                mx = Qk.max(1).values
                top = Qk.argmax(1)
                mbr = (Qk @ OCF_T).argmax(1)
                c = torch.where(mx > th, top, mbr).cpu().numpy()
            else:
                c = Qk.argmax(1).cpu().numpy()
            preds[k] = c
        return preds

    @torch.no_grad()
    def run_em(
        self,
        n_iters: int = 20,
        w_pic: float = 1.0,
        w_link_q: float = 3.0,
        w_hop2: float = 0.3,
        w_ctx: float = 0.0,
        w_Mprior: float = 0.0,
        w_rep: float = 3.0,
        T_link0: float = 1.0,
        T_link_end: float = 0.4,
        T_pass: float = 1.0,
        T_q0: float = 1.0,
        T_q_end: float = 0.6,
        damp: float = 0.5,
        hard_succ_after: int = 0,
        hard_succ_temp: float = 0.2,
        eval_every: int = 1,
        ocf_th: float = 0.5,
        M_tr=None,
        verbose: bool = True,
    ):
        dev = self.device
        bin_pics01 = load_bin_pics01()
        OCF_T = torch.as_tensor(self.OCF_np, dtype=torch.float32, device=dev)
        Mt = M_tr.to(dev) if M_tr is not None else None

        # Baseline eval before EM
        res0, _ = self.evaluate_current(bin_pics01, th=ocf_th)
        if verbose:
            print(f"[init] hidden acc={res0['top1']:.4f} (m1 {res0['top1_m1']:.3f}, m2 {res0['top1_m2']:.3f}) OCF={res0['ocf']:.2f} (m1 {res0['ocf_m1']:.2f}, m2 {res0['ocf_m2']:.2f})", flush=True)
        hist = [{"it": -1, **res0}]

        arangeG = torch.arange(G, device=dev)
        for it in range(n_iters):
            t0 = time.time()
            frac = it / max(1, n_iters - 1)
            T_link = T_link0 * ((T_link_end / T_link0) ** frac)
            T_q = T_q0 * ((T_q_end / T_q0) ** frac)

            P_succ_prev = self.P_succ.clone()
            P_pred_prev = P_succ_prev.transpose(1, 2).contiguous()  # [p, c, a]
            sum_succ = P_succ_prev.sum(0)  # (G, G)

            L_p = torch.zeros((5, G, G), device=dev, dtype=torch.float32)
            L_tr5_new = {}
            L_Q_new = {}

            for k in self.keys:
                st = self.st[k]
                S_r = torch.from_numpy(np.array(self.S_cpu[k])).to(device=dev, dtype=torch.float32)  # (Npool, Npool)
                S_r.fill_diagonal_(0.0)  # a trial never follows itself
                U, q_miss = self._build_U_and_qmiss(k, self.P5[k], self.Q[k])

                score_tr_p = torch.zeros((5, G, st["Npool"]), device=dev, dtype=torch.float32)
                for p in range(5):
                    Up = U[p]
                    F_out = Up @ S_r  # [c, j]: score char c's pass-p trial -> trial j
                    B_into_T = Up @ S_r.T  # [b, i]: score trial i -> char b's pass-p trial (transpose of B_into)

                    L_p[p] += F_out @ Up.T

                    L_left = P_pred_prev[p] @ F_out  # [c, i]: pred_p[c]'s trial -> trial i
                    L_right = P_succ_prev[p] @ B_into_T  # [c, i]: trial i -> succ_p[c]'s trial
                    sc1 = L_left + L_right
                    if w_hop2 > 0:
                        P_pred2 = P_pred_prev[p] @ P_pred_prev[p]
                        P_succ2 = P_succ_prev[p] @ P_succ_prev[p]
                        sc1 = sc1 + w_hop2 * ((P_pred2 @ F_out) + (P_succ2 @ B_into_T))
                    if w_ctx > 0:
                        xmU = Up @ st["xm"]  # (G, U_dim)
                        xm_pool = st["xm"]  # (Npool, U_dim)
                        ctx_l = (P_pred_prev[p] @ xmU) @ xm_pool.T
                        ctx_r = (P_succ_prev[p] @ xmU) @ xm_pool.T
                        sc1 = sc1 + w_ctx * (ctx_l + ctx_r)
                    score_tr_p[p] = sc1

                # Global standardization per recording (preserves relative confidence across trials/slots, prevents tiny-scale drowning by ll_u)
                mu_sc = score_tr_p.mean()
                sd_sc = score_tr_p.std().clamp(min=1e-6)
                score_tr_p = (score_tr_p - mu_sc) / sd_sc

                # L_tr5[c, s, p] = score_tr_p[p][c, k_rows5[c, s]] (explicit gather per s)
                Ltr = torch.zeros((G, 5, 5), device=dev, dtype=torch.float32)  # [c, s, p]
                for s in range(5):
                    Ltr[:, s, :] = score_tr_p[:, arangeG, st["k_rows5"][:, s]].T  # [5_p, G] -> .T [G, 5_p]
                L_tr5_new[k] = Ltr

                # Q link score: convex average over missing passes of slot score (weights q_miss[c,p]/m_c[c])
                slot_u = score_tr_p[:, :, st["u_pool"]]  # (5_p, G_c, N_u) [p, c, u]
                w_pass = (q_miss / st["m_c"][:, None].clamp(min=1.0)).t()  # (5_p, G_c) sums to 1 over p for each c
                Sc_Q = torch.einsum("pc,pcu->uc", w_pass, slot_u)
                Sc_Q = (Sc_Q - Sc_Q.mean()) / Sc_Q.std().clamp(min=1e-6)  # global std=1, keeps sample-wise confidence
                L_Q_new[k] = (w_link_q * Sc_Q + w_pic * st["ll_u"]) / T_q

                del S_r, U, score_tr_p, slot_u

            # Update P_succ
            new_Psucc = []
            for p in range(5):
                other = sum_succ - P_succ_prev[p]
                Lp = L_p[p]
                # double-standardize link matrix over (c, b) to kill hub biases and normalize variance to 1
                for _ in range(2):
                    Lp = (Lp - Lp.mean(1, keepdim=True)) / Lp.std(1, keepdim=True).clamp(min=1e-6)
                    Lp = (Lp - Lp.mean(0, keepdim=True)) / Lp.std(0, keepdim=True).clamp(min=1e-6)
                Zp = Lp / T_link - w_rep * other
                if Mt is not None and w_Mprior > 0:
                    Zp = Zp + (w_Mprior / T_link) * Mt
                logPp = sk_sq(Zp, n_iters=35, eye_mask=True)
                Pp = logPp.exp()
                if hard_succ_after > 0 and it >= hard_succ_after:
                    logPp2 = sk_sq(torch.log(Pp.clamp(min=1e-12)) / hard_succ_temp, n_iters=35, eye_mask=True)
                    Pp = logPp2.exp()
                Pp = (1 - damp) * P_succ_prev[p] + damp * Pp
                new_Psucc.append(Pp)
            self.P_succ = torch.stack(new_Psucc, 0)

            # Update P5 and Q
            P5_new = {}
            Q_new = {}
            ones5 = torch.ones(5, device=dev)
            onesG5 = torch.ones(G, 5, device=dev)
            for k in self.keys:
                st = self.st[k]
                Z5 = L_tr5_new[k] / T_pass
                Z5 = torch.where(st["slot_valid"][:, :, None], Z5, torch.zeros_like(Z5))
                logP5 = sk_batched(Z5, ones5, ones5, n_iters=25).exp()  # row_t over s dim (-2), col_t over p dim (-1)
                # In sk_batched L: (..., R, C) with R=s (dim 1), C=p (dim 2) -> row_t is size-5 for s, col_t size-5 for p: correct!
                P5c = (1 - damp) * self.P5[k] + damp * logP5
                P5_new[k] = P5c

                Zq = L_Q_new[k]
                logPq = sk_batched(Zq, torch.ones(st["N_u"], device=dev), st["m_c"], n_iters=25)
                Q_new[k] = (1 - damp) * self.Q[k] + damp * logPq.exp()

            self.P5 = P5_new
            self.Q = Q_new

            do_eval = self.fold is not None and (it % eval_every == 0 or it == n_iters - 1)
            msg = f"it {it:2d} Tl={T_link:.3f} Tq={T_q:.3f} t={time.time()-t0:.1f}s"
            if do_eval:
                res, _ = self.evaluate_current(bin_pics01, th=ocf_th)
                hist.append({"it": it, **res})
                msg += f" | acc={res['top1']:.4f} (m1 {res['top1_m1']:.3f}, m2 {res['top1_m2']:.3f}) OCF={res['ocf']:.2f} (m1 {res['ocf_m1']:.2f}, m2 {res['ocf_m2']:.2f})"
            if verbose:
                print(msg, flush=True)
        return hist
