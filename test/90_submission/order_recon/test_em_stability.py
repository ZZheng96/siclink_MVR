"""Controlled soft-EM stability experiments starting from the successful iter-0 regime.

Key differences from run_em:
- Explicit per-variable damping (damp_succ, damp_pass, damp_q) and constant (non-annealed-hard) temperatures.
- P_succ anchored to train-only link matrix M_tr (no self-reinforcement from noisy Q) and cross-pass repulsion.
- Soft P5 updates (higher T_pass, small damp_pass, or frozen near uniform).
- Each config runs in its own FIFO gpu_session block with full CUDA cleanup on exit.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
sys.path.insert(0, r"D:\WORK\siclink\test\90_submission\order_recon")
from gpu_lock import gpu_session

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from em_solver import OrderEM, sk_batched, sk_sq, G


def run_stable(em: OrderEM, M_tr, cfg: dict):
    dev = em.device
    from rehearsal import load_bin_pics01, score_rehearsal, choose_mbr
    bin_pics01 = load_bin_pics01()
    OCF_t = torch.as_tensor(em.OCF_np, dtype=torch.float32, device=dev)
    Mt = M_tr.to(dev)

    n_iters = cfg.get("n_iters", 10)
    w_pic = cfg.get("w_pic", 1.0)
    w_link_q = cfg.get("w_link_q", 2.0)
    w_hop2 = cfg.get("w_hop2", 0.3)
    w_Mprior = cfg.get("w_Mprior", 0.5)
    w_rep = cfg.get("w_rep", 1.0)
    T_link = cfg.get("T_link", 0.5)
    T_pass = cfg.get("T_pass", 2.0)
    T_q = cfg.get("T_q", 1.0)
    damp_succ = cfg.get("damp_succ", 0.3)
    damp_pass = cfg.get("damp_pass", 0.1)
    damp_q = cfg.get("damp_q", 0.5)
    freeze_succ = cfg.get("freeze_succ", False)
    freeze_pass = cfg.get("freeze_pass", False)

    arangeG = torch.arange(G, device=dev)
    hist = []

    def evaluate(it, tag=""):
        preds = em.decode_t3(OCF_t, th=0.5)
        res = score_rehearsal(preds, em.recs, bin_pics01)
        # Also raw argmax of Q (no MBR) and confidence stats
        p_argmax = em.decode_t3(None)
        p_cat = np.concatenate([p_argmax[k][:em.recs[k].n_scored] for k in em.keys])
        g_cat = np.concatenate([em.recs[k].gt_u[:em.recs[k].n_scored] for k in em.keys])
        am_acc = float((p_cat == g_cat).mean())
        qmax = float(np.mean([em.Q[k].max(1).values.mean().item() for k in em.keys]))
        smax = float(em.P_succ.max(2).values.mean().item())
        p5max = float(np.mean([em.P5[k].max(2).values.mean().item() for k in em.keys]))
        hist.append({"it": it, **res, "acc_argmax": am_acc, "qmax": qmax, "smax": smax, "p5max": p5max})
        print(f"it {it:2d}: OCF={res['ocf']:.2f} (m1 {res['ocf_m1']:.2f} m2 {res['ocf_m2']:.2f}) | MBR acc={res['top1']:.4f} argmax acc={am_acc:.4f} | qmax={qmax:.3f} smax={smax:.3f} p5max={p5max:.3f}", flush=True)

    evaluate(-1)

    for it in range(n_iters):
        t0 = time.time()
        P_succ_prev = em.P_succ.clone()
        P_pred_prev = P_succ_prev.transpose(1, 2).contiguous()
        sum_succ = P_succ_prev.sum(0)

        L_p = torch.zeros((5, G, G), device=dev, dtype=torch.float32)
        L_tr5_new, L_Q_new = {}, {}

        for k in em.keys:
            st = em.st[k]
            S_r = torch.from_numpy(np.array(em.S_cpu[k])).to(device=dev, dtype=torch.float32)
            S_r.fill_diagonal_(0.0)
            U, q_miss = em._build_U_and_qmiss(k, em.P5[k], em.Q[k])

            score_tr_p = torch.zeros((5, G, st["Npool"]), device=dev, dtype=torch.float32)
            for p in range(5):
                Up = U[p]
                F_out = Up @ S_r
                B_into_T = Up @ S_r.T
                L_p[p] += F_out @ Up.T
                L_left = P_pred_prev[p] @ F_out
                L_right = P_succ_prev[p] @ B_into_T
                sc1 = L_left + L_right
                if w_hop2 > 0:
                    P_pred2 = P_pred_prev[p] @ P_pred_prev[p]
                    P_succ2 = P_succ_prev[p] @ P_succ_prev[p]
                    sc1 = sc1 + w_hop2 * ((P_pred2 @ F_out) + (P_succ2 @ B_into_T))
                score_tr_p[p] = sc1

            score_tr_p = (score_tr_p - score_tr_p.mean()) / score_tr_p.std().clamp(min=1e-6)
            Ltr = torch.zeros((G, 5, 5), device=dev, dtype=torch.float32)
            for s in range(5):
                Ltr[:, s, :] = score_tr_p[:, arangeG, st["k_rows5"][:, s]].T
            L_tr5_new[k] = Ltr

            slot_u = score_tr_p[:, :, st["u_pool"]]
            w_pass = (q_miss / st["m_c"][:, None].clamp(min=1.0)).t()
            Sc_Q = torch.einsum("pc,pcu->uc", w_pass, slot_u)
            Sc_Q = (Sc_Q - Sc_Q.mean()) / Sc_Q.std().clamp(min=1e-6)
            L_Q_new[k] = (w_link_q * Sc_Q + w_pic * st["ll_u"]) / T_q

            del S_r, U, score_tr_p, slot_u

        if not freeze_succ:
            new_Psucc = []
            for p in range(5):
                other = sum_succ - P_succ_prev[p]
                Lp = L_p[p]
                for _ in range(2):
                    Lp = (Lp - Lp.mean(1, keepdim=True)) / Lp.std(1, keepdim=True).clamp(min=1e-6)
                    Lp = (Lp - Lp.mean(0, keepdim=True)) / Lp.std(0, keepdim=True).clamp(min=1e-6)
                Zp = Lp / T_link + w_Mprior * Mt - w_rep * other
                logPp = sk_sq(Zp, n_iters=40, eye_mask=True)
                Pp = logPp.exp()
                Pp = (1 - damp_succ) * P_succ_prev[p] + damp_succ * Pp
                new_Psucc.append(Pp)
            em.P_succ = torch.stack(new_Psucc, 0)

        P5_new, Q_new = {}, {}
        ones5 = torch.ones(5, device=dev)
        for k in em.keys:
            st = em.st[k]
            if not freeze_pass:
                Z5 = L_tr5_new[k] / T_pass
                Z5 = torch.where(st["slot_valid"][:, :, None], Z5, torch.zeros_like(Z5))
                P5t = sk_batched(Z5, ones5, ones5, n_iters=30).exp()
                P5_new[k] = (1 - damp_pass) * em.P5[k] + damp_pass * P5t
            else:
                P5_new[k] = em.P5[k]

            Zq = L_Q_new[k]
            logPq = sk_batched(Zq, torch.ones(st["N_u"], device=dev), st["m_c"], n_iters=40)
            Q_new[k] = (1 - damp_q) * em.Q[k] + damp_q * logPq.exp()

        em.P5 = P5_new
        em.Q = Q_new
        evaluate(it)

    return hist


def main():
    configs = [
        dict(name="A_freezePass_anchorSucc", freeze_pass=True, freeze_succ=False, damp_succ=0.3, damp_q=0.5,
             w_link_q=2.0, w_pic=1.0, w_Mprior=0.5, T_link=0.5, T_q=1.0, w_rep=1.0, n_iters=10),
        dict(name="B_freezeSucc_softPass", freeze_pass=False, freeze_succ=True, damp_pass=0.2, damp_q=0.5,
             w_link_q=2.0, w_pic=1.0, T_pass=2.0, T_q=1.0, n_iters=10),
        dict(name="C_allSoft_anchored", freeze_pass=False, freeze_succ=False, damp_succ=0.25, damp_pass=0.15, damp_q=0.5,
             w_link_q=2.0, w_pic=1.0, w_Mprior=0.5, T_link=0.5, T_pass=2.0, T_q=1.0, w_rep=1.0, n_iters=10),
        dict(name="D_allSoft_link4", freeze_pass=False, freeze_succ=False, damp_succ=0.3, damp_pass=0.2, damp_q=0.5,
             w_link_q=4.0, w_pic=1.0, w_Mprior=0.5, T_link=0.5, T_pass=1.5, T_q=1.0, w_rep=1.5, n_iters=10),
    ]
    summary = []
    for cfg in configs:
        print(f"\n######## STABILITY {cfg['name']} ########", flush=True)
        with gpu_session():
            em = None
            M_tr = None
            try:
                em = OrderEM(fold=0, device="cuda", S_tag="v3")
                M_tr = em.compute_M_tr()
                # Normalize M_tr once for w_Mprior (make row/col double-z like Lp)
                for _ in range(2):
                    M_tr = (M_tr - M_tr.mean(1, keepdim=True)) / M_tr.std(1, keepdim=True).clamp(min=1e-6)
                    M_tr = (M_tr - M_tr.mean(0, keepdim=True)) / M_tr.std(0, keepdim=True).clamp(min=1e-6)
                em.init_state(init_mode="M_peel", M_tr=M_tr, T_succ_init=0.5)
                hist = run_stable(em, M_tr, cfg)
                Path(rf"E:\siclink_work\order_recon\em_stab_{cfg['name']}.json").write_text(
                    json.dumps({"cfg": cfg, "hist": hist}, indent=2), encoding="utf-8")
                np.savez(rf"E:\siclink_work\order_recon\em_stab_{cfg['name']}_state.npz", **em.export_state())
                summary.append({"name": cfg["name"], "best_ocf": max(h["ocf"] for h in hist), "best_acc": max(h["top1"] for h in hist)})
            except Exception as e:
                import traceback
                traceback.print_exc()
            finally:
                if em is not None:
                    em.P_succ = None
                    em.P5 = {}
                    em.Q = {}
                    em.st = {}
                em = None
                M_tr = None
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        print(f"Summary so far: {summary}", flush=True)
    print("STABILITY SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
