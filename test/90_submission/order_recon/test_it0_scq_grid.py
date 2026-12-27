"""Reproduce exact it-0 link context score from em_solver and sweep fusion/damping feedback-free.

Uses exact em_solver._build_U_and_qmiss at P5 uniform and Q_init (image Sinkhorn), plus P_succ from M_peel.
Screen grid by instant top-1 accuracy on hidden labels; compute official exact OCF on top-5 only.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
sys.path.insert(0, r"D:\WORK\siclink\test\90_submission\order_recon")
sys.path.insert(0, r"D:\WORK\siclink")
from gpu_lock import gpu_session

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import src.ocf.score as _ocs
assert _ocs.__file__.startswith(r"D:\WORK\siclink\src")
from src.ocf.score import score as ocf_score

from em_solver import OrderEM, sk_batched, G


def compute_scq_at_init(em, T_link=1.0, w_hop2=0.3):
    """Exact copy of em_solver.run_em scoring step given current em.P5, em.Q, em.P_succ."""
    dev = em.device
    P_succ_prev = em.P_succ.clone()
    P_pred_prev = P_succ_prev.transpose(1, 2).contiguous()
    L_Q = {}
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
            sc1 = (P_pred_prev[p] @ F_out) + (P_succ_prev[p] @ B_into_T)
            if w_hop2 > 0:
                P_pred2 = P_pred_prev[p] @ P_pred_prev[p]
                P_succ2 = P_succ_prev[p] @ P_succ_prev[p]
                sc1 = sc1 + w_hop2 * ((P_pred2 @ F_out) + (P_succ2 @ B_into_T))
            score_tr_p[p] = sc1
        score_tr_p = (score_tr_p - score_tr_p.mean()) / score_tr_p.std().clamp(min=1e-6)
        slot_u = score_tr_p[:, :, st["u_pool"]]
        w_pass = (q_miss / st["m_c"][:, None].clamp(min=1.0)).t()
        Sc_Q = torch.einsum("pc,pcu->uc", w_pass, slot_u)
        Sc_Q = (Sc_Q - Sc_Q.mean()) / Sc_Q.std().clamp(min=1e-6)
        L_Q[k] = Sc_Q.cpu()  # store on CPU (tiny: 8*36MB = 290MB) to free GPU
        del S_r, U, score_tr_p, slot_u
    torch.cuda.empty_cache()
    return L_Q


def main():
    t0 = time.time()
    with gpu_session():
        try:
            bin_u8 = np.load(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset\train\pictures.npz")["images"]
            B01 = (bin_u8 >= 128).astype(np.float32)

            candidates = []
            for S_tag in ("v3", "v1"):
                em = OrderEM(fold=0, device="cuda", S_tag=S_tag)
                M_tr = em.compute_M_tr()
                gt_cat = np.concatenate([em.recs[k].gt_u[:em.recs[k].n_scored] for k in em.keys])
                gt_t = torch.as_tensor(gt_cat, device="cuda")

                for T_suc in (0.5, 0.25):
                    em.init_state(init_mode="M_peel", M_tr=M_tr, T_succ_init=T_suc, T_ll_init=1.0)
                    Q_init = {k: em.Q[k].detach().clone() for k in em.keys}
                    L_Q = compute_scq_at_init(em, w_hop2=0.3)  # CPU tensors (N_u, G)
                    L_Q_gpu = {k: L_Q[k].to(device="cuda") for k in em.keys}

                    # Form 1: exact em run_em formula at iter 0: Z = (w_l*Sc_Q + w_pic*ll_u)/T_q, Qn = sinkhorn(Z), Q = (1-a)*Q_init + a*Qn
                    for w_l in (1.0, 2.0, 3.0, 5.0, 8.0):
                        for w_pic in (1.0, 2.0):
                            for T_q in (0.5, 1.0, 1.5):
                                for a in (0.5, 1.0):
                                    preds = []
                                    for k in em.keys:
                                        st = em.st[k]
                                        Z = (w_l * L_Q_gpu[k] + w_pic * st["ll_u"]) / T_q
                                        Qn = sk_batched(Z, torch.ones(st["N_u"], device="cuda"), st["m_c"], n_iters=25).exp()
                                        Q = (1 - a) * Q_init[k] + a * Qn
                                        n = em.recs[k].n_scored
                                        preds.append(Q[:n].argmax(1).cpu().numpy())
                                    pc = np.concatenate(preds)
                                    acc = float((pc == gt_cat).mean())
                                    candidates.append((acc, S_tag, T_suc, "logit_sink", w_l, w_pic, T_q, a, pc))

                    # Form 2: convex mix of posteriors: Q = (1-a)*Q_init + a*sinkhorn(Sc_Q / T_q + ll_u/T_ll) etc. (test mix weight on Sc_Q in prob space via softmax)
                    for w_l in (1.0, 2.0, 4.0):
                        for T_q in (0.4, 0.8):
                            # link-only Sinkhorn posterior
                            Ql = {}
                            for k in em.keys:
                                st = em.st[k]
                                Z = (w_l * L_Q_gpu[k]) / T_q
                                Ql[k] = sk_batched(Z, torch.ones(st["N_u"], device="cuda"), st["m_c"], n_iters=25).exp()
                            for a in (0.2, 0.4, 0.6):
                                # mix with image Sinkhorn at various sharpness (Q_init is T_ll=1); also mix argmax weighted by probs
                                for w_pi in (1.0, 3.0, 6.0):
                                    preds = []
                                    for k in em.keys:
                                        Q = Q_init[k] + w_pi * a * Ql[k] + w_l * 0.0  # linear posterior mixture then argmax (or MBR later)
                                        Qm = a * Ql[k] + (1 - a) * Q_init[k]
                                        n = em.recs[k].n_scored
                                        preds.append(Qm[:n].argmax(1).cpu().numpy())
                                    break
                                preds = []
                                for k in em.keys:
                                    Qm = a * Ql[k] + (1 - a) * Q_init[k]
                                    n = em.recs[k].n_scored
                                    preds.append(Qm[:n].argmax(1).cpu().numpy())
                                pc = np.concatenate(preds)
                                acc = float((pc == gt_cat).mean())
                                candidates.append((acc, S_tag, T_suc, "prob_mix", w_l, 1.0, T_q, a, pc))
                    del L_Q_gpu
                    torch.cuda.empty_cache()

                candidates_all_for_tag = candidates
                # free em GPU tensors before next S_tag loop but keep within lock
                del em, M_tr
                torch.cuda.empty_cache()

            candidates.sort(key=lambda x: -x[0])
            print(f"Screened {len(candidates)} combos in {time.time()-t0:.0f}s. TOP 15:", flush=True)
            # Compute exact OCF on top 5 distinct parameter sets
            seen = set()
            top_uniq = []
            for c in candidates:
                key = (c[1], c[2], c[3], c[4], c[5], c[6], c[7])
                if key not in seen:
                    seen.add(key)
                    top_uniq.append(c)
                if len(top_uniq) >= 5:
                    break
            out_rows = []
            for idx, c in enumerate(candidates[:15]):
                acc, S_tag, T_suc, form, w_l, w_pic, T_q, a, pc = c
                print(f"  #{idx+1}: top1={acc:.4f} ({S_tag} Ts={T_suc} {form} w_l={w_l} w_pic={w_pic} Tq={T_q} a={a})", flush=True)
            for idx, c in enumerate(top_uniq):
                acc, S_tag, T_suc, form, w_l, w_pic, T_q, a, pc = c
                ocf_vals = []
                for st_i in range(0, len(pc), 2048):
                    pe = pc[st_i:st_i + 2048]
                    gt_c = gt_cat[st_i:st_i + 2048]
                    ocf_vals.append(ocf_score(B01[pe], B01[gt_c], device="cuda:0", batch_size=128))
                ocf_m = float(np.concatenate(ocf_vals).mean())
                print(f"  [EXACT OCF #{idx+1}] OCF={ocf_m:.2f}, top1={acc:.4f} ({S_tag} Ts={T_suc} {form} w_l={w_l} w_pic={w_pic} Tq={T_q} a={a})", flush=True)
                out_rows.append({"ocf": ocf_m, "acc": acc, "S_tag": S_tag, "T_suc": T_suc, "form": form, "w_l": w_l, "w_pic": w_pic, "T_q": T_q, "a": a})
            with open(r"E:\siclink_work\order_recon\it0_scq_grid.json", "w") as f:
                json.dump(out_rows, f, indent=2)
        finally:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
