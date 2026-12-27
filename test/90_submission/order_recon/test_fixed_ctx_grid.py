"""Feedback-free context scoring for T3 unknown trials + fast exact-OCF grid search.

Context distributions U_tr[p][c] use ONLY known train trials of char c (never Q of unknown trials) ->
no self-reinforcement loop from guesses on guesses. P_succ fixed from M_peel of train-only M_tr.
Compare pass aggregations: mean_p vs lse_p (best-pass emphasis). Sweep (w_link_q, T_q, T_succ_init, S_tag).

Uses official src.ocf.score in-process (asserts src path to avoid v10_port shadowing).
"""
from __future__ import annotations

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
assert _ocs.__file__.startswith(r"D:\WORK\siclink\src"), f"wrong src: {_ocs.__file__}"
from src.ocf.score import score as ocf_score

from em_solver import OrderEM, sk_batched, sk_sq, G, RECS


def main():
    dev = "cuda"
    t0 = time.time()
    with gpu_session():
        try:
            em = OrderEM(fold=0, device=dev, S_tag="v3")
            bin_u8 = np.load(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset\train\pictures.npz")["images"]
            B01 = torch.as_tensor(((bin_u8 >= 128).astype(np.float32)), device=dev)
            OCF = torch.as_tensor(em.OCF_np, dtype=torch.float32, device=dev)

            # Precompute S_r on GPU one at a time per S_tag and build Sc_Q for fold 0
            results = []
            for S_tag in ("v3", "v1"):
                em.S_cpu = {k: np.load(rf"E:\siclink_work\order_recon\S_link_{S_tag}_{k[0]}_s{k[1]}.npy", mmap_mode="r") for k in em.keys}
                M_tr = em.compute_M_tr()  # already row/col z-scored
                # Build train-only U_tr context and F_out_tr, B_in_tr per recording (shared across P_succ inits!)
                tr_ctx = {}
                for k in em.keys:
                    st = em.st[k]
                    Npool = st["Npool"]
                    S_r = torch.from_numpy(np.array(em.S_cpu[k])).to(device=dev, dtype=torch.float32)
                    S_r.fill_diagonal_(0.0)
                    # U_tr[p][c]: uniform over char c's known train pool rows k_rows5[c, 0..K_c-1]
                    Kf = st["K_c"].float().clamp(min=1)  # (G,)
                    w_tr = (st["slot_valid"].float() / Kf[:, None])  # (G, 5) sums to 1 per char c over s
                    U_tr = torch.zeros((5, G, Npool), device=dev, dtype=torch.float32)
                    for p in range(5):
                        # add weights into columns k_rows5[c, s] for valid slots
                        U_p = torch.zeros((G, Npool), device=dev)
                        for s in range(5):
                            # weight for slot s across all chars (G,) -> scatter to [c, k_rows5[c, s]]
                            U_p[torch.arange(G, device=dev), st["k_rows5"][:, s]] += w_tr[:, s]
                        U_tr[p] = U_p
                    # F_out_tr[p][c, j] = score char c's pass-p trial -> trial j (from train-only context)
                    # Instead of storing 5*(2*150MB) per rec for all 8 recs (2.4GB - fits!), store per rec and compute Sc_Q on the fly per P_succ init? Recompute U@S for each init is expensive; cache F_out_tr and B_in_tr on GPU (~2.4GB total) - fits in 16GB!
                    F_tr = torch.stack([U_tr[p] @ S_r for p in range(5)], 0)  # (5, G, Npool)
                    B_tr = torch.stack([U_tr[p] @ S_r.T for p in range(5)], 0)  # (5, G, Npool)
                    tr_ctx[k] = (F_tr.cpu().numpy().astype(np.float16), B_tr.cpu().numpy().astype(np.float16))
                    del S_r, U_tr, F_tr, B_tr
                    torch.cuda.empty_cache()
                print(f"Built train-only context tensors for S_tag={S_tag} (t={time.time()-t0:.0f}s)", flush=True)

                # Prebuild ground truth tensors for scoring fold 0
                gt_cat_np = np.concatenate([em.recs[k].gt_u[:em.recs[k].n_scored] for k in em.keys])
                gt_idx_per_k = []
                off = 0
                for k in em.keys:
                    n = em.recs[k].n_scored
                    gt_idx_per_k.append((off, off + n))
                    off += n

                for T_succ_init in (0.5, 0.25, 0.15):
                    em.init_state(init_mode="M_peel", M_tr=M_tr, T_succ_init=T_succ_init, T_ll_init=1.0)
                    P_succ = em.P_succ.clone()  # (5, G, G)
                    P_pred = P_succ.transpose(1, 2).contiguous()

                    # Compute per-recording sc_tr[p, c, i] on unknown trials u_pool -> slot_u (5, G, N_u)
                    slot_u_per_k = {}
                    for k in em.keys:
                        st = em.st[k]
                        F_tr = torch.from_numpy(tr_ctx[k][0].astype(np.float32)).to(device=dev)
                        B_tr = torch.from_numpy(tr_ctx[k][1].astype(np.float32)).to(device=dev)
                        slot_u = torch.empty((5, G, st["N_u"]), device=dev, dtype=torch.float32)
                        for p in range(5):
                            sc_p = (P_pred[p] @ F_tr[p]) + (P_succ[p] @ B_tr[p])  # (G, Npool)
                            slot_u[p] = sc_p[:, st["u_pool"]]
                        slot_u = (slot_u - slot_u.mean()) / slot_u.std().clamp(min=1e-6)
                        slot_u_per_k[k] = slot_u.cpu()  # store on CPU; move to GPU per grid step
                        del F_tr, B_tr, slot_u
                    torch.cuda.empty_cache()

                    for pass_agg in ("mean", "lse0.5", "lse0.2"):
                        # Build base Sc_Q dict per k
                        Sc_base = {}
                        for k in em.keys:
                            su = slot_u_per_k[k].to(device=dev)  # (5, G, N_u)
                            if pass_agg == "mean":
                                sc = su.mean(0).t()  # (N_u, G)
                            else:
                                tp = float(pass_agg[3:])
                                sc = (torch.logsumexp(su / tp, dim=0) * tp).t()
                            sc = (sc - sc.mean()) / sc.std().clamp(min=1e-6)
                            Sc_base[k] = sc

                        best_for_combo = []
                        for w_lq in (0.5, 1.0, 2.0, 4.0, 8.0):
                            for T_q in (0.35, 0.6, 1.0):
                                accs_mbr, accs_am = [], []
                                pred_cat_mbr, pred_cat_am = [], []
                                for k in em.keys:
                                    st = em.st[k]
                                    Zq = (w_lq * Sc_base[k] + st["ll_u"]) / T_q
                                    Q = sk_batched(Zq, torch.ones(st["N_u"], device=dev), st["m_c"], n_iters=25).exp()
                                    mx = Q.max(1).values
                                    c_mbr = torch.where(mx > 0.5, Q.argmax(1), (Q @ OCF).argmax(1)).cpu().numpy()
                                    c_am = Q.argmax(1).cpu().numpy()
                                    n = em.recs[k].n_scored
                                    pred_cat_mbr.append(c_mbr[:n])
                                    pred_cat_am.append(c_am[:n])
                                pm = np.concatenate(pred_cat_mbr)
                                pa = np.concatenate(pred_cat_am)
                                # Exact OCF via batched official score on GPU (stack into single call per method for speed)
                                Bpm = B01[torch.as_tensor(pm, device=dev)]
                                Bpa = B01[torch.as_tensor(pa, device=dev)]
                                Bgt = B01[torch.as_tensor(gt_cat_np, device=dev)]
                                ocf_m = float(ocf_score(Bpm, Bgt, device="cuda:0", batch_size=256).mean())
                                ocf_a = float(ocf_score(Bpa, Bgt, device="cuda:0", batch_size=256).mean())
                                acc_m = float((pm == gt_cat_np).mean())
                                acc_a = float((pa == gt_cat_np).mean())
                                results.append((max(ocf_m, ocf_a), S_tag, T_succ_init, pass_agg, w_lq, T_q, round(ocf_m, 2), round(ocf_a, 2), round(acc_m, 4), round(acc_a, 4)))
                        # Print best so far for this (T_succ_init, pass_agg)
                        sub = [r for r in results if r[1] == S_tag and r[2] == T_succ_init and r[3] == pass_agg]
                        sub.sort(reverse=True)
                        print(f"  [{S_tag} Ts={T_succ_init} {pass_agg}] BEST: maxOCF={sub[0][0]:.2f} (w_lq={sub[0][4]}, Tq={sub[0][5]}) OCF_mbr/am={sub[0][6]}/{sub[0][7]} acc_mbr/am={sub[0][8]}/{sub[0][9]} (t={time.time()-t0:.0f}s)", flush=True)
                    torch.cuda.empty_cache()

            results.sort(reverse=True)
            print("\nTOP 15 OVERALL:")
            for r in results[:15]:
                print(r, flush=True)
            import json
            with open(r"E:\siclink_work\order_recon\fixed_ctx_grid_results.json", "w") as f:
                json.dump(results, f, indent=2)
        finally:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
