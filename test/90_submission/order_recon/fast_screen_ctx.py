"""Fast Rehearsal screening of feedback-free context link+image fusion.

Screens thousands of combinations using exact top-1 label accuracy (instant, zero OCF warp calls),
then evaluates official exact OCF on top-5 configs only. Saves best posterior state for link sharpening.
All GPU work inside one FIFO gpu_session() block; official OCF in-process on GPU (verified src path).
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
assert _ocs.__file__.startswith(r"D:\WORK\siclink\src"), f"wrong src: {_ocs.__file__}"
from src.ocf.score import score as ocf_score

from rehearsal import RecData, G

KEYS = [(m, s) for m in ("mice1", "mice2") for s in (1, 2, 3, 4)]
OUT = r"E:\siclink_work\order_recon"


def norm2(M):
    for _ in range(2):
        M = (M - M.mean(1, keepdim=True)) / M.std(1, keepdim=True).clamp(min=1e-6)
        M = (M - M.mean(0, keepdim=True)) / M.std(0, keepdim=True).clamp(min=1e-6)
    return M


def sk(L, n=20):
    Lb = L.clone()
    for _ in range(n):
        Lb = Lb - torch.logsumexp(Lb, dim=-1, keepdim=True)
        Lb = Lb - torch.logsumexp(Lb, dim=-2, keepdim=True)
    return Lb.exp()


def build_raw_S(m, s):
    """Moran-style last(200-250ms) -> first(0-50ms) dot from cached 5ms sqrt bins (z-scored per unit on train)."""
    x = np.load(rf"{OUT}\pool_x_fast_{m}_s{s}.npy", mmap_mode="r")
    last = np.asarray(x[:, :, 40:].mean(2), dtype=np.float32)
    first = np.asarray(x[:, :, :10].mean(2), dtype=np.float32)
    mu_l, sd_l = last[:10992].mean(0), last[:10992].std(0) + 1e-5
    mu_f, sd_f = first[:10992].mean(0), first[:10992].std(0) + 1e-5
    L = torch.as_tensor((last - mu_l) / sd_l, device="cuda")
    F = torch.as_tensor((first - mu_f) / sd_f, device="cuda")
    S = L @ F.T / L.shape[1]  # (Npool, Npool): [i, j] = dot(last_i, first_j) / U
    S = norm2(S)
    return S


def main():
    dev = "cuda"
    t0 = time.time()
    with gpu_session():
        try:
            recs = {k: RecData(k[0], k[1], fold=0, device="cpu") for k in KEYS}
            gt_per_k = [torch.as_tensor(recs[k].gt_u[:recs[k].n_scored], device=dev) for k in KEYS]
            gt_cat = np.concatenate([recs[k].gt_u[:recs[k].n_scored] for k in KEYS])
            bin_u8 = np.load(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset\train\pictures.npz")["images"]
            B01 = (bin_u8 >= 128).astype(np.float32)
            OCF = torch.as_tensor(np.load(r"D:\data\siclink\work\cache\ocf_near_exact_2748.npy"), dtype=torch.float32, device=dev)

            # Build ll_u on GPU per recording
            ll_us = {}
            u_t_list = {}
            kp_t_list = {}
            lab_k_list = {}
            for k in KEYS:
                rec = recs[k]
                ll = torch.as_tensor(rec.ll_u, dtype=torch.float32, device=dev)
                ll_us[k] = ll - ll.mean(1, keepdim=True)
                u_t_list[k] = torch.as_tensor(rec.u_pool, dtype=torch.long, device=dev)
                kp_t_list[k] = torch.as_tensor(rec.known_pool, dtype=torch.long, device=dev)
                lab_k_list[k] = torch.as_tensor(rec.known_labels, dtype=torch.long, device=dev)

            # Candidate score matrices registry: name -> {k: (N_u, G) torch tensor on CPU float16 to save VRAM}
            candidates = {}

            for S_tag in ("v3", "raw"):
                # Compute per-rec S and M_tr
                M_tr = torch.zeros((G, G), device=dev)
                S_dict = {}
                for k in KEYS:
                    if S_tag == "raw":
                        S = build_raw_S(k[0], k[1])
                    else:
                        S = torch.from_numpy(np.load(rf"{OUT}\S_link_v3_{k[0]}_s{k[1]}.npy").astype(np.float32)).to(device=dev)
                        S = norm2(S)
                    S.fill_diagonal_(0.0)
                    S_dict[k] = S
                    # M_tr from known train trials (use known_pool & known_labels of fold 0 so hidden labels NOT used!)
                    rec = recs[k]
                    kp = kp_t_list[k]
                    lab = lab_k_list[k]
                    # S on kp: (N_known, N_known) -> reshape per char via index_add grouping:
                    Skp = S[kp][:, kp]  # (10442, 10442)
                    # Compute mean over 4x4 known trials of char pair: scatter via E matrix (G, N_known)
                    E = torch.zeros((G, len(kp)), device=dev)
                    E[lab, torch.arange(len(kp), device=dev)] = 0.25
                    # Only valid where 4 known trials exist; hidden chars have 3 -> normalize rows by count later via row z anyway
                    Mr = E @ Skp @ E.t()
                    M_tr += norm2(Mr) / len(KEYS)
                    del Skp, E, Mr
                # --- Part A: M_peel neighbor context on train-only U_tr ---
                for T_suc in (0.5, 0.25):
                    # Peel 5 from M_tr
                    from scipy.optimize import linear_sum_assignment
                    Mw = M_tr.detach().cpu().numpy().copy()
                    np.fill_diagonal(Mw, -1e6)
                    Ps = []
                    for p in range(5):
                        Z = torch.as_tensor(Mw / T_suc, dtype=torch.float32, device=dev)
                        Z[ torch.arange(G, device=dev), torch.arange(G, device=dev)] = -1e6
                        Pp = sk(Z, 30)
                        Ps.append(Pp)
                        r, c = linear_sum_assignment(-np.log(Pp.cpu().numpy().clip(1e-20)))
                        Mw[r, c] = -1e6
                    P_succ = torch.stack(Ps, 0)
                    P_pred = P_succ.transpose(1, 2).contiguous()

                    for k in KEYS:
                        st_rec = recs[k]
                        S = S_dict[k]
                        # Train-only context U_tr: uniform over known train trials of each char (rec.kidx_pool? Build from kp & lab)
                        Npool = st_rec.Npool
                        U_tr_p = []
                        for p in range(5):
                            Up = torch.zeros((G, Npool), device=dev)
                            # count per char in kp
                            cnt = torch.zeros(G, device=dev).index_add_(0, lab_k_list[k], torch.ones(len(kp_t_list[k]), device=dev)).clamp(min=1)
                            Up[lab_k_list[k], kp_t_list[k]] = (1.0 / cnt)[lab_k_list[k]]
                            U_tr_p.append(Up)
                        F_tr = torch.stack([Up @ S for Up in U_tr_p], 0)
                        B_tr = torch.stack([Up @ S.T for Up in U_tr_p], 0)
                        su = torch.empty((5, G, len(u_t_list[k])), device=dev)
                        for p in range(5):
                            scp = (P_pred[p] @ F_tr[p]) + (P_succ[p] @ B_tr[p])
                            su[p] = scp[:, u_t_list[k]]
                        su = (su - su.mean()) / su.std().clamp(min=1e-6)
                        # mean, lse, max over p -> (N_u, G) transpose to [u, c]
                        c_mean = su.mean(0).t().contiguous()
                        c_lse = (torch.logsumexp(su / 0.5, dim=0) * 0.5).t().contiguous()
                        c_max = su.max(0).values.t().contiguous()
                        candidates.setdefault(f"A_mean_{S_tag}_Ts{T_suc}", {})[k] = c_mean.cpu().half()
                        candidates.setdefault(f"A_lse_{S_tag}_Ts{T_suc}", {})[k] = c_lse.cpu().half()
                        candidates.setdefault(f"A_max_{S_tag}_Ts{T_suc}", {})[k] = c_max.cpu().half()
                        del F_tr, B_tr, su, c_mean, c_lse, c_max, U_tr_p
                    torch.cuda.empty_cache()

                # --- Part B: HMM train-anchor context ---
                # T_succ from M_tr (row-normalized softmax at T_c)
                for T_c in (0.3, 0.8):
                    Ts = torch.softmax(M_tr / T_c - (M_tr / T_c).max(1, keepdim=True).values, dim=1)
                    T_prev = (Ts / Ts.sum(0, keepdim=True).clamp(min=1e-8)).t()  # [b, c] = P(prev=c | next=b)
                    for T_s in (0.5, 1.0):
                        ctx_mat = {}
                        for k in KEYS:
                            S = S_dict[k]
                            kp = kp_t_list[k]; up = u_t_list[k]; lab = lab_k_list[k]
                            SL = S[kp][:, up].t() / T_s  # [u, i_known]
                            SR = S[up][:, kp] / T_s
                            wL = torch.softmax(SL - SL.max(1, keepdim=True).values, dim=1)
                            wR = torch.softmax(SR - SR.max(1, keepdim=True).values, dim=1)
                            qL = torch.zeros((len(up), G), device=dev).index_add_(1, lab, wL)
                            qR = torch.zeros((len(up), G), device=dev).index_add_(1, lab, wR)
                            Llike = (qL @ Ts).clamp(min=1e-12)
                            Rlike = (qR @ T_prev).clamp(min=1e-12)
                            sc_log = (torch.log(Llike) + torch.log(Rlike))
                            sc_log = (sc_log - sc_log.mean()) / sc_log.std().clamp(min=1e-6)
                            ctx_mat[k] = sc_log.cpu().half()
                            del wL, wR, qL, qR, SL, SR
                        candidates[f"B_hmm_{S_tag}_Tc{T_c}_Ts{T_s}"] = ctx_mat
                del S_dict
                torch.cuda.empty_cache()

            print(f"\nComputed {len(candidates)} candidate context matrices (t={time.time()-t0:.0f}s) — screening grid by top-1 acc...", flush=True)

            # Load candidates to GPU one at a time and screen (w_link, T_q, w_pic)
            screened = []
            for name, mat_dict in candidates.items():
                mats = {k: mat_dict[k].to(device=dev, dtype=torch.float32) for k in KEYS}
                best_for_name = None
                for w_l in (1.0, 2.0, 4.0, 8.0):
                    for T_q in (0.35, 0.6, 1.0):
                        for w_pic in (1.0, 2.0):
                            correct = 0
                            total = 0
                            pred_parts = []
                            for i, k in enumerate(KEYS):
                                st_ll = ll_us[k]
                                Z = (w_l * mats[k] + w_pic * st_ll) / T_q
                                Q = sk(Z, 20)
                                n = recs[k].n_scored
                                pred = Q[:n].argmax(1)
                                correct += int((pred == gt_per_k[i]).sum())
                                total += n
                                pred_parts.append(pred.cpu().numpy())
                                del Q, Z
                            acc = correct / total
                            screened.append((acc, name, w_l, T_q, w_pic, pred_parts))

            # Sort by top-1 acc desc, keep unique (name, params) top 12
            screened.sort(key=lambda x: -x[0])
            # Deduplicate by (name, w_l, T_q, w_pic) automatically unique already
            top = screened[:15]
            print("\nTOP 15 BY TOP-1 ACCURACY (computing exact official OCF for top 8):", flush=True)
            final_list = []
            for idx, (acc, name, w_l, T_q, w_pic, pred_parts) in enumerate(top):
                pred_cat = np.concatenate(pred_parts)
                # Official exact OCF in chunks of 1024 (batch_size=128)
                ocf_list = []
                for st_i in range(0, len(pred_cat), 1024):
                    pe = pred_cat[st_i:st_i + 1024]
                    gt_c = gt_cat[st_i:st_i + 1024]
                    ocf_list.append(ocf_score(B01[pe], B01[gt_c], device="cuda:0", batch_size=128))
                ocf_mean = float(np.concatenate(ocf_list).mean())
                final_list.append({"acc": round(acc, 4), "name": name, "w_l": w_l, "T_q": T_q, "w_pic": w_pic, "ocf": round(ocf_mean, 3)})
                print(f"  #{idx+1}: acc={acc:.4f} OCF={ocf_mean:.2f} | {name} w_l={w_l} T_q={T_q} w_pic={w_pic}", flush=True)
            # Save top exact-OCF summary
            best_f = max(final_list, key=lambda d: d["ocf"])
            print("Best exact OCF:", best_f, flush=True)
            with open(rf"{OUT}\fast_screen_best.json", "w") as f:
                json.dump({"top": final_list, "best": best_f}, f, indent=2)
        finally:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
