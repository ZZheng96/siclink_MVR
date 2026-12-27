"""Test greedy chain reconstruction on S_r via cross-recording character-pair edge overlap.

Uses ONLY train-train transitions among train trials (known labels) first:
- Precompute top-K successors per trial on GPU in <2s, walk chains on CPU (very fast).
- Compare character-pair edge sets {(tg[i], tg[j])} from chains of recording A vs recording B.
- Null: permute labels tg within each recording independently (preserves chain topology & label frequencies).
Metric: mean overlap of top edges / fraction of chain edges shared with >=1 other recording.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
from gpu_lock import gpu_session

OUT = Path(r"E:\siclink_work\order_recon")
G = 2748


def trial_z(S):
    for _ in range(2):
        S = (S - S.mean(1, keepdim=True)) / S.std(1, keepdim=True).clamp(min=1e-6)
        S = (S - S.mean(0, keepdim=True)) / S.std(0, keepdim=True).clamp(min=1e-6)
    return S


def walk_chains(S_topj, S_topv, tg_labels, L=400, n_starts=2000, k_cand=10, avoid_labels=True, seed=0, start_trials=None):
    """Greedy chain walk on CPU. S_topj: (N, K) top successor trial indices; S_topv: scores; tg_labels: per trial label or -1 for unknown."""
    rng = np.random.default_rng(seed)
    N = S_topj.shape[0]
    all_edges = []
    all_chain_labels = []
    starts = start_trials if start_trials is not None else rng.choice(N, size=n_starts, replace=False)
    for s0 in starts:
        used_trial = {int(s0)}
        used_lab = {int(tg_labels[s0])} if tg_labels[s0] >= 0 else set()
        cur = int(s0)
        labs = [int(tg_labels[cur])] if tg_labels[cur] >= 0 else []
        for _ in range(L - 1):
            # scan top k_cand candidates in order of link score, pick first unused & label not used
            nxt = -1
            for j in S_topj[cur, :k_cand].tolist():
                if j in used_trial:
                    continue
                lj = int(tg_labels[j])
                if avoid_labels and lj >= 0 and lj in used_lab:
                    continue
                nxt = j
                break
            if nxt < 0:
                break
            if tg_labels[cur] >= 0 and tg_labels[nxt] >= 0:
                all_edges.append((int(tg_labels[cur]), int(tg_labels[nxt])))
            used_trial.add(nxt)
            ln = int(tg_labels[nxt])
            if ln >= 0:
                used_lab.add(ln)
                labs.append(ln)
            cur = nxt
        all_chain_labels.append(labs)
    return all_edges, all_chain_labels


def overlap_report(edges_per_rec, keys, tag):
    sets = [set(e) for e in edges_per_rec]
    ov_pairs = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            ov_pairs.append(len(sets[i] & sets[j]))
    # Cross-mouse vs within-mouse overlap
    xm, wm = [], []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = len(sets[i] & sets[j])
            if keys[i][0] != keys[j][0]:
                xm.append(inter)
            else:
                wm.append(inter)
    print(f"[{tag}] mean unique edges/rec={np.mean([len(s) for s in sets]):.0f} | pair overlap WM={np.mean(wm):.1f} XM={np.mean(xm):.1f} (chance ~{np.mean([len(s) for s in sets])**2/ (G*G):.1f})", flush=True)


def main():
    t0 = time.time()
    keys = [(m, s) for m in ("mice1", "mice2") for s in (1, 2, 3, 4)]
    top_data = {}
    tg_dict = {}
    # Compute top-64 successors on GPU in one short lock block
    with gpu_session():
        try:
            for k in keys:
                Sv3 = torch.from_numpy(np.load(OUT / f"S_link_v3_{k[0]}_s{k[1]}.npy").astype(np.float32)).to(device="cuda")
                # Only train-train links for clean label evaluation (also test including T3 via unknown labels -1 later)
                S_tr = Sv3[:10992, :10992].contiguous()
                S_tr.fill_diagonal_(-1e6)
                S_tr = trial_z(S_tr)
                v, j = S_tr.topk(64, dim=1)
                z = np.load(OUT / f"pool_x_{k[0]}_s{k[1]}.npz")
                tg = z["tg_tr"]
                top_data[k] = (j.cpu().numpy().astype(np.int32), v.cpu().numpy().astype(np.float32))
                tg_dict[k] = tg
                del Sv3, S_tr
            torch.cuda.empty_cache()
        finally:
            torch.cuda.empty_cache()

    for k_cand in (1, 3, 5, 10):
        for avoid in (True, False):
            edges = []
            lens = []
            for k in keys:
                tj, tv = top_data[k]
                e, clabs = walk_chains(tj, tv, tg_dict[k], L=400, n_starts=2000, k_cand=k_cand, avoid_labels=avoid, seed=42)
                edges.append(e)
                lens.extend([len(x) for x in clabs])
            # Null with permuted labels per recording
            rng = np.random.default_rng(0)
            edges_null = []
            for k in keys:
                tg_n = rng.permutation(tg_dict[k])
                e_n, _ = walk_chains(top_data[k][0], top_data[k][1], tg_n, L=400, n_starts=2000, k_cand=k_cand, avoid_labels=avoid, seed=42)
                edges_null.append(e_n)
            print(f"k_cand={k_cand} avoid_labels={avoid} mean_chain_len={np.mean(lens):.1f}", flush=True)
            overlap_report(edges, keys, f"OBS kc={k_cand} avoid={avoid}")
            overlap_report(edges_null, keys, f"NULL kc={k_cand} avoid={avoid}")
    print(f"Chain test done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
