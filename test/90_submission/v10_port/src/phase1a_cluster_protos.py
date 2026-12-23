"""Phase 1A: Strictly Offline [0..255] Grayscale Cluster-Prototype Expansion of Exact O_dir
+ Out-of-Fold 2-Parameter Monotonic Row-Entropy MBR Temperature T(H_r).

Zero test leakage:
  - Clustering & prototype optimization use ONLY the 2,748 training glyph images (`train/pictures.npz`)
    and `cache/ocf_exact_dir_2748.npy`. ZERO neural data, ZERO test data, ZERO test-time gradient steps!
  - Every prototype is quantized to exact uint8 [0..255] and scored against ALL 2,748 binary training
    targets via the 100% unmodified official `src.ocf.score.score` (`max_err < 1e-4` verified).
  - Benchmarks on ALL 8 Task 3 v5.1 OOF blocks (`W_CLEAN`, `s1..s4 x mice1,mice2`) AND
    ALL 8 Task 2 v5.1 post-EM LOSO folds (`prod_v5/t2_v5_1_cv_cache/`, `em5_mg_qp08`),
    reporting `OCF_real`, `OCF_null`, `Delta_SwapGuard`, prototype selection rate, and `maxP` buckets.
  - Also benchmarks strictly out-of-fold 2-parameter monotonic row-entropy temperature curves T(H_r).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

sys.path.insert(0, "/data/siclink/raw_data/participant_package_en/participant_package_en")
from src.ocf.ocf_cuda import kernel_spectrum
from src.ocf.score import score as official_ocf_score

from ocf_optimizer import exact_align_targets
from prod_common import fit_global_temp_nll, fit_sinkhorn_temp_nll, fuse_calibrated_lls
from prod_train_v5 import V5_CNN_VIEWS
from siclink_core import (
    CACHE_DIR,
    N_CHARS_TRAIN,
    load_train_pictures,
    mbr_select,
    sinkhorn_log,
)
from stn_v5 import A5_NAME, PROD_V5_DIR, DifferentiableGabor, wait_for_free_vram
from test_fast_aligned_ocf import diff_ocf_cached_aligned, precompute_aligned_target_contours

PROTO_DIR = CACHE_DIR / "cluster_protos"
ALL_CNN = [v["name"] for v in V5_CNN_VIEWS]
VIEWS7 = ALL_CNN + ["KRR_v5", "C_contrastive_fine24_v5"]
W_CLEAN_7 = np.array([0.20, 0.00, 0.14, 0.10, 0.28, 0.06, 0.22], dtype=np.float64)


# =============================================================================
# 1. STRICTLY OFFLINE STRUCTURAL CLUSTERING (2,748 TRAIN GLYPHS ONLY)
# =============================================================================
@torch.no_grad()
def compute_contour_cosine_dist(bin_pics: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    """Multi-scale V1 Gabor oriented-contour feature cosine dissimilarity (2748 x 2748)."""
    g9 = DifferentiableGabor(2).to(device)
    feats = []
    for s in range(0, len(bin_pics), 256):
        xb = torch.as_tensor(bin_pics[s:s + 256], dtype=torch.float32, device=device)[:, None]
        gb = g9(xb)  # (B, 9, 64, 64)
        # Multi-scale spatial pooling: 8x8 + 4x4 -> 9*(64+16) = 720-dim
        f8 = F.avg_pool2d(gb, 8).flatten(1)
        f4 = F.avg_pool2d(gb, 16).flatten(1)
        f = F.normalize(torch.cat([f8, f4], dim=1), dim=1)
        feats.append(f.cpu())
    del g9
    torch.cuda.empty_cache()
    F_all = torch.cat(feats, dim=0)
    cos = (F_all @ F_all.T).clamp(-1.0, 1.0).numpy().astype(np.float32)
    D = np.maximum(1.0 - cos, 0.0)
    np.fill_diagonal(D, 0.0)
    return D


def cluster_characters_ocf(
    O_dir: np.ndarray,
    D_cont: np.ndarray,
    K: int,
    pam_iters: int = 8,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Hierarchical average-linkage + directed-OCF k-medoids refinement on 2,748 glyphs.

    Compares pure D_ocf vs combined 0.80*D_ocf + 0.20*D_cont, refines both with alternating
    exact directed-OCF medoid updates, and returns the partition with highest mean intra-cluster OCF.
    """
    N = O_dir.shape[0]
    D_ocf = np.maximum(100.0 - 0.5 * (O_dir + O_dir.T), 0.0).astype(np.float64)
    np.fill_diagonal(D_ocf, 0.0)
    D_comb = 0.80 * (D_ocf / max(D_ocf.mean(), 1e-8)) + 0.20 * (D_cont.astype(np.float64) / max(D_cont.mean(), 1e-8))
    np.fill_diagonal(D_comb, 0.0)

    best_out = None
    for name, D_mat in [("D_ocf", D_ocf), ("D_comb", D_comb)]:
        Z = linkage(squareform(D_mat, checks=False), method="average")
        labels = fcluster(Z, t=K, criterion="maxclust") - 1  # 0..K-1
        K_act = int(labels.max()) + 1

        # Alternating directed-OCF k-medoids refinement: monotonically increases mean O_dir[medoid, member]
        medoids = np.zeros(K_act, dtype=np.int32)
        for it in range(pam_iters):
            for c in range(K_act):
                idx = np.where(labels == c)[0]
                if len(idx) == 0:
                    continue
                # Best real binary medoid over ALL 2,748 chars for this cluster
                medoids[c] = int(O_dir[:, idx].mean(axis=1).argmax())
            # Reassign every char to its highest-O_dir medoid
            scores_mc = O_dir[medoids, :]  # (K_act, N)
            new_labels = scores_mc.argmax(axis=0).astype(np.int32)
            # Repair any emptied cluster by stealing the single worst-served char
            counts = np.bincount(new_labels, minlength=K_act)
            empties = np.where(counts == 0)[0]
            if len(empties) > 0:
                cur_sc = scores_mc[new_labels, np.arange(N)]
                worst = np.argsort(cur_sc)
                wi = 0
                for ec in empties:
                    while counts[new_labels[worst[wi]]] <= 1:
                        wi += 1
                    ch = worst[wi]
                    counts[new_labels[ch]] -= 1
                    new_labels[ch] = ec
                    counts[ec] += 1
                    wi += 1
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels

        # Final exact medoid per cluster
        for c in range(K_act):
            idx = np.where(labels == c)[0]
            medoids[c] = int(O_dir[:, idx].mean(axis=1).argmax())
        mean_med_ocf = float(O_dir[medoids[labels], np.arange(N)].mean())
        sizes = np.bincount(labels, minlength=K_act)
        print(
            f"  [Cluster K={K:3d} {name:6s}] mean_medoid_OCF={mean_med_ocf:.3f} | "
            f"size min/med/max={sizes.min()}/{int(np.median(sizes))}/{sizes.max()}",
            flush=True,
        )
        if best_out is None or mean_med_ocf > best_out[2]:
            best_out = (labels.copy(), medoids.copy(), mean_med_ocf)

    assert best_out is not None
    return best_out


# =============================================================================
# 2. OFFLINE CRISP-EDGED UINT8 GRAYSCALE PROTOTYPE OPTIMIZER (ZERO TEST DATA)
# =============================================================================
def optimize_single_cluster_proto(
    member_bins: np.ndarray,
    medoid_bin: np.ndarray,
    medoid_exact_ocf: float,
    n_steps: int = 75,
    lr: float = 0.12,
    align_every: int = 15,
    max_batch_k: int = 64,
    device: str = "cuda:0",
    seed: int = 42,
) -> Tuple[np.ndarray, float]:
    """Optimize one crisp-edged uint8 [0..255] grayscale prototype against ALL members of its cluster.

    Tests two warm-starts:
      1) medoid_bin (crisp strokes from exact OCF medoid)
      2) 0.5 * medoid_bin + 0.5 * normalized_cluster_mean (escapes single-char stroke basin)
    Evaluates exact uint8-quantized official `src.ocf.score` against ALL cluster members (capped at
    512 stratified members for global K=1) and returns strictly the best valid uint8 image (>= medoid!).
    """
    M = len(member_bins)
    if M <= 1:
        u8 = (medoid_bin * 255.0).round().astype(np.uint8)
        return u8, medoid_exact_ocf

    rng = np.random.default_rng(seed)
    eval_bins = member_bins if M <= 512 else member_bins[rng.choice(M, size=512, replace=False)]
    T_all = torch.as_tensor(member_bins, dtype=torch.float32, device=device)
    batch_k = min(M, max_batch_k)
    pad_extra = 16
    pad_total = 24

    cmean = member_bins.mean(axis=0).astype(np.float32)
    cmean_norm = cmean / max(float(cmean.max()), 1e-4)
    init_blend = np.clip(0.55 * medoid_bin + 0.45 * cmean_norm, 0.0, 1.0).astype(np.float32)

    best_u8 = (medoid_bin * 255.0).round().astype(np.uint8)
    best_sc = float(medoid_exact_ocf)

    # For very small clusters (M<=3), only run medoid init; otherwise test both warm-starts
    inits = [medoid_bin] if M <= 3 else [medoid_bin, init_blend]
    for init_i, init_im in enumerate(inits):
        kernel_spectrum.cache_clear()
        P_var = torch.tensor(np.clip(init_im, 0.0, 1.0)[None], dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.Adam([P_var], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.10)
        t_feats = None

        for st in range(n_steps):
            if st % align_every == 0:
                with torch.no_grad():
                    if M <= max_batch_k:
                        T_rep = T_all
                    else:
                        idx = rng.choice(M, size=batch_k, replace=False)
                        T_rep = T_all[idx]
                    cur = P_var.detach().clamp(0.0, 1.0)
                    if float(cur.sum().item()) < 5.0:
                        cur = torch.as_tensor(medoid_bin[None], dtype=torch.float32, device=device)
                    P_rep = cur.expand(batch_k, 64, 64)
                    al = exact_align_targets(P_rep, T_rep, pad_extra=pad_extra)
                    t_feats = precompute_aligned_target_contours(al)
                    del al, P_rep, T_rep

            opt.zero_grad(set_to_none=True)
            x = P_var.clamp(0.0, 1.0)
            ocf = diff_ocf_cached_aligned(x, t_feats, batch_k, pad_total=pad_total)
            loss = -ocf.mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                P_var.clamp_(0.0, 1.0)
            sched.step()

            if st in (n_steps // 2, n_steps - 1):
                with torch.no_grad():
                    cand_u8 = np.round(P_var[0].detach().clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
                # Ensure non-degenerate glyph matching preflight Check 14 bounds
                if cand_u8.max() == 0 or cand_u8.min() == 255:
                    continue
                ink128 = float((cand_u8 >= 128).mean())
                if ink128 < 0.04 or ink128 > 0.50:
                    continue
                cand_f = (cand_u8.astype(np.float32) / 255.0)
                preds = np.broadcast_to(cand_f[None], eval_bins.shape).copy()
                sc = float(official_ocf_score(preds, eval_bins, device=device, batch_size=256).mean())
                if sc > best_sc + 1e-4:
                    best_sc = sc
                    best_u8 = cand_u8.copy()
        del t_feats, P_var, opt, sched
    del T_all
    kernel_spectrum.cache_clear()
    return best_u8, best_sc


def compute_exact_O_proto(
    protos_u8: np.ndarray,
    bin_pics: np.ndarray,
    device: str = "cuda:0",
    batch_size: int = 256,
) -> np.ndarray:
    """Compute 100% exact directed official OCF matrix O_proto[k, i] = score(protos_u8[k]/255, bin_pics[i])."""
    K = len(protos_u8)
    N = len(bin_pics)
    O_proto = np.empty((K, N), dtype=np.float32)
    t0 = time.time()
    for k in range(K):
        pf = (protos_u8[k].astype(np.float32) / 255.0)
        preds = np.broadcast_to(pf[None], bin_pics.shape).copy()
        O_proto[k] = official_ocf_score(preds, bin_pics, device=device, batch_size=batch_size).astype(np.float32)
        if (k + 1) % 16 == 0 or k == K - 1:
            el = time.time() - t0
            rate = ((k + 1) * N) / max(el, 1e-6)
            eta = ((K - k - 1) * N) / max(rate, 1e-6)
            print(f"    [O_proto] {k+1:3d}/{K:3d} ({rate:6.0f} pairs/s, ETA {eta/60.0:4.1f}m)", flush=True)
    kernel_spectrum.cache_clear()
    return O_proto


def build_or_load_stage(
    stage: str,
    bin_pics: np.ndarray,
    O_dir: np.ndarray,
    D_cont: np.ndarray,
    device: str = "cuda:0",
) -> dict:
    """Build or load cached offline grayscale prototypes + exact (K, 2748) O_proto matrix."""
    PROTO_DIR.mkdir(parents=True, exist_ok=True)
    out_p = PROTO_DIR / f"stage_{stage}.npz"
    if out_p.exists():
        z = np.load(out_p, allow_pickle=False)
        print(
            f"[CACHE HIT] {out_p.name}: K={len(z['protos_u8'])} | "
            f"mean_cluster_gain={float(z['proto_ocf'].mean() - z['medoid_ocf'].mean()):+.3f} | "
            f"mean_unif_ocf={float(z['O_proto'].mean()):.3f}",
            flush=True,
        )
        return {k: z[k] for k in z.files}

    t0 = time.time()
    wait_for_free_vram(2.0)
    print(f"\n>>> Building Offline Grayscale Prototype Stage: {stage} <<<", flush=True)
    if stage == "global":
        K = 1
        labels = np.zeros(N_CHARS_TRAIN, dtype=np.int32)
        medoids = np.array([int(O_dir.mean(axis=1).argmax())], dtype=np.int32)
        n_steps = 110
        max_bk = 64
    else:
        K = int(stage)
        labels, medoids, _ = cluster_characters_ocf(O_dir, D_cont, K=K, pam_iters=8)
        n_steps = 65 if K >= 128 else 75
        max_bk = 64

    K_act = len(medoids)
    protos_u8 = np.zeros((K_act, 64, 64), dtype=np.uint8)
    medoid_ocfs = np.zeros(K_act, dtype=np.float32)
    proto_ocfs = np.zeros(K_act, dtype=np.float32)
    cluster_sizes = np.zeros(K_act, dtype=np.int32)

    for c in range(K_act):
        idx = np.where(labels == c)[0]
        cluster_sizes[c] = len(idx)
        m_idx = int(medoids[c])
        med_ocf = float(O_dir[m_idx, idx].mean())
        medoid_ocfs[c] = med_ocf
        u8, p_ocf = optimize_single_cluster_proto(
            bin_pics[idx],
            bin_pics[m_idx],
            medoid_exact_ocf=med_ocf,
            n_steps=n_steps,
            lr=0.12,
            align_every=15,
            max_batch_k=max_bk,
            device=device,
            seed=1000 + K_act * 10 + c,
        )
        protos_u8[c] = u8
        proto_ocfs[c] = p_ocf
        if (c + 1) % 16 == 0 or c == K_act - 1:
            gains = proto_ocfs[:c + 1] - medoid_ocfs[:c + 1]
            frac_gray = float((~np.all((protos_u8[:c + 1] == 0) | (protos_u8[:c + 1] == 255), axis=(1, 2))).mean())
            print(
                f"  [Opt {stage} {c+1:3d}/{K_act:3d}] ({time.time()-t0:5.1f}s) "
                f"med_ocf={medoid_ocfs[:c+1].mean():.3f} -> proto_ocf={proto_ocfs[:c+1].mean():.3f} "
                f"(gain={gains.mean():+.3f}, max={gains.max():+.3f}) | gray_frac={frac_gray:.2f}",
                flush=True,
            )

    print(f"  Computing 100% EXACT ({K_act} x {N_CHARS_TRAIN}) directed official O_proto...", flush=True)
    O_proto = compute_exact_O_proto(protos_u8, bin_pics, device=device, batch_size=256)

    # Exact parity check on 64 random (proto, target) pairs
    rng = np.random.default_rng(777)
    ck_k = rng.integers(0, K_act, size=64)
    ck_i = rng.integers(0, N_CHARS_TRAIN, size=64)
    live = official_ocf_score(protos_u8[ck_k].astype(np.float32) / 255.0, bin_pics[ck_i], device=device, batch_size=64)
    max_err = float(np.abs(O_proto[ck_k, ck_i] - live).max())
    assert max_err < 1e-4, f"O_proto parity error {max_err}!"

    # Recompute true exact cluster OCF from full O_proto (handles K=1 where eval_bins was 512)
    for c in range(K_act):
        idx = np.where(labels == c)[0]
        proto_ocfs[c] = float(O_proto[c, idx].mean())

    w_med = float(np.sum(medoid_ocfs * cluster_sizes) / np.sum(cluster_sizes))
    w_pro = float(np.sum(proto_ocfs * cluster_sizes) / np.sum(cluster_sizes))
    unif_means = O_proto.mean(axis=1)
    ink_vals = (protos_u8 >= 128).mean(axis=(1, 2))
    print(
        f"  [DONE stage={stage}] ({time.time()-t0:.1f}s) parity max_err={max_err:.2e} | "
        f"weighted cluster OCF: {w_med:.3f} -> {w_pro:.3f} ({w_pro - w_med:+.3f}) | "
        f"unif OCF min/med/max={unif_means.min():.2f}/{np.median(unif_means):.2f}/{unif_means.max():.2f} | "
        f"ink(>=128)={ink_vals.mean():.3f}",
        flush=True,
    )

    data = {
        "protos_u8": protos_u8,
        "O_proto": O_proto,
        "labels": labels,
        "medoids": medoids,
        "medoid_ocf": medoid_ocfs,
        "proto_ocf": proto_ocfs,
        "cluster_sizes": cluster_sizes,
    }
    np.savez_compressed(out_p, **data)
    return data


# =============================================================================
# 3. ALL-8 BENCHMARKING (T3 v5.1 OOF + T2 v5.1 POST-EM OOF) + SWAPGUARD + BUCKETS
# =============================================================================
def load_t3_v51_oof(device: str = "cuda:0") -> List[Tuple[str, np.ndarray, float]]:
    """Build exact leak-free ALL-8 Task 3 v5.1 OOF (W_CLEAN) with strict OOF Sinkhorn NLL temps."""
    all_chars = np.arange(N_CHARS_TRAIN)
    oof, t_sv = {}, {}
    for m in ("mice1", "mice2"):
        for vn in VIEWS7:
            vd = PROD_V5_DIR / m / vn
            for s in range(4):
                ll = np.load(vd / f"oof_T3_s{s+1}.npy")
                oof[(m, vn, s)] = ll
                t_sv[(m, vn, s)] = fit_global_temp_nll(ll, all_chars, device=device)

    folds = []
    for m in ("mice1", "mice2"):
        for vs in range(4):
            cs_l = [s for s in range(4) if s != vs]
            t_c = [float(np.mean([t_sv[(m, vn, cs)] for cs in cs_l])) for vn in VIEWS7]
            cal_fused = [fuse_calibrated_lls([oof[(m, vn, cs)] for vn in VIEWS7], W_CLEAN_7.tolist(), t_c) for cs in cs_l]
            t_sink = float(np.mean([fit_sinkhorn_temp_nll(cf, all_chars, n_iters=40, device=device) for cf in cal_fused]))
            ll_v = fuse_calibrated_lls([oof[(m, vn, vs)] for vn in VIEWS7], W_CLEAN_7.tolist(), t_c)
            folds.append((f"{m}_s{vs+1}", ll_v.astype(np.float32), t_sink))
    return folds


def load_t2_v51_oof(device: str = "cuda:0") -> List[Tuple[str, np.ndarray, float]]:
    """Load exact leak-free ALL-8 Task 2 v5.1 post-EM OOF (`em5_mg_qp08`) with strict OOF NLL temps."""
    all_chars = np.arange(N_CHARS_TRAIN)
    cache_dir = PROD_V5_DIR / "t2_v5_1_cv_cache"
    lls = []
    ts = []
    names = []
    for m in ("mice1", "mice2"):
        for s in range(4):
            z = np.load(cache_dir / f"{m}_s{s+1}.npz", allow_pickle=False)
            ll = z["em5_mg_qp08"].astype(np.float32)
            lls.append(ll)
            ts.append(fit_global_temp_nll(ll, all_chars, device=device))
            names.append(f"{m}_s{s+1}")
    folds = []
    for idx_f in range(8):
        bm = 0 if idx_f < 4 else 4
        t_oof = float(np.mean([ts[j] for j in range(bm, bm + 4) if j != idx_f]))
        folds.append((names[idx_f], lls[idx_f], t_oof))
    return folds


def eval_posteriors_on_Omat(
    P_list: List[np.ndarray],
    O_mat: np.ndarray,
    n_base: int = N_CHARS_TRAIN,
    device: str = "cuda:0",
    swap_seed: int = 12345,
) -> dict:
    """Exact table-lookup official OCF + exact analytical E[OCF_null] SwapGuard + maxP buckets across ALL 8 folds."""
    gt_idx = np.arange(n_base)
    u_row = O_mat.mean(axis=1)  # Exact analytical E_{perm}[O_mat[act, perm]] over all N! permutations (zero MC noise!)
    ocfs_r, ocfs_n, ocfs_n_1s, dsgs, p_fracs = [], [], [], [], []
    b_edges = [(0.0, 0.05, "<0.05"), (0.05, 0.15, "0.05-0.15"), (0.15, 0.40, "0.15-0.40"), (0.40, 1.01, ">0.40")]
    b_real = {nm: [] for _, _, nm in b_edges}
    b_null = {nm: [] for _, _, nm in b_edges}
    b_pfrac = {nm: [] for _, _, nm in b_edges}

    for fi, P in enumerate(P_list):
        act = mbr_select(P, O_mat, device=device)
        sc_r = O_mat[act, gt_idx]
        sc_n = u_row[act]  # Exact expectation over uniform random target (eliminates +/-0.05 single-seed MC noise!)
        rng = np.random.default_rng(swap_seed)
        perm = rng.permutation(n_base)
        sc_n_1s = O_mat[act, gt_idx[perm]]

        ocfs_r.append(float(sc_r.mean()))
        ocfs_n.append(float(sc_n.mean()))
        ocfs_n_1s.append(float(sc_n_1s.mean()))
        dsgs.append(float(sc_r.mean() - sc_n.mean()))
        is_proto = (act >= n_base)
        p_fracs.append(float(is_proto.mean()))

        mp = P.max(axis=1)
        for lo, hi, nm in b_edges:
            m = (mp >= lo) & (mp < hi)
            if m.any():
                b_real[nm].append(sc_r[m])
                b_null[nm].append(sc_n[m])
                b_pfrac[nm].append(is_proto[m])

    buckets = {}
    for _, _, nm in b_edges:
        if b_real[nm]:
            rr = np.concatenate(b_real[nm])
            nn = np.concatenate(b_null[nm])
            pf = np.concatenate(b_pfrac[nm])
            buckets[nm] = {
                "n": int(len(rr)),
                "ocf_real": float(rr.mean()),
                "ocf_null": float(nn.mean()),
                "dSG": float(rr.mean() - nn.mean()),
                "proto_frac": float(pf.mean()),
            }
    return {
        "ocf_real": float(np.mean(ocfs_r)),
        "ocf_null": float(np.mean(ocfs_n)),
        "ocf_null_1seed": float(np.mean(ocfs_n_1s)),
        "dSG": float(np.mean(dsgs)),
        "m1": float(np.mean(ocfs_r[:4])),
        "m2": float(np.mean(ocfs_r[4:])),
        "m1_dSG": float(np.mean(dsgs[:4])),
        "m2_dSG": float(np.mean(dsgs[4:])),
        "per_fold": [round(x, 3) for x in ocfs_r],
        "proto_frac": float(np.mean(p_fracs)),
        "buckets": buckets,
    }


def compute_row_entropy_norm(P: np.ndarray) -> np.ndarray:
    """Normalized row entropy H_r in [0, 1] of posterior P (N, M)."""
    P_c = np.clip(P.astype(np.float64), 1e-12, 1.0)
    H = -(P_c * np.log(P_c)).sum(axis=1) / np.log(P.shape[1])
    return np.clip(H, 0.0, 1.0).astype(np.float32)


def apply_post_sinkhorn_entropy_temp(P_base: np.ndarray, H_r: np.ndarray, c0: float, c1: float) -> np.ndarray:
    """Monotonic row-entropy power sharpening on Sinkhorn posterior: P_r^(1 / (c0 + c1 * H_r))."""
    m_r = np.maximum(c0 + c1 * H_r, 0.20)[:, None]
    logP = np.log(np.clip(P_base.astype(np.float64), 1e-12, 1.0)) / m_r
    logP -= logP.max(axis=1, keepdims=True)
    Q = np.exp(logP)
    Q /= Q.sum(axis=1, keepdims=True)
    return Q.astype(np.float32)


def benchmark_entropy_temp_oof(
    folds: List[Tuple[str, np.ndarray, float]],
    O_mat: np.ndarray,
    base_mult: float,
    task_label: str,
    device: str = "cuda:0",
) -> dict:
    """Strictly nested leave-one-session-out 2-param monotonic T(H_r) benchmark (Post-Sinkhorn & Pre-Sinkhorn)."""
    # 1) Precompute calibrated Sinkhorn posteriors at T_oof (mult=1.0) and baseline mult
    P_unit = [sinkhorn_log(ll, temp=t_oof, n_iters=50, device=device) for _, ll, t_oof in folds]
    H_list = [compute_row_entropy_norm(P) for P in P_unit]
    P_base = [sinkhorn_log(ll, temp=t_oof * base_mult, n_iters=50, device=device) for _, ll, t_oof in folds]
    res_base = eval_posteriors_on_Omat(P_base, O_mat, device=device)

    # Grid over monotonic (c0, c1) with c1 >= 0 (Post-Sinkhorn power calibration)
    c0_grid = np.linspace(0.45, 1.05, 13)
    c1_grid = np.linspace(0.00, 0.70, 15)
    gt_idx = np.arange(N_CHARS_TRAIN)

    # Precompute per-fold OCF_real and dSG for each (c0, c1) on Post-Sinkhorn so OOF selection is instant!
    # Also test c1=0 (constant scalar post-Sinkhorn) vs c1>=0 (entropy-adaptive)
    grid_pts = [(float(c0), float(c1)) for c0 in c0_grid for c1 in c1_grid]
    fold_scores = np.zeros((8, len(grid_pts)), dtype=np.float32)
    fold_dsgs = np.zeros((8, len(grid_pts)), dtype=np.float32)
    Ot = torch.as_tensor(O_mat, dtype=torch.float32, device=device)
    gt_t = torch.as_tensor(gt_idx, dtype=torch.long, device=device)
    rng_sw = np.random.default_rng(12345)
    perm_t = torch.as_tensor(rng_sw.permutation(N_CHARS_TRAIN), dtype=torch.long, device=device)

    with torch.inference_mode():
        for fi in range(8):
            logP0 = torch.log(torch.as_tensor(P_unit[fi], dtype=torch.float32, device=device).clamp_min(1e-12))
            Hr_t = torch.as_tensor(H_list[fi], dtype=torch.float32, device=device)[:, None]
            for gi, (c0, c1) in enumerate(grid_pts):
                m_r = (c0 + c1 * Hr_t).clamp_min(0.20)
                Q = torch.softmax(logP0 / m_r, dim=1)
                act = (Q @ Ot.T).argmax(dim=1)
                sc_r = Ot[act, gt_t].mean().item()
                sc_n = Ot[act[perm_t], gt_t].mean().item()
                fold_scores[fi, gi] = sc_r
                fold_dsgs[fi, gi] = sc_r - sc_n

    # Strictly OOF selection (leave-one-session-out within each mouse)
    P_const_oof, P_ent_oof = [], []
    chosen_const, chosen_ent = [], []
    const_mask = np.array([c1 == 0.0 for _, c1 in grid_pts])
    for fi in range(8):
        bm = 0 if fi < 4 else 4
        cal_idx = [j for j in range(bm, bm + 4) if j != fi]
        # Best constant c0 (c1=0)
        mean_c = np.where(const_mask, fold_scores[cal_idx].mean(axis=0), -1e9)
        gi_c = int(mean_c.argmax())
        chosen_const.append(grid_pts[gi_c])
        P_const_oof.append(apply_post_sinkhorn_entropy_temp(P_unit[fi], H_list[fi], *grid_pts[gi_c]))
        # Best monotonic (c0, c1 >= 0)
        mean_e = fold_scores[cal_idx].mean(axis=0)
        gi_e = int(mean_e.argmax())
        chosen_ent.append(grid_pts[gi_e])
        P_ent_oof.append(apply_post_sinkhorn_entropy_temp(P_unit[fi], H_list[fi], *grid_pts[gi_e]))

    res_const = eval_posteriors_on_Omat(P_const_oof, O_mat, device=device)
    res_ent = eval_posteriors_on_Omat(P_ent_oof, O_mat, device=device)

    # Direct Pre-Sinkhorn OOF grid search over (c0, c1) with c1 >= 0!
    # Keep grid compact (c0 centered around base_mult) so 8-fold OOF Sinkhorn takes <15s total.
    pre_c0_vals = sorted(set([round(base_mult + d, 2) for d in (-0.20, -0.15, -0.10, -0.05, 0.00, 0.05, 0.10) if base_mult + d >= 0.35]))
    pre_c1_vals = [0.00, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50]
    pre_pts = [(float(c0), float(c1)) for c0 in pre_c0_vals for c1 in pre_c1_vals]
    pre_scores = np.zeros((8, len(pre_pts)), dtype=np.float32)
    pre_dsgs = np.zeros((8, len(pre_pts)), dtype=np.float32)
    for fi in range(8):
        _, ll, t_oof = folds[fi]
        Hr = H_list[fi]
        for gi, (c0, c1) in enumerate(pre_pts):
            m_r = np.maximum(c0 + c1 * Hr, 0.25)[:, None]
            P_f = sinkhorn_log(ll / (t_oof * m_r), temp=1.0, n_iters=45, device=device)
            act = mbr_select(P_f, O_mat, device=device)
            sc_r = float(O_mat[act, gt_idx].mean())
            sc_n = float(O_mat[act, gt_idx[perm_t.cpu().numpy()]].mean())
            pre_scores[fi, gi] = sc_r
            pre_dsgs[fi, gi] = sc_r - sc_n

    pre_const_mask = np.array([c1 == 0.0 for _, c1 in pre_pts])
    P_pre_const_oof, P_pre_ent_oof = [], []
    chosen_pre_const, chosen_pre_ent = [], []
    for fi in range(8):
        bm = 0 if fi < 4 else 4
        cal_idx = [j for j in range(bm, bm + 4) if j != fi]
        _, ll, t_oof = folds[fi]
        Hr = H_list[fi]
        gi_c = int(np.where(pre_const_mask, pre_scores[cal_idx].mean(axis=0), -1e9).argmax())
        chosen_pre_const.append(pre_pts[gi_c])
        c0_c, c1_c = pre_pts[gi_c]
        P_pre_const_oof.append(sinkhorn_log(ll / (t_oof * np.maximum(c0_c + c1_c * Hr, 0.25)[:, None]), temp=1.0, n_iters=50, device=device))

        gi_e = int(pre_scores[cal_idx].mean(axis=0).argmax())
        chosen_pre_ent.append(pre_pts[gi_e])
        c0_e, c1_e = pre_pts[gi_e]
        P_pre_ent_oof.append(sinkhorn_log(ll / (t_oof * np.maximum(c0_e + c1_e * Hr, 0.25)[:, None]), temp=1.0, n_iters=50, device=device))

    res_pre_const = eval_posteriors_on_Omat(P_pre_const_oof, O_mat, device=device)
    res_pre = eval_posteriors_on_Omat(P_pre_ent_oof, O_mat, device=device)

    print(f"\n  --- [{task_label}] Strictly OOF Row-Entropy Temperature T(H_r) (O_mat shape={O_mat.shape}) ---", flush=True)
    for nm, r, extra in [
        (f"Base_Sink(m={base_mult:.2f})", res_base, ""),
        ("PostSink_Const_OOF", res_const, f"c0_med={np.median([x[0] for x in chosen_const]):.2f}"),
        ("PostSink_Ent_T(Hr)", res_ent, f"c0/c1={[(round(a,2),round(b,2)) for a,b in chosen_ent]}"),
        ("PreSink_Const_OOF", res_pre_const, f"c0={[(round(a,2)) for a,_ in chosen_pre_const]}"),
        ("PreSink_Ent_T(Hr)", res_pre, f"c0/c1={[(round(a,2),round(b,2)) for a,b in chosen_pre_ent]}"),
    ]:
        print(
            f"    [{nm:20s}] OCF={r['ocf_real']:6.3f} (dBase={r['ocf_real']-res_base['ocf_real']:+6.3f}) | "
            f"null={r['ocf_null']:6.3f} | dSG={r['dSG']:+6.3f} (ddSG={r['dSG']-res_base['dSG']:+6.3f}) | "
            f"m1={r['m1']:5.2f} m2={r['m2']:5.2f} | proto%={100*r['proto_frac']:4.1f}% {extra}",
            flush=True,
        )
    return {
        "base": res_base, "post_const": res_const, "post_ent": res_ent,
        "pre_const": res_pre_const, "pre_ent": res_pre, "chosen_pre_ent": chosen_pre_ent,
    }


def load_t3_phase1b_oof() -> List[Tuple[str, np.ndarray, float]]:
    """Load exact leak-free ALL-8 Task 3 Phase 1B OOF (MicroGaze+ptGain) if cached."""
    pdir = PROD_V5_DIR / "t3_phase1b_oof"
    meta_p = pdir / "best_cfg.json"
    if not meta_p.exists():
        return []
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    ts = meta["t_sink_oof"]
    folds = []
    for m in ("mice1", "mice2"):
        for s in range(4):
            k = f"{m}_s{s+1}"
            folds.append((k, np.load(pdir / f"{k}.npy").astype(np.float32), float(ts[k])))
    return folds


def run_benchmark(
    stages_data: Dict[str, dict],
    O_dir: np.ndarray,
    device: str = "cuda:0",
    run_temp: bool = True,
) -> dict:
    t3_folds = load_t3_v51_oof(device=device)
    t3_p1b_folds = load_t3_phase1b_oof()
    t2_folds = load_t2_v51_oof(device=device)

    P_t3 = [sinkhorn_log(ll, temp=t_oof * 0.90, n_iters=50, device=device) for _, ll, t_oof in t3_folds]
    P_t3_p1b = [sinkhorn_log(ll, temp=t_oof * 0.90, n_iters=50, device=device) for _, ll, t_oof in t3_p1b_folds]
    P_t2 = [sinkhorn_log(ll, temp=t_oof * 0.65, n_iters=50, device=device) for _, ll, t_oof in t2_folds]

    # Build action-bank candidates from available stages
    banks: List[Tuple[str, np.ndarray]] = [("Base_2748_Odir", O_dir)]
    if "global" in stages_data:
        banks.append(("+1G_only", np.vstack([O_dir, stages_data["global"]["O_proto"]])))
    for k_str in ("64", "128", "256"):
        if k_str in stages_data:
            banks.append((f"+K{k_str}_noG", np.vstack([O_dir, stages_data[k_str]["O_proto"]])))
            if "global" in stages_data:
                banks.append((f"+K{k_str}+1G", np.vstack([O_dir, stages_data[k_str]["O_proto"], stages_data["global"]["O_proto"]])))
    # Multi-granularity banks
    avail_ks = [k_str for k_str in ("64", "128", "256") if k_str in stages_data]
    if len(avail_ks) >= 2:
        comb_noG = np.vstack([O_dir] + [stages_data[k]["O_proto"] for k in avail_ks])
        banks.append((f"+Multi({'+'.join(avail_ks)})_noG", comb_noG))
        if "global" in stages_data:
            banks.append((f"+Multi({'+'.join(avail_ks)})+1G", np.vstack([comb_noG, stages_data["global"]["O_proto"]])))

    # Anti-prior-cheating ablations: filter by max uniform OCF AND/OR require prototype margin > 0!
    if len(avail_ks) >= 1:
        all_p = np.vstack([stages_data[k]["O_proto"] for k in avail_ks])
        u_mean = all_p.mean(axis=1)
        for u_cap in (14.5, 15.0, 15.5, 15.8):
            keep_spec = u_mean <= u_cap
            if keep_spec.any():
                banks.append((f"+Spec(u<={u_cap:.1f},K={int(keep_spec.sum())})", np.vstack([O_dir, all_p[keep_spec]])))
        # Margin-gated bank: prototype must beat best binary char by >= margin OCF (evaluated on true O_dir_exp!)
        # Note: implemented cleanly inside eval_posteriors_on_Omat_margin below!
    margin_banks = []
    if len(avail_ks) >= 1:
        all_p = np.vstack([stages_data[k]["O_proto"] for k in avail_ks])
        u_mean = all_p.mean(axis=1)
        for u_cap in (15.0, 15.5, 99.0):
            keep_spec = u_mean <= u_cap
            if keep_spec.any():
                O_full = np.vstack([O_dir, all_p[keep_spec]])
                for m_pen in (0.30, 0.60, 1.00):
                    margin_banks.append((f"+Spec(u<={u_cap:.0f},m={m_pen:.2f})", O_full, m_pen))

    summary = {}
    task_specs = [("T3_ALL8_v5.1", P_t3, t3_folds, 0.90)]
    if t3_p1b_folds:
        task_specs.append(("T3_ALL8_Phase1B_MG", P_t3_p1b, t3_p1b_folds, 0.90))
    task_specs.append(("T2_ALL8_v5.1_PostEM", P_t2, t2_folds, 0.65))
    for task_lbl, P_list, folds, bmult in task_specs:
        print("\n" + "=" * 124, flush=True)
        print(f"PHASE 1A BENCHMARK: {task_lbl} (base_mult={bmult:.2f})", flush=True)
        print("=" * 124, flush=True)
        base_r = None
        best_sg_bank = ("Base_2748_Odir", O_dir, -1e9)
        task_res = {}
        for bname, O_m in banks:
            r = eval_posteriors_on_Omat(P_list, O_m, device=device)
            if base_r is None:
                base_r = r
            d_ocf = r["ocf_real"] - base_r["ocf_real"]
            d_dsg = r["dSG"] - base_r["dSG"]
            print(
                f"  [{bname:28s}] OCF={r['ocf_real']:6.3f} ({d_ocf:+6.3f}) | null={r['ocf_null']:6.3f} | "
                f"dSG={r['dSG']:+6.3f} ({d_dsg:+6.3f}) | m1={r['m1']:5.2f}({r['m1_dSG']:+5.2f}) "
                f"m2={r['m2']:5.2f}({r['m2_dSG']:+5.2f}) | proto%={100*r['proto_frac']:4.1f}%",
                flush=True,
            )
            # Print maxP bucket breakdown
            b_parts = []
            for bk in ("<0.05", "0.05-0.15", "0.15-0.40", ">0.40"):
                if bk in r["buckets"]:
                    bv = r["buckets"][bk]
                    b_parts.append(f"{bk}(n={bv['n']}):{bv['ocf_real']:.2f}/dSG{bv['dSG']:+.2f}/p{100*bv['proto_frac']:.0f}%")
            print(f"      buckets: {' | '.join(b_parts)}", flush=True)
            task_res[bname] = r
            # Track best bank that preserves/improves dSG (within -0.02 tolerance for exploration)
            if d_dsg >= -0.02 and r["ocf_real"] > best_sg_bank[2]:
                best_sg_bank = (bname, O_m, r["ocf_real"])

        # Margin-gated evaluation (selection uses O_sel with -margin on prototypes, scoring uses exact O_true!)
        for mname, O_true, m_pen in margin_banks:
            O_sel = O_true.copy()
            O_sel[N_CHARS_TRAIN:, :] -= float(m_pen)
            gt_idx = np.arange(N_CHARS_TRAIN)
            ocfs_r, ocfs_n, dsgs, p_fracs = [], [], [], []
            for P in P_list:
                act = mbr_select(P, O_sel, device=device)
                sc_r = O_true[act, gt_idx]
                perm = np.random.default_rng(12345).permutation(N_CHARS_TRAIN)
                sc_n = O_true[act, gt_idx[perm]]
                ocfs_r.append(float(sc_r.mean()))
                ocfs_n.append(float(sc_n.mean()))
                dsgs.append(float(sc_r.mean() - sc_n.mean()))
                p_fracs.append(float((act >= N_CHARS_TRAIN).mean()))
            mr = {
                "ocf_real": float(np.mean(ocfs_r)), "ocf_null": float(np.mean(ocfs_n)),
                "dSG": float(np.mean(dsgs)), "m1": float(np.mean(ocfs_r[:4])), "m2": float(np.mean(ocfs_r[4:])),
                "m1_dSG": float(np.mean(dsgs[:4])), "m2_dSG": float(np.mean(dsgs[4:])),
                "proto_frac": float(np.mean(p_fracs)),
            }
            d_ocf = mr["ocf_real"] - base_r["ocf_real"]
            d_dsg = mr["dSG"] - base_r["dSG"]
            print(
                f"  [{mname:28s}] OCF={mr['ocf_real']:6.3f} ({d_ocf:+6.3f}) | null={mr['ocf_null']:6.3f} | "
                f"dSG={mr['dSG']:+6.3f} ({d_dsg:+6.3f}) | m1={mr['m1']:5.2f}({mr['m1_dSG']:+5.2f}) "
                f"m2={mr['m2']:5.2f}({mr['m2_dSG']:+5.2f}) | proto%={100*mr['proto_frac']:4.1f}%",
                flush=True,
            )
            task_res[mname] = mr

        if run_temp:
            # Test OOF T(H_r) on baseline O_dir AND on best SwapGuard-preserving expanded bank
            task_res["temp_base"] = benchmark_entropy_temp_oof(folds, O_dir, bmult, f"{task_lbl} Base_2748", device=device)
            if best_sg_bank[0] != "Base_2748_Odir":
                task_res["temp_best_bank"] = benchmark_entropy_temp_oof(folds, best_sg_bank[1], bmult, f"{task_lbl} {best_sg_bank[0]}", device=device)
        summary[task_lbl] = task_res

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", type=str, default="global,64", help="Comma-separated stages: global,64,128,256")
    ap.add_argument("--no-temp", action="store_true", help="Skip OOF T(H_r) benchmark")
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda:0"
    _, bin_pics = load_train_pictures()
    O_dir = np.load(CACHE_DIR / "ocf_exact_dir_2748.npy").astype(np.float32)

    wait_for_free_vram(2.0)
    D_cont = compute_contour_cosine_dist(bin_pics, device=device)

    stages_req = [s.strip() for s in args.stages.split(",") if s.strip()]
    stages_data = {}
    for st in stages_req:
        stages_data[st] = build_or_load_stage(st, bin_pics, O_dir, D_cont, device=device)

    # Also auto-load any other already-cached stages for full comparison
    for st in ("global", "64", "128", "256"):
        if st not in stages_data and (PROTO_DIR / f"stage_{st}.npz").exists():
            stages_data[st] = build_or_load_stage(st, bin_pics, O_dir, D_cont, device=device)

    summary = run_benchmark(stages_data, O_dir, device=device, run_temp=not args.no_temp)
    out_json = PROTO_DIR / f"phase1a_summary_{'_'.join(stages_req)}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n>>> PHASE 1A ({args.stages}) COMPLETE in {(time.time()-t0)/60.0:.2f}m! Saved {out_json} <<<", flush=True)


if __name__ == "__main__":
    main()
