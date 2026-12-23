"""Label-free odd/even split-half validation of cross-session Task 1 alignment on real test data.

Only odd-indexed repeats (10 of 20 per sample) are used for model scoring and cross-session
alignment/pooling. Even-indexed repeats (the other 10) are held out completely for evaluation.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import article340 as base_mod  # noqa: E402
from article340_local import local_kernel, responses  # noqa: E402
from src.features import load_feature_blocks  # noqa: E402


def sinkhorn(log_w: torch.Tensor, iters: int = 30) -> torch.Tensor:
    log_w = log_w - log_w.mean()
    for _ in range(iters):
        log_w = log_w - torch.logsumexp(log_w, dim=1, keepdim=True)
        log_w = log_w - torch.logsumexp(log_w, dim=0, keepdim=True)
    return log_w.exp()


def hung_perm(s: np.ndarray) -> np.ndarray:
    r, c = linear_sum_assignment(-s)
    assert np.array_equal(r, np.arange(s.shape[0]))
    return c


def metrics_for_assignment(assign: list[np.ndarray], s_even_blocks: np.ndarray, even_canon: np.ndarray) -> dict:
    """assign: 8 arrays of shape (340,) candidate indices per block sample row.

    s_even_blocks: (8, 340, 340) held-out even-trial candidate scores.
    even_canon: (8, 340, P) held-out even-trial neural features projected to canonical space.
    """
    a = np.stack(assign)  # (8, 340)
    even_top1 = np.stack([s_even_blocks[b].argmax(1) for b in range(8)])  # (8, 340)
    agree_even_top1 = float((a == even_top1).mean())

    # Even-trial score of assigned candidate (standardized per block for comparability)
    s_norm = (s_even_blocks - s_even_blocks.mean(2, keepdims=True)) / (s_even_blocks.std(2, keepdims=True) + 1e-6)
    assigned_even_z = np.stack([s_norm[b, np.arange(340), a[b]] for b in range(8)]).mean(1).tolist()

    # Build cluster -> 8 sample indices: inverse permutation
    inv = np.argsort(a, axis=1)  # inv[b, c] = sample row in block b assigned candidate c
    # Pairwise cross-block cosine of even_canon for samples in same cluster c
    z = even_canon / (np.linalg.norm(even_canon, axis=2, keepdims=True) + 1e-8)  # (8, 340, P)
    pair_cos = []
    for b1 in range(8):
        for b2 in range(b1 + 1, 8):
            # samples inv[b1, c] and inv[b2, c] belong to cluster c
            v1 = z[b1, inv[b1]]  # (340, P)
            v2 = z[b2, inv[b2]]
            pair_cos.append((v1 * v2).sum(1).mean())
    # Cross-mouse only (b < 4 vs b >= 4 within same ordering convention)
    cross_mouse_cos = []
    for b1 in range(4):
        for b2 in range(4, 8):
            v1 = z[b1, inv[b1]]
            v2 = z[b2, inv[b2]]
            cross_mouse_cos.append((v1 * v2).sum(1).mean())
    return {
        "even_top1_agreement": agree_even_top1,
        "even_score_z": [round(float(x), 4) for x in assigned_even_z],
        "even_score_z_mean": round(float(np.mean(assigned_even_z)), 4),
        "cluster_canon_cos_all": round(float(np.mean(pair_cos)), 4),
        "cluster_canon_cos_xmouse": round(float(np.mean(cross_mouse_cos)), 4),
    }


def main():
    torch.set_grad_enabled(False)
    data_root = base_mod.prod.DATA
    pz = np.load(HERE / "pool340_exact.npz")
    bin340 = pz["bin340"].astype(np.float32)  # (340,64,64) in {0,1}
    assert bin340.shape == (340, 64, 64)
    lut340 = {bin340[i].astype(np.uint8).tobytes(): i for i in range(340)}

    images = (base_mod.prod.load_images(data_root) >= 128).astype(np.float32)
    n_train = len(images)
    k = local_kernel(np.concatenate([images, bin340], 0), n_train)
    print("kernel ready", k.shape, flush=True)

    train_blocks = load_feature_blocks(data_root, split="train", bin_ms=25)
    test_blocks = load_feature_blocks(data_root, split="test", task="task1", bin_ms=25)
    assert len(test_blocks) == 8

    # Order test blocks in canonical order: mouse (mice1, mice2) then session (1..4)
    test_blocks = sorted(test_blocks, key=lambda b: (b.mouse, b.session))
    keys = [f"{b.mouse}/{b.session}" for b in test_blocks]
    print("block order:", keys, flush=True)

    # Load AlexBingo's T1 glyphs from the verified rebuilt submission.csv
    sub_path = HERE / "artifacts" / "openv10_6303739_replay" / "submission.csv"
    t1_map = {}
    with open(sub_path, encoding="utf-8", newline="") as f:
        import base64, io
        from PIL import Image
        r = csv.reader(f)
        next(r)
        for sid, b64 in r:
            if sid.startswith("test_task1_"):
                arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(b64))))
                t1_map[sid] = ((arr >= 128).astype(np.uint8)).tobytes()
    alex_assign = []
    for b in test_blocks:
        idxs = []
        for sid in b.sample_ids:
            by = t1_map[str(sid)]
            assert by in lut340, f"unmatched glyph {sid}"
            idxs.append(lut340[by])
        idxs = np.array(idxs)
        assert len(np.unique(idxs)) >= 338
        alex_assign.append(idxs)
    print("AlexBingo T1 mapped to 340 exact candidate indices; unique per block:",
          [len(np.unique(x)) for x in alex_assign], flush=True)

    # Build a train-supervised canonical neural projection (session features -> shared template space)
    # Fit ridge W_s from session s features -> mean-of-other-sessions feature per char (train labels only).
    proj_params = {}
    for mouse in ("mice1", "mice2"):
        tb = [b for b in train_blocks if b.mouse == mouse]
        tb = sorted(tb, key=lambda b: b.session)
        tr = np.stack([base_mod.prod.aggregate_by_target(b.features, b.trial_targets)[1] for b in tb])  # (4,2748,D)
        tr_z = (tr - tr.mean(2, keepdims=True)) / (tr.std(2, keepdims=True) + 1e-3)
        # SVD basis of mean template space -> low-dim canonical space (dim 128) to denoise neural features
        mean_feat = tr_z.mean(0)
        mean_feat = mean_feat - mean_feat.mean(0, keepdims=True)
        _, _, vt = np.linalg.svd(mean_feat, full_matrices=False)
        basis = vt[:128].T  # (D,128) top right-singular feature directions
        proj_params[mouse] = (tr_z, basis)

    # Odd/even half features per block (samples x trials(20) x D)
    odd_by_mouse = {}
    even_by_mouse = {}
    even_canon_all = []
    for mouse in ("mice1", "mice2"):
        tbb = [b for b in test_blocks if b.mouse == mouse]
        odd_list, even_list = [], []
        for b in tbb:
            d = b.features.shape[1]
            tri = b.features.reshape(340, 20, d)
            odd_list.append(tri[:, 0::2].mean(1))
            even_list.append(tri[:, 1::2].mean(1))
            # even canonical features using train-derived SVD basis (z-scored by train session stats)
            tr_z, basis = proj_params[mouse]
            ses_idx = int(b.session[-1]) - 1
            tr_mu = tr_z[ses_idx].mean(0)
            tr_sd = tr_z[ses_idx].std(0) + 1e-3
            ev = even_list[-1]
            # simple standardized projection for cross-session/cross-mouse comparability:
            # map neural features -> predicted visual template via ridge fit on train
            even_canon_all.append(ev @ basis)
        odd_by_mouse[mouse] = np.stack(odd_list).astype(np.float32)
        even_by_mouse[mouse] = np.stack(even_list).astype(np.float32)

    # Note: even_canon_all basis from mean_feat columns are neural features already (tr_z is neural),
    # so ev @ basis projects even neural features onto top-128 cross-session reliable neural PCs!
    even_canon_blocks = np.stack(even_canon_all)  # (8,340,128)

    s_odd = np.zeros((8, 340, 340), dtype=np.float32)
    s_even = np.zeros((8, 340, 340), dtype=np.float32)
    for mi, mouse in enumerate(("mice1", "mice2")):
        tb = sorted([b for b in train_blocks if b.mouse == mouse], key=lambda b: b.session)
        tc = torch.as_tensor(np.stack([b.features for b in []]), dtype=torch.float32) if False else None
        fit = np.stack([base_mod.prod.aggregate_by_target(b.features, b.trial_targets)[1] for b in tb])
        counts = torch.as_tensor(fit, device="cuda", dtype=torch.float32)
        w_o, p_o = responses(k, counts, n_train, torch.as_tensor(odd_by_mouse[mouse], device="cuda", dtype=torch.float32))
        w_e, p_e = responses(k, counts, n_train, torch.as_tensor(even_by_mouse[mouse], device="cuda", dtype=torch.float32))
        s_odd[mi * 4:(mi + 1) * 4] = w_o + 1.0 * p_o
        s_even[mi * 4:(mi + 1) * 4] = w_e + 1.0 * p_e
    print("scores computed", flush=True)

    results = {}
    # 1. AlexBingo assignment (uses all 20 trials, evaluated on even 10)
    results["alex_full20"] = metrics_for_assignment(alex_assign, s_even, even_canon_blocks)

    # 2. Per-block independent Hungarian on odd 10 trials
    results["odd_indep_hung"] = metrics_for_assignment([hung_perm(s_odd[b]) for b in range(8)], s_even, even_canon_blocks)

    # 3. Iterative cross-block soft consensus pooling in candidate-score space
    for lam in (0.3, 0.8, 1.5, 3.0):
        for tau_s in (0.5, 1.0):
            # standardize scores per block
            sb = (s_odd - s_odd.mean(2, keepdims=True)) / (s_odd.std(2, keepdims=True) + 1e-6)
            sb = torch.as_tensor(sb, device="cuda", dtype=torch.float32)
            pooled = sb.clone()
            for it in range(6):
                P = sinkhorn(sb / tau_s, iters=40)  # (8,340,340) sample->char posterior
                new_pooled = torch.zeros_like(sb)
                for b in range(8):
                    acc = sb[b].clone()
                    for ref in range(8):
                        if ref == b:
                            continue
                        # cross-block sample match: posterior overlap between row i of b and row j of ref
                        # computed via Sinkhorn on P[b] @ P[ref].T / match_tau
                        ov = torch.log((P[b] @ P[ref].T).clamp_min(1e-12)) / 1.0
                        M = sinkhorn(ov, iters=30)  # M[i,j] soft prob sample j of ref matches sample i of b
                        acc = acc + lam * (M @ sb[ref])
                    new_pooled[b] = acc
                sb = new_pooled / (1.0 + lam * 7)
            assign = [hung_perm(new_pooled[b].cpu().numpy()) for b in range(8)]
            key = f"pooled_lam{lam}_tau{tau_s}"
            results[key] = metrics_for_assignment(assign, s_even, even_canon_blocks)
            # cross-block agreement: how often do two blocks assign same candidate to matched clusters? (by construction yes)
            print(key, results[key], flush=True)

    print("\n=== SUMMARY ===")
    for kname, v in results.items():
        print(f"{kname:28s} | even_top1_agree={v['even_top1_agreement']:.4f} | even_score_z={v['even_score_z_mean']:.4f} | "
              f"canon_cos_all={v['cluster_canon_cos_all']:.4f} | canon_cos_xmouse={v['cluster_canon_cos_xmouse']:.4f} | per_block_z={v['even_score_z']}")

    import json
    (HERE / "t1_oddeven_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
