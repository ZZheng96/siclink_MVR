"""Pure-CPU new visual feature extraction + forward llw sim screening for Task4 v5.

STRICTLY CPU-ONLY: never imports src.ocf, never touches CUDA/GPU. torch.set_num_threads(4) at top.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import gc
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)

REPO = Path(r"D:\WORK\siclink")
HERE = Path(__file__).resolve().parent
for _p in (str(REPO), str(HERE)):
    if _p not in __import__("sys").path:
        __import__("sys").path.insert(0, _p)

WORK = Path(r"E:\siclink_work\task4_v5")
DATA_ROOT = REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset"
BANK_NPZ = Path(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz")

NEW_VKS = ("hogm", "randc", "gfine")
BASE_VARIANT_SPECS = [
    (256, 1.5, "dn256_a15"),
    (192, 1.5, "dn192_a15"),
    (256, 3.0, "dn256_a30"),
    (384, 1.5, "dn384_a15"),
]
R3B_KEYS = {
    "fwdvar_rcw10_aux_llw_dn192_a15": 0.35,
    "fwdvar_fg_llw_a15": 0.35,
    "mlpkt_rcw10_v1": 0.30,
}


def row_std(a):
    a = np.asarray(a, dtype=np.float32)
    return ((a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)).astype(np.float32)


def unit(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)


def _gauss(x, sigma, order=(0, 0)):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(x, sigma=sigma, order=order, mode="constant", truncate=4.0)


def _pool(x, p):
    H, W = x.shape[-2], x.shape[-1]
    lead = x.shape[:-2]
    y = x.reshape(lead + (H // p, p, W // p, p))
    y = y.mean(axis=-3)
    y = y.mean(axis=-1)
    return y


def _hog_bins(im_bin, sigma, cell, stride, nbins=9):
    gy = _gauss(im_bin, sigma, (0, 1))
    gx = _gauss(im_bin, sigma, (1, 0))
    mag = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    ang = np.degrees(np.arctan2(gy, gx)).astype(np.float32) % 180.0
    binf = ang * (nbins / 180.0)
    b0 = np.floor(binf).astype(np.int32) % nbins
    w1 = binf - np.floor(binf)
    w0 = 1.0 - w1
    chs = np.zeros((nbins, 64, 64), dtype=np.float32)
    for b in range(nbins):
        w = np.where(b0 == b, w0, np.where(b0 == (b - 1) % nbins, w1, 0.0)).astype(np.float32)
        chs[b] = mag * w
    if stride == cell:
        p = _pool(chs, cell)  # (nbins, H/c, W/c)
    elif cell == 2 * stride and stride == 4:
        P = _pool(chs, 4)  # (nbins, 16, 16) on 4x4 blocks
        p = 0.25 * (P[:, :-1, :-1] + P[:, 1:, :-1] + P[:, :-1, 1:] + P[:, 1:, 1:])
    else:
        raise ValueError((cell, stride))
    return p, mag  # p: (nbins, h, w)


def _hogm_single(im_bin):
    # Fine HOG: sigma=1.0, cell=8 stride=4 overlapping -> 15x15x9 = 2025, L2-normalized per cell
    p1, mag1 = _hog_bins(im_bin, 1.0, 8, 4)
    p1 = np.moveaxis(p1, 0, -1)  # (15, 15, 9)
    h1 = (p1 / (np.sqrt((p1 * p1).sum(-1, keepdims=True)) + 1e-5)).astype(np.float32).ravel()
    # Coarser HOG: sigma=2.0, cell=8 stride=8 -> 8x8x9 = 576
    p2, _ = _hog_bins(im_bin, 2.0, 8, 8)
    p2 = np.moveaxis(p2, 0, -1)
    h2 = (p2 / (np.sqrt((p2 * p2).sum(-1, keepdims=True)) + 1e-5)).astype(np.float32).ravel()
    # Local gradient energy map at 16x16 (4x4 pooling of magnitude)
    e1 = _pool(mag1, 4).ravel().astype(np.float32)
    return np.concatenate([h1, h2, e1]).astype(np.float32)


_RANDC_W = None


def _randc_weights():
    global _RANDC_W
    if _RANDC_W is None:
        rng = np.random.default_rng(123)
        w1 = (rng.standard_normal((24, 1, 5, 5)).astype(np.float32) / math.sqrt(25.0))
        b1 = (rng.standard_normal(24).astype(np.float32) * 0.1)
        w2 = (rng.standard_normal((32, 24, 3, 3)).astype(np.float32) / math.sqrt(24.0 * 9.0))
        b2 = (rng.standard_normal(32).astype(np.float32) * 0.1)
        _RANDC_W = (
            torch.from_numpy(w1), torch.from_numpy(b1),
            torch.from_numpy(w2), torch.from_numpy(b2),
        )
    return _RANDC_W


def _randc_chunk(arr):
    w1, b1, w2, b2 = _randc_weights()
    x = torch.from_numpy(arr).unsqueeze(1).float()  # (N,1,64,64)
    with torch.no_grad():
        import torch.nn.functional as F
        c1 = F.conv2d(x, w1, bias=b1, stride=2, padding=2)  # (N,24,32,32)
        r1 = F.relu(c1)
        # average pool to 8x8 grid: pool factor 4 on 32x32
        p1 = F.avg_pool2d(r1, kernel_size=4, stride=4)  # (N,24,8,8)
        # second layer on layer1 pooled maps: 24->32, 3x3, ReLU, pool to 4x4
        c2 = F.conv2d(p1, w2, bias=b2, stride=1, padding=1)  # (N,32,8,8)
        r2 = F.relu(c2)
        p2 = F.avg_pool2d(r2, kernel_size=2, stride=2)  # (N,32,4,4)
        # global spatial-pooled max-pooling summary on layer1 (8x8 max-pooled -> 8x8x24? keep <=2600)
        f1 = p1.reshape(len(arr), -1).numpy()  # 1536
        f2 = p2.reshape(len(arr), -1).numpy()  # 512
    return np.concatenate([f1, f2], axis=1).astype(np.float32)


def _gabor_pair(sig, freq, deg):
    from scipy.signal import fftconvolve  # noqa: F401
    rad = int(3.0 * sig + 1)
    y, x = np.mgrid[-rad:rad + 1, -rad:rad + 1].astype(np.float32)
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    u = x * c + y * s
    v = -x * s + y * c
    env = np.exp(-(u * u + 0.7 * 0.7 * v * v) / (2.0 * sig * sig))
    kc = env * np.cos(2 * math.pi * freq * u)
    ksi = env * np.sin(2 * math.pi * freq * u)
    kc = kc - kc.mean()
    return kc.astype(np.float32), ksi.astype(np.float32)


_GFINE_KS = None


def _gfine_ks():
    global _GFINE_KS
    if _GFINE_KS is None:
        ks12 = [_gabor_pair(1.2, 0.22, d) for d in range(0, 180, 22)]
        # exact orthogonal pairs at sig=1.2 for crossings (45, 90, 135; 0 is ks12[0])
        ks12_exact = {0: ks12[0]}
        for d in (45, 90, 135):
            ks12_exact[d] = _gabor_pair(1.2, 0.22, d)
        ks11_exact = {d: _gabor_pair(1.1, 0.24, d) for d in (0, 45, 90, 135)}
        _GFINE_KS = (ks12, ks12_exact, ks11_exact)
    return _GFINE_KS


def _gabor_energy(im_bin, kp):
    from scipy.signal import fftconvolve
    kc, ksi = kp
    rc = fftconvolve(im_bin, kc, mode="same")
    rs = fftconvolve(im_bin, ksi, mode="same")
    return np.sqrt(rc * rc + rs * rs + 1e-8).astype(np.float32)


def _gfine_single(im_bin):
    ks12, ks12_exact, ks11_exact = _gfine_ks()
    blocks = []
    for kp in ks12:
        e = _gabor_energy(im_bin, kp)
        blocks.append(_pool(e, 4).ravel())  # 8 x 256 = 2048
    e = {d: _gabor_energy(im_bin, ks12_exact[d]) for d in (0, 45, 90, 135)}
    ef = {d: _gabor_energy(im_bin, ks11_exact[d]) for d in (0, 45, 90, 135)}
    p_hv = e[0] * e[90]
    p_dg = e[45] * e[135]
    # 4 products pooled to 8x8 -> 4*64 = 256
    for p in (p_hv, p_dg, ef[0] * ef[90], ef[45] * ef[135]):
        blocks.append(_pool(p, 8).ravel())
    # 2 main crossing products pooled to 16x16 -> 2*256 = 512
    blocks.append(_pool(p_hv, 4).ravel())
    blocks.append(_pool(p_dg, 4).ravel())
    return np.concatenate(blocks).astype(np.float32)  # 2816 dims


def _feat_worker_init():
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _feat_worker(args):
    arr, kind = args
    if kind == "randc":
        return _randc_chunk(arr)
    fn = {"hogm": _hogm_single, "gfine": _gfine_single}[kind]
    return np.stack([fn(im) for im in arr], axis=0)


def compute_new_feats_cpu(arr_bin, kind, workers=8, chunk=64):
    jobs = [(np.ascontiguousarray(arr_bin[s:s + chunk]), kind) for s in range(0, len(arr_bin), chunk)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_feat_worker_init) as ex:
        parts = list(ex.map(_feat_worker, jobs, chunksize=1))
    out = np.concatenate(parts, axis=0).astype(np.float32)
    print(f"[compute_new_feats_cpu] {kind} N={len(out)} dim={out.shape[1]} in {time.time()-t0:.1f}s", flush=True)
    return out


def load_bin_images():
    pics_u8 = np.load(DATA_ROOT / "train" / "pictures.npz", allow_pickle=False)["images"]
    bank_u8 = np.load(BANK_NPZ, allow_pickle=False)["images"]
    pics_bin = (pics_u8 >= 128).astype(np.float32)
    bank_bin = (bank_u8 >= 128).astype(np.float32)
    return pics_u8, bank_u8, pics_bin, bank_bin


def check_bank_alignment():
    pics_u8, bank_u8, pics_bin, bank_bin = load_bin_images()
    idxs = [0, 1, 2, 3, 10, 100, 500, 1000, 2000, 2747]
    rng = np.random.default_rng(0)
    idxs += sorted(int(x) for x in rng.choice(2748, size=20, replace=False))
    P = pics_bin.reshape(2748, -1)
    Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-8)
    B = bank_bin.reshape(18860, -1)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    cos_self_pos = []
    cos_best_all = []
    best_matches = []
    for i in idxs:
        cs_pos = float(np.dot(Bn[i], Pn[i]))
        cos_self_pos.append(cs_pos)
        sims = Bn @ Pn[i]  # cosine against ALL 18860 bank rows
        am = int(sims.argmax())
        cos_best_all.append(float(sims[am]))
        best_matches.append((i, am, round(float(sims[am]), 6), round(cs_pos, 6)))
    info = {
        "pics_shape": list(pics_u8.shape),
        "bank_shape": list(bank_u8.shape),
        "n_checked": len(idxs),
        "assumption_bank_row_i_equals_pic_i_holds": bool(min(cos_self_pos) > 0.99),
        "self_pos_min_cos": float(min(cos_self_pos)),
        "self_pos_mean_cos": float(np.mean(cos_self_pos)),
        "best_over_all_bank_min_cos": float(min(cos_best_all)),
        "best_over_all_bank_mean_cos": float(np.mean(cos_best_all)),
        "sample_(i, best_bank_col, best_cos, cos_at_col_i)": best_matches[:8],
    }
    gt_fp = WORK / "gt_bank_col.npy"
    if gt_fp.exists():
        gt_cols = np.load(gt_fp)
        from v5_data import get_fold_indices
        f0 = get_fold_indices(0)[1]
        info["gt_bank_col_file"] = str(gt_fp)
        info["gt_bank_col_first10_for_f0"] = gt_cols[f0[:10]].tolist()
        cos_mapped = [float(np.dot(Bn[int(gt_cols[i])], Pn[i])) for i in idxs]
        info["mapped_gt_col_min_cos"] = float(min(cos_mapped))
        print(f"[bank_check] gt_bank_col.npy mapped pixel cos min={min(cos_mapped):.6f}; "
              f"bank col for fchars[0..9]={gt_cols[f0[:10]].tolist()}", flush=True)
    print(f"[bank_check] pics={pics_u8.shape} bank={bank_u8.shape}; assumption bank[i]==pics[i] holds="
          f"{info['assumption_bank_row_i_equals_pic_i_holds']} (self-pos cos min={info['self_pos_min_cos']:.4f}); "
          f"best match over all 18860 bank rows cos min={info['best_over_all_bank_min_cos']:.6f} "
          f"mean={info['best_over_all_bank_mean_cos']:.6f}", flush=True)
    print(f"[bank_check] (pic_i, best_bank_col, best_cos, cos_at_bank_i) sample: {info['sample_(i, best_bank_col, best_cos, cos_at_col_i)'][:5]}", flush=True)
    return info


def stage_feat(vk):
    fp = WORK / f"vis_cpu_{vk}.npz"
    if fp.exists():
        with np.load(fp, allow_pickle=False) as z:
            print(f"[feat {vk}] skip existing {fp} tr={z['tr'].shape} bank={z['bank'].shape}", flush=True)
        return
    _, _, pics_bin, bank_bin = load_bin_images()
    t0 = time.time()
    tr_f = compute_new_feats_cpu(pics_bin, vk, workers=8, chunk=64)
    bank_f = compute_new_feats_cpu(bank_bin, vk, workers=8, chunk=64)
    assert tr_f.shape[0] == 2748 and bank_f.shape[0] == 18860 and tr_f.shape[1] == bank_f.shape[1]
    np.savez(fp, tr=tr_f.astype(np.float32), bank=bank_f.astype(np.float32))
    print(f"[feat {vk}] saved {fp} dim={tr_f.shape[1]} total {time.time()-t0:.1f}s", flush=True)


def _get_y_means(na, mouse, nn, pm, fold):
    from cpu_lin_v5 import precond_cpu
    from v5_data import get_fold_indices
    tr_idx, q_idx = get_fold_indices(fold)
    tr_arr = na["tr"][nn][tr_idx]
    pre_tr = na["tr_pre"][tr_idx]
    if fold is not None:
        q_arr = na["tr"][nn][q_idx]
        pre_q = na["tr_pre"][q_idx]
    else:
        q_arr = na["te"][nn]
        pre_q = na["te_pre"]
    tr_z, q_z = precond_cpu(tr_arr, pre_tr, q_arr, pre_q, mode=pm)
    torch.set_num_threads(4)
    y_tr = tr_z.mean(1).reshape(len(tr_idx), -1).astype(np.float32)
    y_q = q_z.mean(1).reshape(q_z.shape[0], -1).astype(np.float32)
    del tr_z, q_z, tr_arr, q_arr, pre_tr, pre_q
    gc.collect()
    return tr_idx, q_idx, y_tr, y_q


def _get_vis_eig(vk, fold, tr_idx, vis_cache):
    if (vk, fold) not in vis_cache:
        t0 = time.time()
        with np.load(WORK / f"vis_cpu_{vk}.npz", allow_pickle=False) as zv:
            ptr_raw = zv["tr"][tr_idx].copy()
            pbk_raw = zv["bank"].copy()
        mu_v = ptr_raw.mean(0, keepdims=True)
        sd_v = ptr_raw.std(0, keepdims=True) + 1e-4
        Xc = torch.from_numpy(((ptr_raw - mu_v) / sd_v).astype(np.float32))
        Xbc = torch.from_numpy(((pbk_raw - mu_v) / sd_v).astype(np.float32))
        xm = Xc.mean(0, keepdim=True)
        Xc = Xc - xm
        Xbc = Xbc - xm
        K = (Xc @ Xc.T) / Xc.shape[1]
        Kb = (Xbc @ Xc.T) / Xc.shape[1]
        sc = float(torch.diagonal(K).mean().item())
        K = K / sc
        Kb = Kb / sc
        ev, U = torch.linalg.eigh(K)
        ev = ev.clamp_min(0.0)
        vis_cache[(vk, fold)] = (ev, U, Kb)
        del Xc, Xbc, K, ptr_raw, pbk_raw
        gc.collect()
        print(f"  [vis_eig] {vk} fold={fold} done in {time.time()-t0:.1f}s (Ntr={len(tr_idx)})", flush=True)
    return vis_cache[(vk, fold)]


def _compute_fwd_core(ev, U, Kb, Vn, ym_n, y_tr, y_q, dn, alpha, sh, kind):
    Ntr = y_tr.shape[0]
    Yc = torch.from_numpy((y_tr - ym_n).astype(np.float32))
    Ztr = Yc @ Vn
    Zq = torch.from_numpy((y_q - ym_n).astype(np.float32)) @ Vn
    UtZ = U.T @ Ztr
    filt = ev / (ev + alpha)
    inv = 1.0 / (ev + alpha)
    Yhat = U @ (filt[:, None] * UtZ)
    h_ii = (U.square() @ filt).clamp_max(0.99)
    E_loo = (Ztr - Yhat) / (1.0 - h_ii)[:, None]
    A_bank = (Kb @ U) * inv[None, :]
    Mu_bank = A_bank @ UtZ
    S_e = (E_loo.T @ E_loo) / Ntr
    md = torch.diagonal(S_e).mean()
    S_sh = (1.0 - sh) * S_e + sh * md * torch.eye(dn) + 1e-3 * md * torch.eye(dn)
    L = torch.linalg.cholesky(S_sh)
    Zw_q = torch.linalg.solve_triangular(L, Zq.T, upper=False).T
    Zw_b = torch.linalg.solve_triangular(L, Mu_bank.T, upper=False).T
    if kind == "llw":
        sim_t = torch.empty((Zq.shape[0], Zw_b.shape[0]), dtype=torch.float32)
        for b0 in range(0, Zw_b.shape[0], 2048):
            zbc = Zw_b[b0:b0 + 2048]
            sim_t[:, b0:b0 + 2048] = Zw_q @ zbc.T - 0.5 * (zbc.square().sum(1))[None, :]
        return row_std(sim_t.numpy())
    raise ValueError(kind)


def _get_vn(nn, fold, d_n, y_tr, vn_cache):
    k = (nn, fold, d_n)
    if k not in vn_cache:
        ym_n = y_tr.mean(0, keepdims=True)
        Yc = torch.from_numpy((y_tr - ym_n).astype(np.float32))
        torch.manual_seed(0)
        _, _, Vn = torch.pca_lowrank(Yc, q=d_n, center=False)
        vn_cache[k] = (Vn[:, :d_n].contiguous(), ym_n)
    return vn_cache[k]


def compute_fwd_cached(mouse, spec, fold, y_tr, y_q, vis_cache, vn_cache):
    from v5_data import get_fold_indices
    tr_idx, _ = get_fold_indices(fold)
    nn = spec["neural"]
    vk = spec["visual"]
    dn = int(spec["d_n"])
    alpha = float(spec["alpha"])
    sh = float(spec["sh"])
    kind = spec["kind"]
    ev, U, Kb = _get_vis_eig(vk, fold, tr_idx, vis_cache)
    Vn, ym_n = _get_vn(nn, fold, dn, y_tr, vn_cache)
    return _compute_fwd_core(ev, U, Kb, Vn, ym_n, y_tr, y_q, dn, alpha, sh, kind)


def make_variant_spec(vk, dn, alpha, suffix):
    key = f"fwdvar_{vk}_llw_{suffix}"
    comp = {
        "key": key, "neural": "rcw10_aux", "precond": "v4", "visual": vk,
        "d_n": dn, "alpha": alpha, "sh": 0.4, "kind": "llw",
    }
    return comp


def stage_sims_fold0():
    from v5_fwd import compute_fwd_component_sim
    from v5_data import build_neural_all, get_fold_indices
    import cpu_lin_v5  # noqa: F401

    torch.set_num_threads(4)
    out_dir = WORK / "sims_fold0"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Reference check: let v5_fwd.compute_fwd_component_sim compute one variant from scratch first
    ref_key = "fwdvar_hogm_llw_dn256_a15"
    ref_fp = out_dir / f"mice1__{ref_key}.npy"
    ref_existed = ref_fp.exists()
    if ref_existed:
        ref_fp.unlink()  # remove only our own candidate cache if present so reference truly computes
    comp_ref = make_variant_spec("hogm", 256, 1.5, "dn256_a15")
    t0 = time.time()
    ref_sim = compute_fwd_component_sim("mice1", comp_ref, fold=0, out_dir=out_dir)
    torch.set_num_threads(4)
    print(f"[verify] compute_fwd_component_sim reference computed in {time.time()-t0:.1f}s, shape={ref_sim.shape}", flush=True)

    vis_cache, vn_cache = {}, {}
    max_diff_ref = None
    allclose_ref = None

    for mouse in ("mice1", "mice2"):
        tm = time.time()
        na = build_neural_all(mouse)
        tr_idx, _ = get_fold_indices(0)
        y_tr, y_q = _get_y_means(na, mouse, "rcw10_aux", "v4", 0)[2:]
        del na
        gc.collect()
        vis_cache.clear()
        vn_cache.clear()
        for vk in NEW_VKS:
            for dn, alpha, suffix in BASE_VARIANT_SPECS:
                comp = make_variant_spec(vk, dn, alpha, suffix)
                key = comp["key"]
                fp = out_dir / f"{mouse}__{key}.npy"
                sim = compute_fwd_cached(mouse, comp, 0, y_tr, y_q, vis_cache, vn_cache)
                if mouse == "mice1" and key == ref_key:
                    max_diff_ref = float(np.max(np.abs(sim - ref_sim)))
                    allclose_ref = bool(np.allclose(sim, ref_sim, atol=1e-3))
                    print(f"[verify] cached wrapper vs v5_fwd.compute_fwd_component_sim: "
                          f"allclose(atol=1e-3)={allclose_ref}, max_abs_diff={max_diff_ref:.3e}", flush=True)
                np.save(fp, sim.astype(np.float32))
        print(f"[sims_fold0] {mouse} 12 variants done in {time.time()-tm:.1f}s", flush=True)
    # ensure saved mice1 ref file is our verified allclose sim (already saved above)
    if not allclose_ref:
        raise RuntimeError(f"Cached wrapper mismatch vs v5_fwd: max_diff={max_diff_ref}")
    ver = {"ref_allclose_atol_1e_3": allclose_ref, "ref_max_abs_diff": max_diff_ref, "ref_preexisted": ref_existed}
    out_fp = WORK / "new_vis_l0_results.json"
    prev = json.loads(out_fp.read_text(encoding="utf-8")) if out_fp.exists() else {}
    prev["reference_check"] = ver
    out_fp.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    return ver


def _eval_sim(s, Zbank, Zgt):
    ti = np.argpartition(-s, 128, axis=1)[:, :128]
    tv = np.take_along_axis(s, ti, axis=1)
    e = np.exp((tv - tv.max(1, keepdims=True)) / 0.4)
    p = e / e.sum(1, keepdims=True)
    pmf = unit(np.einsum("nk,nkd->nd", p, Zbank[ti]))
    cs = np.sum(pmf * Zgt, axis=1)
    pm04 = float(np.mean(cs))
    hA = float(np.mean(cs[:275]))
    hB = float(np.mean(cs[275:]))
    t1 = float(np.mean(np.sum(Zgt * Zbank[s.argmax(1)], axis=1)))
    return {"pm04": pm04, "A": hA, "B": hB, "t1": t1}


def _load_zgt_zbank(f0):
    with np.load(WORK / "vis_cpu_v1.npz", allow_pickle=False) as z:
        Ztr_raw = z["tr"][f0].copy()
        Zbank_raw = z["bank"].copy()
    mu = Ztr_raw.mean(0, keepdims=True)
    sd = Ztr_raw.std(0, keepdims=True) + 1e-4
    Ztr_s = ((Ztr_raw - mu) / sd).astype(np.float32)
    Zbank_s = ((Zbank_raw - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(0)
    Rp = (rng.standard_normal((Ztr_s.shape[1], 512)).astype(np.float32) / np.sqrt(512.0))
    Zgt = unit(Ztr_s @ Rp)
    Zbank = unit(Zbank_s @ Rp)
    del Zbank_s, Ztr_s, Zbank_raw, Ztr_raw
    gc.collect()
    return Zgt, Zbank


def stage_l0():
    from v5_data import get_fold_indices

    t0 = time.time()
    out_dir = WORK / "sims_fold0"
    _, f0 = get_fold_indices(0)
    assert len(f0) == 550
    Zgt, Zbank = _load_zgt_zbank(f0)

    all_keys = []
    key_specs = {}
    for vk in NEW_VKS:
        for dn, alpha, suffix in BASE_VARIANT_SPECS:
            c = make_variant_spec(vk, dn, alpha, suffix)
            all_keys.append(c["key"])
            key_specs[c["key"]] = c

    # Load per-mouse data and compute per-mouse metrics
    per_mouse = {}
    for mouse in ("mice1", "mice2"):
        r3b_s = {k: np.load(out_dir / f"{mouse}__{k}.npy").astype(np.float32) for k in R3B_KEYS}
        ks = list(R3B_KEYS.keys())
        s1, s2, s3 = r3b_s[ks[0]], r3b_s[ks[1]], r3b_s[ks[2]]
        base_fused = row_std(0.35 * s1 + 0.35 * s2 + 0.3 * s3)
        new_s = {k: row_std(np.load(out_dir / f"{mouse}__{k}.npy")) for k in all_keys}

        sims_map = {}
        meta_map = {}
        sims_map["baseline"] = base_fused
        meta_map["baseline"] = {"kind": "baseline", "keys": ks}

        for k in all_keys:
            sn = new_s[k]
            sims_map[f"{k}|solo"] = sn
            meta_map[f"{k}|solo"] = {"kind": "solo", "keys": [k]}
            for w in (0.15, 0.30, 0.45):
                nm = f"{k}|w{int(round(w*100)):02d}"
                sims_map[nm] = row_std((1.0 - w) * base_fused + w * sn)
                meta_map[nm] = {"kind": "blend_base", "keys": [k], "w_new": w}
            # replace base s2 (visual llw component)
            nm = f"replace_fg:{k}"
            sims_map[nm] = row_std(0.35 * s1 + 0.35 * sn + 0.3 * s3)
            meta_map[nm] = {"kind": "replace_s2", "keys": [k]}

        # pairwise new-visual blends
        for i in range(len(all_keys)):
            for j in range(i + 1, len(all_keys)):
                ka, kb = all_keys[i], all_keys[j]
                sn_mix = row_std(0.5 * new_s[ka] + 0.5 * new_s[kb])
                nm1 = f"pair_b50:{ka}+{kb}"
                sims_map[nm1] = row_std(0.5 * base_fused + 0.5 * sn_mix)
                meta_map[nm1] = {"kind": "pair_base", "keys": [ka, kb]}
                nm2 = f"pair_solo:{ka}+{kb}"
                sims_map[nm2] = sn_mix
                meta_map[nm2] = {"kind": "pair_solo", "keys": [ka, kb]}

        per_mouse[mouse] = (base_fused, new_s, sims_map, meta_map)

    base_m = {m: _eval_sim(per_mouse[m][0], Zbank, Zgt) for m in ("mice1", "mice2")}
    baseline_json = {
        "mice1": base_m["mice1"], "mice2": base_m["mice2"],
        "mean_pm04": 0.5 * (base_m["mice1"]["pm04"] + base_m["mice2"]["pm04"]),
        "mean_A": 0.5 * (base_m["mice1"]["A"] + base_m["mice2"]["A"]),
        "mean_B": 0.5 * (base_m["mice1"]["B"] + base_m["mice2"]["B"]),
        "mean_t1": 0.5 * (base_m["mice1"]["t1"] + base_m["mice2"]["t1"]),
    }

    names = list(per_mouse["mice1"][2].keys())
    candidates = {}
    for nm in names:
        if nm == "baseline":
            continue
        m1r = _eval_sim(per_mouse["mice1"][2][nm], Zbank, Zgt)
        m2r = _eval_sim(per_mouse["mice2"][2][nm], Zbank, Zgt)
        # correlations with base_fused (row-std Pearson per row, averaged over rows)
        corr_m1 = float(np.mean(per_mouse["mice1"][2][nm] * per_mouse["mice1"][0]))
        corr_m2 = float(np.mean(per_mouse["mice2"][2][nm] * per_mouse["mice2"][0]))
        # also raw new sim correlation if single key
        b1, snew1 = per_mouse["mice1"][0], per_mouse["mice1"][1]
        b2, snew2 = per_mouse["mice2"][0], per_mouse["mice2"][1]
        mean_pm = 0.5 * (m1r["pm04"] + m2r["pm04"])
        candidates[nm] = {
            **per_mouse["mice1"][3][nm],
            "mice1": m1r, "mice2": m2r,
            "m1_pm04": m1r["pm04"], "m2_pm04": m2r["pm04"], "mean_pm04": mean_pm,
            "m1_t1": m1r["t1"], "m2_t1": m2r["t1"],
            "delta_pm04_vs_base": mean_pm - baseline_json["mean_pm04"],
            "delta_A_vs_base": 0.5 * ((m1r["A"] - base_m["mice1"]["A"]) + (m2r["A"] - base_m["mice2"]["A"])),
            "delta_B_vs_base": 0.5 * ((m1r["B"] - base_m["mice1"]["B"]) + (m2r["B"] - base_m["mice2"]["B"])),
            "m1_delta_pm04": m1r["pm04"] - base_m["mice1"]["pm04"],
            "m2_delta_pm04": m2r["pm04"] - base_m["mice2"]["pm04"],
            "m1_delta_A": m1r["A"] - base_m["mice1"]["A"],
            "m1_delta_B": m1r["B"] - base_m["mice1"]["B"],
            "m2_delta_A": m2r["A"] - base_m["mice2"]["A"],
            "m2_delta_B": m2r["B"] - base_m["mice2"]["B"],
            "corr_with_base": 0.5 * (corr_m1 + corr_m2),
            "m1_corr_with_base": corr_m1, "m2_corr_with_base": corr_m2,
        }

    # standalone corr of each raw new sim with base_fused
    raw_sim_corr = {}
    for k in all_keys:
        raw_sim_corr[k] = {
            "m1_corr": float(np.mean(per_mouse["mice1"][1][k] * per_mouse["mice1"][0])),
            "m2_corr": float(np.mean(per_mouse["mice2"][1][k] * per_mouse["mice2"][0])),
            "mean_corr": 0.5 * float(np.mean(per_mouse["mice1"][1][k] * per_mouse["mice1"][0])
                                   + np.mean(per_mouse["mice2"][1][k] * per_mouse["mice2"][0])),
        }

    out_fp = WORK / "new_vis_l0_results.json"
    prev = json.loads(out_fp.read_text(encoding="utf-8")) if out_fp.exists() else {}
    prev.update({
        "baseline": baseline_json,
        "key_specs": key_specs,
        "candidates": candidates,
        "raw_sim_corr_with_base": raw_sim_corr,
    })
    out_fp.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print(f"[l0] evaluated {len(candidates)} candidates in {time.time()-t0:.1f}s, saved {out_fp}", flush=True)
    prev["bank_alignment_check"] = check_bank_alignment()
    out_fp.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    print_summary_from_json(prev)
    return prev


def select_promoted_keys(data, explicit=None):
    if explicit:
        return list(explicit), "explicit --keys override"
    cands = data["candidates"]
    all_keys = list(data["key_specs"].keys())
    print(f"{'key':<32} {'w15_d':>7} {'w30_d':>7} {'w45_d':>7} | w30: d_A d_B m1_d m2_d (x1e-3) | solo_d", flush=True)
    for k in all_keys:
        c15, c30, c45 = cands[f"{k}|w15"], cands[f"{k}|w30"], cands[f"{k}|w45"]
        csolo = cands[f"{k}|solo"]
        print(f"{k:<32} {c15['delta_pm04_vs_base']*1e3:>+7.3f} {c30['delta_pm04_vs_base']*1e3:>+7.3f} "
              f"{c45['delta_pm04_vs_base']*1e3:>+7.3f} |     {c30['delta_A_vs_base']*1e3:>+6.2f} {c30['delta_B_vs_base']*1e3:>+6.2f} "
              f"{c30['m1_delta_pm04']*1e3:>+6.2f} {c30['m2_delta_pm04']*1e3:>+6.2f} | {csolo['delta_pm04_vs_base']*1e3:>+7.3f}", flush=True)
    # For each of the 12 sim keys, consider its blends with baseline at w in {0.15, 0.30, 0.45}.
    best_per_key = {}
    for k in all_keys:
        opts = []
        for wtag in ("w15", "w30", "w45"):
            c = cands[f"{k}|{wtag}"]
            strict = (c["delta_pm04_vs_base"] > 0 and c["delta_A_vs_base"] > 0 and c["delta_B_vs_base"] > 0
                      and c["m1_delta_pm04"] > 0 and c["m2_delta_pm04"] > 0)
            opts.append((c["delta_pm04_vs_base"], wtag, strict, c))
        opts.sort(key=lambda x: -x[0])
        best_per_key[k] = opts[0]  # highest mean delta blend for this key

    strict_pool = [(v[0], k, v[1], v[2]) for k, v in best_per_key.items() if v[2]]
    strict_pool.sort(key=lambda x: -x[0])
    if len(strict_pool) >= 2:
        chosen = [strict_pool[0][1], strict_pool[1][1]]
        return chosen, "top2 keys with strict positive delta (overall, A-half, B-half, m1, m2) in base blends w15/w30/w45"

    # relax: rank all keys by best blend delta, prefer positive overall delta
    all_ranked = sorted([(v[0], k, v[1]) for k, v in best_per_key.items()], key=lambda x: -x[0])
    chosen = [x[1] for x in all_ranked[:2]]
    return chosen, f"fallback top2 by best blend mean delta (strict_pool size={len(strict_pool)})"


def stage_promote(explicit_keys=None):
    from v5_data import build_neural_all, get_fold_indices

    torch.set_num_threads(4)
    out_fp = WORK / "new_vis_l0_results.json"
    data = json.loads(out_fp.read_text(encoding="utf-8"))
    keys, reason = select_promoted_keys(data, explicit_keys)
    print(f"[promote] selected keys={keys} reason={reason}", flush=True)

    key_specs = {k: data["key_specs"][k] for k in keys}
    for fold, dname in ((1, "sims_fold1"), (2, "sims_fold2"), (None, "sims_test")):
        odir = WORK / dname
        odir.mkdir(parents=True, exist_ok=True)
        tr_idx, q_idx = get_fold_indices(fold)
        for mouse in ("mice1", "mice2"):
            todo = [k for k in keys if not (odir / f"{mouse}__{k}.npy").exists()]
            if not todo:
                print(f"[promote] {mouse} fold={fold} all exist, skip", flush=True)
                continue
            na = build_neural_all(mouse)
            y_tr, y_q = _get_y_means(na, mouse, "rcw10_aux", "v4", fold)[2:]
            nq_expected = len(q_idx) if fold is not None else y_q.shape[0]
            del na
            gc.collect()
            vis_cache, vn_cache = {}, {}
            for k in todo:
                t0 = time.time()
                sim = compute_fwd_cached(mouse, key_specs[k], fold, y_tr, y_q, vis_cache, vn_cache)
                assert sim.shape == (nq_expected, 18860), (sim.shape, nq_expected)
                np.save(odir / f"{mouse}__{k}.npy", sim.astype(np.float32))
                print(f"[promote] saved {odir / f'{mouse}__{k}.npy'} shape={sim.shape} in {time.time()-t0:.1f}s", flush=True)
            del vis_cache, vn_cache, y_tr, y_q
            gc.collect()
    data["promoted_keys"] = keys
    data["promoted_reason"] = reason
    out_fp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print_summary_from_json(data)


def print_summary_from_json(data):
    base = data.get("baseline", {})
    print("=" * 110, flush=True)
    print(f"[baseline] m1 pm04={base['mice1']['pm04']:.5f} m2 pm04={base['mice2']['pm04']:.5f} "
          f"mean={base['mean_pm04']:.5f} (A={base['mean_A']:.5f} B={base['mean_B']:.5f}) t1={base['mean_t1']:.5f}", flush=True)
    cands = data.get("candidates", {})
    ranked = sorted(cands.items(), key=lambda kv: -kv[1]["delta_pm04_vs_base"])
    print(f"{'rank':>4} {'candidate':<64} {'d_pm04':>8} {'d_A':>8} {'d_B':>8} {'m1_d':>8} {'m2_d':>8} {'corrB':>7}", flush=True)
    for i, (nm, c) in enumerate(ranked[:10]):
        print(f"{i+1:>4} {nm[:64]:<64} {c['delta_pm04_vs_base']*1e3:>+8.3f} {c['delta_A_vs_base']*1e3:>+8.3f} "
              f"{c['delta_B_vs_base']*1e3:>+8.3f} {c['m1_delta_pm04']*1e3:>+8.3f} {c['m2_delta_pm04']*1e3:>+8.3f} "
              f"{c['corr_with_base']:>7.3f}  (x1e-3 for deltas)", flush=True)
    if "raw_sim_corr_with_base" in data:
        print("[raw new sim corr with base_fused]:")
        for k, v in data["raw_sim_corr_with_base"].items():
            print(f"  {k:<34} mean_corr={v['mean_corr']:.4f} (m1={v['m1_corr']:.4f}, m2={v['m2_corr']:.4f})", flush=True)
    if "promoted_keys" in data:
        print(f"[promoted] {data['promoted_keys']} ({data.get('promoted_reason', '')})", flush=True)
    if "bank_alignment_check" in data:
        b = data["bank_alignment_check"]
        print(f"[bank_alignment] bank[i]==pics[i] holds={b.get('assumption_bank_row_i_equals_pic_i_holds')} "
              f"(self-pos cos min={b.get('self_pos_min_cos', 0):.4f}); mapped gt col min cos={b.get('mapped_gt_col_min_cos')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "check", "feat_hogm", "feat_randc", "feat_gfine", "feats",
                             "sims_fold0", "l0", "promote", "summary"])
    ap.add_argument("--keys", default="", help="comma-separated keys override for promote")
    args = ap.parse_args()
    torch.set_num_threads(4)
    WORK.mkdir(parents=True, exist_ok=True)

    st = args.stage
    if st in ("check", "all"):
        info = check_bank_alignment()
        out_fp = WORK / "new_vis_l0_results.json"
        prev = json.loads(out_fp.read_text(encoding="utf-8")) if out_fp.exists() else {}
        prev["bank_alignment_check"] = info
        out_fp.write_text(json.dumps(prev, indent=2), encoding="utf-8")
    if st in ("feat_hogm", "feats", "all"):
        stage_feat("hogm")
    if st in ("feat_randc", "feats", "all"):
        stage_feat("randc")
    if st in ("feat_gfine", "feats", "all"):
        stage_feat("gfine")
    if st in ("sims_fold0", "all"):
        ver = stage_sims_fold0()
        print(f"[sims_fold0] verification={ver}", flush=True)
    if st in ("l0", "all"):
        stage_l0()
    if st in ("promote", "all"):
        explicit = [x.strip() for x in args.keys.split(",") if x.strip()] if args.keys else None
        stage_promote(explicit)
    if st == "summary":
        data = json.loads((WORK / "new_vis_l0_results.json").read_text(encoding="utf-8"))
        print_summary_from_json(data)


if __name__ == "__main__":
    main()
