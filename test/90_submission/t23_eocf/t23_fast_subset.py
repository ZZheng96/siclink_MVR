"""Fast paired exact-OCF subset experiments for T2/T3 continuous synthesis (MC-EOCF & blends).

Usage: python t23_fast_subset.py --mode bench_eocf | t2pm | t3eocf | t2eocf
Fixed Dev-A subset per task; baseline predictions on identical rows scored with exact official score.
Every gpu_session block is short (~2-20s); EOCF chunks checkpointed to disk.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\WORK\siclink")
WORK_E = Path(r"E:\siclink_work\t23_eocf")
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(REPO / "test" / "90_submission" / "task4_v5"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.append(str(REPO / "test" / "90_submission" / "v10_port" / "src"))
sys.path.append(r"D:\data\siclink\work")

import src
assert str(src.__file__).startswith(str(REPO / "src")), src.__file__

from gpu_lock import gpu_session
from src.ocf.score import score

DATA = REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset"
O_HYB = r"D:\data\siclink\work\cache\ocf_t3boost_hybrid_2748.npy"
CACHE_DIR = WORK_E / "subset_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def load_bank():
    with np.load(DATA / "train" / "pictures.npz") as z:
        return (z["images"] >= 128).astype(np.float32)


def score_gray_exact(p01: np.ndarray, gt: np.ndarray, bank: np.ndarray) -> np.ndarray:
    out = np.empty(len(p01), dtype=np.float64)
    for s in range(0, len(p01), 512):
        e = min(s + 512, len(p01))
        with gpu_session(poll_s=0.15, verbose=False):
            import torch
            torch.cuda.empty_cache()
            out[s:e] = score(p01[s:e].astype(np.float32), bank[gt[s:e]], device="cuda:0", batch_size=e - s)
            torch.cuda.empty_cache()
    return out


def post_u8(P: np.ndarray, kind: str) -> np.ndarray:
    x = np.clip(P, 0, 1).astype(np.float32)
    if kind == "raw":
        y = x
    elif kind == "pow1.3_g1.1":
        y = np.clip((x ** 1.3) * 1.1, 0, 1)
    elif kind == "pow1.6_g1.12":
        y = np.clip((x ** 1.6) * 1.12, 0, 1)
    elif kind == "pow2.0_g1.2":
        y = np.clip((x ** 2.0) * 1.2, 0, 1)
    elif kind.startswith("sig_"):
        # sig_q{b}_beta{beta} e.g. sig_q0.88_b10
        _, qs, bs = kind.split("_")
        q, b = float(qs[1:]), float(bs[1:])
        flat = x.reshape(len(x), -1)
        thr = np.quantile(flat, q, axis=1).reshape(-1, 1, 1)
        sd = flat.std(axis=1).reshape(-1, 1, 1) + 1e-5
        y = 1.0 / (1.0 + np.exp(-np.clip(b * (x - thr) / sd, -30, 30)))
    else:
        raise ValueError(kind)
    return (np.round(np.clip(y, 0, 1) * 255.0) / 255.0).astype(np.float32)


def run_mc_eocf_chunked(tag: str, sim_rows: np.ndarray, bank: np.ndarray, ekw: dict, chunk: int = 64) -> np.ndarray:
    from compact_eocf import compact_eocf
    N = len(sim_rows)
    out = np.zeros((N, 64, 64), dtype=np.float32)
    for c0 in range(0, N, chunk):
        c1 = min(c0 + chunk, N)
        fp = CACHE_DIR / f"{tag}__{c0}_{c1}.npy"
        if fp.exists():
            out[c0:c1] = np.load(fp)
            continue
        ts = time.time()
        with gpu_session(poll_s=0.15, verbose=False):
            import torch
            torch.cuda.empty_cache()
            kw = dict(ekw)
            kw.pop("seed", None)
            r = compact_eocf(sim_rows[c0:c1], bank, seed=int(ekw.get("seed", 101)) + c0, device="cuda:0", **kw)
            out[c0:c1] = r["final"]
            torch.cuda.empty_cache()
        np.save(fp, out[c0:c1])
        print(f"    [eocf {tag}] rows {c0}:{c1} in {time.time()-ts:.1f}s", flush=True)
    return out


def sinkhorn_logits(ll: np.ndarray, tau: float, n_iters: int = 40) -> np.ndarray:
    import torch
    S_out = np.empty_like(ll, dtype=np.float32)
    with gpu_session(poll_s=0.15, verbose=False):
        import torch
        L0 = torch.as_tensor(ll, dtype=torch.float32, device="cuda:0") / max(tau, 1e-6)
        L0 = L0 - L0.max(dim=1, keepdim=True).values
        lu = torch.zeros((ll.shape[0],), device="cuda:0")
        lv = torch.zeros((ll.shape[1],), device="cuda:0")
        for _ in range(n_iters):
            lu = -torch.logsumexp(L0 + lv[None, :], dim=1)
            lv = -torch.logsumexp(L0 + lu[:, None], dim=0)
        S = L0 + lu[:, None] + lv[None, :]
        S_out = S.cpu().numpy()
        del L0, S
        torch.cuda.empty_cache()
    return S_out


def bench_eocf(bank):
    ll = np.load(r"E:\siclink_work\order_recon\ll_oof_char_mice1_s1.npy")[:64].astype(np.float32)
    S = sinkhorn_logits(ll, 0.65)  # note sinkhorn on 64 rows vs 2748 differs; just for speed bench
    for tag, kw in [
        ("mc8_m32_noshift", dict(T=1.0, top_mask_k=32, m_cache=32, deterministic_k=None, mc_k=8, param_mode="gray", init_mode="pmean", n_steps=30, lr=0.12, pad=12, batch_rows=16, align_shift=False)),
        ("mc8_m32_shift", dict(T=1.0, top_mask_k=32, m_cache=32, deterministic_k=None, mc_k=8, param_mode="gray", init_mode="pmean", n_steps=30, lr=0.12, pad=12, batch_rows=16, align_shift=True)),
        ("mc12_m64_noshift", dict(T=1.0, top_mask_k=64, m_cache=64, deterministic_k=None, mc_k=12, param_mode="gray", init_mode="pmean", n_steps=30, lr=0.12, pad=12, batch_rows=12, align_shift=False)),
    ]:
        t0 = time.time()
        with gpu_session(poll_s=0.15, verbose=False):
            from compact_eocf import compact_eocf
            import torch
            torch.cuda.empty_cache()
            r = compact_eocf(S, bank, device="cuda:0", **kw)
            dt = time.time() - t0
            torch.cuda.empty_cache()
        print(f"{tag}: 64 rows in {dt:.1f}s ({64/dt:.2f} rows/s)", flush=True)


def build_t2_ll_dev():
    from fusion_pipeline import load_t2_sources, calibrate_sources_ll, blend_ll
    raw_t2 = load_t2_sources()
    raw_t2.pop("bowen", None)
    from pack_v6_fusion import add_v6_milestone_sources
    add_v6_milestone_sources(raw_t2, None)
    cal34 = calibrate_sources_ll(raw_t2, folds=(3, 4))
    w_pair = [("v6_full8_noa2_mg49", 0.6), ("nc_ans_t10", 0.2), ("nc_pow_t10", 0.2)]
    out = {}
    for m in ("mice1", "mice2"):
        for s in (3, 4):
            out[(m, s)] = blend_ll(cal34, w_pair, m, "oof", s)
    return out


def mode_t2pm(bank):
    t0 = time.time()
    lls = build_t2_ll_dev()
    folds = [("mice1", 3), ("mice1", 4), ("mice2", 3), ("mice2", 4)]
    gt_dev = np.concatenate([np.random.default_rng(20271227 + 37 * fi).permutation(2748)[:128] for fi in range(4)])

    import torch
    base_p = []
    P_dicts = {}
    for fi, k in enumerate(folds):
        ll = lls[k]
        Lg = torch.as_tensor(ll[None], dtype=torch.float32, device="cuda:0") / 0.5
        lu = torch.zeros((1, 2748), device="cuda:0")
        lv = torch.zeros((1, 2748), device="cuda:0")
        with gpu_session(poll_s=0.15, verbose=False):
            Lg = torch.as_tensor(ll[None], dtype=torch.float32, device="cuda:0") / 0.5
            for _ in range(40):
                lu = -torch.logsumexp(Lg + lv[:, None, :], dim=2)
                lv = -torch.logsumexp(Lg + lu[:, :, None], dim=1)
            S = (Lg + lu[:, :, None] + lv[:, None, :])[0]
            Pbase = torch.softmax(S, dim=1)
            base_p.append(S.argmax(1).cpu().numpy()[gt_dev[fi * 128:(fi + 1) * 128]])
            for tau in (0.5, 0.65, 0.8):
                P_dicts.setdefault(f"sk{tau}", {})[k] = torch.softmax(S * (0.5 / tau), dim=1)[gt_dev[fi * 128:(fi + 1) * 128]].cpu().numpy()
            Lraw = torch.as_tensor(ll[gt_dev[fi * 128:(fi + 1) * 128]], dtype=torch.float32, device="cuda:0")
            for tau in (0.5, 1.0):
                P_dicts.setdefault(f"sm{tau}", {})[k] = torch.softmax(Lraw / tau, dim=1).cpu().numpy()
            del Lg, S, Pbase
            torch.cuda.empty_cache()
    base_p = np.concatenate(base_p)
    base_sc = score_gray_exact(bank[base_p], gt_dev, bank)
    print(f"T2 baseline sk_t0.5 on Dev-A n={len(gt_dev)}: exact OCF = {base_sc.mean():.4f}", flush=True)

    bank_flat = bank.reshape(len(bank), -1)
    top1_glyph = bank[base_p]
    results = []
    for pname, Pd in P_dicts.items():
        Pcat = np.concatenate([Pd[k] for k in folds], axis=0)
        for K in (8, 24, 64):
            idx = np.argpartition(-Pcat, K, axis=1)[:, :K]
            vals = np.take_along_axis(Pcat, idx, axis=1)
            vals /= np.maximum(vals.sum(1, keepdims=True), 1e-12)
            pm = np.einsum("nk,nkd->nd", vals, bank_flat[idx.ravel()].reshape(len(Pcat), K, -1)).reshape(-1, 64, 64).astype(np.float32)
            for alpha in (0.0, 0.35, 0.65):
                mix = alpha * top1_glyph + (1 - alpha) * pm if alpha > 0 else pm
                for pk in ("raw", "pow1.6_g1.12", "pow2.0_g1.2", "sig_q0.88_b10"):
                    u8 = post_u8(mix, pk)
                    sc = score_gray_exact(u8, gt_dev, bank)
                    d = sc - base_sc
                    m1_mask = np.concatenate([np.full(128, k[0] == "mice1") for k in folds])
                    results.append({"cand": f"{pname}_K{K}_a{alpha:g}", "post": pk, "ocf": round(float(sc.mean()), 4),
                                    "diff": round(float(d.mean()), 4), "se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4),
                                    "m1_diff": round(float(d[m1_mask].mean()), 3), "m2_diff": round(float(d[~m1_mask].mean()), 3)})
        print(f"  done {pname} (elapsed {time.time()-t0:.0f}s, best diff={max(r['diff'] for r in results):+.3f})", flush=True)

    results.sort(key=lambda r: -r["diff"])
    (WORK_E / "t2_pm_devA.json").write_text(json.dumps({"base_ocf": float(base_sc.mean()), "results": results}, indent=2), encoding="utf-8")
    print("\n=== T2 Dev-A top 15 ===", flush=True)
    for r in results[:15]:
        print(f"{r['cand']:18s} {r['post']:14s} OCF={r['ocf']:.3f} diff={r['diff']:+.3f}±{r['se']:.3f} m1={r['m1_diff']:+.2f} m2={r['m2_diff']:+.2f}", flush=True)


def mode_eocf(bank, task: str):
    t0 = time.time()
    if task == "t3":
        folds = [("mice1", 1), ("mice1", 3), ("mice2", 2), ("mice2", 4)]
        lls = {k: np.load(rf"E:\siclink_work\order_recon\ll_oof_char_{k[0]}_s{k[1]}.npy").astype(np.float32) for k in folds}
        base_mode = "mbrsk"
        base_tau = 0.65
    else:
        lls = build_t2_ll_dev()
        folds = [("mice1", 3), ("mice1", 4), ("mice2", 3), ("mice2", 4)]
        base_mode = "sk"
        base_tau = 0.5

    gt_list, base_p_list, S_list, ll_list = [], [], [], []
    for fi, k in enumerate(folds):
        idx = np.random.default_rng(20271227 + 37 * fi).permutation(2748)[:128]
        ll = lls[k]
        S_full = sinkhorn_logits(ll, base_tau)
        S_list.append(S_full[idx])
        ll_list.append(ll[idx])
        gt_list.append(idx)
        if task == "t3":
            base_p_list.append(sinkhorn_logits(ll, 0.65).argmax(1)[idx])  # replaced below with exact mbrsk
        else:
            base_p_list.append(S_full.argmax(1)[idx])
    if task == "t3":
        import t3_boost_lib as L
        dec = L.Decoder(o_mat_path=O_HYB)
        base_p_list = [dec.decode_list([lls[k]], "mbrsk_t0.65")[0][np.random.default_rng(20271227 + 37 * fi).permutation(2748)[:128]] for fi, k in enumerate(folds)]

    gt = np.concatenate(gt_list)
    base_p = np.concatenate(base_p_list)
    base_sc = score_gray_exact(bank[base_p], gt, bank)
    print(f"[{task}] baseline on Dev-A n={len(gt)}: exact OCF = {base_sc.mean():.4f}", flush=True)

    S_sk = np.concatenate(S_list, axis=0)
    L_raw = np.concatenate(ll_list, axis=0)
    # row-std raw ll for T comparable to S std (~2.9); use direct T on row-std
    lrs = (L_raw - L_raw.mean(1, keepdims=True)) / (L_raw.std(1, keepdims=True) + 1e-8)

    configs = []
    if task == "t3":
        configs = [
            ("t3_sk_T1_mc8_m64", S_sk, dict(T=1.0, top_mask_k=64, m_cache=64, deterministic_k=None, mc_k=8, param_mode="gray", init_mode="pmean", n_steps=30, lr=0.12, pad=12, batch_rows=12, align_shift=False)),
            ("t3_sk_T2_mc8_m64", S_sk, dict(T=2.0, top_mask_k=64, m_cache=64, deterministic_k=None, mc_k=8, param_mode="gray", init_mode="pmean", n_steps=30, lr=0.12, pad=12, batch_rows=12, align_shift=False)),
        ]
    else:
        configs = [
            ("t2_sk_T1_mc8_m48", S_sk, dict(T=1.0, top_mask_k=48, m_cache=48, deterministic_k=None, mc_k=8, param_mode="gray", init_mode="pmean", n_steps=30, lr=0.12, pad=12, batch_rows=12, align_shift=False)),
            ("t2_sk_T0.6_mc8_m48", S_sk, dict(T=0.6, top_mask_k=48, m_cache=48, deterministic_k=None, mc_k=8, param_mode="gray", init_mode="pmean", n_steps=30, lr=0.12, pad=12, batch_rows=12, align_shift=False)),
        ]

    all_res = []
    for tag, sim_in, ekw in configs:
        P_opt = run_mc_eocf_chunked(tag, sim_in, bank, ekw, chunk=64)
        for pk in ("raw", "pow1.3_g1.1", "pow1.6_g1.12"):
            u8 = post_u8(P_opt, pk)
            sc = score_gray_exact(u8, gt, bank)
            d = sc - base_sc
            m1_mask = np.concatenate([np.full(128, k[0] == "mice1") for k in folds])
            r = {"tag": tag, "post": pk, "ocf": round(float(sc.mean()), 4), "diff": round(float(d.mean()), 4),
                 "se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4), "m1_diff": round(float(d[m1_mask].mean()), 3), "m2_diff": round(float(d[~m1_mask].mean()), 3)}
            all_res.append(r)
            print(f"  {tag} {pk}: OCF={r['ocf']:.3f} diff={r['diff']:+.3f}±{r['se']:.3f} m1={r['m1_diff']:+.2f} m2={r['m2_diff']:+.2f} (elapsed {time.time()-t0:.0f}s)", flush=True)
    (WORK_E / f"{task}_eocf_devA.json").write_text(json.dumps({"base_ocf": float(base_sc.mean()), "results": all_res}, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["bench_eocf", "t2pm", "t3eocf", "t2eocf"])
    args = ap.parse_args()
    bank = load_bank()
    if args.mode == "bench_eocf":
        bench_eocf(bank)
    elif args.mode == "t2pm":
        mode_t2pm(bank)
    elif args.mode == "t3eocf":
        mode_eocf(bank, "t3")
    elif args.mode == "t2eocf":
        mode_eocf(bank, "t2")


if __name__ == "__main__":
    main()
