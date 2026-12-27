"""Task 4 v5 independent self-training pipeline (CV fold or official test inference).

Usage:
  python run_t4_v5.py --mode test --out-dir <dir> [--config <path.json>]
  python run_t4_v5.py --mode cv --fold 1 --out-dir <dir> [--config <path.json>]

Strict legality:
  - independent=True; only local self-trained models on session6 training labels + public prior bank.
  - All normalization, pre-conditioning, ridge, PCA fitted ONLY on training characters of the split.
  - No order inference; no transductive/cross-sample test adaptation. Posterior and expected-OCF
    candidate selection are computed strictly per sample over the fixed public bank.
  - ALL CUDA work inside gpu_session() with clock lock and cleanup.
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
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import src
assert str(src.__file__).startswith(str(REPO / "src"))

WORK = Path(r"E:\siclink_work\task4_v5")
BANK_NPZ = Path(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz")
DATA = REPO / "data" / "siclink_competition_files" / "siclink_chinese_character_decoding_dataset"


def row_std(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return (a - a.mean(axis=1, keepdims=True)) / (a.std(axis=1, keepdims=True) + 1e-8)


def is_fwd_comp(c: dict) -> bool:
    return c.get("nn_type") is None and ("d_n" in c or "sh" in c or bool(c.get("fwd_gls")))


def weighted_sim(sims_cache: dict, weights: dict, row_std_out: bool = True) -> np.ndarray:
    acc = None
    wsum = 0.0
    for k, w in weights.items():
        w = float(w)
        if w == 0.0:
            continue
        s = np.asarray(sims_cache[k], dtype=np.float32)
        acc = w * s if acc is None else acc + w * s
        wsum += w
    out = (acc / max(wsum, 1e-12)).astype(np.float32)
    if row_std_out:
        out = row_std(out)
    return out


def load_fused_sim(mouse: str, cfg: dict, fold, device: str = "cuda:0") -> tuple[np.ndarray, dict]:
    """Compute & fuse all sim components for one mouse. fold=None means official test."""
    from v5_data import compute_component_sims
    from v5_nn import compute_nn_component_sim
    from v5_fwd import compute_fwd_component_sim
    from gpu_lock import gpu_session
    import torch

    sdir = WORK / (f"sims_fold{fold}" if fold is not None else "sims_test")
    sdir.mkdir(parents=True, exist_ok=True)
    comp_registry = {c["key"]: dict(c) for c in cfg.get("components", [])}
    for c in cfg.get("extra_components", []):
        comp_registry[c["key"]] = dict(c)

    base_weights = cfg.get("comp_weights")
    if base_weights is None:
        base_weights = {c["key"]: float(c.get("weight", 1.0)) for c in cfg.get("components", [])}

    req_keys = set(base_weights.keys())
    for cs in cfg.get("candidates", []):
        if cs.get("sim_key"):
            req_keys.add(cs["sim_key"])
        for k in cs.get("comp_weights", {}):
            req_keys.add(k)
    sel_c = cfg.get("sel", {})
    if sel_c.get("sim_key"):
        req_keys.add(sel_c["sim_key"])
    for k in sel_c.get("comp_weights", {}):
        req_keys.add(k)

    s0dir = WORK / "sims_fold0"
    for k in req_keys:
        if k not in comp_registry:
            fp = sdir / f"{mouse}__{k}.npy"
            fp0 = s0dir / f"{mouse}__{k}.npy"
            if not fp.exists() and not fp0.exists():
                raise KeyError(f"Component {k} not in registry and no cached npy found")

    comps_all = [comp_registry[k] for k in comp_registry if k in req_keys and k in comp_registry]
    lin_comps = [c for c in comps_all if c.get("nn_type") is None and not is_fwd_comp(c)]
    fwd_comps = [c for c in comps_all if is_fwd_comp(c)]
    nn_comps = [c for c in comps_all if c.get("nn_type") is not None]

    sim_map = {}
    if lin_comps:
        sim_map.update(compute_component_sims(mouse, lin_comps, fold=fold, out_dir=sdir))
    for c in fwd_comps:
        sim_map[c["key"]] = compute_fwd_component_sim(mouse, c, fold=fold, out_dir=sdir)

    todo_nn = []
    for c in nn_comps:
        fp = sdir / f"{mouse}__{c['key']}.npy"
        if fp.exists():
            sim_map[c["key"]] = np.load(fp)
        else:
            todo_nn.append(c)
    if todo_nn:
        with gpu_session(poll_s=0.1):
            try:
                torch.cuda.empty_cache()
                for c in todo_nn:
                    sim_map[c["key"]] = compute_nn_component_sim(mouse, c, fold=fold, out_dir=sdir)
            finally:
                torch.cuda.empty_cache()

    for k in req_keys:
        if k not in sim_map:
            for d in (sdir, s0dir if fold == 0 else None):
                if d is None:
                    continue
                fp = Path(d) / f"{mouse}__{k}.npy"
                if fp.exists():
                    sim_map[k] = np.load(fp)
                    break
            if k not in sim_map:
                raise KeyError(f"Missing sim component {k} for mouse={mouse} fold={fold}")

    fused = weighted_sim(sim_map, base_weights, row_std_out=bool(cfg.get("row_std_fused", True)))
    return fused, sim_map


def apply_post_np(P: np.ndarray, post: dict) -> np.ndarray:
    from fast_eocf import apply_post

    return apply_post(
        P,
        mode=post.get("mode", "pow"),
        exp=float(post.get("exp", 1.6)),
        gain=float(post.get("gain", 1.12)),
        q=float(post.get("q", 0.80)),
        beta=float(post.get("beta", 12.0)),
    )


def merge_cfg(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_cfg(out[k], v)
        else:
            out[k] = v
    return out


def predict_one_mouse(mouse: str, cfg: dict, fold=None) -> tuple[np.ndarray, dict]:
    """Return u8 (N,64,64) uint8 and diagnostics for one mouse."""
    if cfg.get("per_mouse", {}).get(mouse):
        cfg = merge_cfg({k: v for k, v in cfg.items() if k != "per_mouse"}, cfg["per_mouse"][mouse])
    import torch
    from gpu_lock import gpu_session
    from gpu_safety import wait_free_vram
    from fast_eocf import expected_ocf_matrix

    bank_bin = (np.load(BANK_NPZ)["images"] >= 128).astype(np.float32)
    fused, sim_map = load_fused_sim(mouse, cfg, fold)

    from compact_eocf import compact_eocf

    t0 = time.time()
    smode = cfg.get("synth_mode", "eocf")
    sims_cache = {key: sim_map[key] for key in sim_map}

    def sim_from_spec(spec: dict) -> np.ndarray:
        if spec.get("comp_weights"):
            return weighted_sim(sims_cache, spec["comp_weights"], row_std_out=bool(spec.get("row_std", True)))
        if spec.get("sim_key"):
            return sims_cache[spec["sim_key"]]
        return fused

    with gpu_session(poll_s=0.1):
        eng = None

        def get_eng():
            nonlocal eng
            if eng is None:
                from fast_eocf import EocfEngine
                epad = int(cfg.get("eocf_kw", {}).get("pad") or 12)
                eng = EocfEngine(bank_bin, pad=epad, store_um=True)
            return eng

        def run_compact(s_in: np.ndarray, ekw_in: dict, seed: int) -> tuple[np.ndarray, dict]:
            ekw = dict(ekw_in)
            ekw.pop("seed", None)
            ekw.pop("device", None)
            if ekw.get("pad") is None:
                ekw["pad"] = 12
            torch.cuda.empty_cache()
            r = compact_eocf(s_in, bank_bin, seed=int(seed), device="cuda:0", **ekw)
            torch.cuda.empty_cache()
            return r["final"].astype(np.float32), r["_meta"]

        try:
            torch.cuda.empty_cache()
            wait_free_vram(min_free_gb=6.0, timeout_s=60.0)
            metas = []

            if smode == "eocf":
                ekw = dict(cfg.get("eocf_kw", {}))
                ekind = cfg.get("eocf_type", "gray_engine")
                if ekind == "compact_engine":
                    P_opt, meta = run_compact(fused, ekw, int(cfg.get("seed", 101)))
                elif ekind == "em_aligned":
                    from aligned_eocf import optimize_em_aligned_eocf
                    ekw.pop("pad", None)
                    r = optimize_em_aligned_eocf(fused, bank_bin, seed=int(cfg.get("seed", 101)), **ekw)
                    P_opt, meta = r["final"].astype(np.float32), r["_meta"]
                else:
                    ekw.pop("pad", None)
                    r = get_eng().optimize(fused, seed=int(cfg.get("seed", 101)), **ekw)
                    P_opt, meta = r["final"].astype(np.float32), r["_meta"]
                metas.append(meta)
                P_out = apply_post_np(P_opt, cfg.get("post", {"mode": "pow", "exp": 1.6, "gain": 1.12}))
                diag = {"mode": "eocf", "eocf_meta": meta, "post": cfg.get("post")}
            elif smode == "eocf_avg":
                accP = None
                wsum = 0.0
                spec_metas = []
                for j, es in enumerate(cfg["eocf_specs"]):
                    s_e = sim_from_spec(es)
                    ekw = dict(cfg.get("eocf_kw", {}))
                    ekw.update(es.get("eocf_kw", {}))
                    seed_e = int(es.get("seed", int(cfg.get("seed", 101)) + j * 1000))
                    Pc, meta = run_compact(s_e, ekw, seed_e)
                    w_e = float(es.get("weight", 1.0))
                    accP = w_e * Pc if accP is None else accP + w_e * Pc
                    wsum += w_e
                    spec_metas.append({"kw": es.get("eocf_kw", {}), "meta": meta})
                    print(f"  [eocf_avg {j+1}/{len(cfg['eocf_specs'])}] done ({time.time()-t0:.0f}s)", flush=True)
                P_avg = (accP / max(wsum, 1e-12)).astype(np.float32)
                P_out = apply_post_np(P_avg, cfg.get("post", {"mode": "pow", "exp": 1.6, "gain": 1.12}))
                diag = {"mode": "eocf_avg", "specs": spec_metas, "post": cfg.get("post"), "elapsed_sec": round(time.time() - t0, 1)}
            elif smode == "bayes_select":
                cand_imgs = []
                cand_raws = []
                cand_tags = []
                default_kind = "compact" if cfg.get("eocf_type") == "compact_engine" else "engine"
                for i, cs in enumerate(cfg["candidates"]):
                    ctype = cs.get("type", "eocf")
                    post_c = cs.get("post", cfg.get("post", {"mode": "pow", "exp": 1.6, "gain": 1.12}))
                    if ctype == "top1":
                        sim_for_top1 = sim_from_spec(cs)
                        Pc = bank_bin[sim_for_top1.argmax(axis=1)].astype(np.float32)
                    elif ctype == "avg":
                        from_idxs = [int(x) for x in cs["from"]]
                        ws = cs.get("weights") or [1.0] * len(from_idxs)
                        acc = sum(float(w) * cand_raws[j] for j, w in zip(from_idxs, ws))
                        Pc = (acc / max(float(sum(ws)), 1e-12)).astype(np.float32)
                    else:
                        s_cand = sim_from_spec(cs)
                        kind_c = cs.get("kind", default_kind)
                        seed_c = int(cs.get("seed", cfg.get("seed", 101)))
                        if kind_c == "compact":
                            ekw = dict(cfg.get("eocf_kw", {}))
                            ekw.update(cs.get("eocf_kw", {}))
                            Pc, _ = run_compact(s_cand, ekw, seed_c)
                        elif kind_c == "em_aligned":
                            from aligned_eocf import optimize_em_aligned_eocf
                            ekw = dict(cs.get("eocf_kw", {}))
                            ekw.pop("pad", None)
                            Pc = optimize_em_aligned_eocf(s_cand, bank_bin, seed=seed_c, **ekw)["final"]
                        else:
                            ekw = dict(cfg.get("eocf_kw", {}))
                            ekw.update(cs.get("eocf_kw", {}))
                            ekw.pop("pad", None)
                            Pc = get_eng().optimize(s_cand, seed=seed_c, **ekw)["final"]
                        Pc = np.clip(Pc, 0.0, 1.0).astype(np.float32)
                    cand_raws.append(Pc)
                    cand_imgs.append(apply_post_np(Pc, post_c).astype(np.float32))
                    cand_tags.append(cs.get("tag", f"cand{i}_{ctype}"))
                    print(f"  [cand {i+1}/{len(cfg['candidates'])}] {cand_tags[-1]} done ({time.time()-t0:.0f}s)", flush=True)

                cands_np = np.stack(cand_imgs, axis=1).astype(np.float32)
                if eng is not None:
                    del eng
                    eng = None
                torch.cuda.empty_cache()

                sel_cfg = cfg.get("sel", {})
                sim_sel = sim_from_spec(sel_cfg)
                restrict = sel_cfg.get("restrict_indices")
                pool_idx = np.array(restrict, dtype=int) if restrict is not None else np.arange(cands_np.shape[1])

                es = expected_ocf_matrix(
                    cands_np[:, pool_idx], sim_sel, bank_bin,
                    T_sel=float(sel_cfg.get("T_sel", 0.25)),
                    m_top=int(sel_cfg.get("m_top", 32)),
                    align_shift=bool(sel_cfg.get("align_shift", False)),
                    batch_rows=int(sel_cfg.get("batch_rows", 8)),
                    pad=int(sel_cfg.get("pad", 12)),
                    device="cuda:0",
                )
                topn = sel_cfg.get("topn_by_es")
                if topn is not None:
                    rank_local = np.argsort(-es.mean(0))[: int(topn)]
                    best_local = rank_local[np.argmax(es[:, rank_local], axis=1)]
                else:
                    best_local = np.argmax(es, axis=1)
                chosen_global = pool_idx[best_local]
                P_out = np.clip(np.round(cands_np[np.arange(len(cands_np)), chosen_global] * 255.0) / 255.0, 0, 1).astype(np.float32)
                diag = {
                    "mode": "bayes_select", "sel": sel_cfg,
                    "chosen_hist": {cand_tags[i]: int((chosen_global == i).sum()) for i in range(len(cand_tags)) if (chosen_global == i).sum() > 0},
                    "elapsed_sec": round(time.time() - t0, 1),
                }
            else:
                raise ValueError(smode)
        finally:
            torch.cuda.empty_cache()

    u8 = (np.clip(P_out, 0, 1) * 255.0).round().astype(np.uint8)
    diag["mean_ink_u8_gt127"] = float((u8 > 127).mean())
    diag["mean_u8"] = float(u8.mean())
    return u8, diag


def self_check_pngs(out_dir: Path, expected_sids: list[str]) -> dict:
    from PIL import Image

    pngs = sorted(out_dir.glob("*.png"))
    assert len(pngs) == len(expected_sids), f"Expected {len(expected_sids)} PNGs in {out_dir}, found {len(pngs)}"
    assert {p.stem for p in pngs} == set(expected_sids), "PNG stems do not match expected sample_ids"
    max_bytes = 0
    for sid in expected_sids:
        fp = out_dir / f"{sid}.png"
        size = fp.stat().st_size
        max_bytes = max(max_bytes, size)
        assert size <= 65536, f"{fp} size {size} > 65536"
        with Image.open(fp) as im:
            assert im.format == "PNG" and im.mode == "L" and im.size == (64, 64), f"bad format {fp}: {im.format} {im.mode} {im.size}"
            arr = np.asarray(im)
        assert arr.max() > 0 and arr.min() < 255, f"all-black or all-white PNG {fp} (min={arr.min()} max={arr.max()})"
    return {"n_png": len(pngs), "max_png_bytes": max_bytes, "all_checks_passed": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["test", "cv"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--config", default=str(HERE / "t5_config.json"))
    ap.add_argument("--device", default="cuda:0", help="device for CV official scoring")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    assert cfg.get("independent", True) is True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "test":
        all_sids = []
        diags = {}
        for mouse in ("mice1", "mice2"):
            with np.load(DATA / "test" / "task4" / mouse / "session6.npz", allow_pickle=False) as z:
                sids_official = [str(x) for x in z["sample_ids"]]
            u8, diag = predict_one_mouse(mouse, cfg, fold=None)
            assert u8.shape == (len(sids_official), 64, 64)
            from PIL import Image

            for i, sid in enumerate(sids_official):
                Image.fromarray(u8[i], mode="L").save(out_dir / f"{sid}.png", format="PNG")
            all_sids.extend(sids_official)
            diags[mouse] = diag
            print(f"[test {mouse}] saved {len(sids_official)} PNGs; diag={diag}", flush=True)

        expected = [f"test_task4_pic{i}" for i in range(600)]
        assert set(all_sids) == set(expected) and len(all_sids) == 600
        chk = self_check_pngs(out_dir, expected)
        summary = {"mode": "test", "independent": True, "out_dir": str(out_dir), "self_check": chk, "diags": diags, "config_path": str(args.config)}
        Path(str(out_dir) + "_diag.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[test] self-check passed: {chk}; PNGs at {out_dir}", flush=True)
    else:
        perm = np.random.default_rng(2026).permutation(2748)
        fmap = {0: perm[:550], 1: perm[550:1100], 2: perm[1100:1650]}
        fold_chars = fmap[args.fold]
        pics = (np.load(DATA / "train" / "pictures.npz")["images"] >= 128).astype(np.float32)
        gt = pics[fold_chars]

        from src.ocf.score import score
        from gpu_lock import gpu_session
        from gpu_safety import wait_free_vram
        import torch

        fold_res = {"fold": args.fold, "independent": True, "config_path": str(args.config), "config": cfg}
        for mouse in ("mice1", "mice2"):
            u8, diag = predict_one_mouse(mouse, cfg, fold=args.fold)
            np.save(out_dir / f"cv_fold{args.fold}_{mouse}_u8.npy", u8)
            p01 = u8.astype(np.float32) / 255.0
            if args.device.startswith("cuda"):
                sc_list = []
                with gpu_session(poll_s=0.1):
                    try:
                        torch.cuda.empty_cache()
                        wait_free_vram(min_free_gb=3.0, timeout_s=60.0)
                        for s in range(0, len(p01), 128):
                            sc_list.append(score(p01[s:s + 128], gt[s:s + 128], device="cuda:0", batch_size=128))
                    finally:
                        torch.cuda.empty_cache()
                sc = np.concatenate(sc_list)
            else:
                sc = score(p01, gt, device="cpu", batch_size=32)
            fold_res[mouse] = {"ocf": round(float(sc.mean()), 4), "diag": diag}
            print(f"[cv fold{args.fold} {mouse}] official OCF = {sc.mean():.4f}", flush=True)
        m1 = fold_res["mice1"]["ocf"]
        m2 = fold_res["mice2"]["ocf"]
        fold_res["mean_ocf"] = round(0.5 * (m1 + m2), 4)
        (out_dir / f"cv_fold{args.fold}_summary.json").write_text(json.dumps(fold_res, indent=2), encoding="utf-8")
        print(f"[cv fold{args.fold}] mean OCF = {fold_res['mean_ocf']:.4f} (m1={m1}, m2={m2})", flush=True)


if __name__ == "__main__":
    main()
