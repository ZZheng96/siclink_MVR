"""Master fusion CV + independent submission packager (T1, T2, T3).

Principles:
- Every OOF source is temperature-calibrated with LOFO NLL temperature (fitted on other folds/sessions only).
- Every blind source is calibrated with mean OOF NLL temperature (training labels only) and aligned by sample_ids.
- Ensemble weights & decoding modes are reported both with honest cross-fold / cross-mouse selection
  (choose on fold A / mouse A, evaluate on fold B / mouse B) and with the global-CV-best setting for blind inference.
- All reported CV scores use exact official src.ocf.score via SQLite pair cache on binary glyphs (0/1 float32).
- Outputs a complete 30,200-row submission zip verified by verify_archive, with all glyphs drawn from:
  * T1: pool340_bowen binary glyphs (300 exact table unseen + Bowen 40).
  * T2, T3: train/pictures.npz binary glyphs ((pics>=128)*255).
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from siclink_core import sinkhorn_log, load_mouse_test_blocks
from prod_common import fit_global_temp_nll
from pair_ocf import score_pairs_exact, score_many
from pred_sources import load_bowen, load_alex, write_submission

ROOT = Path(r"D:\WORK\siclink")
DATA = ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset"
A1 = Path(r"D:\data\siclink\work\lean_run\A1")
BOW = Path(r"D:\data\siclink\work\bowen_ens")
KRR = Path(r"D:\data\siclink\work\krr_ll")
SUP = Path(r"D:\data\siclink\work\super_em")
NC = Path(r"D:\data\siclink\work\nc_clean")
AFIX = Path(r"D:\data\siclink\work\a1_fix")
T1A1 = Path(r"D:\data\siclink\work\t1_a1_cal")

PICS = np.load(DATA / "train/pictures.npz")["images"]
BIN_TR_U8 = ((PICS >= 128).astype(np.uint8)) * 255
POOL_NPZ_PATH = ROOT / "test/90_submission/pool340_bowen.npz"
if not POOL_NPZ_PATH.exists():
    import subprocess
    subprocess.run([sys.executable, "-B", str(ROOT / "test/90_submission/build_pool340_bowen.py")], check=True)
POOL = np.load(POOL_NPZ_PATH)
BIN340_U8 = POOL["bin340"].astype(np.uint8)
O_PROXY = np.load(r"D:\data\siclink\work\cache\ocf_fast_proxy_2748.npy")


def align_rows(ll: np.ndarray, sids: np.ndarray, target_sids: list[str]) -> np.ndarray:
    sids = np.asarray(sids).astype(str)
    pos = {s: i for i, s in enumerate(sids)}
    idx = np.array([pos[s] for s in target_sids], dtype=np.int64)
    return ll[idx]


# =============================================================================
# T2 Sources
# =============================================================================
def load_t2_sources() -> dict:
    """Return {src_name: {mouse: {"oof": {s: ll}, "blind": (ll, sids)}}} for sources with both OOF & blind."""
    folds = (3, 4)
    out = {}

    def add(name, oof_fn, blind_fn):
        rec = {}
        for m in ("mice1", "mice2"):
            try:
                oof = {s: oof_fn(m, s) for s in folds}
                bll, bsids = blind_fn(m)
                if any(v is None for v in oof.values()) or bll is None:
                    continue
                rec[m] = {"oof": oof, "blind": (np.asarray(bll, dtype=np.float32), np.asarray(bsids).astype(str))}
            except (FileNotFoundError, OSError, ValueError, EOFError, zipfile.BadZipFile):
                rec.pop(m, None)
                continue
        if len(rec) == 2:
            out[name] = rec

    def _a1_blind(m, key):
        pf_norm = AFIX / f"blind_t2_fix_{m}_norm.npz"
        pf = AFIX / f"blind_t2_fix_{m}.npz"
        p = pf_norm if pf_norm.exists() else (pf if pf.exists() else (A1 / m / "blind_t2.npz"))
        with np.load(p) as z:
            return z[key], z["sample_ids"]

    add("a1_std",
        lambda m, s: np.load(A1 / m / f"oof_T2_s{s}.npy"),
        lambda m: _a1_blind(m, "ll_std"))
    add("a1_ptg",
        lambda m, s: np.load(A1 / m / f"oof_T2_ptg_s{s}.npy"),
        lambda m: _a1_blind(m, "ll_ptg"))
    add("krr_both",
        lambda m, s: np.load(KRR / f"oof_T2_s{s}_{m}.npz")["ll_both"],
        lambda m: (np.load(KRR / f"blind_T2_{m}.npz")["ll_both"], np.load(KRR / f"blind_T2_{m}.npz")["sample_ids"]))
    add("krr_white",
        lambda m, s: np.load(KRR / f"oof_T2_s{s}_{m}.npz")["ll_white"],
        lambda m: (np.load(KRR / f"blind_T2_{m}.npz")["ll_white"], np.load(KRR / f"blind_T2_{m}.npz")["sample_ids"]))
    add("bowen",
        lambda m, s: np.load(BOW / m / f"oof_T2_s{s}.npy"),
        lambda m: (np.load(BOW / m / "blind_t2.npz")["ll"], np.load(BOW / m / "blind_t2.npz")["sample_ids"]))

    for fam, tag in (("anscombe", "nc_ans"), ("pow75", "nc_pow")):
        for key, nm in (("ll_t05", "t05"), ("ll_t10", "t10"), ("ll_tta9", "tta")):
            add(f"{tag}_{nm}",
                lambda m, s, fam=fam, key=key: np.load(NC / fam / m / f"oof_T2_s{s}_nc.npz")[key],
                lambda m, fam=fam, key=key: (np.load(NC / fam / m / "blind_T2_nc.npz")[key], np.load(NC / fam / m / "blind_T2_nc.npz")["sample_ids"]))

    # Super-EM rounds (only added when present for both mice; OOF saved by updated run_super_em.py)
    for rd in (1, 2, 3, 4, 5):
        def _o(m, s, rd=rd):
            with np.load(SUP / f"cv_t2_em_ll_{m}.npz") as zz:
                return zz[f"ll_rd{rd}"][0 if s == 3 else 1]
        def _b(m, rd=rd):
            with np.load(SUP / f"blind_t2_em_{m}.npz") as bb:
                return bb[f"ll_rd{rd}"], bb["sample_ids"]
        add(f"a1_em{rd}", _o, _b)

    return out


def calibrate_sources_ll(sources: dict, folds=(3, 4), n_folds_for_cal=None) -> dict:
    """Return calibrated OOF (LOFO T) and blind (mean OOF T) LLs, plus diagnostics."""
    all_chars = np.arange(2748)
    cal = {}
    for name, rec in sources.items():
        cal[name] = {}
        for m, d in rec.items():
            ts_self = {s: float(fit_global_temp_nll(d["oof"][s], all_chars, device="cuda:0")) for s in folds}
            oof_cal = {}
            for s in folds:
                oth = [j for j in folds if j != s]
                t_lofo = float(np.mean([ts_self[j] for j in oth])) if oth else ts_self[s]
                oof_cal[s] = (d["oof"][s] / max(t_lofo, 1e-6)).astype(np.float32)
            t_b = float(np.mean(list(ts_self.values())))
            bll, bsids = d["blind"]
            # Label-free scale alignment between OOF raw and blind raw std
            oof_raw_std = float(np.mean([np.std(d["oof"][s]) for s in folds]))
            b_std = float(np.std(bll))
            alpha = oof_raw_std / max(b_std, 1e-6)
            alpha_adj = alpha if (alpha < 0.67 or alpha > 1.5) else 1.0
            bll_cal = (bll * alpha_adj / max(t_b, 1e-6)).astype(np.float32)
            cal[name][m] = {"oof": oof_cal, "blind": (bll_cal, bsids), "T_self": ts_self, "alpha_adj": round(alpha_adj, 4),
                            "std_ratio_b_oof": round(b_std / max(oof_raw_std, 1e-6), 3)}
    return cal


def decode_t2(ll: np.ndarray, mode: str) -> np.ndarray:
    if mode == "argmax":
        return ll.argmax(1)
    if mode.startswith("sk_"):
        tau = float(mode.split("_t")[1])
        return sinkhorn_log(ll, temp=tau, n_iters=40).argmax(1)
    if mode == "hung_ll":
        r, c = linear_sum_assignment(-ll)
        p = np.empty(len(r), dtype=int); p[r] = c
        return p
    if mode.startswith("hung_sk"):
        tau = float(mode.split("sk")[1])
        P = sinkhorn_log(ll, temp=tau, n_iters=40)
        r, c = linear_sum_assignment(-P)
        p = np.empty(len(r), dtype=int); p[r] = c
        return p
    raise ValueError(mode)


def sinkhorn_argmax_batch(lls: list[np.ndarray], temp: float, n_iters: int = 40, batch_size: int = 4) -> list[np.ndarray]:
    """Batched exact log-domain Sinkhorn argmax identical to sinkhorn_log(ll, temp, n_iters).argmax(1)."""
    import torch
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out = []
    for st in range(0, len(lls), batch_size):
        chunk = lls[st:st + batch_size]
        B = len(chunk)
        with torch.inference_mode():
            L = torch.as_tensor(np.stack(chunk, 0), dtype=torch.float32, device=device) / max(float(temp), 1e-6)
            N, M = L.shape[1], L.shape[2]
            L = L - L.max(dim=2, keepdim=True).values
            log_u = torch.zeros((B, N), dtype=torch.float32, device=device)
            log_v = torch.zeros((B, M), dtype=torch.float32, device=device)
            for _ in range(n_iters):
                log_u = -torch.logsumexp(L + log_v[:, None, :], dim=2)
                log_v = -torch.logsumexp(L + log_u[:, :, None], dim=1)
            am = (L + log_u[:, :, None] + log_v[:, None, :]).argmax(dim=2).cpu().numpy().astype(np.int64)
            for b in range(B):
                out.append(am[b])
        del L, log_u, log_v
    return out


def decode_t2_multi(lls: list[np.ndarray], mode: str) -> list[np.ndarray]:
    if mode == "argmax":
        return [ll.argmax(1) for ll in lls]
    if mode.startswith("sk_"):
        tau = float(mode.split("_t")[1])
        return sinkhorn_argmax_batch(lls, tau, n_iters=40, batch_size=4)
    if mode == "hung_ll":
        return [decode_t2(ll, mode) for ll in lls]
    raise ValueError(mode)


def blend_ll(cal: dict, names_weights: list[tuple[str, float]], m: str, which: str, s=None) -> np.ndarray:
    acc = None
    wsum = 0.0
    for nm, w in names_weights:
        if w == 0:
            continue
        ll = cal[nm][m]["oof"][s] if which == "oof" else cal[nm][m]["blind"][0]
        acc = w * ll if acc is None else acc + w * ll
        wsum += w
    return acc / max(wsum, 1e-8)


def run_t2_cv_and_predict(cal: dict, out_dir: Path, report: dict):
    mice = ("mice1", "mice2")
    # Candidate blends over the core strong diverse families (filtered by availability)
    core_pool = [k for k in ("a1_std", "nc_ans_t05", "nc_pow_t05", "bowen") if k in cal]
    # Add a1_em best round if present as alternative base
    base_a1 = "a1_em4" if "a1_em4" in cal else "a1_std"
    blends = {}

    def reg(name, pairs):
        if all(nm in cal for nm, _ in pairs):
            blends[name] = pairs

    # Include every available source in singles so exact baselines are always reported
    for nm in cal:
        reg(f"single_{nm}", [(nm, 1.0)])
    if "a1_em4" in cal and "a1_std" in cal:
        reg("a1std_em4_half", [("a1_std", 0.5), ("a1_em4", 0.5)])
    # Diverse family pool for cross-family blends (prefer one strong representative per family)
    div_pool = [k for k in (base_a1, "nc_ans_t05", "nc_ans_t10", "nc_pow_t05", "nc_pow_t10", "bowen", "krr_both", "a1_ptg") if k in cal]
    # 2-way blends of base_a1 with every other available diverse source
    for other in div_pool:
        if other == base_a1:
            continue
        for w in (0.3, 0.5, 0.7):
            reg(f"{base_a1}_{w}_{other}", [(base_a1, w), (other, 1 - w)])
    # Extra pairwise blends not anchored on base_a1 (NC pair, NC + KRR, KRR + Bowen)
    extra_pairs = [
        ("nc_ans_t05", "nc_pow_t05"),
        ("nc_ans_t10", "nc_pow_t10"),
        ("nc_ans_t05", "krr_both"),
        ("nc_ans_t10", "krr_both"),
        ("nc_pow_t05", "krr_both"),
        ("nc_pow_t10", "krr_both"),
        ("nc_ans_t05", "a1_ptg"),
        ("nc_ans_t05", "bowen"),
        ("krr_both", "bowen"),
        ("a1_em4", "nc_ans_t05"),
        ("a1_em4", "krr_both"),
    ]
    for n1, n2 in extra_pairs:
        for w in (0.3, 0.5, 0.7):
            reg(f"{n1}_{w}_{n2}", [(n1, w), (n2, 1 - w)])
    # 3-way blends over main strong families
    tri_specs = [
        (("a1_std", "nc_ans_t05", "nc_pow_t05"), "tri_a1_ans_pow"),
        (("a1_std", "nc_ans_t10", "nc_pow_t10"), "tri_a1_ans10_pow10"),
        (("a1_std", "nc_ans_t05", "krr_both"), "tri_a1_ans_krr"),
        (("a1_std", "nc_ans_t10", "krr_both"), "tri_a1_ans10_krr"),
        (("a1_std", "nc_pow_t10", "krr_both"), "tri_a1_pow10_krr"),
        (("a1_std", "nc_ans_t05", "a1_ptg"), "tri_a1_ans_ptg"),
        (("nc_ans_t05", "nc_pow_t05", "krr_both"), "tri_ans_pow_krr"),
        (("nc_ans_t10", "nc_pow_t10", "krr_both"), "tri_ans10_pow10_krr"),
        (("a1_std", "nc_ans_t05", "bowen"), "tri_a1_ans_bow"),
        (("a1_std", "krr_both", "bowen"), "tri_a1_krr_bow"),
    ]
    for (n1, n2, n3), nm in tri_specs:
        reg(f"{nm}_eq", [(n1, 1 / 3), (n2, 1 / 3), (n3, 1 / 3)])
        reg(f"{nm}_half1", [(n1, 0.5), (n2, 0.25), (n3, 0.25)])
    # 4-way cross-family blends (A1 STN + KRR + two NeuroCLIP families)
    reg("quad_a1_krr_ans10_pow10_eq", [("a1_std", 0.25), ("krr_both", 0.25), ("nc_ans_t10", 0.25), ("nc_pow_t10", 0.25)])
    reg("quad_a1_krr_ans10_pow10_ncw", [("a1_std", 0.2), ("krr_both", 0.2), ("nc_ans_t10", 0.3), ("nc_pow_t10", 0.3)])
    reg("quad_a1_krr_ans_pow_eq", [("a1_std", 0.25), ("krr_both", 0.25), ("nc_ans_t05", 0.25), ("nc_pow_t05", 0.25)])
    if "nc_ans_t05" in cal and "nc_pow_t05" in cal and "bowen" in cal:
        reg("nc2_bowen", [("nc_ans_t05", 0.375), ("nc_pow_t05", 0.375), ("bowen", 0.25)])

    modes = ["argmax", "sk_t0.6", "sk_t0.7", "sk_t0.8", "sk_t1.0", "sk_t1.3", "hung_ll"]
    keys = list(blends.keys())
    gt = np.arange(2748)
    # Precompute decoded OOF predictions once per (blend, mode, mouse, fold); score fast proxy everywhere
    oof_preds = {}
    proxy_sc = {k: {md: {m: {} for m in mice} for md in modes} for k in keys}
    ks_ms = [(m, s) for m in mice for s in (3, 4)]
    for bk in keys:
        ll_map = {(m, s): blend_ll(cal, blends[bk], m, "oof", s) for m, s in ks_ms}
        for md in modes:
            ps = decode_t2_multi([ll_map[k] for k in ks_ms], md)
            for (m, s), p in zip(ks_ms, ps):
                oof_preds[(bk, md, m, s)] = p
                proxy_sc[bk][md][m][s] = float(O_PROXY[p, gt].mean())

    def pmean(bk, md, m_sel, s_sel):
        return float(np.mean([proxy_sc[bk][md][m][s] for m in m_sel for s in s_sel]))

    def topk(m_sel, s_sel, k):
        return [(bk, md) for _, bk, md in sorted(((pmean(bk, md, m_sel, s_sel), bk, md) for bk in keys for md in modes), reverse=True)[:k]]

    # Build bounded exact-scoring set: target splits ONLY exact-score configs chosen on disjoint source splits
    need_exact = set()
    for (bk, md) in topk(("mice1",), (3, 4), 5):
        for s in (3, 4):
            need_exact.add((bk, md, "mice2", s))
    for (bk, md) in topk(("mice2",), (3, 4), 5):
        for s in (3, 4):
            need_exact.add((bk, md, "mice1", s))
    for (bk, md) in topk(mice, (3,), 4):
        for m in mice:
            need_exact.add((bk, md, m, 4))
    for (bk, md) in topk(mice, (4,), 4):
        for m in mice:
            need_exact.add((bk, md, m, 3))
    # Pre-registered single-source baselines exact-scored on all folds (for reference & global best pool)
    exact_full_keys = set()
    for nm in cal:
        bkn = f"single_{nm}"
        if bkn in blends:
            exact_full_keys.add((bkn, "sk_t1.0"))
            exact_full_keys.add((bkn, "argmax"))
    exact_full_keys.update(topk(mice, (3, 4), 8))
    for (bk, md) in exact_full_keys:
        for m in mice:
            for s in (3, 4):
                need_exact.add((bk, md, m, s))

    exact_list = sorted(need_exact)
    print(f"[T2 CV] proxy screened {len(keys) * len(modes)} configs; exact-scoring {len(exact_list)} rule-fold runs via score_many...", flush=True)
    batch_pairs = [(oof_preds[(bk, md, m, s)], gt) for (bk, md, m, s) in exact_list]
    scores = {k: {md: {m: {} for m in mice} for md in modes} for k in keys}
    for (bk, md, m, s), sc_arr in zip(exact_list, score_many(batch_pairs)):
        scores[bk][md][m][s] = float(sc_arr.mean())

    def mean_over(bk, md, m_sel, s_sel):
        vals = [scores[bk][md][m][s] for m in m_sel for s in s_sel if s in scores[bk][md][m]]
        return float(np.mean(vals)) if vals else float("nan")

    # Honest cross-selection: select by source-split proxy over FULL grid, evaluate target split with EXACT OCF
    best_for_m1 = max(((pmean(bk, md, ("mice1",), (3, 4)), bk, md) for bk in keys for md in modes))
    best_for_m2 = max(((pmean(bk, md, ("mice2",), (3, 4)), bk, md) for bk in keys for md in modes))
    best_for_s3 = max(((pmean(bk, md, mice, (3,)), bk, md) for bk in keys for md in modes))
    best_for_s4 = max(((pmean(bk, md, mice, (4,)), bk, md) for bk in keys for md in modes))

    honest = {
        "note": "Config chosen on source split via label-clean train proxy; target split scored with exact official OCF. Zero target-label selection leakage.",
        "select_on_mice1_score_mice2": round(mean_over(best_for_m1[1], best_for_m1[2], ("mice2",), (3, 4)), 4),
        "select_on_mice2_score_mice1": round(mean_over(best_for_m2[1], best_for_m2[2], ("mice1",), (3, 4)), 4),
        "best_mice1_cfg": [best_for_m1[1], best_for_m1[2]],
        "best_mice2_cfg": [best_for_m2[1], best_for_m2[2]],
        "select_on_s3_score_s4": round(mean_over(best_for_s3[1], best_for_s3[2], mice, (4,)), 4),
        "select_on_s4_score_s3": round(mean_over(best_for_s4[1], best_for_s4[2], mice, (3,)), 4),
        "best_s3_cfg": [best_for_s3[1], best_for_s3[2]],
        "best_s4_cfg": [best_for_s4[1], best_for_s4[2]],
    }
    print("[T2 honest cross-selection CV] " + json.dumps(honest, ensure_ascii=False), flush=True)

    # Global best among exact-complete configs (used for final blind recipe; label as CV-selected, not honest OOS)
    complete_keys = [bk_md for bk_md in exact_full_keys if all(s in scores[bk_md[0]][bk_md[1]][m] for m in mice for s in (3, 4))]
    ranked = sorted(((mean_over(bk, md, mice, (3, 4)), bk, md, mean_over(bk, md, ("mice1",), (3, 4)), mean_over(bk, md, ("mice2",), (3, 4))) for bk, md in complete_keys), reverse=True)
    best_all = (ranked[0][0], ranked[0][1], ranked[0][2])
    print(f"[T2 global best CV among exact finalists] {best_all[1]} / {best_all[2]} -> {best_all[0]:.4f}", flush=True)
    print("[T2 top-10 exact finalist CV configs]", flush=True)
    for sc, bk, md, sm1, sm2 in ranked[:10]:
        print(f"  {bk:26s} {md:12s} all={sc:.4f} m1={sm1:.3f} m2={sm2:.3f}", flush=True)

    pred_idx = {}
    sample_ids_by_mouse = {}
    chosen_recipe = {"name": best_all[1], "weights": blends[best_all[1]], "mode": best_all[2], "cv_mean": round(best_all[0], 4),
                     "selection_note": "chosen on global CV among exact finalists (honest OOS numbers in t2.honest)"}
    for m in mice:
        ll_b = blend_ll(cal, blends[best_all[1]], m, "blind")
        s0 = blends[best_all[1]][0][0]
        bsids0 = cal[s0][m]["blind"][1]
        for nm, _ in blends[best_all[1]]:
            assert np.array_equal(cal[nm][m]["blind"][1], bsids0), f"blind sample_ids order mismatch in {nm} vs {s0}"
        te_sids = list(load_mouse_test_blocks(m, "task2", rep_name="rc12", transform="anscombe")[0]["sample_ids"])
        assert sorted(te_sids) == sorted(bsids0.tolist()), f"blind sids set mismatch with test task2 {m}"
        pos = {bs: i for i, bs in enumerate(bsids0.tolist())}
        order_idx = np.array([pos[ts] for ts in te_sids], dtype=np.int64)
        ll_b_ord = ll_b[order_idx]
        p_ord = decode_t2(ll_b_ord, best_all[2])
        pred_idx[m] = p_ord
        sample_ids_by_mouse[m] = te_sids

    report["t2"] = {"honest": honest, "chosen": chosen_recipe, "top10_exact_finalists": [
        {"cfg": [bk, md], "all": round(a, 4), "m1": round(m1, 4), "m2": round(m2, 4)} for a, bk, md, m1, m2 in ranked[:10]
    ], "sources_calib": {nm: {m: {"T_self": cal[nm][m]["T_self"], "std_ratio_b_oof": cal[nm][m]["std_ratio_b_oof"], "alpha_adj": cal[nm][m]["alpha_adj"]} for m in mice} for nm in cal}}
    return pred_idx, sample_ids_by_mouse


# =============================================================================
# T3 Sources & Fusion
# =============================================================================
def load_t3_sources() -> dict:
    out = {}

    def add(name, oof_fn, blind_fn):
        rec = {}
        for m in ("mice1", "mice2"):
            try:
                oof = {s: oof_fn(m, s) for s in (1, 2, 3, 4)}
                bll, bsids = blind_fn(m)
                if any(v is None for v in oof.values()) or bll is None:
                    continue
                rec[m] = {"oof": oof, "blind": (np.asarray(bll, dtype=np.float32), np.asarray(bsids).astype(str))}
            except (FileNotFoundError, OSError, ValueError, EOFError, zipfile.BadZipFile):
                rec.pop(m, None)
                continue
        if len(rec) == 2:
            out[name] = rec

    def add_per_s(name, oof_fn, blind_s_fn):
        rec = {}
        for m in ("mice1", "mice2"):
            try:
                oof = {s: oof_fn(m, s) for s in (1, 2, 3, 4)}
                bmap = {s: blind_s_fn(m, s) for s in (1, 2, 3, 4)}
                if any(v is None for v in oof.values()) or any(v[0] is None for v in bmap.values()):
                    continue
                rec[m] = {"oof": oof, "blind_by_s": bmap}
            except (FileNotFoundError, OSError, ValueError, EOFError, zipfile.BadZipFile):
                rec.pop(m, None)
                continue
        if len(rec) == 2:
            out[name] = rec

    add_per_s("a1_t3",
              lambda m, s: np.load(A1 / m / f"oof_T3_s{s}.npy"),
              lambda m, s: (np.load(A1 / m / f"blind_t3_s{s}.npz")["ll"], np.load(A1 / m / f"blind_t3_s{s}.npz")["sample_ids"]))

    add_per_s("krr_t3_both",
              lambda m, s: np.load(KRR / f"oof_T3_s{s}_{m}.npz")["ll_both"],
              lambda m, s: (np.load(KRR / f"blind_T3_s{s}_{m}.npz")["ll_both"], np.load(KRR / f"blind_T3_s{s}_{m}.npz")["sample_ids"]))
    add_per_s("krr_t3_white",
              lambda m, s: np.load(KRR / f"oof_T3_s{s}_{m}.npz")["ll_white"],
              lambda m, s: (np.load(KRR / f"blind_T3_s{s}_{m}.npz")["ll_white"], np.load(KRR / f"blind_T3_s{s}_{m}.npz")["sample_ids"]))
    add_per_s("bowen_t3",
              lambda m, s: np.load(BOW / m / f"oof_T3_s{s}.npy"),
              lambda m, s: (np.load(BOW / m / f"blind_t3_s{s}.npz")["ll"], np.load(BOW / m / f"blind_t3_s{s}.npz")["sample_ids"]))
    for fam, tag in (("anscombe", "nc_ans_t3"), ("pow75", "nc_pow_t3")):
        for key, nm in (("ll_t05", "t05"), ("ll_t10", "t10")):
            add_per_s(f"{tag}_{nm}",
                      lambda m, s, fam=fam, key=key: np.load(NC / fam / m / f"oof_T3_s{s}_nc.npz")[key],
                      lambda m, s, fam=fam, key=key: (np.load(NC / fam / m / f"blind_T3_s{s}_nc.npz")[key], np.load(NC / fam / m / f"blind_T3_s{s}_nc.npz")["sample_ids"]))
    add_per_s("a1_t3_mg49",
              lambda m, s: np.load(AFIX / f"oof_T3_mg49_s{s}_{m}.npy"),
              lambda m, s: (np.load(AFIX / f"blind_T3_mg49_s{s}_{m}.npz")["ll"], np.load(AFIX / f"blind_T3_mg49_s{s}_{m}.npz")["sample_ids"]))
    add_per_s("a1_t3_ptg",
              lambda m, s: np.load(AFIX / f"oof_T3_ptg_s{s}_{m}.npy"),
              lambda m, s: (np.load(AFIX / f"blind_T3_ptg_s{s}_{m}.npz")["ll"], np.load(AFIX / f"blind_T3_ptg_s{s}_{m}.npz")["sample_ids"]))
    return out


def top_cands(blends, modes, proxy_sc, mice, ss, k):
    return [(bk, md) for _, bk, md in sorted(
        ((float(np.mean([proxy_sc[bk][md][m][s] for m in mice for s in ss])), bk, md) for bk in blends for md in modes),
        reverse=True)[:k]]


def run_t3_cv_and_predict(t3_src: dict, out_dir: Path, report: dict):
    sessions = (1, 2, 3, 4)
    all_chars = np.arange(2748)
    cal = {}
    for name, rec in t3_src.items():
        cal[name] = {}
        for m, d in rec.items():
            ts_self = {s: float(fit_global_temp_nll(d["oof"][s], all_chars, device="cuda:0")) for s in sessions}
            oof_cal = {}
            for s in sessions:
                oth = [j for j in sessions if j != s]
                t_lofo = float(np.mean([ts_self[j] for j in oth]))
                oof_cal[s] = (d["oof"][s] / max(t_lofo, 1e-6)).astype(np.float32)
            bmap_cal = {}
            for s in sessions:
                t_b = float(np.mean([ts_self[j] for j in sessions if j != s]))  # LOO-session T for blind session s? Use all sessions mean T (train labels only)
                t_b_all = float(np.mean(list(ts_self.values())))
                bll, bsids = d["blind_by_s"][s]
                oof_std = float(np.std(d["oof"][s]))
                b_std = float(np.std(bll))
                alpha = oof_std / max(b_std, 1e-6)
                alpha_adj = alpha if (alpha < 0.67 or alpha > 1.5) else 1.0
                bmap_cal[s] = ((bll * alpha_adj / max(t_b_all, 1e-6)).astype(np.float32), bsids)
            cal[name][m] = {"oof": oof_cal, "blind_by_s": bmap_cal}

    # Candidate blends
    avail = list(cal.keys())
    blends = {f"single_{nm}": [(nm, 1.0)] for nm in avail}
    core_t3 = [k for k in ("a1_t3", "a1_t3_mg49", "a1_t3_ptg", "krr_t3_both", "nc_ans_t3_t05", "nc_ans_t3_t10", "nc_pow_t3_t05", "nc_pow_t3_t10") if k in cal]
    # Symmetric all-pairs blends over core diverse families so no source is privileged by anchoring
    for i, n1 in enumerate(core_t3):
        for n2 in core_t3[i + 1:]:
            for w in (0.35, 0.5, 0.65):
                blends[f"{n1}_{w}_{n2}"] = [(n1, w), (n2, 1 - w)]
    if "a1_t3_mg49" in cal and "a1_t3" in cal and "krr_t3_both" in cal:
        blends["mg49_a1_krr_tri"] = [("a1_t3_mg49", 0.5), ("a1_t3", 0.25), ("krr_t3_both", 0.25)]
    if "a1_t3_mg49" in cal and "krr_t3_both" in cal and "a1_t3_ptg" in cal:
        blends["mg49_krr_ptg_tri"] = [("a1_t3_mg49", 0.5), ("krr_t3_both", 0.25), ("a1_t3_ptg", 0.25)]
    if "a1_t3_mg49" in cal and "nc_ans_t3_t05" in cal and "krr_t3_both" in cal:
        blends["mg49_nc_krr_tri"] = [("a1_t3_mg49", 0.4), ("nc_ans_t3_t05", 0.35), ("krr_t3_both", 0.25)]
    if "a1_t3" in cal and "nc_ans_t3_t05" in cal and "krr_t3_both" in cal:
        blends["a1_nc_krr_tri"] = [("a1_t3", 0.4), ("nc_ans_t3_t05", 0.3), ("krr_t3_both", 0.3)]
    if "nc_ans_t3_t05" in cal and "nc_pow_t3_t05" in cal and "krr_t3_both" in cal:
        blends["nc2_krr_tri"] = [("nc_ans_t3_t05", 0.35), ("nc_pow_t3_t05", 0.35), ("krr_t3_both", 0.3)]
    if all(k in cal for k in ("a1_t3_mg49", "nc_ans_t3_t05", "nc_pow_t3_t05", "krr_t3_both")):
        blends["quad_mg49_ans_pow_krr_eq"] = [("a1_t3_mg49", 0.25), ("nc_ans_t3_t05", 0.25), ("nc_pow_t3_t05", 0.25), ("krr_t3_both", 0.25)]
        blends["quad_mg49_ans_pow_krr_mg49w"] = [("a1_t3_mg49", 0.34), ("nc_ans_t3_t05", 0.22), ("nc_pow_t3_t05", 0.22), ("krr_t3_both", 0.22)]
    if all(k in cal for k in ("a1_t3", "nc_ans_t3_t05", "nc_pow_t3_t05", "krr_t3_both")):
        blends["quad_a1_ans_pow_krr_eq"] = [("a1_t3", 0.25), ("nc_ans_t3_t05", 0.25), ("nc_pow_t3_t05", 0.25), ("krr_t3_both", 0.25)]

    mice = ("mice1", "mice2")
    modes = ["argmax", "sk_t0.4", "sk_t0.5", "sk_t0.6", "sk_t0.7", "sk_t1.0"]
    preds_oof = {}
    proxy_sc = {bk: {md: {m: {} for m in mice} for md in modes} for bk in blends}
    ks_sm = [(m, s) for s in sessions for m in mice]
    for bk, pairs in blends.items():
        ll_list = [sum(w * cal[nm][m]["oof"][s] for nm, w in pairs) / sum(w for _, w in pairs) for m, s in ks_sm]
        for md in modes:
            ps = decode_t2_multi(ll_list, md)
            for (m, s), p in zip(ks_sm, ps):
                preds_oof[(bk, md, m, s)] = p
                proxy_sc[bk][md][m][s] = float(O_PROXY[p, all_chars].mean())

    def pavg(bk, md, ss):
        return float(np.mean([proxy_sc[bk][md][m][s] for m in mice for s in ss]))

    need_exact = set()
    best_12 = max(((pavg(bk, md, (1, 2)), bk, md) for bk in blends for md in modes))
    best_34 = max(((pavg(bk, md, (3, 4)), bk, md) for bk in blends for md in modes))
    for bk, md in top_cands(blends, modes, proxy_sc, mice, (1, 2), 6):
        for m in mice:
            for s in (3, 4):
                need_exact.add((bk, md, m, s))
    for bk, md in top_cands(blends, modes, proxy_sc, mice, (3, 4), 6):
        for m in mice:
            for s in (1, 2):
                need_exact.add((bk, md, m, s))
    exact_full = set()
    for nm in avail:
        exact_full.add((f"single_{nm}", "argmax"))
        exact_full.add((f"single_{nm}", "sk_t1.0"))
    exact_full.update(top_cands(blends, modes, proxy_sc, mice, sessions, 8))
    for bk, md in exact_full:
        for m in mice:
            for s in sessions:
                need_exact.add((bk, md, m, s))

    exact_list = sorted(need_exact)
    print(f"[T3 CV] proxy screened {len(blends) * len(modes)} configs; exact-scoring {len(exact_list)} rule-session-mouse runs...", flush=True)
    batch_pairs = [(preds_oof[k], all_chars) for k in exact_list]
    scores = {bk: {md: {m: {} for m in mice} for md in modes} for bk in blends}
    for k, sc_arr in zip(exact_list, score_many(batch_pairs)):
        scores[k[0]][k[1]][k[2]][k[3]] = float(sc_arr.mean())

    def avg(bk, md, ss):
        vals = [scores[bk][md][m][s] for m in mice for s in ss if s in scores[bk][md][m]]
        return float(np.mean(vals)) if vals else float("nan")

    t3_honest = {
        "note": "Config chosen on source sessions via train proxy, target sessions scored with exact official OCF.",
        "select_s12_score_s34": round(avg(best_12[1], best_12[2], (3, 4)), 4),
        "select_s34_score_s12": round(avg(best_34[1], best_34[2], (1, 2)), 4),
        "cfg12": [best_12[1], best_12[2]],
        "cfg34": [best_34[1], best_34[2]],
    }
    print("[T3 honest split-session CV] " + json.dumps(t3_honest), flush=True)
    complete = [(bk, md) for (bk, md) in exact_full if all(s in scores[bk][md][m] for m in mice for s in sessions)]
    ranked = sorted(((avg(bk, md, sessions), bk, md) for bk, md in complete), reverse=True)
    best_all = ranked[0]
    print(f"[T3 global best CV among exact finalists] {best_all[1]} {best_all[2]} -> {best_all[0]:.4f}", flush=True)
    print("[T3 top-8 exact finalist CV configs]", flush=True)
    for sc, bk, md in ranked[:8]:
        print(f"  {bk:26s} {md:10s} all={sc:.4f}", flush=True)

    # Blind predictions per session (joint assignment per mouse-session)
    pred_by_sid = {}
    for s in sessions:
        for m in ("mice1", "mice2"):
            ll_b = sum(w * cal[nm][m]["blind_by_s"][s][0] for nm, w in blends[best_all[1]]) / sum(w for _, w in blends[best_all[1]])
            bsids0 = cal[blends[best_all[1]][0][0]][m]["blind_by_s"][s][1]
            for nm, _ in blends[best_all[1]]:
                assert np.array_equal(cal[nm][m]["blind_by_s"][s][1], bsids0)
            if best_all[2] == "argmax":
                p = ll_b.argmax(1)
            else:
                tau = float(best_all[2].split("_t")[1])
                p = sinkhorn_log(ll_b, temp=tau, n_iters=40).argmax(1)
            for sid, ci in zip(bsids0, p):
                pred_by_sid[str(sid)] = BIN_TR_U8[int(ci)]

    report["t3"] = {"honest": t3_honest, "chosen": {"name": best_all[1], "mode": best_all[2], "cv_mean": round(best_all[0], 4),
                    "selection_note": "chosen on global CV among exact finalists; honest OOS in t3.honest"},
                    "top8": [{"cfg": [bk, md], "all": round(sc, 4)} for sc, bk, md in ranked[:8]]}
    return pred_by_sid


# =============================================================================
# T1 Fusion (BowenEncoder + T1 KRR) over pool340 binary glyphs
# =============================================================================
def decode_t1(z: np.ndarray, mode: str) -> np.ndarray:
    if mode == "argmax":
        return z.argmax(1)
    if mode == "hung":
        r, c = linear_sum_assignment(-z)
        p = np.empty(len(r), dtype=int); p[r] = c
        return p
    if mode.startswith("sk_"):
        tau = float(mode.split("_")[-1].lstrip("t"))
        return sinkhorn_log(z, temp=tau, n_iters=40).argmax(1)
    raise ValueError(mode)


def _compute_krr_oof_on_unseen(unseen_idx: np.ndarray, seen_idx: np.ndarray, mice) -> dict:
    """Fit T1 Gabor-KRR (same recipe as t1_krr.py, fixed lam=10000) excluding ALL unseen_idx characters,
    producing OOF LLs on the exact same 340 OOS characters & 4 sessions as t1_a1. Cached to disk.
    Zero leakage: unseen_idx never used in ridge fitting or gain calibration.
    """
    cache_p = T1A1 / "krr_on_unseen_v1.npz"
    if cache_p.exists():
        with np.load(cache_p) as z:
            return {k: z[k] for k in z.files}
    from t1_krr import get_features, fit_ridge_predict_multi, ridge_fit, ridge_predict_from_model, fit_gain_b, neg_sqdist
    from siclink_core import load_mouse_train_tensors

    F_tr, _, _, _ = get_features()
    N = F_tr.shape[0]
    out = {}
    for m in mice:
        ev_r, _, U = load_mouse_train_tensors(m, "rc12", "anscombe")
        Y_all = [ev_r[s].mean(1).reshape(N, -1).astype(np.float32) for s in range(4)]
        res_all = np.concatenate([(ev_r[s] - ev_r[s].mean(1, keepdims=True)).reshape(-1, U * 12) for s in range(4)], axis=0)
        S_cov = (res_all.T @ res_all) / len(res_all)
        Sig = 0.5 * S_cov + 0.5 * np.diag(np.diag(S_cov)) + 1e-4 * np.eye(S_cov.shape[0])
        ev_v, ev_c = np.linalg.eigh(Sig)
        W_w = (ev_c / np.sqrt(np.maximum(ev_v, 1e-5))[None, :]) @ ev_c.T
        W_w = (W_w * (np.sqrt(W_w.shape[0]) / np.sqrt(np.sum(W_w ** 2)))).astype(np.float32)
        nv = float(((res_all @ W_w) ** 2).mean())
        Yw_all = [Y @ W_w for Y in Y_all]

        # 5-fold cross-fitted ridge predictions on seen_idx only for gain b_s estimation
        mu_cf_w = [np.zeros_like(Yw_all[s]) for s in range(4)]
        perm_s = np.random.default_rng(12345).permutation(seen_idx)
        for f in np.array_split(perm_s, 5):
            tr_mask = np.ones(N, dtype=bool)
            tr_mask[f] = False
            # Also never use unseen_idx in fold training
            tr_mask[unseen_idx] = False
            tr_idx = np.where(tr_mask)[0]
            ps = fit_ridge_predict_multi(F_tr[tr_idx], [Yw_all[s][tr_idx] for s in range(4)], F_tr[f], 30000.0)
            for s in range(4):
                mu_cf_w[s][f] = ps[s]

        for s in range(4):
            mu_val = fit_ridge_predict_multi(F_tr[seen_idx], [Yw_all[s][seen_idx]], F_tr[unseen_idx], 10000.0)[0]
            b_s = fit_gain_b(mu_cf_w[s][seen_idx], Yw_all[s][seen_idx])
            Qw = Yw_all[s][unseen_idx].astype(np.float64)
            Bw = mu_val.astype(np.float64) * b_s[None, :]
            Qc = Qw - Qw.mean(0, keepdims=True)
            Bc = Bw - Bw.mean(0, keepdims=True)
            out[f"oof_krr_{m}_s{s + 1}"] = (neg_sqdist(Qc, Bc) / (2.0 * nv)).astype(np.float32)
    import os as _os
    tmp_p = T1A1 / "krr_on_unseen_v1_writing.npz"
    np.savez(tmp_p, **out)
    _os.replace(tmp_p, cache_p)
    return out


def run_t1_fuse(report: dict) -> dict:
    """Independent T1 decoding: candidates = single/blend of T1 A1 forward model and T1 Gabor-KRR.

    When t1_a1_ll.npz exists, BOTH sources are evaluated on the identical strictly held-out 340 unseen_idx
    characters (models never trained on unseen_idx) across 4 sessions -> zero-leakage OOF exact OCF.
    Fallback to t1_krr simulated blocks when t1_a1 is not ready yet.
    External public predictions are only used afterwards for diagnostic agreement, never for selection.
    """
    import os as _os
    bpx, _, _ = load_bowen()
    apx, _, _ = load_alex()
    mice = ("mice1", "mice2")
    modes = ["argmax", "hung", "sk_0.5", "sk_0.7", "sk_1.0", "sk_1.3"]

    t1a1_path = T1A1 / "t1_a1_ll.npz"
    krr_p = Path(r"D:\data\siclink\work\t1_krr\t1_krr_ll.npz")

    src_oof, src_blind, src_sids_blind = {}, {}, {}
    per_mode_single = {}
    if t1a1_path.exists():
        print(f"Loading T1 A1 clean OOS LLs from {t1a1_path}", flush=True)
        t1a1_files = {"t1_a1": np.load(t1a1_path)}
        t1a1_s1_p = T1A1.parent / "t1_a1_cal_s1" / "t1_a1_ll.npz"
        if t1a1_s1_p.exists():
            t1a1_files["t1_a1_s1"] = np.load(t1a1_s1_p)
            print(f"Loading 2nd-seed T1 A1 clean OOS LLs from {t1a1_s1_p}", flush=True)
        t1a1 = t1a1_files["t1_a1"]
        unseen_idx = t1a1["unseen_idx"].astype(np.int64)
        seen_idx = t1a1["seen_idx"].astype(np.int64)
        for nm_k, zf in t1a1_files.items():
            assert np.array_equal(zf["unseen_idx"].astype(np.int64), unseen_idx), f"unseen_idx mismatch in {nm_k}"
        krr_u = _compute_krr_oof_on_unseen(unseen_idx, seen_idx, mice)
        t1krr_file = np.load(krr_p)

        src_names = list(t1a1_files.keys()) + ["t1_krr"]
        oof_raw = {nm: {} for nm in src_names}
        for s in range(1, 5):
            for nm, zf in t1a1_files.items():
                oof_raw[nm][s] = {m: zf[f"oof_ll_s_{m}"][s - 1].astype(np.float32) for m in mice}
            oof_raw["t1_krr"][s] = {m: krr_u[f"oof_krr_{m}_s{s}"].astype(np.float32) for m in mice}

        cal_z = {"oof": {}, "blind": {}}
        for nm in src_names:
            cal_z["oof"][nm] = {m: {} for m in mice}
            cal_z["blind"][nm] = {m: {} for m in mice}
            for m in mice:
                ts_self = {s: float(fit_global_temp_nll(oof_raw[nm][s][m], np.arange(340), device="cuda:0")) for s in range(1, 5)}
                oof_cal = {}
                for s in range(1, 5):
                    t_lofo = float(np.mean([ts_self[j] for j in range(1, 5) if j != s]))
                    oof_cal[s] = (oof_raw[nm][s][m] / max(t_lofo, 1e-6)).astype(np.float32)
                    cal_z["oof"][nm][m][s] = oof_cal[s]
                oof_post_std = float(np.mean([np.std(oof_cal[s]) for s in range(1, 5)]))
                for s in range(1, 5):
                    if nm in t1a1_files:
                        bll = t1a1_files[nm][f"blind_ll_{m}_s{s}"].astype(np.float32)
                        bsids = t1a1_files[nm][f"blind_sids_{m}_s{s}"].astype(str)
                    else:
                        bll = t1krr_file[f"ll_m_{m}_s{s}"].astype(np.float32)
                        bsids = t1krr_file[f"sids_{m}_s{s}"].astype(str)
                    # Global scalar std matching between OOF post-temp LL and blind LL (no row-wise ops)
                    sc = oof_post_std / max(float(np.std(bll)), 1e-6)
                    cal_z["blind"][nm][m][s] = (bll * sc).astype(np.float32)
                    src_sids_blind[(nm, m, s)] = bsids

        oof_gt_train_idx = unseen_idx  # local col j -> train glyph index unseen_idx[j]
        blends = {
            "single_t1_a1": {"t1_a1": 1.0},
            "single_t1_krr": {"t1_krr": 1.0},
            "t1a1_0.5_krr": {"t1_a1": 0.5, "t1_krr": 0.5},
            "t1a1_0.7_krr": {"t1_a1": 0.7, "t1_krr": 0.3},
            "t1a1_0.85_krr": {"t1_a1": 0.85, "t1_krr": 0.15},
            "t1a1_0.95_krr": {"t1_a1": 0.95, "t1_krr": 0.05},
        }
        if "t1_a1_s1" in t1a1_files:
            blends.update({
                "single_t1_a1_s1": {"t1_a1_s1": 1.0},
                "t1a1ens_1.0": {"t1_a1": 0.5, "t1_a1_s1": 0.5},
                "t1a1ens_0.85_krr": {"t1_a1": 0.425, "t1_a1_s1": 0.425, "t1_krr": 0.15},
                "t1a1ens_0.7_krr": {"t1_a1": 0.35, "t1_a1_s1": 0.35, "t1_krr": 0.3},
                "t1a1ens_0.55_krr": {"t1_a1": 0.275, "t1_a1_s1": 0.275, "t1_krr": 0.45},
            })
        blend_oof = {}
        for bk, wmap in blends.items():
            for m in mice:
                for s in range(1, 5):
                    blend_oof[(bk, m, s)] = sum(w * cal_z["oof"][nm][m][s] for nm, w in wmap.items())

        pairs_batch, meta = [], []
        for (bk, m, s), z in blend_oof.items():
            for md in modes:
                p = decode_t1(z, md)
                pairs_batch.append((oof_gt_train_idx[p], oof_gt_train_idx))
                meta.append((bk, m, s, md))
        sc_arrays = score_many(pairs_batch)
        cv_sc = {k: float(sc.mean()) for k, sc in zip(meta, sc_arrays)}

        def cavg(bk, md, m_sel, s_sel=(1, 2, 3, 4)):
            return float(np.mean([cv_sc[(bk, m, s, md)] for m in m_sel for s in s_sel]))

        all_cfgs = [(bk, md) for bk in blends for md in modes]
        best_on_m1 = max(all_cfgs, key=lambda c: cavg(c[0], c[1], ("mice1",)))
        best_on_m2 = max(all_cfgs, key=lambda c: cavg(c[0], c[1], ("mice2",)))
        lobo_sc = []
        for m_out in mice:
            for s_out in range(1, 5):
                other_pairs = [(m, s) for m in mice for s in range(1, 5) if not (m == m_out and s == s_out)]
                bo = max(all_cfgs, key=lambda c: float(np.mean([cv_sc[(c[0], m, s, c[1])] for (m, s) in other_pairs])))
                lobo_sc.append(cv_sc[(bo[0], m_out, s_out, bo[1])])
        best_all_cfg = max(all_cfgs, key=lambda c: cavg(c[0], c[1], mice))
        bk_sel, md_sel = best_all_cfg
        wmap_sel = blends[bk_sel]

        # Fixed pre-registered baselines for context (CV only)
        baseline_cv = {
            "single_t1_a1_hung": round(cavg("single_t1_a1", "hung", mice), 4),
            "single_t1_a1_sk_1.0": round(cavg("single_t1_a1", "sk_1.0", mice), 4),
            "single_t1_krr_hung": round(cavg("single_t1_krr", "hung", mice), 4),
        }
        for nm_b in list(blends.keys()):
            per_mode_single[nm_b] = {md: round(cavg(nm_b, md, mice), 4) for md in modes}

        pred_by_sid = {}
        for m in mice:
            te1_blocks = load_mouse_test_blocks(m, "task1", rep_name="rc12", transform="anscombe")
            for s in range(1, 5):
                blk = [b for b in te1_blocks if b["session"] == f"session{s}"][0]
                sids = [str(x) for x in blk["sample_ids"]]
                z_b = None
                for nm, w in wmap_sel.items():
                    bll = cal_z["blind"][nm][m][s]
                    bsl = src_sids_blind[(nm, m, s)]
                    pos = {x: i for i, x in enumerate(bsl.tolist())}
                    bll_ord = bll[[pos[x] for x in sids]]
                    z_b = w * bll_ord if z_b is None else z_b + w * bll_ord
                z_b /= sum(wmap_sel.values())
                p = decode_t1(z_b, md_sel)
                for sid, ci in zip(sids, p):
                    pred_by_sid[sid] = BIN340_U8[int(ci)]

        cv_note = ("Exact official OCF on the identical 340 unseen_idx training characters strictly excluded from BOTH "
                   "t1_a1 CNN training and t1_krr ridge fitting (and gain calibration). OOF uses LOFO-across-session global "
                   "NLL temperature; blind LL uses global scalar std matching to OOF post-temp std (hung is scale-invariant). "
                   "Queries in CV are 4-trial means vs 20-trial blind. Mode/weights selected purely on train GT CV.")
    else:
        # Fallback: KRR-only with scale-invariant hung preferred (avoid v1's 4t->20t Sinkhorn temperature mismatch)
        krr = np.load(krr_p)
        oof_z, oof_gt = {}, {}
        for m in mice:
            ts_self = [float(x) for x in krr[f"oof_t_self_{m}"]]
            for bi in range(4):
                t_lofo = float(np.mean([ts_self[j] for j in range(4) if j != bi]))
                oof_z[(m, bi)] = (krr[f"oof_ll_{m}_{bi}"] / max(t_lofo, 1e-6)).astype(np.float32)
                oof_gt[(m, bi)] = krr[f"oof_val_idx_{m}_{bi}"].astype(np.int64)
        pairs_batch, meta = [], []
        for md in ("hung", "argmax"):
            for m in mice:
                for bi in range(4):
                    p = decode_t1(oof_z[(m, bi)], md)
                    pairs_batch.append((oof_gt[(m, bi)][p], oof_gt[(m, bi)]))
                    meta.append((m, bi, md))
        sc_arrays = score_many(pairs_batch)
        cv_sc = {k: float(sc.mean()) for k, sc in zip(meta, sc_arrays)}
        hung_all = float(np.mean([cv_sc[(m, bi, "hung")] for m in mice for bi in range(4)]))
        arg_all = float(np.mean([cv_sc[(m, bi, "argmax")] for m in mice for bi in range(4)]))
        md_sel = "hung" if hung_all >= arg_all else "argmax"
        bk_sel, wmap_sel = "single_t1_krr", {"t1_krr": 1.0}
        best_on_m1, best_on_m2, lobo_sc = (bk_sel, md_sel), (bk_sel, md_sel), []
        cavg = lambda bk, md, m_sel, s_sel=(0, 1, 2, 3): hung_all if md == "hung" else arg_all
        baseline_cv = {"single_t1_krr_hung": round(hung_all, 4)}
        pred_by_sid = {}
        for m in mice:
            te1_blocks = load_mouse_test_blocks(m, "task1", rep_name="rc12", transform="anscombe")
            for s in range(1, 5):
                blk = [b for b in te1_blocks if b["session"] == f"session{s}"][0]
                sids = [str(x) for x in blk["sample_ids"]]
                ksids = krr[f"sids_{m}_s{s}"].astype(str)
                ll_cal = align_rows(krr[f"ll_m_{m}_s{s}"], ksids, sids)
                p = decode_t1(ll_cal, md_sel)
                for sid, ci in zip(sids, p):
                    pred_by_sid[sid] = BIN340_U8[int(ci)]
        cv_note = "KRR-only fallback on 4 simulated blocks; selected between scale-robust hung and argmax on CV (avoiding v1 sk_0.4 temperature mismatch)."

    # Diagnostic-only external agreement of CV-chosen predictions
    pool_flat = (BIN340_U8 >= 128).reshape(340, -1).astype(np.float32)
    ab_per_b, aa_per_b = [], []
    for m in mice:
        te1_blocks = load_mouse_test_blocks(m, "task1", rep_name="rc12", transform="anscombe")
        for s in range(1, 5):
            sids = [str(x) for x in [b for b in te1_blocks if b["session"] == f"session{s}"][0]["sample_ids"]]
            Qb = (np.stack([(pred_by_sid[sid] >= 128).reshape(-1) for sid in sids])).astype(np.float32)
            inter_b = Qb @ pool_flat.T
            union_b = pool_flat.sum(1)[None, :] + Qb.sum(1)[:, None] - inter_b
            our_idx = (inter_b / np.maximum(union_b, 1.0)).argmax(1)
            for refpx, acc in ((bpx, ab_per_b), (apx, aa_per_b)):
                Qr = (np.stack([(refpx[sid] >= 128).reshape(-1) for sid in sids])).astype(np.float32)
                inter = Qr @ pool_flat.T
                union = pool_flat.sum(1)[None, :] + Qr.sum(1)[:, None] - inter
                ref_idx = (inter / np.maximum(union, 1.0)).argmax(1)
                acc.append(float((our_idx == ref_idx).mean()))

    print(f"[T1 chosen] {bk_sel} / {md_sel} | external agreement diagnostic: bowen={np.mean(ab_per_b):.4f}, alex={np.mean(aa_per_b):.4f}", flush=True)
    report["t1"] = {
        "chosen": {"combo": bk_sel, "weights": wmap_sel, "mode": md_sel},
        "cv": {
            "note": cv_note,
            "cv_of_chosen_all": round(cavg(bk_sel, md_sel, mice), 4) if t1a1_path.exists() else baseline_cv.get("single_t1_krr_hung"),
            "honest_cross_mouse": {
                "select_m1_cfg": [best_on_m1[0], best_on_m1[1]],
                "select_m1_score_m2": round(cavg(best_on_m1[0], best_on_m1[1], ("mice2",)), 4) if t1a1_path.exists() else None,
                "select_m2_cfg": [best_on_m2[0], best_on_m2[1]],
                "select_m2_score_m1": round(cavg(best_on_m2[0], best_on_m2[1], ("mice1",)), 4) if t1a1_path.exists() else None,
            },
            "leave_one_fold_out_selection_mean": round(float(np.mean(lobo_sc)), 4) if lobo_sc else None,
            "pre_registered_baselines": baseline_cv,
            "per_mode_singles": per_mode_single,
        },
        "external_reference_agreement_diagnostic_only": {
            "bowen_agree": round(float(np.mean(ab_per_b)), 4),
            "alex_agree": round(float(np.mean(aa_per_b)), 4),
        },
    }
    return pred_by_sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "test/90_submission/artifacts/independent_ens_v1"))
    ap.add_argument("--t2-only", action="store_true")
    ap.add_argument("--nc-dir", default=None, help="Optional snapshot directory for NC outputs")
    ap.add_argument("--reuse-t2-from", default=None, help="Directory containing partial_t2_preds.npz and partial_t2_report.json")
    args = ap.parse_args()
    global NC
    if args.nc_dir:
        NC = Path(args.nc_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"independent": True, "description": "Independently trained models from official spikes only: SessionSTN A1 forward encoders, NeuroCLIP contrastive encoders, Gabor+pixel ridge linear encoders, T1 SessionSTN and T1 Gabor-KRR trained strictly excluding the 340 OOS CV characters. All weights/modes selected by exact official OCF on GT CV only (external predictions never used). Binary train glyphs for T2/T3, pool340 binary glyphs for T1.", "sources_loaded": {}}

    if args.reuse_t2_from:
        rt = Path(args.reuse_t2_from)
        zp = np.load(rt / "partial_t2_preds.npz")
        t2_pred_idx = {"mice1": zp["pred_mice1"], "mice2": zp["pred_mice2"]}
        t2_sids = {"mice1": zp["sids_mice1"].astype(str).tolist(), "mice2": zp["sids_mice2"].astype(str).tolist()}
        report.update(json.loads((rt / "partial_t2_report.json").read_text(encoding="utf-8")))
        print(f"[reuse T2] loaded T2 predictions and report from {rt}", flush=True)
    else:
        print("================ T2 FUSION ================", flush=True)
        t2_sources = load_t2_sources()
        report["sources_loaded"]["t2"] = list(t2_sources.keys())
        print("Loaded T2 sources:", list(t2_sources.keys()), flush=True)
        t2_cal = calibrate_sources_ll(t2_sources)
        t2_pred_idx, t2_sids = run_t2_cv_and_predict(t2_cal, out_dir, report)
        np.savez(out_dir / "partial_t2_preds.npz",
                 pred_mice1=t2_pred_idx["mice1"], pred_mice2=t2_pred_idx["mice2"],
                 sids_mice1=np.array(t2_sids["mice1"]), sids_mice2=np.array(t2_sids["mice2"]))
        (out_dir / "partial_t2_report.json").write_text(json.dumps({"t2": report["t2"]}, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.t2_only:
        (out_dir / "cv_report_t2.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Saved T2 CV report only (--t2-only).", flush=True)
        return

    print("\n================ T3 FUSION ================", flush=True)
    t3_src = load_t3_sources()
    report["sources_loaded"]["t3"] = list(t3_src.keys())
    print("Loaded T3 sources:", list(t3_src.keys()), flush=True)
    t3_pred_by_sid = run_t3_cv_and_predict(t3_src, out_dir, report)

    print("\n================ T1 FUSION ================", flush=True)
    t1_pred_by_sid = run_t1_fuse(report)

    # Merge into full 30,200-row dict
    full = {}
    full.update(t1_pred_by_sid)
    full.update(t3_pred_by_sid)
    for m in ("mice1", "mice2"):
        for sid, ci in zip(t2_sids[m], t2_pred_idx[m]):
            full[str(sid)] = BIN_TR_U8[int(ci)]
    assert len(full) == 30200, f"Expected 30200 predictions, got {len(full)}"

    res = write_submission(full, out_dir, allow_gray=False)
    report["package"] = res
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ PACKAGE WRITTEN & VERIFIED ================", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
