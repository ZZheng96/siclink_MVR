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

PICS = np.load(DATA / "train/pictures.npz")["images"]
BIN_TR_U8 = ((PICS >= 128).astype(np.uint8)) * 255
POOL_NPZ_PATH = ROOT / "test/90_submission/pool340_bowen.npz"
if not POOL_NPZ_PATH.exists():
    import subprocess
    subprocess.run([sys.executable, "-B", str(ROOT / "test/90_submission/build_pool340_bowen.py")], check=True)
POOL = np.load(POOL_NPZ_PATH)
BIN340_U8 = POOL["bin340"].astype(np.uint8)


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
            except FileNotFoundError:
                continue
        if len(rec) == 2:
            out[name] = rec

    add("a1_std",
        lambda m, s: np.load(A1 / m / f"oof_T2_s{s}.npy"),
        lambda m: (np.load(A1 / m / "blind_t2.npz")["ll_std"], np.load(A1 / m / "blind_t2.npz")["sample_ids"]))
    add("a1_ptg",
        lambda m, s: np.load(A1 / m / f"oof_T2_ptg_s{s}.npy"),
        lambda m: (np.load(A1 / m / "blind_t2.npz")["ll_ptg"], np.load(A1 / m / "blind_t2.npz")["sample_ids"]))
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

    for nm in core_pool + (["a1_em4"] if "a1_em4" in cal else []):
        reg(f"single_{nm}", [(nm, 1.0)])
    reg("a1std_em4_half", [("a1_std", 0.5), ("a1_em4", 0.5)])
    # 2-way blends of base_a1 with each other core source
    for other in core_pool:
        if other == base_a1:
            continue
        for w in (0.3, 0.5, 0.7):
            reg(f"{base_a1}_{w}_{other}", [(base_a1, w), (other, 1 - w)])
    # 3-way blends
    others = [k for k in core_pool if k != base_a1]
    if len(others) >= 2:
        for o1, o2 in ((others[0], others[1]),):
            reg("tri_equal", [(base_a1, 1.0 / 3), (o1, 1.0 / 3), (o2, 1.0 / 3)])
            reg("tri_half_a1", [(base_a1, 0.5), (o1, 0.25), (o2, 0.25)])
            reg("tri_half_nc", [(base_a1, 0.25), (o1, 0.375), (o2, 0.375)])
    if "nc_ans_t05" in cal and "nc_pow_t05" in cal:
        reg("nc_ans_pow_eq", [("nc_ans_t05", 0.5), ("nc_pow_t05", 0.5)])
        if "bowen" in cal:
            reg("nc2_bowen", [("nc_ans_t05", 0.375), ("nc_pow_t05", 0.375), ("bowen", 0.25)])

    modes = ["argmax", "sk_t0.8", "sk_t1.0", "sk_t1.3", "hung_ll", "hung_sk0.8", "hung_sk1.0"]
    keys = list(blends.keys())
    # score_grid[blend][mode] = {mouse: {fold: ocf}}
    scores = {k: {md: {m: {} for m in mice} for md in modes} for k in keys}
    batch_pairs, batch_meta = [], []
    for bk in keys:
        for m in mice:
            for s in (3, 4):
                ll = blend_ll(cal, blends[bk], m, "oof", s)
                gt = np.arange(2748)
                for md in modes:
                    p = decode_t2(ll, md)
                    batch_pairs.append((p, gt))
                    batch_meta.append((bk, md, m, s))
    print(f"[T2 CV] batch scoring {len(batch_pairs)} rule-fold predictions in 1 subprocess...", flush=True)
    all_sc = score_many(batch_pairs)
    for (bk, md, m, s), sc_arr in zip(batch_meta, all_sc):
        scores[bk][md][m][s] = float(sc_arr.mean())

    def mean_over(bk, md, m_sel, s_sel):
        vals = [scores[bk][md][m][s] for m in m_sel for s in s_sel]
        return float(np.mean(vals))

    # Honest out-of-selection evaluation:
    # (a) Choose on mice1 -> evaluate on mice2 (and vice versa)
    best_for_m1 = max(((mean_over(bk, md, ("mice1",), (3, 4)), bk, md) for bk in keys for md in modes))
    best_for_m2 = max(((mean_over(bk, md, ("mice2",), (3, 4)), bk, md) for bk in keys for md in modes))
    # (b) Choose on s3 -> evaluate on s4 (and vice versa)
    best_for_s3 = max(((mean_over(bk, md, mice, (3,)), bk, md) for bk in keys for md in modes))
    best_for_s4 = max(((mean_over(bk, md, mice, (4,)), bk, md) for bk in keys for md in modes))

    honest = {
        "select_on_mice1_score_mice2": round(best_for_m1[0] and mean_over(best_for_m1[1], best_for_m1[2], ("mice2",), (3, 4)), 4),
        "select_on_mice2_score_mice1": round(mean_over(best_for_m2[1], best_for_m2[2], ("mice1",), (3, 4)), 4),
        "best_mice1_cfg": [best_for_m1[1], best_for_m1[2], round(best_for_m1[0], 4)],
        "best_mice2_cfg": [best_for_m2[1], best_for_m2[2], round(best_for_m2[0], 4)],
        "select_on_s3_score_s4": round(mean_over(best_for_s3[1], best_for_s3[2], mice, (4,)), 4),
        "select_on_s4_score_s3": round(mean_over(best_for_s4[1], best_for_s4[2], mice, (3,)), 4),
        "best_s3_cfg": [best_for_s3[1], best_for_s3[2], round(best_for_s3[0], 4)],
        "best_s4_cfg": [best_for_s4[1], best_for_s4[2], round(best_for_s4[0], 4)],
    }
    print("[T2 honest cross-selection CV] " + json.dumps(honest, ensure_ascii=False), flush=True)

    # Global best on all CV (for final blind recipe) and also a fixed conservative equal-core blend
    best_all = max(((mean_over(bk, md, mice, (3, 4)), bk, md) for bk in keys for md in modes))
    print(f"[T2 global best CV] {best_all[1]} / {best_all[2]} -> {best_all[0]:.4f}", flush=True)

    # Top-10 table for inspection
    ranked = sorted(((mean_over(bk, md, mice, (3, 4)), bk, md, mean_over(bk, md, ("mice1",), (3, 4)), mean_over(bk, md, ("mice2",), (3, 4))) for bk in keys for md in modes), reverse=True)
    print("[T2 top-12 CV configs]", flush=True)
    for sc, bk, md, sm1, sm2 in ranked[:12]:
        print(f"  {bk:26s} {md:12s} all={sc:.4f} m1={sm1:.3f} m2={sm2:.3f}", flush=True)

    # Blind predictions for global-best recipe (align to canonical test sample_ids order)
    pred_idx = {}
    sample_ids_by_mouse = {}
    chosen_recipe = {"name": best_all[1], "weights": blends[best_all[1]], "mode": best_all[2], "cv_mean": round(best_all[0], 4)}
    for m in mice:
        ll_b = blend_ll(cal, blends[best_all[1]], m, "blind")
        # reorder blind rows to canonical test task2 session5 sample_ids order
        # get bsids from first source in blend and assert all blended sources share identical order
        s0 = blends[best_all[1]][0][0]
        bsids0 = cal[s0][m]["blind"][1]
        for nm, _ in blends[best_all[1]]:
            assert np.array_equal(cal[nm][m]["blind"][1], bsids0), f"blind sample_ids order mismatch in {nm} vs {s0}"
        te_sids = list(load_mouse_test_blocks(m, "task2", rep_name="rc12", transform="anscombe")[0]["sample_ids"])
        assert sorted(te_sids) == sorted(bsids0.tolist()), f"blind sids set mismatch with test task2 {m}"
        order_idx = np.array([list(bsids0).index(ts) for ts in te_sids], dtype=np.int64)
        ll_b_ord = ll_b[order_idx]
        # Note: decode joint assignment on canonical order (permutation-invariant for sk/hung; argmax also invariant per row)
        p_ord = decode_t2(ll_b_ord, best_all[2])
        pred_idx[m] = p_ord
        sample_ids_by_mouse[m] = te_sids

    report["t2"] = {"honest": honest, "chosen": chosen_recipe, "top12": [
        {"cfg": [bk, md], "all": round(a, 4), "m1": round(m1, 4), "m2": round(m2, 4)} for a, bk, md, m1, m2 in ranked[:12]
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
            except FileNotFoundError:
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
            except FileNotFoundError:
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
        add_per_s(f"{tag}_t05",
                  lambda m, s, fam=fam: np.load(NC / fam / m / f"oof_T3_s{s}_nc.npz")["ll_t05"],
                  lambda m, s, fam=fam: (np.load(NC / fam / m / f"blind_T3_s{s}_nc.npz")["ll_t05"], np.load(NC / fam / m / f"blind_T3_s{s}_nc.npz")["sample_ids"]))
    return out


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
    base = "a1_t3" if "a1_t3" in cal else avail[0]
    for other in avail:
        if other == base:
            continue
        for w in (0.4, 0.6, 0.68, 0.75, 0.85):
            blends[f"{base}_{w}_{other}"] = [(base, w), (other, 1 - w)]
    if "a1_t3" in cal and "nc_ans_t3_t05" in cal:
        blends["a1_nc_ans_eq"] = [("a1_t3", 0.5), ("nc_ans_t3_t05", 0.5)]
    if "bowen_t3" in cal and "a1_t3" in cal and "nc_ans_t3_t05" in cal:
        blends["tri_t3_eq"] = [("a1_t3", 1 / 3), ("bowen_t3", 1 / 3), ("nc_ans_t3_t05", 1 / 3)]

    modes = ["argmax", "sk_t0.7", "sk_t1.0", "sk_t1.3", "sk_t2.0"]
    scores = {bk: {md: {s: [] for s in sessions} for md in modes} for bk in blends}
    batch_pairs, batch_meta = [], []
    for bk, pairs in blends.items():
        for s in sessions:
            for m in ("mice1", "mice2"):
                ll = sum(w * cal[nm][m]["oof"][s] for nm, w in pairs) / sum(w for _, w in pairs)
                for md in modes:
                    if md == "argmax":
                        p = ll.argmax(1)
                    else:
                        tau = float(md.split("_t")[1])
                        p = sinkhorn_log(ll, temp=tau, n_iters=40).argmax(1)
                    batch_pairs.append((p, all_chars))
                    batch_meta.append((bk, md, s))
    print(f"[T3 CV] batch scoring {len(batch_pairs)} rule-session-mouse predictions in 1 subprocess...", flush=True)
    for (bk, md, s), sc_arr in zip(batch_meta, score_many(batch_pairs)):
        scores[bk][md][s].append(float(sc_arr.mean()))

    def avg(bk, md, ss):
        return float(np.mean([v for s in ss for v in scores[bk][md][s]]))

    ranked = sorted(((avg(bk, md, sessions), bk, md) for bk in blends for md in modes), reverse=True)
    # Honest split-half session selection: choose on {1,2} -> score on {3,4}, and vice versa
    best_12 = max(((avg(bk, md, (1, 2)), bk, md) for bk in blends for md in modes))
    best_34 = max(((avg(bk, md, (3, 4)), bk, md) for bk in blends for md in modes))
    t3_honest = {
        "select_s12_score_s34": round(avg(best_12[1], best_12[2], (3, 4)), 4),
        "select_s34_score_s12": round(avg(best_34[1], best_34[2], (1, 2)), 4),
        "cfg12": [best_12[1], best_12[2], round(best_12[0], 4)],
        "cfg34": [best_34[1], best_34[2], round(best_34[0], 4)],
    }
    print("[T3 honest split-session CV] " + json.dumps(t3_honest), flush=True)
    best_all = ranked[0]
    print(f"[T3 global best CV] {best_all[1]} {best_all[2]} -> {best_all[0]:.4f}", flush=True)
    print("[T3 top-8 CV configs]", flush=True)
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

    report["t3"] = {"honest": t3_honest, "chosen": {"name": best_all[1], "mode": best_all[2], "cv_mean": round(best_all[0], 4)},
                    "top8": [{"cfg": [bk, md], "all": round(sc, 4)} for sc, bk, md in ranked[:8]]}
    return pred_by_sid


# =============================================================================
# T1 Fusion (BowenEncoder + T1 KRR) over pool340 binary glyphs
# =============================================================================
def run_t1_fuse(report: dict) -> dict:
    bpx, _, _ = load_bowen()
    apx, _, _ = load_alex()
    # Load BowenEncoder T1 LLs if available, plus KRR T1 LLs
    bow_ll = {}
    bow_sids = {}
    for m in ("mice1", "mice2"):
        bow_ll[m] = {}
        bow_sids[m] = {}
        for s in (1, 2, 3, 4):
            p = BOW / m / f"t1_ll_sess{s}.npz"
            if p.exists():
                with np.load(p) as z:
                    bow_ll[m][s] = z["ll"].astype(np.float32)
                    bow_sids[m][s] = z["sample_ids"].astype(str)

    krr_p = Path(r"D:\data\siclink\work\t1_krr\t1_krr_ll.npz")
    krr = np.load(krr_p) if krr_p.exists() else None

    # Build aligned candidate predictions (indices into pool340) per block (mouse, session)
    block_cands = {}  # (m, s, cand_name, mode_name) -> array of 340 indices aligned to canonical sids
    block_sids = {}

    for m in ("mice1", "mice2"):
        # get canonical test task1 block sample_ids for session s (from test files)
        te1_blocks = load_mouse_test_blocks(m, "task1", rep_name="rc12", transform="anscombe")
        for s in range(1, 5):
            sids = [str(x) for x in [b for b in te1_blocks if b["session"] == s][0]["sample_ids"]]
            block_sids[(m, s)] = sids
            mats = {}
            if m in bow_ll and s in bow_ll[m]:
                mats["bow"] = align_rows(bow_ll[m][s], bow_sids[m][s], sids)
            if krr is not None:
                # krr indices order: krr sids are test task1 sids
                ksids = krr[f"sids_{m}_s{s}"].astype(str)
                mats["krr"] = align_rows(krr[f"ll_m_{m}_s{s}"], ksids, sids)

            # normalize each matrix by its global std (single scalar temperature, preserves relative row confidence)
            mats_norm = {k: v / max(float(v.std()), 1e-6) for k, v in mats.items()}
            combos = {k: mats_norm[k] for k in mats_norm}
            if "bow" in mats_norm and "krr" in mats_norm:
                for w in (0.3, 0.5, 0.7):
                    combos[f"bow_{w}_krr"] = w * mats_norm["bow"] + (1 - w) * mats_norm["krr"]
            for cname, mat in combos.items():
                block_cands[(m, s, cname, "argmax")] = mat.argmax(1)
                for tau in (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
                    p = sinkhorn_log(mat, temp=tau, n_iters=40).argmax(1)
                    block_cands[(m, s, cname, f"sk{tau}")] = p
                r, c = linear_sum_assignment(-mat)
                p = np.empty(len(r), dtype=int); p[r] = c
                block_cands[(m, s, cname, "hung")] = p

    # Score agreement with Bowen and AlexBingo external T1 predictions (label-free external reference agreement)
    cand_keys = sorted({(k[2], k[3]) for k in block_cands.keys()})
    summary = {}
    for cname, mname in cand_keys:
        ab_list, aa_list = [], []
        for (m, s) in block_sids:
            if (m, s, cname, mname) not in block_cands:
                continue
            p = block_cands[(m, s, cname, mname)]
            sids = block_sids[(m, s)]
            imgs_p = np.stack([BIN340_U8[i] for i in p]).reshape(len(p), -1).astype(np.float32)
            # agreement by glyph IoU (handles pool340 vs any reference pixel variant)
            for refpx, acc in ((bpx, ab_list), (apx, aa_list)):
                Qr = np.stack([(refpx[sid] >= 128).reshape(-1).astype(np.float32) for sid in sids])
                # exact glyph match or IoU
                Qb = np.stack([BIN340_U8[i].reshape(-1).astype(np.float32) for i in p])
                same = np.all((Qr > 0) == (Qb > 0), axis=1).mean()
                if same >= 0.99:
                    acc.append(float(same))
                else:
                    bf = BIN340_U8.reshape(340, -1).astype(np.float32)
                    inter = Qr @ bf.T
                    union = bf.sum(1)[None, :] + Qr.sum(1)[:, None] - inter
                    best_iou_idx = (inter / np.maximum(union, 1.0)).argmax(1)
                    acc.append(float((p == best_iou_idx).mean()))
        summary[f"{cname}|{mname}"] = (round(float(np.mean(ab_list)), 4), round(float(np.mean(aa_list)), 4))

    ranked = sorted(summary.items(), key=lambda kv: (kv[1][0] + kv[1][1]), reverse=True)
    print("[T1 label-free agreement with external T1 references] top-12:", flush=True)
    for k, (ab, aa) in ranked[:12]:
        print(f"  {k:28s} bowen_agree={ab:.4f} alex_agree={aa:.4f}", flush=True)

    # Choose best combined agreement; output binary pool340 glyphs (100 OCF when exact character is right)
    best_key = ranked[0][0]
    cname, mname = best_key.split("|")
    pred_by_sid = {}
    for (m, s), sids in block_sids.items():
        p = block_cands[(m, s, cname, mname)]
        for sid, ci in zip(sids, p):
            pred_by_sid[sid] = BIN340_U8[int(ci)]

    report["t1"] = {"chosen": {"combo": cname, "mode": mname, "bowen_agree": summary[best_key][0], "alex_agree": summary[best_key][1]},
                    "note": "Agreement with external public T1 predictions (label-free reference agreement, NOT ground-truth CV). BowenEncoder alone modes also in table.",
                    "top12": [{"key": k, "bowen_agree": v[0], "alex_agree": v[1]} for k, v in ranked[:12]]}
    return pred_by_sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "test/90_submission/artifacts/independent_ens_v1"))
    ap.add_argument("--t2-only", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"independent": True, "description": "Independently trained models from official spikes: A1 SessionSTN (+EM), NeuroCLIP (contrastive), BowenEncoder (clean-room forward CNN), Gabor KRR forward linear encoder. Binary train glyphs for T2/T3, pool340 binary glyphs for T1."}

    print("================ T2 FUSION ================", flush=True)
    t2_sources = load_t2_sources()
    print("Loaded T2 sources:", list(t2_sources.keys()), flush=True)
    t2_cal = calibrate_sources_ll(t2_sources)
    t2_pred_idx, t2_sids = run_t2_cv_and_predict(t2_cal, out_dir, report)

    if args.t2_only:
        (out_dir / "cv_report_t2.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("Saved T2 CV report only (--t2-only).", flush=True)
        return

    print("\n================ T3 FUSION ================", flush=True)
    t3_src = load_t3_sources()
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
