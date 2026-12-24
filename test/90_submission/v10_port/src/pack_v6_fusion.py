"""Fuse locally trained v6 EM sources with our existing independent T2 sources and package a full submission.

- Every source has both zero-leakage OOF LL (sessions s3/s4 where all legacy sources exist) and blind S5 LL.
- LOFO NLL temperature calibration on OOF; mean OOF NLL temperature + label-free std alignment on blind.
- Candidate blends/modes screened with proxy OCF, then finalists scored with EXACT official src.ocf.score
  via pair_ocf.score_many (SQLite cached).
- Honest cross-mouse & cross-fold selection reported alongside global-CV-selected blind recipe.
- T1 and T3 predictions are taken pixel-identical from independent_ens_v3_all (T1 CV 72.21, T3 CV 22.70).
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SRC = Path(__file__).resolve().parent
SUB_ROOT = SRC.parent.parent
REPO_ROOT = SUB_ROOT.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SUB_ROOT))
sys.path.insert(0, str(SRC))

from fusion_pipeline import (
    BIN_TR_U8,
    O_PROXY,
    align_rows,
    blend_ll,
    calibrate_sources_ll,
    decode_t2,
    decode_t2_multi,
    load_t2_sources,
)
from pair_ocf import score_many
from pred_sources import write_submission
from prod_common import fit_global_temp_nll
from siclink_core import load_mouse_test_blocks

WORK = Path(r"D:\data\siclink\work")
V3_ZIP = SUB_ROOT / "artifacts" / "independent_ens_v3_all" / "kaggle_submission.zip"

MILESTONES = [
    ("m1_core4", WORK / "prod_v6_blind_m1", WORK / "prod_v6" / "t2_v6_cv_cache_m1_core4"),
    ("full8_noa2", WORK / "prod_v6_blind_full8", WORK / "prod_v6" / "t2_v6_cv_cache_full8_noa2"),
]


def add_v6_milestone_sources(raw_sources: dict, tags_filter: list[str] | None = None) -> dict:
    added = {}
    for tag, blind_dir, cache_dir in MILESTONES:
        if tags_filter and tag not in tags_filter:
            continue
        if not (blind_dir / "DONE_OK").exists():
            print(f"[v6 source] skip {tag}: DONE_OK not present", flush=True)
            continue
        rec_mg, rec_mean = {}, {}
        ok = True
        for m in ("mice1", "mice2"):
            try:
                oof49, oofmean = {}, {}
                for s in (3, 4):
                    with np.load(cache_dir / f"{m}_s{s}.npz", allow_pickle=False) as z:
                        oof49[s] = z["em5_mg49_au"].astype(np.float32)
                        oofmean[s] = z["em5_mean"].astype(np.float32)
                ll_b49 = np.load(blind_dir / f"t2_v6_ll_ens_{m}.npy").astype(np.float32)
                te_sids = np.asarray(load_mouse_test_blocks(m, "task2", rep_name="rc12", transform="anscombe")[0]["sample_ids"]).astype(str)
                rec_mg[m] = {"oof": oof49, "blind": (ll_b49, te_sids)}
                if (blind_dir / f"t2_v6_ll_mean_{m}.npy").exists():
                    ll_bmean = np.load(blind_dir / f"t2_v6_ll_mean_{m}.npy").astype(np.float32)
                    rec_mean[m] = {"oof": oofmean, "blind": (ll_bmean, te_sids)}
            except (FileNotFoundError, KeyError, ValueError, OSError) as e:
                print(f"[v6 source] incomplete {tag} {m}: {e}", flush=True)
                ok = False
                break
        if ok and len(rec_mg) == 2:
            raw_sources[f"v6_{tag}_mg49"] = rec_mg
            added[f"v6_{tag}_mg49"] = True
            if len(rec_mean) == 2:
                raw_sources[f"v6_{tag}_mean"] = rec_mean
                added[f"v6_{tag}_mean"] = True
            print(f"[v6 source] added v6_{tag} (mg49 + mean)", flush=True)
    return added


def load_v3_non_t2_pixels(t2_sids: set[str]) -> dict:
    out = {}
    with zipfile.ZipFile(V3_ZIP) as z:
        with z.open("submission.csv") as f:
            rd = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            next(rd)
            for sid, b64 in rd:
                if sid in t2_sids:
                    continue
                im = Image.open(io.BytesIO(base64.b64decode(b64)))
                arr = np.asarray(im, dtype=np.uint8)
                assert arr.shape == (64, 64)
                out[sid] = arr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-name", type=str, required=True)
    ap.add_argument("--tags", nargs="*", default=None, help="Optional subset of milestone tags to include")
    ap.add_argument("--max-exact-configs", type=int, default=45)
    args = ap.parse_args()

    out_dir = SUB_ROOT / "artifacts" / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = load_t2_sources()
    print(f"Loaded {len(raw)} legacy independent sources: {sorted(raw.keys())}", flush=True)
    added = add_v6_milestone_sources(raw, args.tags)
    if not added:
        raise RuntimeError("No new v6 milestone sources available (need DONE_OK). Aborting without packaging.")
    print(f"Added v6 sources: {sorted(added.keys())}", flush=True)

    cal = calibrate_sources_ll(raw, folds=(3, 4))
    # Align all blind sample_ids orders per mouse to canonical task2 test order and verify equality after blend
    mice = ("mice1", "mice2")
    for m in mice:
        canonical = np.asarray(load_mouse_test_blocks(m, "task2", rep_name="rc12", transform="anscombe")[0]["sample_ids"]).astype(str)
        for nm in cal:
            bll, bsids = cal[nm][m]["blind"]
            aligned = align_rows(bll, bsids, canonical.tolist())
            cal[nm][m]["blind"] = (aligned.astype(np.float32), canonical)

    blends = {}

    def reg(name, pairs):
        if all(nm in cal for nm, _ in pairs):
            # normalize weights to sum 1
            s = sum(w for _, w in pairs)
            blends[name] = [(nm, float(w) / s) for nm, w in pairs]

    for nm in cal:
        reg(f"single_{nm}", [(nm, 1.0)])

    v6_srcs = sorted(added.keys())
    legacy_core = [k for k in ("a1_std", "a1_em4", "krr_both", "nc_ans_t10", "nc_pow_t10", "nc_ans_t05", "nc_pow_t05", "bowen") if k in cal]

    # 2-way: each v6 source with each legacy diverse family
    for v in v6_srcs:
        for lg in legacy_core:
            for w in (0.4, 0.55, 0.7, 0.85):
                reg(f"{v}*{w:.2f}+{lg}", [(v, w), (lg, 1 - w)])

    # 3-way & 4-way: v6 + complementary families
    v0 = v6_srcs[0]
    combos = [
        ("a1_std", "krr_both"), ("nc_ans_t10", "nc_pow_t10"), ("krr_both", "nc_ans_t10"),
        ("krr_both", "nc_pow_t10"), ("a1_std", "nc_ans_t10"), ("krr_both", "bowen"), ("nc_pow_t10", "bowen"),
    ]
    for v in v6_srcs:
        for n1, n2 in combos:
            if n1 in cal and n2 in cal:
                reg(f"{v}_half+{n1}+{n2}", [(v, 0.5), (n1, 0.25), (n2, 0.25)])
                reg(f"{v}_60+{n1}+{n2}", [(v, 0.6), (n1, 0.2), (n2, 0.2)])
        if "a1_std" in cal and "krr_both" in cal and "nc_ans_t10" in cal:
            reg(f"{v}_40+a1+krr+ans_eq", [(v, 0.4), ("a1_std", 0.2), ("krr_both", 0.2), ("nc_ans_t10", 0.2)])

    modes = ["argmax", "sk_t0.5", "sk_t0.6", "sk_t0.7", "sk_t0.8", "sk_t1.0"]
    keys = list(blends.keys())
    gt = np.arange(2748)
    ks_ms = [(m, s) for m in mice for s in (3, 4)]

    oof_preds = {}
    proxy_sc = {bk: {md: {m: {} for m in mice} for md in modes} for bk in keys}
    print(f"[T2 CV] screening {len(keys)} blends x {len(modes)} modes with proxy...", flush=True)
    for bk in keys:
        ll_map = {(m, s): blend_ll(cal, blends[bk], m, "oof", s) for m, s in ks_ms}
        for md in modes:
            ps = decode_t2_multi([ll_map[k] for k in ks_ms], md)
            for (m, s), p in zip(ks_ms, ps):
                oof_preds[(bk, md, m, s)] = p
                proxy_sc[bk][md][m][s] = float(O_PROXY[p, gt].mean())

    def pmean(bk, md, m_sel, s_sel=(3, 4)):
        return float(np.mean([proxy_sc[bk][md][m][s] for m in m_sel for s in s_sel]))

    def topk(m_sel, k):
        return [(bk, md) for _, bk, md in sorted(((pmean(bk, md, m_sel), bk, md) for bk in keys for md in modes), reverse=True)[:k]]

    exact_keys = set()
    for nm in cal:
        for md in ("argmax", "sk_t0.7", "sk_t1.0"):
            exact_keys.add((f"single_{nm}", md))
    # Best config chosen per source mouse -> scored on the other mouse (honest cross-mouse)
    best_for_m1 = max(((pmean(bk, md, ("mice1",)), bk, md) for bk in keys for md in modes))
    best_for_m2 = max(((pmean(bk, md, ("mice2",)), bk, md) for bk in keys for md in modes))
    # Cross-fold selection
    best_s3 = max(((pmean(bk, md, mice, (3,)), bk, md) for bk in keys for md in modes)) if False else max(
        ((float(np.mean([proxy_sc[bk][md][m][3] for m in mice])), bk, md) for bk in keys for md in modes)
    )
    best_s4 = max(
        ((float(np.mean([proxy_sc[bk][md][m][4] for m in mice])), bk, md) for bk in keys for md in modes)
    )

    for bk_md in topk(("mice1",), 6) + topk(("mice2",), 6) + topk(mice, args.max_exact_configs):
        exact_keys.add(bk_md)
    exact_keys.add((best_for_m1[1], best_for_m1[2]))
    exact_keys.add((best_for_m2[1], best_for_m2[2]))
    exact_keys.add((best_s3[1], best_s3[2]))
    exact_keys.add((best_s4[1], best_s4[2]))

    exact_list = sorted(exact_keys)
    print(f"[T2 CV] exact-scoring {len(exact_list)} configs x 4 mouse-folds via official OCF (cached SQLite)...", flush=True)
    all_batch = []
    keys_idx = []
    for ei, (bk, md) in enumerate(exact_list):
        for (m, s) in ks_ms:
            all_batch.append((oof_preds[(bk, md, m, s)], gt))
            keys_idx.append((bk, md, m, s))
    flat_scores = score_many(all_batch, batch_size=2048)
    scores = {}
    for (bk, md, m, s), arr in zip(keys_idx, flat_scores):
        scores.setdefault(bk, {}).setdefault(md, {}).setdefault(m, {})[s] = float(arr.mean())

    def emean(bk, md, m_sel, s_sel):
        vals = [scores[bk][md][m][s] for m in m_sel for s in s_sel if s in scores.get(bk, {}).get(md, {}).get(m, {})]
        return float(np.mean(vals)) if vals else float("nan")

    honest = {
        "note": "Config selected on source split (proxy OCF), target split evaluated with EXACT official OCF (zero target-label selection leakage). Folds s3,s4 for both mice.",
        "select_on_mice1_score_mice2": round(emean(best_for_m1[1], best_for_m1[2], ("mice2",), (3, 4)), 4),
        "best_mice1_cfg": [best_for_m1[1], best_for_m1[2]],
        "select_on_mice2_score_mice1": round(emean(best_for_m2[1], best_for_m2[2], ("mice1",), (3, 4)), 4),
        "best_mice2_cfg": [best_for_m2[1], best_for_m2[2]],
        "select_on_s3_score_s4": round(emean(best_s3[1], best_s3[2], mice, (4,)), 4),
        "best_s3_cfg": [best_s3[1], best_s3[2]],
        "select_on_s4_score_s3": round(emean(best_s4[1], best_s4[2], mice, (3,)), 4),
        "best_s4_cfg": [best_s4[1], best_s4[2]],
    }
    print("[T2 honest cross-selection] " + json.dumps(honest, ensure_ascii=False), flush=True)

    ranked = []
    for (bk, md) in exact_list:
        if all(s in scores.get(bk, {}).get(md, {}).get(m, {}) for m in mice for s in (3, 4)):
            ranked.append((emean(bk, md, mice, (3, 4)), bk, md, emean(bk, md, ("mice1",), (3, 4)), emean(bk, md, ("mice2",), (3, 4))))
    ranked.sort(reverse=True)
    print("[T2 top-10 exact CV configs]", flush=True)
    for sc, bk, md, m1, m2 in ranked[:10]:
        print(f"  {bk:44s} {md:9s} all={sc:.4f} m1={m1:.3f} m2={m2:.3f}", flush=True)

    best_sc, best_bk, best_md, bm1, bm2 = ranked[0]
    t2_pred = {}
    for m in mice:
        ll_b = blend_ll(cal, blends[best_bk], m, "blind")
        p = decode_t2_multi([ll_b], best_md)[0]
        if best_md.startswith("sk_"):
            p_ref = decode_t2(ll_b, best_md)
            assert np.array_equal(p, p_ref), "GPU batched Sinkhorn argmax differs from reference sinkhorn_log"
        te_sids = cal[blends[best_bk][0][0]][m]["blind"][1].tolist()
        for sid, pi in zip(te_sids, p):
            t2_pred[str(sid)] = BIN_TR_U8[int(pi)]

    t2_sids = set(t2_pred.keys())
    assert len(t2_sids) == 5496
    non_t2 = load_v3_non_t2_pixels(t2_sids)
    assert len(non_t2) == 30200 - 5496
    pred_by_sid = {**non_t2, **t2_pred}
    info = write_submission(pred_by_sid, out_dir, allow_gray=False)
    print(f"[package] wrote and verified {info['zip']}", flush=True)

    # Full ALL-8 exact CV for pure v6 milestone LL alone (reference vs official v6.1 50.179 / v10 53.060)
    pure_v6_all8 = {}
    cache_dir_for = {}
    for tag, _, cdir in MILESTONES:
        cache_dir_for[f"v6_{tag}_mg49"] = (cdir, "em5_mg49_au")
        cache_dir_for[f"v6_{tag}_mean"] = (cdir, "em5_mean")
    for v in v6_srcs:
        cache_dir, key_in_npz = cache_dir_for[v]
        oof_l = {}
        for m in mice:
            for s in (1, 2, 3, 4):
                with np.load(cache_dir / f"{m}_s{s}.npz", allow_pickle=False) as z:
                    ll = z[key_in_npz].astype(np.float32)
                t_oof = float(fit_global_temp_nll(ll, np.arange(2748), device="cuda:0"))
                oof_l[(m, s)] = ll / max(t_oof, 1e-6)
        ks8 = [(m, s) for m in mice for s in (1, 2, 3, 4)]
        for md in ("argmax", "sk_t0.65", "sk_t0.8"):
            ps = decode_t2_multi([oof_l[k] for k in ks8], md)
            sc = score_many([(p, np.arange(2748)) for p in ps], batch_size=2048)
            pure_v6_all8[f"{v}_{md}"] = round(float(np.mean([x.mean() for x in sc])), 4)
    print("[pure v6 ALL-8 exact OCF CV] " + json.dumps(pure_v6_all8, indent=2), flush=True)

    report = {
        "archive": info,
        "t2": {
            "cv_folds": "s3,s4 x mice1,mice2 (common folds with legacy sources)",
            "global_best": {"name": best_bk, "weights": blends[best_bk], "mode": best_md, "cv_exact": round(best_sc, 4), "m1": round(bm1, 4), "m2": round(bm2, 4)},
            "honest": honest,
            "top10_exact": [{"name": bk, "weights": blends[bk], "mode": md, "cv": round(a, 4), "m1": round(m1, 4), "m2": round(m2, 4)} for a, bk, md, m1, m2 in ranked[:10]],
            "pure_v6_all8_exact_cv": pure_v6_all8,
        },
        "t1_t3_source": str(V3_ZIP),
        "independent": True,
        "o_dir_note": "Internal EOCF training regularizer and internal pipeline MBR used ocf_near_exact_2748.npy (114,962 top-64 neighbor pairs scored with official exact src.ocf.score + calibrated quadratic tail). Reported CV and model selection above use 100% exact official src.ocf.score via pair_ocf.score_many.",
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] report saved to {out_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
