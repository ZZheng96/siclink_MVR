"""Evaluate available local OOF T2 sources with EXACT official OCF (pair_ocf.score_many).

Reads standard oof_T2_s{1..4}.npy + loso_t2_calib_s{s}.npz (or C_v5 / KRR_v5 done_v5.json T_opt_t2).
Reports per-view ALL-8 LOSO exact OCF and a simple temperature-calibrated blend of available views.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from prod_common import fit_global_temp_nll
from siclink_core import CalibratedWhitenedScorer, load_train_pictures, sinkhorn_log, N_CHARS_TRAIN
from pair_ocf import score_many

WORK = Path(r"D:\data\siclink\work")


def make_lofo_temp_map(vd: Path) -> dict:
    all_chars = np.arange(N_CHARS_TRAIN)
    ts_self = {}
    for s in (1, 2, 3, 4):
        cal_p = vd / f"loso_t2_calib_s{s}.npz"
        if cal_p.exists():
            with np.load(cal_p, allow_pickle=False) as z:
                if "T_opt_cal" in z:
                    ts_self[s] = float(z["T_opt_cal"])
                    continue
        ll = np.load(vd / f"oof_T2_s{s}.npy")
        ts_self[s] = float(fit_global_temp_nll(ll, all_chars, device="cuda:0"))
    # Note: loso T_opt_cal from prod scripts is already LOFO-calibrated on cal_ss; use directly when present,
    # and use mean of other sessions' T for plain self-fit NLL temps (C_v5).
    out = {}
    for s in (1, 2, 3, 4):
        cal_p = vd / f"loso_t2_calib_s{s}.npz"
        if cal_p.exists():
            with np.load(cal_p, allow_pickle=False) as z:
                if "T_opt_cal" in z:
                    out[s] = ts_self[s]
                    continue
        oth = [ts_self[j] for j in (1, 2, 3, 4) if j != s]
        out[s] = float(np.mean(oth))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=r"D:\data\siclink\work\oof_exact_report.json")
    args = ap.parse_args()

    _, bin_pics = load_train_pictures()
    gt = np.arange(N_CHARS_TRAIN)

    candidates = {}
    for base, names in [
        (Path(r"D:\data\siclink\work\prod_v5"), ["A1_v1pro_rc12_ansc", "A5_v1pyramid_se_rc12_pow75", "A3_v1pro_rc12ns_ansc", "A4_v1pro_bin5_ansc", "A2_v1pro_rc12_raw", "C_contrastive_fine24_v5", "KRR_v5"]),
        (Path(r"D:\data\siclink\work\prod_v6"), ["A1_v6_eocf", "A5_v6_eocf", "D_white_gated_v6"]),
    ]:
        for m in ("mice1", "mice2"):
            for vn in names:
                vd = base / m / vn
                if all((vd / f"oof_T2_s{s}.npy").exists() for s in (1, 2, 3, 4)):
                    candidates[f"{m}:{vn}"] = {s: vd / f"oof_T2_s{s}.npy" for s in (1, 2, 3, 4)} | {"dir": vd}

    # also group by view name across both mice
    report = {"per_mouse_view": {}, "combined_view_all8": {}, "equal_blend_available_views": {}}
    by_view = {}
    for k in candidates:
        m, vn = k.split(":", 1)
        by_view.setdefault(vn, {})[m] = candidates[k]

    import torch

    def sink_peaks(ll_list, temp):
        out = []
        for ll in ll_list:
            L = torch.as_tensor(ll, dtype=torch.float32, device="cuda:0") / temp
            log_u = torch.zeros(N_CHARS_TRAIN, device="cuda:0")
            log_v = torch.zeros(N_CHARS_TRAIN, device="cuda:0")
            for _ in range(40):
                log_u = -torch.logsumexp(L + log_v[None, :], dim=1)
                log_v = -torch.logsumexp(L + log_u[:, None], dim=0)
            out.append((L + log_u[:, None] + log_v[None, :]).argmax(1).cpu().numpy())
        return out

    jobs, job_keys = [], []
    tmap_cache = {}
    for vn, mdict in by_view.items():
        if len(mdict) != 2:
            continue
        for m in mdict:
            tmap_cache[(vn, m)] = make_lofo_temp_map(mdict[m]["dir"])
        for mode_name, temp in (("sk_t0.7", 0.7), ("sk_t1.0", 1.0)):
            for m in ("mice1", "mice2"):
                vd = mdict[m]["dir"]
                lls = [np.load(vd / f"oof_T2_s{s}.npy").astype(np.float32) / max(tmap_cache[(vn, m)][s], 1e-6) for s in (1, 2, 3, 4)]
                ps = sink_peaks(lls, temp)
                for s, p in zip((1, 2, 3, 4), ps):
                    jobs.append((p, gt)); job_keys.append(("all", vn, m, mode_name, s))

    complete_views = [vn for vn, md in by_view.items() if len(md) == 2 and not vn.startswith("A2_")]
    if len(complete_views) >= 2:
        for m in ("mice1", "mice2"):
            lls4 = []
            for s in (1, 2, 3, 4):
                acc = np.zeros((N_CHARS_TRAIN, N_CHARS_TRAIN), dtype=np.float32)
                for vn in complete_views:
                    ll = np.load(by_view[vn][m]["dir"] / f"oof_T2_s{s}.npy").astype(np.float32)
                    acc += (ll / max(tmap_cache[(vn, m)][s], 1e-6)) / len(complete_views)
                lls4.append(acc)
            ps = sink_peaks(lls4, 0.7)
            for s, p in zip((1, 2, 3, 4), ps):
                jobs.append((p, gt)); job_keys.append(("blend", "+".join(complete_views), m, "sk_t0.7", s))

    if jobs:
        res = score_many(jobs, batch_size=2048)
        for jk, arr in zip(job_keys, res):
            kind, vn, m, md, s = jk
            mean_v = round(float(arr.mean()), 4)
            if kind == "all":
                report["combined_view_all8"].setdefault(f"{vn}|{md}", {})[f"{m}_s{s}"] = mean_v
            elif kind == "blend":
                brec = report["equal_blend_available_views"].setdefault(md, {"views": vn, "folds": {}})
                brec["folds"][f"{m}_s{s}"] = mean_v

    for k, folds in report["combined_view_all8"].items():
        report["combined_view_all8"][k]["ALL8_mean"] = round(float(np.mean(list(folds.values()))), 4)
    for k, rec in report["equal_blend_available_views"].items():
        rec["ALL8_mean"] = round(float(np.mean(list(rec["folds"].values()))), 4)

    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
