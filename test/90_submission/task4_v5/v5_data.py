"""Shared, leak-free data/simulation pipeline for Task4 v5 (CV fold0/1/2 and official test).

Every normalization, pre-conditioner, ridge solution, and visual PCA basis is fitted ONLY on
training characters `tr_idx` (for test: all 2748 training characters). No cross-sample test
statistics are ever computed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from cpu_lin_v5 import (
    WORK,
    build_neural_dict,
    precond_cpu,
    std_visual,
    DualRidgeEngine,
    row_std_np,
)

V4_WORK = Path(r"D:\data\siclink\work\t4_v4")


def build_neural_all(mouse: str) -> dict:
    """Returns {'tr': feats_dict (2748,5,U,B), 'te': te_feats_dict (300,20,U,B), 'tr_pre', 'te_pre', 'te_sample_ids'}."""
    tr_feats, tr_pre, tr_cnt = build_neural_dict(mouse)
    from cpu_lin_v5 import rc_from_bins

    with np.load(WORK / f"s6_{mouse}_cnt5.npz", allow_pickle=False) as zc:
        te_cnt = zc["te"]
        te_sids_c = zc["te_sample_ids"]
    with np.load(V4_WORK / f"s6_{mouse}_features_v1.npz", allow_pickle=False) as zv:
        te_aux = zv["te_aux"]
        te_rc12 = zv["te_rc12"]
        te_b10 = zv["te_b10"]
        te_pre = zv["te_pre"]
        te_sids_v = zv["te_sample_ids"]
    assert np.array_equal(te_sids_c, te_sids_v), "cnt5 test group order mismatch with v4"

    te_rcw10 = rc_from_bins(te_cnt, np.linspace(40, 240, 10), 34.0)
    te_feats = {
        "rcw10": te_rcw10,
        "rcw10_aux": np.concatenate([te_rcw10, te_aux], axis=-1),
        "rc12": te_rc12,
        "rc12_aux": np.concatenate([te_rc12, te_aux], axis=-1),
        "b10": te_b10,
    }
    te_rc_early = rc_from_bins(te_cnt, [35, 48, 62, 76, 92], 24.0)
    te_rc_late = rc_from_bins(te_cnt, [105, 125, 148, 175, 205, 235], 32.0)
    te_feats["rcw_el_aux"] = np.concatenate([te_rc_early, te_rc_late, te_aux], axis=-1)

    tr_feats = dict(tr_feats)
    with np.load(V4_WORK / f"s6_{mouse}_features_v1.npz", allow_pickle=False) as zv:
        tr_feats["b10"] = zv["tr_b10"]
        tr_aux = zv["tr_aux"]
    tr_feats["aux"] = tr_aux
    tr_feats["v4_nc"] = np.concatenate([tr_feats["rc12"], tr_feats["b10"], tr_aux], axis=-1)
    te_feats["v4_nc"] = np.concatenate([te_rc12, te_b10, te_aux], axis=-1)

    return {
        "tr": tr_feats,
        "te": te_feats,
        "tr_pre": tr_pre,
        "te_pre": te_pre,
        "te_sample_ids": te_sids_v,
    }


def compute_cosp_direct(
    eng: DualRidgeEngine,
    Ztr_std: np.ndarray,
    Zbank_std: np.ndarray,
    specs: List[tuple],
    pca_mode: str = "exact_q",
) -> Dict[str, np.ndarray]:
    """Compute cos_pca sims identical to DualRidgeEngine.eval_family math.

    specs: list of (out_key, alpha, d_pca, pe).
    pca_mode='exact_q': PCA per distinct d_pca with q=d_pca (matches eval_family keys `lin_*__cos_pca_d{d}`).
    """
    Ytr = torch.from_numpy(Ztr_std)
    Ybank = torch.from_numpy(Zbank_std)
    ym = Ytr.mean(0, keepdim=True)
    Yc = Ytr - ym

    by_d: dict[int, list] = {}
    for key, alpha, d_pca, pe in specs:
        by_d.setdefault(int(d_pca), []).append((key, float(alpha), float(pe)))

    out = {}
    for d, items in by_d.items():
        d_eff = min(d, eng.N - 1, Yc.shape[1])
        torch.manual_seed(0)
        _, _, V = torch.pca_lowrank(Yc, q=d_eff, center=False)
        Vp = V[:, :d_eff].T  # (d_eff, F) matches eval_family `Vp = V[:, :d].T`
        Ptr_raw = Yc @ Vp.T
        Pbank_raw = (Ybank - ym) @ Vp.T
        alphas = sorted({a for _, a, _ in items})
        A_map = {a: eng.filter_mats(a)[0] for a in alphas}
        for pe in sorted({pe for _, _, pe in items}):
            scale = (Ptr_raw.std(0) + 1e-6) ** (-2.0 * pe)
            Ptr_s = Ptr_raw * scale[None, :]
            Pbank_s = Pbank_raw * scale[None, :]
            pm = Ptr_s.mean(0, keepdim=True)
            Pc = Ptr_s - pm
            Pb = Pbank_s - pm
            UtP = eng.U.T @ Pc
            Pb_n = torch.nn.functional.normalize(Pb, dim=1)
            for key, a, pe_i in items:
                if pe_i != pe:
                    continue
                Ph_c = A_map[a] @ UtP
                s = (torch.nn.functional.normalize(Ph_c, dim=1) @ Pb_n.T).numpy()
                out[key] = row_std_np(s)
    return out


def get_fold_indices(fold: Optional[int]) -> tuple[np.ndarray, Optional[np.ndarray]]:
    if fold is None:
        return np.arange(2748), None
    perm = np.random.default_rng(2026).permutation(2748)
    fmap = {0: perm[:550], 1: perm[550:1100], 2: perm[1100:1650]}
    fchars = fmap[int(fold)]
    tr_idx = np.setdiff1d(np.arange(2748), fchars)
    return tr_idx, fchars


def compute_component_sims(
    mouse: str,
    comps: List[dict],
    fold: Optional[int] = None,
    visual_cache: Optional[dict] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    """Compute requested linear component sims for CV fold (0/1/2) or test (fold=None).

    Each comp dict: {"key", "neural", "precond" ("v4"/"none"), "visual" ("v1"/"ocffeat"/...), "kind" ("cos_pca"/"cos"), "alpha", "d_pca", "pe"}.
    For kind='cos' (full space), key is arbitrary logical key; computed via DualRidgeEngine eval math.
    Saves each sim to out_dir / f"{mouse}__{key}.npy" if out_dir given (skips computing if file exists).
    """
    tr_idx, q_idx = get_fold_indices(fold)
    out_dir = Path(out_dir) if out_dir is not None else (WORK / f"sims_fold{fold}" if fold is not None else WORK / "sims_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    result: Dict[str, np.ndarray] = {}
    todo = []
    for c in comps:
        fp = out_dir / f"{mouse}__{c['key']}.npy"
        if fp.exists():
            result[c["key"]] = np.load(fp)
        else:
            todo.append(c)
    if not todo:
        return result

    neural_all = build_neural_all(mouse)
    # group by (neural, precond)
    groups: dict = {}
    for c in todo:
        groups.setdefault((c["neural"], c.get("precond", "v4")), []).append(c)

    vis_cache = visual_cache if visual_cache is not None else {}
    for (nn, pm), cs in groups.items():
        tr_arr = neural_all["tr"][nn][tr_idx]
        pre_tr = neural_all["tr_pre"][tr_idx]
        if fold is not None:
            q_arr = neural_all["tr"][nn][q_idx]
            pre_q = neural_all["tr_pre"][q_idx]
        else:
            q_arr = neural_all["te"][nn]
            pre_q = neural_all["te_pre"]
        ev_tr, ev_q = precond_cpu(tr_arr, pre_tr, q_arr, pre_q, mode=pm)
        eng = DualRidgeEngine(ev_tr, ev_q, kernel="linear")

        by_vis: dict[str, list] = {}
        for c in cs:
            by_vis.setdefault(c["visual"], []).append(c)
        for vk, vcs in by_vis.items():
            if (vk, "pair") not in vis_cache:
                with np.load(WORK / f"vis_cpu_{vk}.npz", allow_pickle=False) as z:
                    Ztr, Zbank = std_visual(z["tr"][tr_idx], z["bank"])
                vis_cache[(vk, "pair")] = (Ztr, Zbank)
            Ztr, Zbank = vis_cache[(vk, "pair")]

            cosp_items = [(c["key"], c["alpha"], c.get("d_pca", 256), c.get("pe", 0.25)) for c in vcs if c.get("kind", "cos_pca") == "cos_pca"]
            if cosp_items:
                got = compute_cosp_direct(eng, Ztr, Zbank, cosp_items)
                for k, s in got.items():
                    np.save(out_dir / f"{mouse}__{k}.npy", s.astype(np.float32))
                    result[k] = s

            cos_items = [c for c in vcs if c.get("kind", "cos_pca") == "cos"]
            for c in cos_items:
                alphas = [c["alpha"]]
                out, _ = eng.eval_family(Ztr, Zbank, c["key"], alphas=alphas, kinds=("cos",), ll_shrinks=(), pca_exps=(0.0,))
                # key in out is f"{tag}_a{alpha:g}__cos"
                arr = next(iter(out.values())).astype(np.float32)
                np.save(out_dir / f"{mouse}__{c['key']}.npy", arr)
                result[c["key"]] = arr
        del eng
    return result
