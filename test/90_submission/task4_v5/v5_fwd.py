"""Leak-free forward response model (picture -> neural response) LOO-GLS similarity components.

Fitted ONLY on training characters of the split (tr_idx); LOO residuals computed ONLY on tr_idx
via exact hat-matrix leave-one-character-out formula. Pure CPU (torch). Cached per (fold/test) and mouse.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from cpu_lin_v5 import WORK, precond_cpu, row_std_np
from v5_data import build_neural_all, get_fold_indices


def compute_fwd_component_sim(mouse: str, comp: dict, fold=None, out_dir: Path | None = None) -> np.ndarray:
    """comp keys: key, neural ('rcw10_aux'), precond ('v4'|'none'), visual ('gabor8'|'v1'), d_n (256), alpha (3.0), sh (0.4), kind ('csw'|'llw'|'crw')."""
    torch.set_num_threads(4)
    out_dir = Path(out_dir) if out_dir is not None else (WORK / f"sims_fold{fold}" if fold is not None else WORK / "sims_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    key = comp["key"]
    fp = out_dir / f"{mouse}__{key}.npy"
    if fp.exists():
        return np.load(fp)

    dn = int(comp.get("d_n", 256))
    alpha = float(comp.get("alpha", 3.0))
    sh = float(comp.get("sh", 0.4))
    kind = comp.get("kind", "csw")
    nn = comp.get("neural", "rcw10_aux")
    pm = comp.get("precond", "v4")
    vk = comp.get("visual", "gabor8")

    tr_idx, q_idx = get_fold_indices(fold)
    na = build_neural_all(mouse)
    tr_arr = na["tr"][nn][tr_idx]
    pre_tr = na["tr_pre"][tr_idx]
    if fold is not None:
        q_arr = na["tr"][nn][q_idx]
        pre_q = na["tr_pre"][q_idx]
    else:
        q_arr = na["te"][nn]
        pre_q = na["te_pre"]
    tr_z, q_z = precond_cpu(tr_arr, pre_tr, q_arr, pre_q, mode=pm)
    y_tr = tr_z.mean(1).reshape(len(tr_idx), -1).astype(np.float32)
    y_q = q_z.mean(1).reshape(q_z.shape[0], -1).astype(np.float32)
    del tr_z, q_z, na

    with np.load(WORK / f"vis_cpu_{vk}.npz", allow_pickle=False) as zv:
        ptr_raw = zv["tr"][tr_idx].copy()
        pbk_raw = zv["bank"].copy()

    Ntr = y_tr.shape[0]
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

    ym_n = y_tr.mean(0, keepdims=True)
    Yc = torch.from_numpy((y_tr - ym_n).astype(np.float32))
    Yqc = torch.from_numpy((y_q - ym_n).astype(np.float32))
    torch.manual_seed(0)
    _, _, Vn = torch.pca_lowrank(Yc, q=dn, center=False)
    Vn = Vn[:, :dn]
    Ztr = Yc @ Vn
    Zq = Yqc @ Vn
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

    if kind == "csw":
        zq_n = torch.nn.functional.normalize(Zw_q, dim=1)
        zb_n = torch.nn.functional.normalize(Zw_b, dim=1)
        sim = row_std_np((zq_n @ zb_n.T).numpy())
    elif kind == "llw":
        sim_t = torch.empty((Zq.shape[0], Zw_b.shape[0]), dtype=torch.float32)
        for b0 in range(0, Zw_b.shape[0], 2048):
            zbc = Zw_b[b0:b0 + 2048]
            sim_t[:, b0:b0 + 2048] = Zw_q @ zbc.T - 0.5 * (zbc.square().sum(1))[None, :]
        sim = row_std_np(sim_t.numpy())
    else:
        sim = row_std_np((Zw_q @ Zw_b.T).numpy())

    np.save(fp, sim.astype(np.float32))
    return sim.astype(np.float32)
