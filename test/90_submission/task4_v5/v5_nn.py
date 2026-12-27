"""NN similarity components for CV fold or test, leak-free and callable inside gpu_session."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(r"D:\WORK\siclink")
HERE = Path(__file__).resolve().parent
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(REPO / "test" / "90_submission" / "task4_v4"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cpu_lin_v5 import WORK, precond_cpu, std_visual
from v5_data import build_neural_all, get_fold_indices


def _gpu_infonce(tr_ni, te_ni, tr_v1_raw, bank_v1_raw, seeds=(42, 1042), epochs=40):
    import torch
    import torch.nn.functional as F
    from t4_pipeline import train_infonce_sims

    dev = "cuda:0"
    mu_v = tr_v1_raw.mean(axis=0, keepdims=True)
    sd_v = tr_v1_raw.std(axis=0, keepdims=True) + 1e-4
    Phi_tr = F.normalize(torch.as_tensor((tr_v1_raw - mu_v) / sd_v, dtype=torch.float32, device=dev), dim=1)
    Phi_bank = F.normalize(torch.as_tensor((bank_v1_raw - mu_v) / sd_v, dtype=torch.float32, device=dev), dim=1)
    s = train_infonce_sims(tr_ni, te_ni, Phi_tr, Phi_bank, seeds=seeds, epochs=epochs, device=dev)
    a = s.cpu().numpy().astype(np.float32)
    return ((a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)).astype(np.float32)


def _gpu_mlpkt(tr_z, te_z, Ztr, Zbank, seeds=(11, 22, 33), epochs=40, d_pca=512):
    import torch
    from t4v5_models import train_mlp_ktrial

    Ztr_t = torch.as_tensor(Ztr, dtype=torch.float32, device="cuda:0")
    Zbank_t = torch.as_tensor(Zbank, dtype=torch.float32, device="cuda:0")
    r = train_mlp_ktrial(tr_z, te_z, Ztr_t, Zbank_t, d_pca=d_pca, seeds=seeds, epochs=epochs)
    return r["cos_pca"].astype(np.float32)


def compute_nn_component_sim(mouse: str, comp: dict, fold=None, out_dir: Path = None) -> np.ndarray:
    """Compute (and cache) NN sim for comp with 'key', 'nn_type' ('infonce_v4' or 'mlpkt'), 'neural', 'precond', 'visual'."""
    from gpu_safety import run_gpu

    tr_idx, q_idx = get_fold_indices(fold)
    out_dir = Path(out_dir) if out_dir is not None else (WORK / f"sims_fold{fold}" if fold is not None else WORK / "sims_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    key = comp["key"]
    fp = out_dir / f"{mouse}__{key}.npy"
    if fp.exists():
        return np.load(fp)

    neural_all = build_neural_all(mouse)
    nn = comp.get("neural", "v4_nc" if comp["nn_type"] == "infonce_v4" else "rcw10_aux")
    pm = comp.get("precond", "v4")
    ev_tr_all, pre_tr_all = neural_all["tr"][nn][tr_idx], neural_all["tr_pre"][tr_idx]
    if fold is not None:
        ev_q_all, pre_q_all = neural_all["tr"][nn][q_idx], neural_all["tr_pre"][q_idx]
    else:
        ev_q_all, pre_q_all = neural_all["te"][nn], neural_all["te_pre"]
    tr_z, te_z = precond_cpu(ev_tr_all, pre_tr_all, ev_q_all, pre_q_all, mode=pm)

    vk = comp.get("visual", "v1")
    with np.load(WORK / f"vis_cpu_{vk}.npz", allow_pickle=False) as z:
        Ztr_s, Zbank_s = std_visual(z["tr"][tr_idx], z["bank"])
        tr_v1_raw = z["tr"][tr_idx]
        bank_v1_raw = z["bank"]

    if comp["nn_type"] == "infonce_v4":
        seeds = tuple(comp.get("seeds", (42, 1042)))
        s = run_gpu(_gpu_infonce, tr_z, te_z, tr_v1_raw, bank_v1_raw, seeds=seeds, epochs=int(comp.get("epochs", 40)), min_free_gb=5.0)
    elif comp["nn_type"] == "mlpkt":
        seeds = tuple(comp.get("seeds", (11, 22, 33)))
        s = run_gpu(_gpu_mlpkt, tr_z, te_z, Ztr_s, Zbank_s, seeds=seeds, epochs=int(comp.get("epochs", 40)), d_pca=int(comp.get("d_pca", 512)), min_free_gb=5.0)
    else:
        raise ValueError(comp["nn_type"])
    np.save(fp, s.astype(np.float32))
    return s.astype(np.float32)
