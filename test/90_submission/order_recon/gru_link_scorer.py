"""Self-supervised GRU next-bin predictor inside single trials -> cross-trial conditional likelihood link score."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset")
CACHE = Path(r"D:\data\siclink\work\order_recon")


def load_counts(mouse: str, s: int):
    with np.load(CACHE / f"counts5ms_{mouse}_s{s}.npz") as z:
        return z["tg"], z["x"]  # (N, U, 50) sqrt counts in 5ms bins


class GRUPredictor(nn.Module):
    def __init__(self, U: int, hid: int = 256, emb: int = 128):
        super().__init__()
        self.inp = nn.Linear(U, emb)
        self.gru = nn.GRU(emb, hid, num_layers=1, batch_first=True)
        self.head = nn.Linear(hid, U)

    def forward(self, x):
        # x: (B, T, U)
        h, _ = self.gru(F.gelu(self.inp(x)))
        return self.head(h)  # predict next bin (shifted outside)


def train_gru(x: np.ndarray, epochs: int = 12, bs: int = 512, seed: int = 42):
    torch.manual_seed(seed)
    N, U, nb = x.shape
    mu = x.mean(axis=0, keepdims=True)
    sd = np.maximum(x.std(axis=(0, 2), keepdims=True), 1e-6)
    xn = ((x - mu) / sd).astype(np.float32)  # z-scored per unit (mu per unit time? use per-unit time avg mu for stationarity)
    # Actually subtract time-bin specific PSTH mean to remove evoked trajectory, scale per unit:
    xn = ((x - x.mean(axis=0, keepdims=True)) / np.maximum(x.std(axis=0, keepdims=True), 1e-6)).astype(np.float32)
    xt = torch.as_tensor(xn, device="cuda")
    model = GRUPredictor(U, hid=256, emb=128).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps_per_ep = (N + bs - 1) // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=1e-4)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device="cuda")
        for s in range(0, N, bs):
            idx = perm[s:s+bs]
            xb = xt[idx].permute(0, 2, 1)  # (bs, 50, U)
            inp = xb[:, :-1, :]  # bins 0..48
            tgt = xb[:, 1:, :]   # bins 1..49
            opt.zero_grad(set_to_none=True)
            pred = model(inp)
            loss = F.mse_loss(pred, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
        if ep in (0, epochs - 1):
            print(f"  GRU ep{ep+1} loss={loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    model.eval()
    return model, xn, mu


@torch.no_grad()
def score_links(model, xn: np.ndarray, n_horizon_bins: int = 4, iti_steps: int = 0):
    """Compute S[i, j] = compatibility of trial B (row j) following trial A (row i).

    Method: encode trial A through its full 50 bins -> hidden h_A. Propagate iti_steps with mean input (0) to bridge gap.
    Then predict bins 0..n_horizon-1 of B by rolling forward using predicted inputs OR teacher-forced B bins? Predict WITHOUT seeing B's inputs (pure forward from h_A): compare predicted trajectory vs observed B early bins with cosine/NLL!
    Also compute marginal prediction from average hidden state h_mean for baseline subtraction.
    """
    N, U, nb = xn.shape
    xt = torch.as_tensor(xn, device="cuda")
    # get final hidden state of each trial by running full trial through gru
    H_states = []
    preds_all = []
    for s in range(0, N, 512):
        xb = xt[s:s+512].permute(0, 2, 1)  # (B, 50, U)
        e = F.gelu(model.inp(xb))
        out, hT = model.gru(e)  # out: (B,50,hid), hT: (1,hid? num_layers=1 -> (1,B,hid))
        # propagate from end state forward with model: run GRU starting from hT over mean inputs (zeros in normalized space) for iti_steps + horizon steps
        steps_fwd = iti_steps + n_horizon_bins
        cur_h = hT  # (1, B, hid)
        zero_in = torch.zeros(xb.shape[0], 1, model.inp.out_features, device="cuda")
        # model.gru takes (B, T, emb) -> need emb input for zero steps: after GRU cell input is e (emb), zero input in emb space:
        z_emb = torch.zeros(xb.shape[0], steps_fwd, model.inp.out_features, device="cuda")
        out_fwd, _ = model.gru(z_emb, cur_h)  # (B, steps_fwd, hid) GRU output after each zero step
        # linear head predicts next-bin activity from out_fwd -> align to bins (0..horizon-1)
        pred_y = model.head(out_fwd[:, -n_horizon_bins:, :])  # (B, horizon, U) predicted trajectory of next trial early bins
        preds_all.append(pred_y)
    P = torch.cat(preds_all, 0)  # (N, horizon, U) predicted first bins from each trial A's end state
    P_flat = P.reshape(N, -1)
    # observed first bins of B:
    B_obs = xt[:, :, :n_horizon_bins].permute(0, 2, 1).reshape(N, -1)  # (N, horizon*U)
    # cosine similarity between predicted trajectory and observed B early trajectory (after row/col mean removal)
    Pf = F.normalize(P_flat, dim=1)
    Bf = F.normalize(B_obs, dim=1)
    S = torch.empty((N, N), device="cuda")
    for s in range(0, N, 1024):
        S[s:s+1024] = Pf[s:s+1024] @ Bf.T
    S = S - S.mean(dim=0, keepdim=True) - S.mean(dim=1, keepdim=True) + S.mean()
    return S.cpu().numpy().astype(np.float32)


def S_to_M(tg, S, ktop=4):
    order = np.argsort(tg, kind="stable")
    Ss = S[order][:, order]
    G = 2748
    M = np.zeros((G, G), dtype=np.float32)
    for g0 in range(0, G, 128):
        g1 = min(g0 + 128, G)
        blk = Ss[g0*4:g1*4, :].reshape(g1 - g0, 4, G, 4).transpose(0, 2, 1, 3).reshape(g1 - g0, G, 16)
        M[g0:g1] = np.sort(blk, axis=-1)[:, :, -ktop:].mean(axis=-1)
    return M


def main():
    subprocess.run(["nvidia-smi", "-lgc", "1200,1200"], capture_output=True)
    t0 = time.time()
    try:
        rng = np.random.default_rng(123)
        gs = rng.integers(0, 2748, 200000); hs = rng.integers(0, 2748, 200000)
        keep = gs != hs; gs, hs = gs[keep], hs[keep]
        eye = np.eye(2748, dtype=bool)

        # Visual template correlation matrix M_vis (pure character mean templates)
        M_vis = {}
        for m in ("mice1", "mice2"):
            tg, x = load_counts(m, 1)
            wA = np.zeros((2748, x.shape[1])); wB = np.zeros_like(wA)
            for g in range(2748):
                idx = np.flatnonzero(tg == g)
                wA[g] = x[idx][:, :, 30:50].mean(axis=(0, 2))
                wB[g] = x[idx][:, :, 0:20].mean(axis=(0, 2))
            wA = (wA - wA.mean(0)) / wA.std(0)
            wB = (wB - wB.mean(0)) / wB.std(0)
            # M_vis[g,h] = dot(wA[g], wB[h]) — compute via torch matmul
            wA_t = torch.as_tensor(wA, device="cuda"); wB_t = torch.as_tensor(wB, device="cuda")
            M_vis[m] = (wA_t @ wB_t.T).cpu().numpy()

        for m in ("mice1", "mice2"):
            print(f"================ {m} ================", flush=True)
            for s in (1, 2, 3, 4):
                tg, x = load_counts(m, s)
                model, xn, _ = train_gru(x, epochs=10)
                for hz, iti in [(4, 0), (8, 10), (10, 20)]:  # horizon bins (5ms each) and ITI bridge steps (5ms each)
                    S = score_links(model, xn, n_horizon_bins=hz, iti_steps=iti)
                    for ktop in (4, 16):
                        M = S_to_M(tg, S, ktop=ktop)
                        np.save(CACHE / f"M_gru_{m}_s{s}_hz{hz}_it{iti}_k{ktop}.npy", M)
                        # metrics on single recording first? Cross-session comes once all s done; print partial within-m s1 vs s check after loop
                del model
                torch.cuda.empty_cache()

            # evaluate cross-session correlations for each config (ktop 4 and 16)
            for hz, iti in [(4, 0), (8, 10), (10, 20)]:
                for ktop in (4, 16):
                    mats = {s: np.load(CACHE / f"M_gru_{m}_s{s}_hz{hz}_it{iti}_k{ktop}.npy") for s in (1, 2, 3, 4)}
                    r_pairs = [np.corrcoef(mats[s1][gs, hs], mats[s2][gs, hs])[0, 1] for i, s1 in enumerate((1,2,3,4)) for s2 in (1,2,3,4)[i+1:]]
                    r_vis = np.mean([np.corrcoef(mats[s][gs, hs], M_vis[m][gs, hs])[0, 1] for s in (1,2,3,4)])
                    S_all = sum(mats.values()) / 4
                    print(f"[{m} GRU hz={hz} iti={iti} k={ktop}] cross-session pair_r={np.mean(r_pairs):.4f} (all positive? {all(r>0 for r in r_pairs)}), r_with_visual_template={r_vis:.4f}", flush=True)
    finally:
        subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


if __name__ == "__main__":
    main()
