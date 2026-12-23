"""Test cross-boundary ISI adjacency likelihood and cross-session successor consistency."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
import time

ROOT = 'data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset'
SR = 30000.0
NB = 400  # 1ms bins (30 ticks) up to 400 ms; tail binned coarser via censoring


def load_trials(m, s, nu):
    z = np.load(f'{ROOT}/train/{m}/session{s}.npz')
    sp = z['spike_samples'].astype(np.int64)
    ui = z['unit_index'].astype(np.int64)
    tp = z['trial_ptr']
    t = z['target']
    nt = len(tp) - 1
    tid = np.repeat(np.arange(nt), np.diff(tp))
    key = tid * nu + ui
    first_mask = np.ones(len(sp), dtype=bool)
    first_mask[1:] = key[1:] != key[:-1]
    last_mask = np.ones(len(sp), dtype=bool)
    last_mask[:-1] = key[:-1] != key[1:]
    t_first = np.full((nt, nu), 7500.0, dtype=np.float32)
    t_last = np.full((nt, nu), 7500.0, dtype=np.float32)
    t_first[tid[first_mask], ui[first_mask]] = sp[first_mask].astype(np.float32)
    t_last[tid[last_mask], ui[last_mask]] = (7500.0 - sp[last_mask]).astype(np.float32)

    # ISIs within trials per unit
    isis = {u: [] for u in range(nu)}
    # faster: sort by key then compute diff
    order = np.argsort(key, kind='stable')
    k_sorted = key[order]
    sp_sorted = sp[order]
    same_unit_prev = np.zeros(len(sp), dtype=bool)
    same_unit_prev[1:] = k_sorted[1:] == k_sorted[:-1]
    isi_vals = (sp_sorted[1:] - sp_sorted[:-1])[same_unit_prev[1:]]
    u_of_diff = ui[order][1:][same_unit_prev[1:]]
    bins = np.clip((isi_vals // 30).astype(int), 0, NB - 1)
    # per unit histogram with pseudocount
    hist = np.ones((nu, NB), dtype=np.float64) * 0.05
    np.add.at(hist, (u_of_diff, bins), 1.0)
    # fit smooth gamma-like density by binning in 1ms with kernel smoothing + exponential tail
    from scipy.ndimage import gaussian_filter1d
    hist_s = gaussian_filter1d(hist, sigma=2.0, axis=1)
    # convert to rate per tick, extend tail exponentially beyond 400ms
    pdf = hist_s / hist_s.sum(axis=1, keepdims=True)  # probability mass per 1ms bin
    # survival S(t): integral from t to inf (using 1ms resolution t in ms)
    S = 1.0 - np.cumsum(pdf, axis=1) + pdf * 0.5
    S = np.clip(S, 1e-8, 1.0)
    return t_last, t_first, t, pdf.astype(np.float32), S.astype(np.float32)


def compute_llr(t_last, t_first, pdf, S, device='cuda', chunk=128):
    nt, nu = t_last.shape
    dev = torch.device(device)
    pdf_t = torch.tensor(pdf, device=dev)  # (nu, NB) mass per 30 ticks
    S_t = torch.tensor(S, device=dev)
    # r_u(b) forward recurrence density per tick: S_u(b) / mean_ISI_u
    mean_isi_ticks = torch.tensor(np.maximum(30.0 / (pdf.sum(1) / 30.0 * 30.0), 100.0), dtype=torch.float32) if False else None
    # compute mean ISI from survival: E[T] = sum S(t) dt (in ticks)
    dt = 30.0
    mean_ticks = (S * dt).sum(axis=1) + dt  # approx mean ticks (add small tail)
    # limit mean to >= 150 ticks (5ms) for sanity
    mean_ticks = np.maximum(mean_ticks, 150.0).astype(np.float32)
    r_t = torch.tensor(S / (mean_ticks[:, None] / dt), device=dev)  # density per 30-tick bin

    tl = torch.tensor(t_last, device=dev)
    tf = torch.tensor(t_first, device=dev)
    out = torch.zeros((nt, nt), device=dev, dtype=torch.float32)
    t0 = time.time()
    for st in range(0, nt, chunk):
        a = tl[st:st + chunk][:, None, :]  # (b,1,nu) ticks
        b = tf[None, :, :]  # (1,nt,nu)
        L = (a + b) / 30.0  # in 1ms bin units
        ib = L.clamp(0, NB - 1.001).long()
        a_b = (a / 30.0).clamp(0, NB - 1.001).long()
        b_b = (b / 30.0).clamp(0, NB - 1.001).long()
        nu_idx = torch.arange(nu, device=dev)[None, None, :]
        f_L = pdf_t[nu_idx, ib] / 30.0
        S_a = S_t[nu_idx, a_b]
        r_b = r_t[nu_idx, b_b]
        # log f(L) - log S(a) - log r(b); cap extreme values
        llr_u = (torch.log(f_L + 1e-20) - torch.log(S_a + 1e-8) - torch.log(r_b + 1e-20)).clamp(-15.0, 15.0)
        out[st:st + chunk] = llr_u.sum(-1)
    return out.cpu().numpy()


def char_successor_matrix(llr, t):
    # C[a, b] = mean over trials i with target a of logsumexp over trials j with target b of llr[i,j]
    # approximate by sum of exp(llr - rowmax) normalized: use exp of mean or mean of top-k links
    C = np.zeros((2748, 2748), dtype=np.float32)
    row_max = llr.max(axis=1, keepdims=True)
    P = np.exp(np.clip(llr - row_max, -40, 0))  # link posterior-like weights
    # exclude same-target links (within ~16ms of same char? just exclude same char to avoid trivial self)
    for a in range(2748):
        rows = np.where(t == a)[0]
        w = P[rows].sum(0)
        C[a] = np.bincount(t, weights=w, minlength=2748) / (len(rows) * len(rows))  # normalize by ~4*4
    C = C / (C.sum(axis=1, keepdims=True) + 1e-12)
    return C


if __name__ == '__main__':
    for m, nu in (('mice1', 134), ('mice2', 78)):
        data = {}
        for s in (1, 2):
            t_last, t_first, t, pdf, S = load_trials(m, s, nu)
            llr = compute_llr(t_last, t_first, pdf, S)
            np.fill_diagonal(llr, -1e9)
            C = char_successor_matrix(llr, t)
            data[s] = (llr, t, C)
            print(f'{m} session{s} llr computed, C rowmax/mean ratio: {(C.max(1).mean()/C.mean()):.2f}', flush=True)

        C1, C2 = data[1][2], data[2][2]
        r, c = linear_sum_assignment(-np.log(C1 + 1e-12))
        s_pred_hung = np.zeros(2748, dtype=int)
        s_pred_hung[r] = c
        s_pred_arg = C1.argmax(1)

        # evaluate on session2: compare log C2 scores
        logC2 = np.log(C2 + 1e-12)
        rng = np.random.default_rng(0)
        null_scores = []
        for _ in range(50):
            perm = rng.permutation(2748)
            null_scores.append(logC2[np.arange(2748), perm].mean())
        null_mean = float(np.mean(null_scores))
        null_sd = float(np.std(null_scores))
        for name, sp in [('hung(C1)', s_pred_hung), ('argmax(C1)', s_pred_arg)]:
            sc = float(logC2[np.arange(2748), sp].mean())
            z = (sc - null_mean) / (null_sd + 1e-12)
            # also compare to C1 self score to measure overfitting
            sc_in = float(np.log(C1[np.arange(2748), sp] + 1e-12).mean())
            print(f'{m} {name}: C2 mean logP={sc:.5f}, null={null_mean:.5f}+-{null_sd:.5f}, z={z:+.2f} | C1(in-sample)={sc_in:.5f}', flush=True)
        # also reverse: C2 -> C1
        r2, c2 = linear_sum_assignment(-np.log(C2 + 1e-12))
        sp2 = np.zeros(2748, dtype=int); sp2[r2] = c2
        sc21 = float(np.log(C1[np.arange(2748), sp2] + 1e-12).mean())
        nulls1 = [np.log(C1[np.arange(2748), rng.permutation(2748)] + 1e-12).mean() for _ in range(50)]
        print(f'{m} reverse C2->C1 z={(sc21-np.mean(nulls1))/np.std(nulls1):+.2f}', flush=True)
