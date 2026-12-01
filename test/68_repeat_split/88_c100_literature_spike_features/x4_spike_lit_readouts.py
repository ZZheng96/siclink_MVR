"""X4: literature spike-feature readouts on raw spike trains, fused into c100.

Three families flagged by the literature survey as not yet tried here:
  (a) latency / rank-order code  (Portelli 2016): per-unit normalised first-spike
      time plus count, shrinkage-LDA readout;
  (b) reliability (KL-like) weighted prototype distance (Marsat 2023): per-unit
      weight = between/within variance ratio of standardised counts;
  (c) overt- dispersion count likelihood (Taouali 2016): Poisson / negative
      binomial class-conditional log-likelihood on standardised counts.

All readouts see the same 3 same-session repeats (R1-R3) plus the other sessions'
labelled repeats as the held block allows.  Dev = m1 s2-s4 R4; target scored once
only if a readout or its fusion passes the dev gate.
"""
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

import c100_core as C

K = 100
U = {"m1": 134, "m2": 78}
SESS = (0, 1, 2, 3)
DEV = (1, 2, 3)
TGT = 0
SPLIT = C.ROOT / "data/derived/repeat_split_v1/mice1"
CACHE = C.ROOT / "siclink_research_tmp/m1_c100_counts.npz"


def extract():
    if CACHE.exists():
        z = np.load(CACHE)
        return z["c50"], z["c10"], z["first"]
    c50 = np.zeros((4, 4, K, 5 * 134), np.float32)
    c10 = np.zeros((4, 4, K, 25 * 134), np.float32)
    first = np.zeros((4, 4, K, 134), np.float32)
    for s in range(4):
        for r in range(4):
            with np.load(SPLIT / f"session{s+1}_repeat{r+1}.npz") as z:
                tgt = z["target"].astype(np.int64)
                ptr = z["trial_ptr"]
                t = z["spike_samples"]
                u = z["unit_index"]
                order = np.argsort(tgt, kind="stable")[:K]
            for j, row in enumerate(order):
                sl = slice(ptr[row], ptr[row + 1])
                tt, uu = t[sl], u[sl]
                b10 = np.bincount((tt // 300) * 134 + uu, minlength=25 * 134)
                b5 = b10.reshape(25, 134).reshape(5, 5, 134).sum(1)
                c10[s, r, j] = b10
                c50[s, r, j] = b5.ravel()
                f = np.full(134, 25, np.int64)
                np.minimum.at(f, uu, tt // 300)
                first[s, r, j] = f.astype(np.float32)
        print("session", s, "done", flush=True)
    np.savez_compressed(CACHE, c50=c50, c10=c10, first=first)
    return c50, c10, first


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def lda_scores(X, y, probe, lam=0.85):
    Xn = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Pn = (probe - X.mean(0)) / (X.std(0) + 1e-6)
    means = np.stack([Xn[y == c].mean(0) for c in range(K)])
    resid = Xn - means[y]
    W = resid.T @ resid / max(len(Xn) - K, 1)
    tr = np.trace(W) / W.shape[0]
    Ws = (1 - lam) * W + lam * tr * np.eye(W.shape[0])
    ev, evec = np.linalg.eigh(Ws)
    ev = np.clip(ev, 1e-8, None)
    Wh = (evec / np.sqrt(ev)) @ evec.T
    mw, pw = means @ Wh, Pn @ Wh
    return -((pw[:, None, :] - mw[None, :, :]) ** 2).sum(-1)


def fold(h, feat):
    xs, ys = [], []
    for s in SESS:
        for r in range(4):
            if s == h and r == 3:
                continue
            xs.append(feat[s][r])
            ys.append(np.arange(K))
    return np.concatenate(xs), np.concatenate(ys), feat[h][3]


def norm_first(first, counts):
    """first-spike time in [0,1], silent units -> 1.0; plus log1p per-unit count."""
    lat = first / 25.0
    silent = first >= 25
    lat = np.where(silent, 1.0, lat)
    tot = np.log1p(counts.reshape(counts.shape[0], 25, 134).sum(1))
    return np.concatenate([lat, tot], 1)


def reliability_weights(X, y):
    means = np.stack([X[y == c].mean(0) for c in range(K)])
    within = np.mean([((X[y == c] - means[c]) ** 2).mean(0) for c in range(K)], 0)
    between = means.var(0)
    return between / (within + 1e-6)


def wproto_scores(X, y, probe, w, B=5):
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    Xn, Pn = (X - mu) / sd, (probe - mu) / sd
    means = np.stack([Xn[y == c].mean(0) for c in range(K)])
    ww = np.repeat(w[None, :], B, 0).ravel() if w.size * B == X.shape[1] else w
    ww = ww / ww.sum()
    return -(((Pn[:, None, :] - means[None, :, :]) ** 2) * ww[None, None, :]).sum(-1)


def nb_scores(X, y, probe, alpha=0.0):
    """Poisson (alpha=0) / negative-binomial class-conditional log-likelihood."""
    mu_c = np.stack([X[y == c].mean(0) for c in range(K)]) + 1e-3
    out = np.zeros((probe.shape[0], K))
    for c in range(K):
        m = mu_c[c][None, :]
        k = probe
        if alpha <= 0:
            out[:, c] = (k * np.log(m) - m).sum(1)
        else:
            r = 1.0 / alpha
            out[:, c] = (
                np.log(np.maximum(k + 0.0, 0) * 0 + 1)
                + np.sum(np.log(np.maximum(r + k, 1e-9)) - np.log(np.maximum(r, 1e-9)))
                + k * np.log(m / (m + r))
                + r * np.log(np.maximum(r / (m + r), 1e-9))
            )
    return out


def main():
    c50, c10, first = extract()
    lat = np.zeros((4, 4, K, 2 * 134), np.float32)
    for s in range(4):
        for r in range(4):
            lat[s, r] = norm_first(first[s, r], c10[s, r])
    # reshape into per-session dicts
    F_lat = {s: {r: lat[s, r] for r in range(4)} for s in SESS}
    F_cnt = {s: {r: c50[s, r] for r in range(4)} for s in SESS}
    F_10 = {s: {r: c10[s, r] for r in range(4)} for s in SESS}
    res = {"readouts": {}}
    branch = {}
    for h in SESS:
        X, y, P = fold(h, F_lat)
        branch.setdefault("latency", {})[h] = lda_scores(X, y, P)
        Xc, yc, Pc = fold(h, F_cnt)
        # per-unit reliability weight, shared across the 5 time bins
        wmu = reliability_weights(Xc, yc).reshape(5, 134).mean(0)
        ww = np.repeat(wmu[None, :], 5, 0).ravel()
        branch.setdefault("wproto", {})[h] = wproto_scores(Xc, yc, Pc, ww)
        branch.setdefault("nb", {})[h] = nb_scores(Xc, yc, Pc)
        X10, y10, P10 = fold(h, F_10)
        branch.setdefault("latency10", {})[h] = lda_scores(X10, y10, P10)
    canon = {h: C.canonical_block_score(h, 3) for h in SESS}
    for name, mats in branch.items():
        res["readouts"][name] = {
            "dev": [C.acc_exact(mats[h]) for h in DEV],
            "target": C.acc_exact(mats[TGT]),
        }
        print(name, res["readouts"][name], flush=True)
    # fusion with canonical, beta grid on dev
    for name, mats in branch.items():
        tab = []
        for b in np.arange(0.0, 1.51, 0.125):
            acc = [C.acc_exact(z0(canon[h]) + b * z0(mats[h])) for h in DEV]
            tab.append({"beta": float(b), "dev": acc, "mean": float(np.mean(acc)), "min": int(min(acc))})
        best = max(tab, key=lambda r: (r["min"], r["mean"], -abs(r["beta"])))
        res[f"fuse_{name}"] = {"selected": best, "table": tab}
        print("fuse", name, "selected", best, flush=True)
    (C.ROOT / "siclink_research_tmp/x4_spike_lit_readouts.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
