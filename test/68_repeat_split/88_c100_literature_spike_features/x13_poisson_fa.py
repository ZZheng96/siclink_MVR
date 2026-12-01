"""X13: Poisson count-likelihood latent-factor backbone (GPFA-style, lean).

Mechanism (literature's top-ranked untried family): model the 50 ms spike counts
with a low-rank Poisson rate  log lam[n,t,i] = mu[t,i] + sum_k v[n,k] u[k,t,i],
fit by alternating Poisson Newton steps on the labelled repeats of the 100
classes, and score the held R4 trial from the denoised representation instead of
raw counts.  Two readouts:
  (a) latent trajectory v (d dims),
  (b) fitted log-rate lam_hat (670 dims, low rank).
Readout = shrinkage LDA (lambda=0.85).  Gate on the 7 clean dev blocks only.
"""
import json

import numpy as np

import c100_core as C

K = 100
SESS = (0, 1, 2, 3)
DEV1 = (1, 2, 3)
D_FACTORS = 12
L2 = 0.02
ITERS = 6


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def load_counts(mouse):
    if mouse == "m1":
        with np.load(C.ROOT / "siclink_research_tmp/m1_c100_counts.npz") as z:
            return z["c50"].reshape(4, 4, K, 5, 134)
    with np.load(C.ROOT / "siclink_research_tmp/m2_c100_lat25.npz") as z:
        fine = z["fine"].reshape(4, 4, K, 25, 78)
    return fine.reshape(4, 4, K, 5, 5, 78).sum(3)


def blocks_excluding(h):
    return [(s, r) for s in SESS for r in range(4) if not (s == h and r == 3)]


def logpca_warmstart(X, d):
    mu = X.mean(0) + 1e-3
    Y = np.log(X + 0.5) - np.log(mu)
    U_, S_, Vt = np.linalg.svd(Y, full_matrices=False)
    return U_[:, :d] * S_[:d], Vt[:d] * mu.mean()


def poisson_fit(X, d, iters=ITERS):
    n, D = X.shape
    mu = X.mean(0) + 1e-3
    off = np.log(mu)
    V, U = logpca_warmstart(X, d)          # V (n,d), U (d,D)
    Ut = U.T
    for _ in range(iters):
        # V step (per-trial Newton, U fixed)
        lam = np.exp(np.clip(off[None, :] + V @ U, -8, 4))
        B = lam[:, :, None] * Ut[None, :, :]
        H = np.einsum("nfi,fj->nij", B, Ut) + 1e-6 * np.eye(d)[None]
        g = (X - lam) @ Ut
        V = V + np.linalg.solve(H, g[:, :, None])[:, :, 0]
        # U step (per-feature Newton, V fixed)
        lam = np.exp(np.clip(off[None, :] + V @ U, -8, 4))
        B = lam[:, :, None] * V[:, None, :]
        H = np.einsum("nfi,nj->fij", B, V) + L2 * np.eye(d)[None]
        g = (X - lam).T @ V
        U = U + np.linalg.solve(H, g[:, :, None])[:, :, 0].T
    return V, U, off


def infer_v(X, U, off, d, iters=25):
    V = np.zeros((X.shape[0], d))
    Ut = U.T
    for _ in range(iters):
        lam = np.exp(np.clip(off[None, :] + V @ U, -8, 4))
        B = lam[:, :, None] * Ut[None, :, :]
        H = np.einsum("nfi,fj->nij", B, Ut) + 1e-6 * np.eye(d)[None]
        g = (X - lam) @ Ut
        V = V + np.linalg.solve(H, g[:, :, None])[:, :, 0]
    return V


def lda_scores(X, y, probe, lam=0.85):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn, Pn = (X - mu) / sd, (probe - mu) / sd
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


def main():
    res = {}
    scores = {}
    for mouse in ("m1", "m2"):
        Cnt = load_counts(mouse)
        rows = {}
        for h in SESS:
            tr = [Cnt[s, r] for (s, r) in blocks_excluding(h)]
            X = np.concatenate([t.reshape(K, -1) for t in tr]).astype(np.float64)
            y = np.tile(np.arange(K), len(tr))
            probe = Cnt[h, 3].reshape(K, -1).astype(np.float64)
            V, U, off = poisson_fit(X, D_FACTORS)
            Vp = infer_v(probe, U, off, D_FACTORS)
            lam_hat = np.log(np.exp(np.clip(off[None, :] + Vp @ U, -8, 4)) + 1e-3)
            rows[h] = {
                "latent": lda_scores(V, y, Vp),
                "rate": lda_scores(V @ U, y, lam_hat),
            }
            print(mouse, "block", h, "done", flush=True)
        scores[mouse] = {name: {h: rows[h][name] for h in SESS} for name in ("latent", "rate")}
        res[mouse] = {
            name: {h: C.acc_exact(rows[h][name]) for h in SESS}
            for name in ("latent", "rate")
        }
        print(mouse, res[mouse], flush=True)
    # fusion with the existing references
    with np.load(C.HERE / "base_scores_m2.npz") as z:
        base2 = {h: C.zscore(z["csls"][h, 3]) + C.zscore(z["column"][h, 3]) for h in SESS}
    canon = {h: C.canonical_block_score(h, 3) for h in SESS}
    fusion = {}
    for name in ("latent", "rate"):
        for beta in (0.0, 0.25, 0.5, 1.0):
            m1 = [C.acc_exact(z0(canon[h]) + beta * z0(scores["m1"][name][h])) for h in DEV1]
            m2 = [C.acc_exact(z0(base2[h]) + beta * z0(scores["m2"][name][h])) for h in SESS]
            fusion[f"{name}_b{beta}"] = {"m1": m1, "m2": m2}
            print(name, "beta", beta, "m1", m1, "m2", m2, flush=True)
    res["fusion"] = fusion
    (C.ROOT / "siclink_research_tmp/x13_poisson_fa.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
