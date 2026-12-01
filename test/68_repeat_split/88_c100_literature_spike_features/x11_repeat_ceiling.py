"""X11: empirical perfect-template ceiling by extrapolating in the number of
labelled repeats per class.

For every test block (mouse x session, repeat4) we use n randomly chosen of the
15 remaining labelled repeats per class as the class template, score the held
R4 trial with a fixed shrinkage-LDA metric, and measure 100-way Hungarian
accuracy.  Fitting acc(n) and extrapolating n -> infinity gives the accuracy
that unlimited template data of the same kind would buy, i.e. the ceiling of
this readout family without any generative assumption.

If the extrapolated ceiling is below 40, the 40/100 stage line is unreachable
by better template estimation alone.
"""
import json

import numpy as np
from scipy.optimize import curve_fit

import c100_core as C
import x2_hier_lda as X2

K = 100
SESS = (0, 1, 2, 3)
LAM = 0.85
NS = (1, 2, 4, 8, 15)
SUBSETS = 15


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def blocks_excluding(h):
    return [(s, r) for s in SESS for r in range(4) if not (s == h and r == 3)]


def prep(F, b, h):
    """Return per-block (block mean, probe) in the fixed whitened metric."""
    ci, si = divmod(b, 3)
    feats = {(s, r): F[ci, si, s, r].astype(np.float64) for s in SESS for r in range(4)}
    train = [feats[s, r] for (s, r) in blocks_excluding(h)]
    X = np.concatenate(train)
    y = np.tile(np.arange(K), len(train))
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    pooled = np.stack([Xn[y == c].mean(0) for c in range(K)])
    resid = Xn - pooled[y]
    W = resid.T @ resid / max(len(Xn) - K, 1)
    tr = np.trace(W) / W.shape[0]
    Ws = (1 - LAM) * W + LAM * tr * np.eye(W.shape[0])
    ev, evec = np.linalg.eigh(Ws)
    ev = np.clip(ev, 1e-8, None)
    Wh = (evec / np.sqrt(ev)) @ evec.T
    means = {sr: ((feats[sr] - mu) / sd) @ Wh for sr in feats if sr != (h, 3)}
    probe = ((feats[h, 3] - mu) / sd) @ Wh
    return means, probe


def acc_n(means, probe, n, rng, subsets=SUBSETS):
    keys = list(means)
    hits = []
    for _ in range(subsets):
        pick = [keys[i] for i in rng.choice(len(keys), n, replace=False)]
        centre = np.mean([means[k] for k in pick], 0)
        sc = -((probe[:, None, :] - centre[None, :, :]) ** 2).sum(-1)
        hits.append(C.acc_exact(sc))
    return float(np.mean(hits))


def sat(n, a, b, p):
    return a - b / np.power(n, p)


def main():
    rng = np.random.default_rng(20261201)
    for mouse in ("m1", "m2"):
        F, _ = C.hidden(mouse)
        acc = {n: [] for n in NS}
        for h in SESS:
            means, probe = prep(F, 0, h)
            for n in NS:
                acc[n].append(acc_n(means, probe, n, rng))
        curve = {n: float(np.mean(v)) for n, v in acc.items()}
        ns = np.array(sorted(curve))
        ys = np.array([curve[n] for n in ns])
        ceiling = None
        try:
            popt, _ = curve_fit(sat, ns, ys, p0=[45.0, 20.0, 0.5], maxfev=20000)
            ceiling = float(sat(1e6, *popt))
            params = [float(x) for x in popt]
        except Exception as exc:  # noqa: BLE001
            params = str(exc)
        print(mouse, {n: round(v, 2) for n, v in curve.items()},
              "extrapolated ceiling=", round(ceiling, 2) if ceiling else None, flush=True)
        (C.ROOT / f"siclink_research_tmp/x11_ceiling_{mouse}.json").write_text(
            json.dumps({"curve": curve, "fit": params,
                        "extrapolated_ceiling": ceiling}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
