"""X11 (v2): empirical perfect-template ceiling by extrapolating in the number of
labelled repeats per class, using the 18-bank shrinkage-LDA soup readout.

For every test block (mouse x session, repeat4) and every n in {1,2,4,8,15} we
use n randomly chosen of the 15 remaining labelled repeats per class as the
template, score the held R4 trial with the fixed shrinkage-LDA metric, z-average
the 18 banks, and measure 100-way Hungarian accuracy.  Extrapolating n -> inf
gives the accuracy unlimited template data of the same kind would buy.

The held R4 trial is never used to build a template (that leak was found and
fixed in the first version of this script).
"""
import json

import numpy as np
from scipy.optimize import curve_fit

import c100_core as C

K = 100
SESS = (0, 1, 2, 3)
LAM = 0.85
NS = (1, 2, 4, 8, 15)
SUBSETS = 12


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def blocks_excluding(h):
    return [(s, r) for s in SESS for r in range(4) if not (s == h and r == 3)]


def prep_bank(F, b, h):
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


def acc_n(preps, n, rng, subsets=SUBSETS):
    keys = sorted(preps[0][0])
    hits = []
    for _ in range(subsets):
        pick = [keys[i] for i in rng.choice(len(keys), n, replace=False)]
        mats = []
        for means, probe in preps:
            centre = np.mean([means[k] for k in pick], 0)
            mats.append(z0(-((probe[:, None, :] - centre[None, :, :]) ** 2).sum(-1)))
        hits.append(C.acc_exact(np.mean(mats, 0)))
    return float(np.mean(hits))


def sat(n, a, b, p):
    return a - b / np.power(n, p)


def main():
    rng = np.random.default_rng(20261201)
    res = {}
    for mouse in ("m1", "m2"):
        F, _ = C.hidden(mouse)
        acc = {n: [] for n in NS}
        for h in SESS:
            preps = [prep_bank(F, b, h) for b in range(18)]
            for n in NS:
                acc[n].append(acc_n(preps, n, rng))
            print(mouse, "block", h, "done", flush=True)
        curve = {n: float(np.mean(v)) for n, v in acc.items()}
        ns = np.array(sorted(curve))
        ys = np.array([curve[n] for n in ns])
        ceiling = None
        params = None
        try:
            popt, _ = curve_fit(sat, ns, ys, p0=[40.0, 20.0, 0.5], maxfev=40000)
            ceiling = float(sat(1e6, *popt))
            params = [float(x) for x in popt]
        except Exception as exc:  # noqa: BLE001
            params = str(exc)
        res[mouse] = {"curve": curve, "fit": params, "extrapolated_ceiling": ceiling,
                      "per_block": {n: v for n, v in acc.items()}}
        print(mouse, {n: round(v, 2) for n, v in curve.items()},
              "ceiling=", round(ceiling, 2) if ceiling else None, flush=True)
    (C.ROOT / "siclink_research_tmp/x11_repeat_ceiling_v2.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
