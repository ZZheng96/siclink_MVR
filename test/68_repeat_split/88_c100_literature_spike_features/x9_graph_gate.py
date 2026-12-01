"""X9: proper 7-block gate for the glyph-graph shrunk readout + canonical fusion.

Caches the per-(bank, block) whitened session/pooled/probe tensors once, then
sweeps (gamma, beta) cheaply.  Selection rule: maximin over the 7 clean dev
blocks (min absolute block accuracy, then mean, then smaller |beta|+|gamma|).
Target is scored once for the selected configuration only.
"""
import json

import numpy as np

import c100_core as C
import x2_hier_lda as X2
import x8_glyph_graph as X8

K = 100
SESS = (0, 1, 2, 3)
DEV1 = (1, 2, 3)
LAM = 0.85
ALPHA = 0.25
GAMMAS = (0.0, 0.1, 0.2, 0.3, 0.5)
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def build(mouse):
    F, _ = C.hidden(mouse)
    cache = {}
    for h in SESS:
        cache[h] = [X2.bank_block(F, b, h, LAM) for b in range(18)]
    return cache


def soup(cache, G, gamma):
    out = {}
    for h in SESS:
        mats = []
        for sess_m, pooled, probe in cache[h]:
            centre = ALPHA * sess_m + (1 - ALPHA) * ((1 - gamma) * pooled + gamma * (G @ pooled))
            mats.append(z0(-((probe[:, None, :] - centre[None, :, :]) ** 2).sum(-1)))
        out[h] = z0(np.mean(mats, 0))
    return out


def main():
    G = X8.glyph_graph("cos")
    cache1, cache2 = build("m1"), build("m2")
    canon = {h: C.canonical_block_score(h, 3) for h in SESS}
    with np.load(C.HERE / "base_scores_m2.npz") as z:
        base2 = {h: C.zscore(z["csls"][h, 3]) + C.zscore(z["column"][h, 3]) for h in SESS}
    ref1 = {h: C.acc_exact(canon[h]) for h in DEV1}
    ref2 = {h: C.acc_exact(base2[h]) for h in SESS}
    ref = {**{f"m1s{h+1}": v for h, v in ref1.items()}, **{f"m2s{h+1}": v for h, v in ref2.items()}}
    rows = []
    for gamma in GAMMAS:
        l1, l2 = soup(cache1, G, gamma), soup(cache2, G, gamma)
        for beta in BETAS:
            acc = {}
            for h in DEV1:
                acc[f"m1s{h+1}"] = C.acc_exact(z0(canon[h]) + beta * l1[h])
            for h in SESS:
                acc[f"m2s{h+1}"] = C.acc_exact(z0(base2[h]) + beta * l2[h])
            delta = {k: acc[k] - ref[k] for k in ref}
            rows.append({
                "gamma": gamma, "beta": beta, "acc": acc, "delta": delta,
                "m1_mean": float(np.mean([acc[f"m1s{h+1}"] for h in DEV1])),
                "m2_mean": float(np.mean([acc[f"m2s{h+1}"] for h in SESS])),
                "mean7": float(np.mean(list(acc.values()))),
                "min_acc": int(min(acc.values())),
                "n_pos": int(sum(v > 0 for v in delta.values())),
                "min_delta": int(min(delta.values())),
            })
            print(rows[-1], flush=True)
    best = max(rows, key=lambda r: (r["min_acc"], r["mean7"], -abs(r["beta"]) - abs(r["gamma"])))
    print("SELECTED", best)
    sel_g, sel_b = best["gamma"], best["beta"]
    # target: one evaluation of the selected configuration
    tgt_lda = soup(cache1, G, sel_g)[0]
    tgt = C.acc_exact(z0(canon[0]) + sel_b * tgt_lda)
    out = {"rows": rows, "selected": best, "reference": ref,
           "target_selected_config": tgt, "target_reference": C.acc_exact(canon[0])}
    (C.ROOT / "siclink_research_tmp/x9_graph_gate.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print("target", tgt, "ref", C.acc_exact(canon[0]))


if __name__ == "__main__":
    main()
