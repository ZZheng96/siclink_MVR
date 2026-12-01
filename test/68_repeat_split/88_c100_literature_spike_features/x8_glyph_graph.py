"""X8: glyph-graph structured shrinkage of same-session class means.

Mechanism: with only ~15 labelled repeats per class the class centre is noisy.
Visually similar glyphs evoke similar population responses (exp 64: within-family
cosine above chance), so a graph-regularised centre
    m_c = a*session_c + (1-a)*[(1-g)*pooled_c + g*sum_j S_cj pooled_j / sum_j S_cj]
with S from the public 64x64 glyph gallery should reduce variance at the cost of
bias.  g is chosen on dev only.  Readout metric = shrinkage LDA (lambda=0.85).

Also records a negative diagnostic: the production encoding prototypes
(repeat_bench_v1/*/task3/*/encoding_prototypes.npy) are essentially uncorrelated
with the empirical class means (class-centred r=0.03), so they are not usable as
a shrinkage prior.
"""
import json

import numpy as np

import c100_core as C
import x2_hier_lda as X2

K = 100
SESS = (0, 1, 2, 3)
DEV1 = (1, 2, 3)
GAMMAS = (0.0, 0.1, 0.2, 0.3, 0.5)
ALPHA = 0.25
LAM = 0.85
GALLERY = (C.ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/"
           "siclink_chinese_character_decoding_dataset/train/pictures.npz")


def glyph_graph(kind="cos"):
    with np.load(GALLERY) as z:
        img = z["images"][:K].astype(np.float64).reshape(K, -1) / 255.0
    x = img - img.mean(1, keepdims=True)
    if kind == "cos":
        n = np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
        s = (x / n) @ (x / n).T
    else:  # RBF on L2
        d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1)
        s = np.exp(-d2 / (2 * np.median(d2)))
    np.fill_diagonal(s, 0.0)
    s = np.clip(s, 0.0, None)
    return s / (s.sum(1, keepdims=True) + 1e-12)


def graph_scores(F, b, h, lam, G, gamma):
    sess_m, pooled, probe = X2.bank_block(F, b, h, lam)
    centre = ALPHA * sess_m + (1 - ALPHA) * ((1 - gamma) * pooled + gamma * (G @ pooled))
    return -((probe[:, None, :] - centre[None, :, :]) ** 2).sum(-1)


def z0(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def soup(mouse, G, gamma):
    F, _ = C.hidden(mouse)
    out = {}
    for h in SESS:
        mats = []
        for b in range(18):
            mats.append(z0(graph_scores(F, b, h, LAM, G, gamma)))
        out[h] = z0(np.mean(mats, 0))
    return out


def main():
    res = {"prototype_prior": {}, "graph": {}}
    # diagnostic: encoding prototypes vs empirical class means
    proto = np.load(C.ROOT / "data/derived/repeat_bench_v1/e53_50e9/task3/mice1/"
                   "encoding_prototypes.npy")[:K]
    with np.load(C.ROOT / "siclink_research_tmp/m1_c100_counts.npz") as z:
        c50 = z["c50"]
    pooled = c50.reshape(-1, K, c50.shape[-1]).mean(0)

    def ccor(a, b):
        a = a - a.mean(0)
        b = b - b.mean(0)
        return float(((a / (a.std(0) + 1e-9)) * (b / (b.std(0) + 1e-9))).mean())

    res["prototype_prior"] = {
        "class_centred_corr_prototype_vs_pooled_mean": ccor(proto, pooled),
        "class_centred_corr_session_mean_vs_other_sessions": float(np.mean([
            ccor(c50[s, :3].mean(0), np.mean([c50[t, :3].mean(0) for t in SESS if t != s], 0))
            for s in SESS])),
        "class_centred_corr_session_mean_vs_R4": float(np.mean([
            ccor(c50[s, :3].mean(0), c50[s, 3]) for s in SESS])),
        "verdict": "encoding prototypes carry no class-specific signal (r~0.03); not usable as prior",
    }
    print(res["prototype_prior"], flush=True)

    G = glyph_graph("cos")
    with np.load(C.HERE / "base_scores_m2.npz") as z:
        base2 = {h: C.zscore(z["csls"][h, 3]) + C.zscore(z["column"][h, 3]) for h in SESS}
    canon = {h: C.canonical_block_score(h, 3) for h in SESS}
    for gamma in GAMMAS:
        m1 = soup("m1", G, gamma)
        m2 = soup("m2", G, gamma)
        row = {
            "gamma": gamma,
            "m1_standalone": [C.acc_exact(m1[h]) for h in DEV1],
            "m1_fused": [C.acc_exact(z0(canon[h]) + 0.5 * m1[h]) for h in DEV1],
            "m2_standalone": [C.acc_exact(m2[h]) for h in SESS],
            "m2_fused": [C.acc_exact(z0(base2[h]) + 0.5 * m2[h]) for h in SESS],
        }
        res["graph"][str(gamma)] = row
        print(row, flush=True)
    (C.ROOT / "siclink_research_tmp/x8_glyph_graph.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
