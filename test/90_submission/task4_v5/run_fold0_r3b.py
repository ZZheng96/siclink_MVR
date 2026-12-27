"""Round-3b fold0 screen (queued right after r3 m1): d_n=192 llw blends in det/MC on both mice, one gpu_session."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(4)

REPO = Path(r"D:\WORK\siclink")
HERE = Path(__file__).resolve().parent
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import src
assert str(src.__file__).startswith(str(REPO / "src"))

WORK = Path(r"E:\siclink_work\task4_v5")
S0 = WORK / "sims_fold0"
P3B = WORK / "r3b_p"
P3B.mkdir(parents=True, exist_ok=True)
BANK_NPZ = Path(r"D:\data\siclink\work\cache\cjk_broad_unseen_pool.npz")
GT_NPZ = REPO / "data/siclink_competition_files/siclink_chinese_character_decoding_dataset/train/pictures.npz"

COMP_SPECS = {
    "mlp": {"key": "mlpkt_rcw10_v1", "nn_type": "mlpkt", "neural": "rcw10_aux", "precond": "v4", "visual": "v1", "seeds": [11, 22, 33], "epochs": 40, "d_pca": 512},
    "fwd_gab": {"key": "fwd_gab_csw_d256_a3_sh04", "neural": "rcw10_aux", "precond": "v4", "visual": "gabor8", "d_n": 256, "alpha": 3.0, "sh": 0.4, "kind": "csw"},
    "fwd_llw_a15": {"key": "fwdvar_fg_llw_a15", "neural": "rcw10_aux", "precond": "v4", "visual": "gabor8", "d_n": 256, "alpha": 1.5, "sh": 0.4, "kind": "llw"},
    "fwd_llw_dn192": {"key": "fwdvar_rcw10_aux_llw_dn192_a15", "neural": "rcw10_aux", "precond": "v4", "visual": "gabor8", "d_n": 192, "alpha": 1.5, "sh": 0.4, "kind": "llw"},
}

SIM_WEIGHTS = {
    "dn192mix": {"fwd_llw_dn192": 0.35, "fwd_llw_a15": 0.35, "mlp": 0.3},
    "dn192_fg_mix": {"fwd_llw_dn192": 0.4, "fwd_gab": 0.3, "mlp": 0.3},
}

DET_KW = dict(param_mode="gray", init_mode="pmean", top_mask_k=24, m_cache=24, deterministic_k=24, n_steps=40, lr=0.10, pad=12, batch_rows=8, align_shift=True)
MC_KW = dict(param_mode="gray", init_mode="pmean", top_mask_k=96, m_cache=96, n_steps=40, mc_k=8, lr=0.12, pad=12, batch_rows=16, align_shift=True)

JOBS = [
    ("det24_dn192mix_T05", "dn192mix", dict(DET_KW, T=0.5)),
    ("det24_dn192mix_T04", "dn192mix", dict(DET_KW, T=0.4)),
    ("mc_dn192mix_T04", "dn192mix", dict(MC_KW, T=0.4)),
    ("det24_dn192fg_T05", "dn192_fg_mix", dict(DET_KW, T=0.5)),
]

POST16 = {"mode": "pow", "exp": 1.6, "gain": 1.12}
POST22 = {"mode": "pow", "exp": 2.2, "gain": 1.12}


def row_std(a):
    a = np.asarray(a, dtype=np.float32)
    return ((a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)).astype(np.float32)


def save_json(fp: Path, obj):
    tmp = fp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(fp)


def build_sim(mouse: str, weights: dict) -> np.ndarray:
    acc, ws = None, 0.0
    for k, w in weights.items():
        s = row_std(np.load(S0 / f"{mouse}__{COMP_SPECS[k]['key']}.npy"))
        acc = float(w) * s if acc is None else acc + float(w) * s
        ws += float(w)
    return row_std(acc / ws)


def main():
    t0 = time.time()
    from gpu_lock import gpu_session
    from compact_eocf import compact_eocf, official_score_u8_np
    from fast_eocf import apply_post, expected_ocf_matrix

    perm = np.random.default_rng(2026).permutation(2748)
    f0 = perm[:550]
    gt = (np.load(GT_NPZ)["images"] >= 128).astype(np.float32)[f0]
    bank = (np.load(BANK_NPZ)["images"] >= 128).astype(np.float32)

    save_json(WORK / "r3b_recipes.json", {"comp_specs": COMP_SPECS, "sim_weights": SIM_WEIGHTS})
    fused = {m: {s: build_sim(m, w) for s, w in SIM_WEIGHTS.items()} for m in ("mice1", "mice2")}

    res_fp = WORK / "r3b_res.json"
    res = json.loads(res_fp.read_text(encoding="utf-8")) if res_fp.exists() else {"mice1": {}, "mice2": {}}

    with gpu_session(poll_s=0.1):
        try:
            torch.cuda.empty_cache()
            for mouse in ("mice1", "mice2"):
                res.setdefault(mouse, {})
                for tag, sname, ekw in JOBS:
                    if tag in res[mouse] and (P3B / f"{mouse}__{tag}.npy").exists():
                        continue
                    ts = time.time()
                    try:
                        torch.cuda.empty_cache()
                        P = compact_eocf(fused[mouse][sname], bank, seed=101, **ekw)["final"].astype(np.float32)
                        np.save(P3B / f"{mouse}__{tag}.npy", P)
                        arr16 = apply_post(P, **POST16)
                        arr22 = apply_post(P, **POST22)
                        v16 = official_score_u8_np(arr16, gt, batch_size=128)
                        v22 = official_score_u8_np(arr22, gt, batch_size=128)
                        res[mouse][tag] = {
                            "sim_name": sname, "weights": SIM_WEIGHTS[sname], "eocf_kw": ekw,
                            "pow16": round(float(v16.mean()), 4), "pow22": round(float(v22.mean()), 4),
                            "vec16": [round(float(x), 4) for x in v16], "elapsed": round(time.time() - ts, 1),
                        }
                        save_json(res_fp, res)
                        print(f"[r3b {mouse} {tag}] pow16={v16.mean():.4f} pow22={v22.mean():.4f} ({time.time()-ts:.0f}s, total {time.time()-t0:.0f}s)", flush=True)
                        del P, arr16, arr22
                    except Exception as e:
                        torch.cuda.empty_cache()
                        print(f"[r3b {mouse} {tag}] ERROR: {type(e).__name__}: {e}", flush=True)
                    gc.collect()

                # quick fixed-post pow16 pool selection on r3b candidates + structural averages + top1
                names, arrs, vecs_l = [], [], []
                Ps = {}
                for tag in res[mouse]:
                    P = np.load(P3B / f"{mouse}__{tag}.npy")
                    Ps[tag] = P
                    arrs.append(apply_post(P, **POST16).astype(np.float32))
                    names.append(tag)
                    vecs_l.append(np.array(res[mouse][tag]["vec16"], dtype=np.float64))
                avgs = {
                    "avg_all4": [t for t, _, _ in JOBS if t in Ps],
                    "avg_det3": [t for t in ("det24_dn192mix_T05", "det24_dn192mix_T04", "det24_dn192fg_T05") if t in Ps],
                    "avg_det05_mc": [t for t in ("det24_dn192mix_T05", "mc_dn192mix_T04") if t in Ps],
                }
                for aname, members in avgs.items():
                    if not members:
                        continue
                    Pa = sum(Ps[m] for m in members) / len(members)
                    np.save(P3B / f"{mouse}__{aname}.npy", Pa.astype(np.float32))
                    arr16 = apply_post(Pa, **POST16)
                    v16 = official_score_u8_np(arr16, gt, batch_size=128)
                    arrs.append(arr16.astype(np.float32))
                    names.append(aname)
                    vecs_l.append(np.asarray(v16, dtype=np.float64))
                    res[mouse][aname] = {"kind": "avg", "members": members, "pow16": round(float(v16.mean()), 4), "vec16": [round(float(x), 4) for x in v16]}
                    print(f"[r3b {mouse} {aname}] pow16={v16.mean():.4f} members={members}", flush=True)
                save_json(res_fp, res)

                t1_img = bank[fused[mouse]["dn192mix"].argmax(1)].astype(np.float32)
                v_t1 = official_score_u8_np(t1_img, gt, batch_size=128)
                arrs.append(t1_img)
                names.append("top1_dn192mix")
                vecs_l.append(np.asarray(v_t1, dtype=np.float64))

                cands_np = np.stack(arrs, axis=1).astype(np.float32)
                Cmat = np.stack(vecs_l, axis=1)
                sel_res = {
                    "names": names,
                    "per_cand_pow16": {names[i]: round(float(Cmat[:, i].mean()), 4) for i in range(len(names))},
                    "oracle": round(float(Cmat.max(1).mean()), 4),
                    "best_single": round(float(Cmat.mean(0).max()), 4),
                }
                for T_sel in (0.3, 0.45):
                    for al in (False, True):
                        es = expected_ocf_matrix(cands_np, fused[mouse]["dn192mix"], bank, T_sel=T_sel, m_top=32, align_shift=al, batch_rows=8, pad=12)
                        rank = np.argsort(-es.mean(0))
                        for topn in (4, 6, len(names)):
                            if topn > len(names):
                                continue
                            rk = rank[:topn]
                            gi = rk[np.argmax(es[:, rk], axis=1)]
                            sel_res[f"sel__T{T_sel}__al{int(al)}__top{topn}"] = round(float(Cmat[np.arange(len(gt)), gi].mean()), 4)
                        del es
                        torch.cuda.empty_cache()
                save_json(WORK / f"r3b_bayes_{mouse}.json", sel_res)
                top = sorted([(v, k) for k, v in sel_res.items() if k.startswith("sel__")], key=lambda x: -x[0])[:6]
                print(f"[r3b bayes {mouse}] oracle={sel_res['oracle']} best_single={sel_res['best_single']} top={top}", flush=True)
        finally:
            torch.cuda.empty_cache()
    print(f"[r3b] ALL DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
