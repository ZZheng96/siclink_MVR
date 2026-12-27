"""Phase 1: fast surrogate screening of binary decoding rules on exact-verified T3/T2 baseline LLs.

Uses O_HYB and O_NEAR only for screening; each (kind, tau, util) group runs in its own short gpu_session.
No external sources; bowen excluded everywhere.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = Path(r"D:\WORK\siclink")
V10_SRC = REPO / "test" / "90_submission" / "v10_port" / "src"
for p in (str(REPO), str(REPO / "test" / "90_submission"), str(HERE), r"D:\data\siclink\work"):
    if p not in sys.path:
        sys.path.insert(0, p)
if str(V10_SRC) not in sys.path:
    sys.path.append(str(V10_SRC))

import src
assert str(src.__file__).startswith(str(REPO / "src")), src.__file__

from gpu_lock import gpu_session

O_HYB = np.load(r"D:\data\siclink\work\cache\ocf_t3boost_hybrid_2748.npy").astype(np.float32)
O_NEAR = np.load(r"D:\data\siclink\work\cache\ocf_near_exact_2748.npy").astype(np.float32)
GT = np.arange(2748)


def sinkhorn_L(L0, tau: float, n_iters: int = 40):
    import torch
    Lg = L0 / max(tau, 1e-6)
    Lg = Lg - Lg.max(dim=2, keepdim=True).values
    B, N = Lg.shape[0], Lg.shape[1]
    log_u = torch.zeros((B, N), device=Lg.device)
    log_v = torch.zeros((B, N), device=Lg.device)
    for _ in range(n_iters):
        log_u = -torch.logsumexp(Lg + log_v[:, None, :], dim=2)
        log_v = -torch.logsumexp(Lg + log_u[:, :, None], dim=1)
    return Lg + log_u[:, :, None] + log_v[:, None, :]


def screen_one_ll_set(name: str, lls: dict, fold_keys: list, base_mode: str, spec_fn):
    specs = spec_fn()
    # group specs by (kind, tau, util)
    groups = {}
    for idx, sp in enumerate(specs):
        gkey = (sp["kind"], float(sp.get("tau", 1.0)), sp.get("util", "hyb"))
        groups.setdefault(gkey, []).append((idx, sp))

    preds_by_idx = {i: {} for i in range(len(specs))}
    t0 = time.time()
    for (kind, tau, util), items in groups.items():
        with gpu_session(poll_s=0.15, verbose=False):
            import torch
            torch.cuda.empty_cache()
            OT = torch.as_tensor((O_HYB if util == "hyb" else O_NEAR).T, dtype=torch.float32, device="cuda:0")
            for k in fold_keys:
                L0 = torch.as_tensor(lls[k][None], dtype=torch.float32, device="cuda:0")
                if kind == "argmax":
                    p = L0[0].argmax(1).cpu().numpy().astype(np.int64)
                    for idx, sp in items:
                        preds_by_idx[idx][k] = p
                    continue
                if kind == "sk":
                    S = sinkhorn_L(L0, tau)
                    p = S[0].argmax(0).cpu().numpy().astype(np.int64)
                    for idx, sp in items:
                        preds_by_idx[idx][k] = p
                    continue
                if kind == "mbrsk":
                    S = sinkhorn_L(L0, tau)
                    P = torch.softmax(S, dim=2)
                elif kind == "mbrsm":
                    P = torch.softmax(L0 / max(tau, 1e-6), dim=2)
                else:
                    raise ValueError(kind)
                A0 = torch.bmm(P, OT[None])[0]  # (G,G) -> careful: P is (1,G,G), OT is (G,G); bmm(P, OT) -> (1,G,G)
                P0 = P[0]
                for idx, sp in items:
                    lam = float(sp.get("lam", 0.0))
                    sc = A0 if lam == 0.0 else A0 + (lam * 100.0) * P0
                    preds_by_idx[idx][k] = sc.argmax(1).cpu().numpy().astype(np.int64)
                del L0, P, A0
            torch.cuda.empty_cache()
        print(f"  [{name}] group {kind} tau={tau} util={util} ({len(items)} specs) done, elapsed {time.time()-t0:.0f}s", flush=True)

    m_list = sorted({k[0] for k in fold_keys})
    s_list = sorted({k[1] for k in fold_keys})
    s_half = 2 if len(s_list) == 4 else 1
    mid_s = sorted(set(s_list[:s_half])), sorted(set(s_list[s_half:]))

    rows = []
    for i, sp in enumerate(specs):
        pr = preds_by_idx[i]
        hyb = np.array([float(O_HYB[pr[k], GT].mean()) for k in fold_keys])
        acc = np.array([float((pr[k] == GT).mean()) for k in fold_keys])
        idx_m = {m: [j for j, k in enumerate(fold_keys) if k[0] == m] for m in m_list}
        idx_s0 = [j for j, k in enumerate(fold_keys) if k[1] in mid_s[0]]
        idx_s1 = [j for j, k in enumerate(fold_keys) if k[1] in mid_s[1]]
        row = dict(sp)
        row["hyb_mean"] = round(float(hyb.mean()), 4)
        row["acc_mean"] = round(float(acc.mean()), 4)
        for m in m_list:
            row[f"hyb_{m}"] = round(float(hyb[idx_m[m]].mean()), 4)
        row["hyb_sfirst"] = round(float(hyb[idx_s0].mean()), 4)
        row["hyb_slast"] = round(float(hyb[idx_s1].mean()), 4)
        row["_fold_hyb"] = hyb.tolist()
        rows.append(row)

    # Save all preds compactly as int16 in one npz? 180*8*2748*2 bytes ~ 8MB -> tiny! Save all for exact selection.
    out_dir = Path(r"E:\siclink_work\t23_eocf")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{name}_phase1_rows.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    np.savez(out_dir / f"{name}_phase1_all_preds.npz", **{
        f"p{i}__{k[0]}_s{k[1]}": preds_by_idx[i][k].astype(np.int16)
        for i in range(len(specs)) for k in fold_keys
    })

    rows_sorted = sorted(rows, key=lambda r: -r["hyb_mean"])
    print(f"\n===== {name} surrogate top 25 (by O_HYB lookup) =====", flush=True)
    mkeys = [f"hyb_{m}" for m in m_list]
    b = next(r for r in rows if r.get("is_base"))
    print(f"BASE: {b['mode']} hyb={b['hyb_mean']:.4f} acc={b['acc_mean']:.4f} m1={b.get('hyb_mice1')} m2={b.get('hyb_mice2')} sA={b['hyb_sfirst']:.3f} sB={b['hyb_slast']:.3f}", flush=True)
    for r in rows_sorted[:25]:
        tag = "BASE" if r.get("is_base") else "    "
        print(f"{tag} {r['mode']:26s} | hyb={r['hyb_mean']:.4f} acc={r['acc_mean']:.4f} | " +
              " ".join(f"{k[4:]}={r[k]:.3f}" for k in mkeys) + f" sA={r['hyb_sfirst']:.3f} sB={r['hyb_slast']:.3f}", flush=True)
    return rows


def t3_specs():
    out = [{"mode": "base_mbrsk_t0.65", "kind": "mbrsk", "tau": 0.65, "lam": 0.0, "util": "hyb", "is_base": True}]
    out.append({"mode": "argmax", "kind": "argmax", "tau": 1.0})
    for tau in (0.25, 0.35, 0.5, 0.65, 0.8, 1.0, 1.3):
        out.append({"mode": f"sk_t{tau:g}", "kind": "sk", "tau": tau})
    for util in ("hyb", "near"):
        for tau in (0.3, 0.45, 0.6, 0.8, 1.0, 1.3):
            out.append({"mode": f"mbrsk_t{tau:g}_{util}", "kind": "mbrsk", "tau": tau, "lam": 0.0, "util": util})
            for lam in (0.02, 0.05, 0.1, 0.2, 0.35, 0.5):
                out.append({"mode": f"hbrsk_t{tau:g}_b{lam:g}_{util}", "kind": "mbrsk", "tau": tau, "lam": lam, "util": util})
            for lam in (-0.05, -0.1, -0.2):
                out.append({"mode": f"hbrsk_t{tau:g}_bm{abs(lam):g}_{util}", "kind": "mbrsk", "tau": tau, "lam": lam, "util": util})
    for tau in (0.5, 0.8, 1.2, 1.8):
        for lam in (0.0, 0.1, 0.3, 0.6, 1.0):
            out.append({"mode": f"hbrsm_t{tau:g}_b{lam:g}", "kind": "mbrsm", "tau": tau, "lam": lam, "util": "hyb"})
    return out


def t2_specs():
    out = [
        {"mode": "base_sk_t0.5", "kind": "sk", "tau": 0.5, "is_base": True},
        {"mode": "argmax", "kind": "argmax", "tau": 1.0},
    ]
    for tau in (0.25, 0.35, 0.5, 0.65, 0.8, 1.0, 1.3):
        out.append({"mode": f"sk_t{tau:g}", "kind": "sk", "tau": tau})
    for util in ("hyb", "near"):
        for tau in (0.3, 0.45, 0.6, 0.8, 1.0, 1.3):
            out.append({"mode": f"mbrsk_t{tau:g}_{util}", "kind": "mbrsk", "tau": tau, "lam": 0.0, "util": util})
            for lam in (0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2):
                out.append({"mode": f"hbrsk_t{tau:g}_b{lam:g}_{util}", "kind": "mbrsk", "tau": tau, "lam": lam, "util": util})
    for tau in (0.4, 0.7, 1.0, 1.5):
        for lam in (0.0, 0.1, 0.3, 0.6, 1.0):
            out.append({"mode": f"hbrsm_t{tau:g}_b{lam:g}", "kind": "mbrsm", "tau": tau, "lam": lam, "util": "hyb"})
    return out


def build_t2_oof_lls(folds=(3, 4)):
    from fusion_pipeline import load_t2_sources, calibrate_sources_ll, blend_ll
    raw_t2 = load_t2_sources()
    raw_t2.pop("bowen", None)
    from pack_v6_fusion import add_v6_milestone_sources
    add_v6_milestone_sources(raw_t2, None)
    cal34 = calibrate_sources_ll(raw_t2, folds=(3, 4))
    w_pair = [("v6_full8_noa2_mg49", 0.6), ("nc_ans_t10", 0.2), ("nc_pow_t10", 0.2)]
    lls = {}
    for m in ("mice1", "mice2"):
        for s in (3, 4):
            lls[(m, s)] = blend_ll(cal34, w_pair, m, "oof", s)
    return lls, raw_t2


def main():
    t2_lls34, _ = build_t2_oof_lls((3, 4))
    screen_one_ll_set("t2_s34", t2_lls34, [(m, s) for m in ("mice1", "mice2") for s in (3, 4)], "sk_t0.5", t2_specs)


if __name__ == "__main__":
    main()
