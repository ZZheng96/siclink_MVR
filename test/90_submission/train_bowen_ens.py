"""Train clean-room forward-CNN ensemble (public Bowen1314 spec) for T1/T2/T3 and evaluate CV.

Checkpoints are cached per (task_tag, mouse, fold_or_full, seed) so reruns never retrain existing models.
"""
from __future__ import annotations

import argparse
import sys
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent / "v10_port" / "src"))
from siclink_core import CalibratedWhitenedScorer, sinkhorn_log
from pair_ocf import score_pairs_exact, score_many
from bowen_forward import BowenEncoder, load_mouse_features, ROOT

OUT_ROOT = Path(r"D:\data\siclink\work\bowen_ens")
CACHE_DIR = Path(r"D:\data\siclink\work\bowen_feats")
EXACT_OCF_PROXY = Path(r"D:\data\siclink\work\cache\ocf_fast_proxy_2748.npy")


def fit_bowen_model(X_imgs: np.ndarray, Y_list: list[np.ndarray], epochs: int, depth: int, seed: int, ckpt_path: Path):
    if ckpt_path.exists():
        obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = obj["model"].cuda().eval()
        print(f"  [cache] {ckpt_path.name}", flush=True)
        return model
    t0 = time.time()
    nu = Y_list[0].shape[2]
    S = len(Y_list)
    D = nu * 5
    model = BowenEncoder(nu, S, depth=depth, rank=3, ntb=3).cuda()
    X_t = torch.as_tensor(X_imgs, dtype=torch.float32, device="cuda")
    Y_t = [torch.as_tensor(y, dtype=torch.float32, device="cuda") for y in Y_list]
    # initial diagonal inverse variance from repeat residuals
    res0 = np.concatenate([(y - y.mean(1, keepdims=True)).reshape(-1, D) for y in Y_list], 0) * np.sqrt(Y_list[0].shape[1] / max(Y_list[0].shape[1] - 1, 1))
    v0 = np.maximum(res0.var(0), 1e-3)
    W_mahal = torch.tensor(np.diag(1.0 / v0), dtype=torch.float32, device="cuda")
    W_mahal = W_mahal * (D / torch.trace(W_mahal))

    bs = 64
    steps_per_ep = int(np.ceil(X_imgs.shape[0] / bs))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * steps_per_ep, pct_start=0.25)
    N = X_imgs.shape[0]
    all_chars = np.arange(N)
    gen = torch.Generator(device="cuda").manual_seed(seed)

    for ep in range(epochs):
        perm = torch.randperm(N, generator=gen, device="cuda")
        model.train()
        for st in range(0, N, bs):
            idx = perm[st:st + bs]
            xb = X_t[idx].clone()
            dy = int(torch.randint(-1, 2, (1,), generator=gen, device="cuda").item())
            dx = int(torch.randint(-1, 2, (1,), generator=gen, device="cuda").item())
            if dy or dx:
                xb = torch.roll(xb, (dy, dx), (-2, -1))
            reps = torch.stack([torch.randint(0, Y_t[s].shape[1], (len(idx),), generator=gen, device="cuda") for s in range(S)])
            outs = m_out = model.forward_all_sessions(xb)
            loss = torch.tensor(0.0, device="cuda")
            for s in range(S):
                yb = Y_t[s][idx, reps[s]]
                d = (outs[s] - yb).flatten(1)
                loss = loss + (((d @ W_mahal) * d).mean()) / S
            reg = 1e-3 * model.mask.abs().mean() + 0.05 * (model.mask_delta.square().mean() + model.tb_delta.square().mean())
            (loss + reg).backward()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        # refresh Mahalanobis metric after epoch 15 and every 25 epochs
        if ep in (15, 45, 75):
            model.eval()
            with torch.no_grad():
                rs = []
                for s in range(S):
                    preds = []
                    for cst in range(0, N, 256):
                        preds.append(model(X_t[cst:cst + 256], sess_idx=s).flatten(1))
                    pm = torch.cat(preds, 0)
                    ym = Y_t[s].mean(1).flatten(1)
                    rs.append((ym - pm).cpu().numpy())
                R = np.concatenate(rs, 0)
                Scov = np.cov(R.T)
                Sa = 0.4 * Scov + 0.6 * np.diag(np.diag(Scov)) + 1e-4 * np.eye(D)
                eig, vec = np.linalg.eigh(Sa)
                Wm = (vec * (1.0 / np.maximum(eig, 1e-5))) @ vec.T
                Wm = Wm * (D / np.trace(Wm))
                W_mahal = torch.tensor(Wm, dtype=torch.float32, device="cuda")
    model.eval()
    torch.save({"model": model.cpu(), "nu": nu, "S": S, "depth": depth, "seed": seed}, ckpt_path)
    model.cuda().eval()
    del X_t, Y_t
    torch.cuda.empty_cache()
    print(f"  [trained] {ckpt_path.name} in {time.time() - t0:.1f}s", flush=True)
    return model


@torch.no_grad()
def predict_mu(models: list, X_cand_gray: np.ndarray, sess_idx: int | None, tta: bool = True, bs: int = 256) -> np.ndarray:
    # sess_idx: int for known session index in model, None to average over model's n_sess readouts (zero-shot day)
    X_cpu = torch.as_tensor(X_cand_gray, dtype=torch.float32)
    N = X_cpu.shape[0]
    out = np.zeros((N, models[0].nu * 5), dtype=np.float32)
    shifts = [(0, 0)] + [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)] if tta else [(0, 0)]
    for st in range(0, N, bs):
        xb = X_cpu[st:st + bs].cuda()
        acc = None
        cnt = 0
        for dy, dx in shifts:
            xs = torch.roll(xb, (dy, dx), (-2, -1)) if (dy or dx) else xb
            for m in models:
                if sess_idx is None:
                    n_s = m.n_sess
                    mu = sum(m(xs, sess_idx=s) for s in range(n_s)) / n_s
                else:
                    mu = m(xs, sess_idx=sess_idx)
                mu_f = mu.flatten(1)
                acc = mu_f if acc is None else acc + mu_f
                cnt += 1
        out[st:st + bs] = (acc / cnt).cpu().numpy().astype(np.float32)
    del X_cpu
    torch.cuda.empty_cache()
    return out


def tta_shifts_9():
    return [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


@torch.no_grad()
def predict_mu_at_shift(models: list, X_cand_gray: np.ndarray, dy: float, dx: float, sess_idx: int | None, tta9: bool = True, bs: int = 256) -> np.ndarray:
    X_cpu = torch.as_tensor(X_cand_gray, dtype=torch.float32)
    N = X_cpu.shape[0]
    out = np.zeros((N, models[0].nu * 5), dtype=np.float32)
    shs = tta_shifts_9() if tta9 else [(0, 0)]
    for st in range(0, N, bs):
        xb = X_cpu[st:st + bs].cuda()
        acc = None
        cnt = 0
        for oy, ox in shs:
            xs = torch.roll(xb, (int(round(dy + oy)), int(round(dx + ox))), (-2, -1)) if (round(dy + oy) or round(dx + ox)) else xb
            for m in models:
                mu = sum(m(xs, sess_idx=s) for s in range(m.n_sess)) / m.n_sess if sess_idx is None else m(xs, sess_idx=sess_idx)
                f = mu.flatten(1)
                acc = f if acc is None else acc + f
                cnt += 1
        out[st:st + bs] = (acc / cnt).cpu().numpy().astype(np.float32)
    del X_cpu
    torch.cuda.empty_cache()
    return out


def score_cv_modes(lls: list[np.ndarray], gt_idx_list: list[np.ndarray], bin_pics01: np.ndarray, O_proxy: np.ndarray | None) -> dict:
    modes = ("argmax", "sk_t1.0", "sk_t2.0", "hung_ll", "hung_sk1.0", "mbr")
    out = {}
    all_modes_pairs = []
    for mode in modes:
        ps = []
        for ll, gt in zip(lls, gt_idx_list):
            if mode == "argmax":
                p = ll.argmax(1)
            elif mode.startswith("sk_"):
                tau = float(mode.split("_t")[1])
                p = sinkhorn_log(ll, temp=tau, n_iters=40).argmax(1)
            elif mode == "hung_ll":
                r, c = linear_sum_assignment(-ll)
                p = np.empty(len(r), dtype=int); p[r] = c
            elif mode == "hung_sk1.0":
                P = sinkhorn_log(ll, temp=1.0, n_iters=40)
                r, c = linear_sum_assignment(-P)
                p = np.empty(len(r), dtype=int); p[r] = c
            else:
                P = sinkhorn_log(ll, temp=1.5, n_iters=40)
                r, c = linear_sum_assignment(-P)
                p = np.empty(len(r), dtype=int); p[r] = c
            ps.append(p)
        pc = np.concatenate(ps, 0)
        gc = np.concatenate(gt_idx_list, 0)
        all_modes_pairs.append((pc, gc))
    all_sc = score_many(all_modes_pairs)
    for mode, s in zip(modes, all_sc):
        out[mode] = round(float(s.mean()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mice", nargs="+", default=["mice1", "mice2"])
    args = ap.parse_args()
    torch.set_grad_enabled(True)
    torch.cuda.set_per_process_memory_fraction(0.15, device=0)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    pics = np.load(ROOT / "data/siclink-mouse-visual-reconstruction-bci-challenge/siclink_chinese_character_decoding_dataset/train/pictures.npz")["images"]
    bin01 = (pics >= 128).astype(np.float32)
    gray_train_in = (pics.astype(np.float32) / 255.0)[:, None]  # (2748,1,64,64)

    pool = np.load(ROOT / "test/90_submission/pool340_bowen.npz")
    gray340_in = (pool["gray340"].astype(np.float32) / 255.0)[:, None]
    bin34001 = (pool["bin340"] >= 128).astype(np.float32)

    O_proxy = np.load(EXACT_OCF_PROXY)

    for mouse in args.mice:
        t_start = time.time()
        print(f"\n================ BowenEncoder {mouse} ================", flush=True)
        mdir = OUT_ROOT / mouse
        mdir.mkdir(parents=True, exist_ok=True)
        feats = load_mouse_features(mouse, CACHE_DIR)
        nu = 134 if mouse == "mice1" else 78
        U = nu
        D = U * 5
        N = 2748

        # ---------------- T2 LOSO on sessions 3 & 4 (val_s = 2, 3) + full-fit ----------------
        t2_folds = [2, 3]
        t2_oof_data = {}
        for val_s in t2_folds:
            tr_ss = [s for s in range(4) if s != val_s]
            Y_tr_list = [feats["train"][s] for s in tr_ss]
            model = fit_bowen_model(gray_train_in, Y_tr_list, epochs=100, depth=1, seed=9100 + val_s, ckpt_path=mdir / f"t2_loso_s{val_s+1}.pt")
            # predict candidate templates zero-shot (mean over model's source sessions)
            mu_cand = predict_mu([model], gray_train_in, sess_idx=None, tta=True)
            # residual covariance from source session means vs mu_cand (raw space D)
            Y_emp = np.mean([Y_tr_list[s].mean(1).reshape(N, D) for s in range(len(tr_ss))], 0)
            res = Y_emp - mu_cand  # (N, D)
            # held-out session 4-trial mean query & variance
            tr_val = feats["train"][val_s].reshape(N, 4, D)
            q_val = tr_val.mean(1)
            v_val = tr_val.var(axis=1, ddof=1).mean(0) * 4.0  # single-trial V per dim -> V/4 in score_ll
            v_single = tr_val.var(axis=1, ddof=1).mean(0)
            # also repeat variance from training sessions
            v_tr_res = np.mean([Y_tr_list[s].var(axis=1, ddof=1).reshape(-1, D).mean(0) for s in range(len(tr_ss))], 0)
            t2_oof_data[val_s] = dict(mu_cand=mu_cand, Y_emp=Y_emp, q_val=q_val, v_single=v_single, res=res, v_tr=v_tr_res)
            print(f"  prepared T2 LOSO fold s{val_s+1}", flush=True)

        # LOFO calibrate on other fold and score CV
        oof_t2_ll = []
        t_oof_scb_list = []
        for val_s in t2_folds:
            cal_ss = [s for s in t2_folds if s != val_s]
            sc = CalibratedWhitenedScorer(alpha=0.6).fit_basis(np.concatenate([t2_oof_data[s]["res"] for s in cal_ss], 0), t2_oof_data[val_s]["mu_cand"])
            # fit calibration on other fold's (query vs mu blend w=0.5)
            Y_c = np.concatenate([t2_oof_data[s]["q_val"] for s in cal_ss], 0)
            Mu_c = np.concatenate([0.5 * t2_oof_data[s]["mu_cand"] + 0.5 * t2_oof_data[s]["Y_emp"] for s in cal_ss], 0)
            V_c = np.mean([t2_oof_data[s]["v_single"] for s in cal_ss], 0)
            sc.fit_calibration(Y_c, Mu_c, V_cal=V_c, n_trials=4.0)
            ll = sc.score_ll(t2_oof_data[val_s]["q_val"], 0.5 * t2_oof_data[val_s]["mu_cand"] + 0.5 * t2_oof_data[val_s]["Y_emp"], V_query=V_c, n_trials=4.0, kappa=0.5)
            t = float(np.mean([np.exp(0)])) # compute T via helper below
            t_opt = fit_temp_simple(ll, np.arange(N))
            oof_t2_ll.append((ll / t_opt).astype(np.float32))
            np.save(mdir / f"oof_T2_s{val_s+1}.npy", (ll / t_opt).astype(np.float32))
            print(f"  [T2 LOSO s{val_s+1}] T_opt={t_opt:.3f} maxP_mean={torch.softmax(torch.tensor(ll/t_opt),1).max(1).values.mean():.4f}", flush=True)

        cv_t2 = score_cv_modes(oof_t2_ll, [np.arange(N) for _ in t2_folds], bin01, O_proxy)
        print(f"[CV T2 Bowen {mouse}] {cv_t2}", flush=True)

        # Full-fit T2 models (2 seeds) for blind session5
        t2_full_models = []
        for k in range(2):
            m = fit_bowen_model(gray_train_in, [feats["train"][s] for s in range(4)], epochs=100, depth=1, seed=9200 + k, ckpt_path=mdir / f"t2_full_s{k}.pt")
            t2_full_models.append(m)
        # Calibrate blind scorer on all OOF folds using full-fit models' zero-shot mu? Use OOF mean pred vs mu blend consistent with OOF:
        sc_b = CalibratedWhitenedScorer(alpha=0.6).fit_basis(np.concatenate([t2_oof_data[s]["res"] for s in t2_folds], 0), t2_oof_data[t2_folds[0]]["mu_cand"])
        Y_cb = np.concatenate([t2_oof_data[s]["q_val"] for s in t2_folds], 0)
        Mu_cb = np.concatenate([0.5 * t2_oof_data[s]["mu_cand"] + 0.5 * t2_oof_data[s]["Y_emp"] for s in t2_folds], 0)
        V_cb = np.mean([t2_oof_data[s]["v_single"] for s in t2_folds], 0)
        sc_b.fit_calibration(Y_cb, Mu_cb, V_cal=V_cb, n_trials=4.0)
        # blind session5 mean query
        q5 = feats["t2"].mean(1).reshape(N, D)
        # label-free shift search on mean LL over coarse grid {-4,-2,0,2,4} then fine +-1
        best_sh, best_sc = (0, 0), -np.inf
        Y_emp4 = np.mean([feats["train"][s].mean(1).reshape(N, D) for s in range(4)], 0)
        for dy in (-4, -2, 0, 2, 4):
            for dx in (-4, -2, 0, 2, 4):
                mu_s = predict_mu_at_shift(t2_full_models, gray_train_in, dy, dx, sess_idx=None, tta9=False)
                ll_s = sc_b.score_ll(q5, 0.5 * mu_s + 0.5 * Y_emp4, V_query=V_cb, n_trials=4.0, kappa=0.5)
                sc_s = ll_s.max(1).mean()
                if sc_s > best_sc:
                    best_sc, best_sh = sc_s, (dy, dx)
        dy_b, dx_b = best_sh
        for dy in (dy_b - 1, dy_b, dy_b + 1):
            for dx in (dx_b - 1, dx_b, dx_b + 1):
                mu_s = predict_mu_at_shift(t2_full_models, gray_train_in, dy, dx, sess_idx=None, tta9=False)
                ll_s = sc_b.score_ll(q5, 0.5 * mu_s + 0.5 * Y_emp4, V_query=V_cb, n_trials=4.0, kappa=0.5)
                sc_s = ll_s.max(1).mean()
                if sc_s > best_sc:
                    best_sc, best_sh = sc_s, (dy, dx)
        print(f"  [blind T2 shift search] best shift (dy,dx) = {best_sh}", flush=True)
        mu5 = predict_mu_at_shift(t2_full_models, gray_train_in, best_sh[0], best_sh[1], sess_idx=None, tta9=True)
        ll5 = sc_b.score_ll(q5, 0.5 * mu5 + 0.5 * Y_emp4, V_query=V_cb, n_trials=4.0, kappa=0.5)
        t5_opt = float(np.mean([fit_temp_simple(t2_oof_data[s]["q_val"], np.arange(N)) for s in t2_folds]))
        t5_cal = float(np.mean([fit_temp_simple(sc_b.score_ll(t2_oof_data[s]["q_val"], 0.5 * t2_oof_data[s]["mu_cand"] + 0.5 * t2_oof_data[s]["Y_emp"], V_query=V_cb, n_trials=4.0, kappa=0.5), np.arange(N)) for s in t2_folds]))
        np.savez(mdir / "blind_t2.npz", ll=(ll5 / t5_cal).astype(np.float32), sample_ids=feats["t2_sids"], shift=np.array(best_sh))
        print(f"  blind T2 saved, t_cal={t5_cal:.3f}", flush=True)

        # ---------------- T3 cal (rep 0..2 -> rep 3) + blind via full models ----------------
        Y_tr_3 = [feats["train"][s][:, :3].copy() for s in range(4)]
        m3 = fit_bowen_model(gray_train_in, Y_tr_3, epochs=100, depth=2, seed=9300, ckpt_path=mdir / "t3_cal_s0.pt")
        # OOF predictions for rep=3 queries against candidate mu + same-session empirical templates
        mu3_cand = predict_mu([m3], gray_train_in, sess_idx=None, tta=False)
        # calibrate on split-half of training (reps 0,1 vs encoder mu) via cross-session leave-session-out empirical templates:
        Y_cal3, Mu_cal3 = [], []
        for s in range(4):
            yc = feats["train"][s][:, 3].reshape(N, D)  # held-out rep 3 queries (not used in m3 training!)
            m_same = mu3_cand # zero-shot mu for candidates
            same_t = feats["train"][s][:, :3].mean(1).reshape(N, D)
            Mu_m = 0.6 * m_same + 0.4 * same_t
            Y_cal3.append(yc); Mu_cal3.append(Mu_m)
        # honest LOO-across-sessions calibration & scoring: use other sessions for sc basis and cal
        oof_t3_ll = []
        t3_ts = []
        for s in range(4):
            other = [o for o in range(4) if o != s]
            sc3 = CalibratedWhitenedScorer(alpha=0.6).fit_basis(t2_oof_data[t2_folds[0]]["res"], mu3_cand)
            Yc = np.concatenate([Y_cal3[o] for o in other], 0)
            Muc = np.concatenate([Mu_cal3[o] for o in other], 0)
            Vc = np.mean(feats["train"][s][:, :3].var(axis=1, ddof=1).reshape(-1, D), axis=0)
            sc3.fit_calibration(Yc, Muc, V_cal=Vc, n_trials=1.0)
            yq = feats["train"][s][:, 3].reshape(N, D)
            ll3 = sc3.score_ll(yq, Mu_cal3[s], V_query=Vc, n_trials=1.0, kappa=1.0)
            t3 = fit_temp_simple(ll3, np.arange(N))
            t3_ts.append(t3)
            oof_t3_ll.append((ll3 / t3).astype(np.float32))
            np.save(mdir / f"oof_T3_s{s+1}.npy", (ll3 / t3).astype(np.float32))
        cv_t3 = score_cv_modes(oof_t3_ll, [np.arange(N) for _ in range(4)], bin01, O_proxy)
        print(f"[CV T3 Bowen {mouse}] {cv_t3}", flush=True)

        # Blind T3 using t2_full_models (trained on all 4 reps of all 4 sessions) + t3 cal
        t3_T = float(np.mean(t3_ts))
        V1_cal = np.mean([feats["train"][s][:, :3].var(axis=1, ddof=1).reshape(-1, D).mean(0) for s in range(4)], 0)
        sc3b = CalibratedWhitenedScorer(alpha=0.6).fit_basis(res0_fallback(feats, D), predict_mu(t2_full_models, gray_train_in, sess_idx=0, tta=False))
        Yc3b, Muc3b = [], []
        for s in range(4):
            yc3 = feats["train"][s][:, 3].reshape(N, D)
            mu_s3 = predict_mu(t2_full_models, gray_train_in, sess_idx=s, tta=False)
            same_s3 = feats["train"][s][:, :3].mean(1).reshape(N, D)
            Yc3b.append(yc3); Muc3b.append(0.6 * mu_s3 + 0.4 * same_s3)
        sc3b.fit_calibration(np.concatenate(Yc3b, 0), np.concatenate(Muc3b, 0), V_cal=V1_cal, n_trials=1.0)
        # Fit t_cal3b on mean over sessions
        t_cal3b = float(np.mean([fit_temp_simple(sc3b.score_ll(Yc3b[s], Muc3b[s], V_query=V1_cal, n_trials=1.0, kappa=1.0), np.arange(N)) for s in range(4)]))
        for s in range(4):
            q3 = feats["t3"][s].reshape(N, D)
            mu_s3 = predict_mu(t2_full_models, gray_train_in, sess_idx=s, tta=True)
            same_full = feats["train"][s].mean(1).reshape(N, D)
            Mu_q = 0.6 * mu_s3 + 0.4 * same_full
            ll_t3_b = sc3b.score_ll(q3, Mu_q, V_query=V1_cal, n_trials=1.0, kappa=1.0) / t_cal3b
            np.savez(mdir / f"blind_t3_s{s+1}.npz", ll=ll_t3_b.astype(np.float32), sample_ids=feats["t3_sids"][s])

        # ---------------- T1 full-fit models (2 seeds, depth=0) + 340 candidate decoding ----------------
        t1_models = []
        for k in range(2):
            m = fit_bowen_model(gray_train_in, [feats["train"][s] for s in range(4)], epochs=120, depth=0, seed=9400 + k, ckpt_path=mdir / f"t1_full_s{k}.pt")
            t1_models.append(m)
        # calibrate T1 scorer on cross-session train templates vs mu_train
        mu_tr = predict_mu(t1_models, gray_train_in, sess_idx=0, tta=False)
        res_t1 = np.concatenate([feats["train"][s].mean(1).reshape(N, D) - mu_tr for s in range(4)], 0)
        sc_t1 = CalibratedWhitenedScorer(alpha=0.6).fit_basis(res_t1, mu_tr)
        # calibrate using cross-session templates (leave-one-session mean as query, model mu of same session)
        Yc1, Muc1 = [], []
        for s in range(4):
            q_other = np.mean([feats["train"][o].mean(1).reshape(N, D) for o in range(4) if o != s], 0)
            mu_s = predict_mu(t1_models, gray_train_in, sess_idx=s, tta=False)
            Yc1.append(q_other); Muc1.append(mu_s)
        V_t1 = np.mean([feats["train"][s].var(axis=1, ddof=1).reshape(-1, D).mean(0) for s in range(4)], 0)
        sc_t1.fit_calibration(np.concatenate(Yc1, 0), np.concatenate(Muc1, 0), V_cal=V_t1, n_trials=4.0)

        t1_preds = {mode: [] for mode in ("sk_t1.0", "sk_t1.5", "sk_t2.0", "hung_ll", "hung_sk1.5")}
        # store LL per block too for potential fusion
        t1_ll_blocks = []
        # loop blocks in canonical session order s=1..4 (align sample_ids!)
        t1_block_ll = {}
        for s in range(4):
            mu340 = predict_mu(t1_models, gray340_in, sess_idx=s, tta=True)
            q20 = feats["t1"][s].mean(1).reshape(340, D)
            # V from block's unlabelled within-sample variance across 20 trials (single-trial V)
            Vb = feats["t1"][s].var(axis=1, ddof=1).reshape(340, D).mean(0)
            ll_b = sc_t1.score_ll(q20, mu340, V_query=Vb, n_trials=20.0, kappa=1.0)
            t1_block_ll[s] = ll_b
        # evaluate label-free agreement with Bowen's T1 predictions for temperature/method selection!
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "test/90_submission"))
        from pred_sources import load_bowen, load_alex
        bpx, _, _ = load_bowen()
        apx, _, _ = load_alex()
        # map bowen & alex glyphs to our bin340 indices (may differ slightly if vocab differs; use IoU best match for agreement)
        b340 = bin34001
        b_flat = b340.reshape(340, -1)
        # build 340x340 proxy OCF from gray cosine as fast approx for MBR-free comparison
        scores_t1 = {}
        agree_bowen = {k: [] for k in t1_preds}
        agree_alex = {k: [] for k in t1_preds}
        # get Bowen/Alex glyph arrays in our block sample_ids order:
        t1_sids_blocks = [[str(x) for x in feats["t1_sids"][s]] for s in range(4)]  # sessions 1..4
        # need all 4 sessions for this mouse -> feats['t1_sids'] is (4,340) already! blocks per session:
        for s in range(4):
            ll_b = t1_block_ll[s]
            preds_ll = {}
            for tau in (1.0, 1.5, 2.0):
                P = sinkhorn_log(ll_b, temp=tau, n_iters=40)
                preds_ll[f"sk_t{tau}"] = P.argmax(1)
            r, c = linear_sum_assignment(-ll_b)
            p_h = np.empty(len(r), dtype=int); p_h[r] = c; preds_ll["hung_ll"] = p_h
            P15 = sinkhorn_log(ll_b, temp=1.5, n_iters=40)
            r, c = linear_sum_assignment(-P15)
            p_hs = np.empty(len(r), dtype=int); p_hs[r] = c; preds_ll["hung_sk1.5"] = p_hs
            # compare with bowen and alex predicted glyph indices (best matching row in bin340 via exact byte or IoU)
            sids_b = [str(x) for x in feats["t1_sids"][s]]
            def glyph_ids(px_dict):
                Q = np.stack([(px_dict[sid] >= 128).reshape(-1) for sid in sids_b]).astype(np.float32)
                # IoU against bin340 (340,4096)
                inter = Q @ b_flat.T
                union = b_flat.sum(1)[None, :] + Q.sum(1)[:, None] - inter
                return (inter / np.maximum(union, 1)).argmax(1)
            gb = glyph_ids(bpx); ga = glyph_ids(apx)
            for k, p in preds_ll.items():
                agree_bowen[k].append(float((p == gb).mean()))
                agree_alex[k].append(float((p == ga).mean()))
                # save predictions in sids_b order -> image bin34001[p]
                for sid_i, sid in enumerate(sids_b):
                    t1_preds[k].append((sid, bin34001[int(p[sid_i])].astype(np.uint8) * 255))
        t1_summary = {}
        for k in t1_preds:
            t1_summary[k] = {"bowen_agree": round(float(np.mean(agree_bowen[k])), 4), "alex_agree": round(float(np.mean(agree_alex[k])), 4)}
            arr_map = dict(t1_preds[k])
            np.savez(mdir / f"t1_preds_{k}.npz", sample_ids=np.array(list(arr_map.keys())), images=np.stack(list(arr_map.values())))
        # save T1 LLs for 4 sessions x 4? we computed per-session s (4 sessions of this mouse -> 4*340=1360 rows per mouse? Actually test/task1 has 4 sessions per mouse: feats['t1'] is (4, 340, 20, U, 5) = 4 sessions!)
        for s in range(4):
            np.savez(mdir / f"t1_ll_sess{s+1}.npz", ll=t1_block_ll[s], sample_ids=feats["t1_sids"][s])
        print(f"[T1 label-free agreement {mouse}] {t1_summary}", flush=True)

        summary = {"mouse": mouse, "cv_t2": cv_t2, "cv_t3": cv_t3, "t1_agreement": t1_summary}
        (mdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"BowenEncoder {mouse} ALL DONE in {time.time()-t_start:.1f}s", flush=True)


def fit_temp_simple(ll: np.ndarray, gt: np.ndarray) -> float:
    # NLL over temperature grid
    from scipy.special import logsumexp
    best_t, best_nll = 1.0, np.inf
    for t in (0.3, 0.5, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0):
        z = ll / t
        nll = float((logsumexp(z, axis=1) - z[np.arange(len(ll)), gt]).mean())
        if nll < best_nll:
            best_nll, best_t = nll, t
    return best_t


def res0_fallback(feats, D):
    return np.concatenate([(feats["train"][s].mean(1).reshape(2748, D) - feats["train"][(s + 1) % 4].mean(1).reshape(2748, D)) for s in range(4)], 0)


if __name__ == "__main__":
    main()
