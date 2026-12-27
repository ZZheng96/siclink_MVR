"""Rehearsal data assembly and exact official OCF evaluation for T3 order solver.

Pool layout per recording (m, s) (m in {'mice1','mice2'}, s in 1..4):
  pool 0..10991     -> train rows in original npz order; labels tg_tr (0..2747, 4 per char)
  pool 10992..13739 -> T3 rows in official T3 npz order; labels unknown (exactly 1 per char)

Strict OOF image LL:
  ll_oof_char[c] is computed by models trained on train slots 0,1,2 of char c (stable sort of target)
  and predicting train slot 3 (pool row ord_tr[4*c+3]). Verified from siclink_core.load_mouse_train_tensors
  (cnt[c] stable assignment) and lean_train_run.py (ev_raw[s,:,3:4] as target, GT=arange(2748)).
So hiding slot k=3 of char c (pool row ord_tr[4*c+3]) with image LL row ll_oof_char[c] is strictly leak-free.
"""
from __future__ import annotations

import contextlib
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
from gpu_lock import gpu_session

import numpy as np
import torch

OUT = Path(r"E:\siclink_work\order_recon")
G = 2748
MICE = ("mice1", "mice2")
SESS = (1, 2, 3, 4)


def ocf_exact(pred_idx: np.ndarray, target_idx: np.ndarray, bin_pics01: np.ndarray, device: str = "cuda:0") -> np.ndarray:
    """Official src.ocf.score in a clean subprocess (PYTHONPATH=D:\\WORK\\siclink) to avoid src shadowing.

    Must be called while GPU mutex is held if device != 'cpu' (or pass device='cpu'). Caller handles gpu_session.
    """
    pred_idx = np.asarray(pred_idx, dtype=np.int64)
    target_idx = np.asarray(target_idx, dtype=np.int64)
    n = len(pred_idx)
    out = np.empty(n, dtype=np.float64)
    with tempfile.TemporaryDirectory(prefix="ocf_eval_", dir=r"E:\siclink_work") as td:
        td = Path(td)
        np.savez(td / "in.npz", p=bin_pics01[pred_idx].astype(np.float32), t=bin_pics01[target_idx].astype(np.float32))
        code = (
            "import sys, numpy as np\n"
            "from src.ocf.score import score\n"
            "d = np.load(sys.argv[1])\n"
            "p, t = d['p'], d['t']\n"
            "out = np.empty(len(p), dtype=np.float64)\n"
            "for st in range(0, len(p), 2048):\n"
            f"    out[st:st+2048] = score(p[st:st+2048], t[st:st+2048], device='{device}', batch_size=128)\n"
            "np.save(sys.argv[2], out)\n"
        )
        (td / "run_ocf.py").write_text(code, encoding="utf-8")
        import os
        env = os.environ.copy()
        env["PYTHONPATH"] = r"D:\WORK\siclink"
        r = subprocess.run(
            [sys.executable, "-B", str(td / "run_ocf.py"), str(td / "in.npz"), str(td / "out.npy")],
            capture_output=True, text=True, env=env, cwd=r"E:\siclink_work",
        )
        if r.returncode != 0:
            raise RuntimeError(f"OCF subprocess failed:\n{r.stdout}\n{r.stderr}")
        out[:] = np.load(td / "out.npy")
    return out


def load_bin_pics01() -> np.ndarray:
    z = np.load(r"D:\WORK\siclink\data\siclink_competition_files\siclink_chinese_character_decoding_dataset\train\pictures.npz")
    return (z["images"] >= 128).astype(np.float32)


class RecData:
    """One recording's rehearsal or real-T3 state."""

    def __init__(self, m: str, s: int, fold: int | None = 0, device: str = "cuda"):
        self.m = m
        self.s = s
        self.fold = fold
        self.device = device
        self.x_np = np.load(OUT / f"pool_x_fast_{m}_s{s}.npy", mmap_mode="r")  # (13740, U, 50) float32 mmap
        self.tg_tr = np.load(OUT / f"tg_tr_{m}_s{s}.npy").astype(np.int64)  # (10992,)
        self.Npool = self.x_np.shape[0]
        self.ord_tr = np.argsort(self.tg_tr, kind="stable")  # pool rows sorted by (tg, row)
        self.tr_rows_of_char = self.ord_tr.reshape(G, 4)  # (G, 4) pool rows

        ll_oof = np.load(OUT / f"ll_oof_char_{m}_s{s}.npy")
        ll_blind = np.load(OUT / f"ll_blind_t3_{m}_s{s}.npy")

        if fold is None:
            # Real T3 mode: 10992 known train trials, 2748 unknown trials (all T3)
            self.known_pool = np.arange(10992, dtype=np.int64)
            self.known_labels = self.tg_tr.copy()  # (10992,)
            self.u_pool = np.arange(10992, 13740, dtype=np.int64)
            self.ll_u = ll_blind.copy()
            self.gt_u = np.full(len(self.u_pool), -1, dtype=np.int64)
            self.n_scored = 0
        else:
            H = np.where(np.arange(G) % 5 == fold)[0].astype(np.int64)  # hidden chars (~550)
            self.H = H
            hidden_pool = self.tr_rows_of_char[H, 3].astype(np.int64)  # pool rows of slot 3 for hidden chars
            is_hidden = np.zeros(10992, dtype=bool)
            is_hidden[hidden_pool] = True
            self.known_pool = np.flatnonzero(~is_hidden).astype(np.int64)  # (10442,)
            self.known_labels = self.tg_tr[self.known_pool]  # (10442,)
            self.u_pool = np.concatenate([hidden_pool, np.arange(10992, 13740, dtype=np.int64)])  # (3298,)
            self.ll_u = np.concatenate([ll_oof[H], ll_blind], axis=0).astype(np.float32)
            self.gt_u = np.concatenate([H, np.full(2748, -1, dtype=np.int64)])  # first len(H) scored
            self.n_scored = len(H)

        # Maps from pool index -> index in known array or u array (-1 if neither)
        self.pool_to_known = np.full(self.Npool, -1, dtype=np.int64)
        self.pool_to_known[self.known_pool] = np.arange(len(self.known_pool), dtype=np.int64)
        self.pool_to_u = np.full(self.Npool, -1, dtype=np.int64)
        self.pool_to_u[self.u_pool] = np.arange(len(self.u_pool), dtype=np.int64)

        # Per character known train slots: K rows per char (4 in real T3, 3 or 4 in rehearsal)
        # Represent as dense (G, Kmax) of known-array indices + mask
        self.Kmax = 4
        kidx = np.full((G, self.Kmax), -1, dtype=np.int64)
        kmask = np.zeros((G, self.Kmax), dtype=bool)
        for c in range(G):
            rows = self.tr_rows_of_char[c]
            ks = self.pool_to_known[rows]
            valid = ks >= 0
            n = int(valid.sum())
            kidx[c, :n] = ks[valid]
            kmask[c, :n] = True
        self.kidx_pool = kidx  # (G, 4) index into known arrays (0..N_known-1)
        self.kmask = kmask  # (G, 4)
        # Known labels sorted by char (kidx[c, j] for j< n has label c)


def choose_mbr(P: torch.Tensor, OCF_T: torch.Tensor, th: float = 0.5) -> np.ndarray:
    """P: (N, G) probabilities (sum 1). OCF_T: (G_true, G_pred)? Use OCF[c_true, c_pred] -> P @ OCF.T."""
    mx = P.max(dim=1).values
    top = P.argmax(dim=1)
    mbr = (P @ OCF_T).argmax(dim=1)
    out = torch.where(mx > th, top, mbr)
    return out.cpu().numpy()


def score_rehearsal(preds_per_rec: dict, recs: dict, bin_pics01: np.ndarray) -> dict:
    """preds_per_rec: {(m,s): pred_char_idx over ALL u_pool rows} (we slice :n_scored for scoring)."""
    all_pred, all_gt = [], []
    per_rec = {}
    for k, rec in recs.items():
        p = np.asarray(preds_per_rec[k])[:rec.n_scored]
        gt = rec.gt_u[:rec.n_scored]
        all_pred.append(p)
        all_gt.append(gt)
        per_rec[f"{k[0][-1]}_s{k[1]}"] = (p, gt)
    pred_cat = np.concatenate(all_pred)
    gt_cat = np.concatenate(all_gt)
    top1 = float((pred_cat == gt_cat).mean())
    with gpu_session():
        sc = ocf_exact(pred_cat, gt_cat, bin_pics01, device="cuda:0")
    m1_mask = np.concatenate([np.full(recs[k].n_scored, k[0] == "mice1") for k in recs])
    m2_mask = ~m1_mask
    res = {
        "top1": round(top1, 4),
        "top1_m1": round(float((pred_cat[m1_mask] == gt_cat[m1_mask]).mean()), 4),
        "top1_m2": round(float((pred_cat[m2_mask] == gt_cat[m2_mask]).mean()), 4),
        "ocf": round(float(sc.mean()), 4),
        "ocf_m1": round(float(sc[m1_mask].mean()), 4),
        "ocf_m2": round(float(sc[m2_mask].mean()), 4),
    }
    # per-session OCF quick summary
    per_s = {}
    for name, (p, gt) in per_rec.items():
        per_s[name] = round(float((p == gt).mean()), 3)
    res["acc_per_sess"] = per_s
    return res
