"""Run OrderEM on Rehearsal fold and report ground-truth hidden-label top-1 and official OCF."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
sys.path.insert(0, r"D:\WORK\siclink\test\90_submission\order_recon")
from gpu_lock import gpu_session
from em_solver import OrderEM, RECS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--w-pic", type=float, default=1.0)
    ap.add_argument("--w-link-q", type=float, default=3.0)
    ap.add_argument("--w-hop2", type=float, default=0.3)
    ap.add_argument("--w-ctx", type=float, default=0.0)
    ap.add_argument("--w-Mprior", type=float, default=0.0)
    ap.add_argument("--w-rep", type=float, default=3.0)
    ap.add_argument("--T-link0", type=float, default=1.0)
    ap.add_argument("--T-link-end", type=float, default=0.4)
    ap.add_argument("--T-pass", type=float, default=1.0)
    ap.add_argument("--T-q0", type=float, default=1.0)
    ap.add_argument("--T-q-end", type=float, default=0.6)
    ap.add_argument("--damp", type=float, default=0.5)
    ap.add_argument("--hard-after", type=int, default=0)
    ap.add_argument("--hard-temp", type=float, default=0.2)
    ap.add_argument("--init", default="M_peel")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--S-tag", default="v1")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    t0 = time.time()
    with gpu_session():
        try:
            em = OrderEM(fold=args.fold, device="cuda", S_tag=args.S_tag)
            M_tr = em.compute_M_tr() if args.init == "M_peel" or args.w_Mprior > 0 else None
            em.init_state(init_mode=args.init, M_tr=M_tr)
            hist = em.run_em(
                n_iters=args.iters,
                w_pic=args.w_pic,
                w_link_q=args.w_link_q,
                w_hop2=args.w_hop2,
                w_ctx=args.w_ctx,
                w_Mprior=args.w_Mprior,
                w_rep=args.w_rep,
                T_link0=args.T_link0,
                T_link_end=args.T_link_end,
                T_pass=args.T_pass,
                T_q0=args.T_q0,
                T_q_end=args.T_q_end,
                damp=args.damp,
                hard_succ_after=args.hard_after,
                hard_succ_temp=args.hard_temp,
                M_tr=M_tr,
            )
            if args.out_json:
                Path(args.out_json).write_text(json.dumps({"args": vars(args), "hist": hist}, indent=2), encoding="utf-8")
        finally:
            # Free all CUDA tensors before releasing GPU mutex
            try:
                del em, M_tr, hist
            except Exception:
                pass
            torch.cuda.empty_cache()
    print(f"TOTAL WALL {time.time()-t0:.1f}s (incl lock wait)", flush=True)


if __name__ == "__main__":
    main()
