"""Save verified it-0 good state, distill supervised link networks on its W_next, then test sharpened links."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
sys.path.insert(0, r"D:\WORK\siclink\test\90_submission\order_recon")
from gpu_lock import gpu_session

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from em_solver import OrderEM
from link_sup import compute_Wnext_from_state, train_link_networks

OUT = Path(r"E:\siclink_work\order_recon")


def run_it0_eval(S_tag, n_iters=4):
    with gpu_session():
        em = None
        try:
            em = OrderEM(fold=0, device="cuda", S_tag=S_tag)
            M_tr = em.compute_M_tr()
            em.init_state(init_mode="M_peel", M_tr=M_tr, T_succ_init=0.5, T_ll_init=1.0)
            hist = em.run_em(n_iters=n_iters, w_pic=1.0, w_link_q=3.0, w_hop2=0.3, T_link0=0.6, T_link_end=0.6,
                             T_pass=0.8, T_q0=1.0, T_q_end=1.0, damp=0.5, M_tr=M_tr, eval_every=1)
            if n_iters == 1:
                st = em.export_state()
                np.savez(OUT / "it0_good_state.npz", **st)
            return hist
        finally:
            if em is not None:
                em.P_succ = None; em.P5 = {}; em.Q = {}; em.st = {}
            em = None
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def main():
    print("=== Step 1: reproduce it0 state on S_link_v3 and save it0_good_state.npz ===", flush=True)
    h0 = run_it0_eval("v3", n_iters=1)
    print("it0 state hist:", h0[-1], flush=True)

    print("=== Step 2: compute W_next from it0 state (CPU dict float16) ===", flush=True)
    st = np.load(OUT / "it0_good_state.npz")
    state_dict = {k: st[k] for k in st.files}
    Wn_cpu = compute_Wnext_from_state(state_dict, fold=0)
    del st, state_dict

    print("=== Step 3: train KL link distillation nets -> S_link_sup1 ===", flush=True)
    train_link_networks(Wn_cpu, out_tag="sup1", steps=1800, blend_with_old="v3")
    del Wn_cpu

    print("=== Step 4: evaluate feedback-free it0 scoring with S_link_sup1 ===", flush=True)
    hs = run_it0_eval("sup1", n_iters=5)
    Path(OUT / "sup1_it0_eval.json").write_text(json.dumps(hs, indent=2), encoding="utf-8")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
