"""Run a list of EM configs sequentially, each inside its own gpu_session() block (fair GPU sharing + clean VRAM)."""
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


def run_cfg(cfg, tag_out):
    with gpu_session():
        em = None
        M_tr = None
        try:
            em = OrderEM(fold=cfg.get("fold", 0), device="cuda", S_tag=cfg.get("S_tag", "v3"))
            if cfg.get("init", "M_peel") == "M_peel" or cfg.get("w_Mprior", 0.0) > 0:
                M_tr = em.compute_M_tr()
            em.init_state(init_mode=cfg.get("init", "M_peel"), M_tr=M_tr, T_succ_init=cfg.get("T_succ_init", 0.5))
            kw = {k: v for k, v in cfg.items() if k not in ("S_tag", "init", "T_succ_init", "out_name", "name", "fold", "iters")}
            kw["n_iters"] = cfg.get("iters", 14)
            hist = em.run_em(M_tr=M_tr, **kw)
            out_p = Path(r"E:\siclink_work\order_recon") / f"{tag_out}.json"
            out_p.write_text(json.dumps({"cfg": cfg, "hist": hist}, indent=2), encoding="utf-8")
            st_np = em.export_state()
            np.savez(rf"E:\siclink_work\order_recon\{tag_out}_state.npz", **st_np)
            return hist
        finally:
            try:
                if em is not None:
                    em.P_succ = None
                    em.P5 = {}
                    em.Q = {}
                    em.st = {}
                em = None
                M_tr = None
                torch.cuda.empty_cache()
            except Exception:
                pass


def get_configs():
    return [
        dict(name="v3_bal", S_tag="v3", iters=14, w_pic=1.0, w_link_q=3.0, T_q0=1.0, T_q_end=0.5,
             T_link0=0.6, T_link_end=0.25, T_pass=0.8, w_rep=1.0, w_hop2=0.3, damp=0.5, fold=0, eval_every=2),
        dict(name="v3_link6", S_tag="v3", iters=14, w_pic=1.0, w_link_q=6.0, T_q0=1.0, T_q_end=0.5,
             T_link0=0.5, T_link_end=0.2, T_pass=0.5, w_rep=1.5, w_hop2=0.3, damp=0.6, fold=0, eval_every=2),
        dict(name="v3_link6_rep4", S_tag="v3", iters=14, w_pic=1.0, w_link_q=6.0, T_q0=1.0, T_q_end=0.4,
             T_link0=0.4, T_link_end=0.2, T_pass=0.4, w_rep=4.0, w_hop2=0.3, damp=0.6, fold=0, eval_every=2),
        dict(name="v1_link6", S_tag="v1", iters=14, w_pic=1.0, w_link_q=6.0, T_q0=1.0, T_q_end=0.5,
             T_link0=0.5, T_link_end=0.2, T_pass=0.5, w_rep=1.5, w_hop2=0.3, damp=0.6, fold=0, eval_every=2),
    ]


def main():
    import os
    only = os.environ.get("EM_SWEEP_ONLY", "")
    for cfg in get_configs():
        if only and cfg["name"] not in only.split(","):
            continue
        print(f"\n########## CONFIG {cfg['name']} ##########", flush=True)
        try:
            run_cfg(cfg, f"em_sweep_{cfg['name']}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"CONFIG {cfg['name']} FAILED: {e}", flush=True)
    print("SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
