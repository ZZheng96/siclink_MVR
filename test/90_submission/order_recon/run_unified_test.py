"""Test UnifiedSolver on Rehearsal fold 0 with a few hyperparameter settings (each in own FIFO gpu_session)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\WORK\siclink\test\90_submission")
sys.path.insert(0, r"D:\WORK\siclink\test\90_submission\order_recon")
from gpu_lock import gpu_session

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from solver_unified import UnifiedSolver


def main():
    configs = [
        dict(name="u_init_imagepic2", n_iters=10, w_pic=2.0, w_link=1.0, w_hop2=0.2, w_rep=1.0,
             T_link=0.5, T_slot=1.0, damp_slot=0.5, damp_succ=0.4, update_succ=True, w_Mprior=0.3),
        dict(name="u_pic4_link1", n_iters=10, w_pic=4.0, w_link=1.0, w_hop2=0.2, w_rep=1.0,
             T_link=0.5, T_slot=1.0, damp_slot=0.5, damp_succ=0.3, update_succ=True, w_Mprior=0.3),
        dict(name="u_freezeSucc_pic2", n_iters=10, w_pic=2.0, w_link=1.5, w_hop2=0.2, w_rep=1.0,
             T_link=0.5, T_slot=1.0, damp_slot=0.5, damp_succ=0.0, update_succ=False, w_Mprior=0.0),
    ]
    for cfg in configs:
        print(f"\n======== UNIFIED {cfg['name']} ========", flush=True)
        with gpu_session():
            s = None
            M_tr = None
            try:
                s = UnifiedSolver(fold=0, S_tag="v3", device="cuda")
                M_tr = s.compute_M_tr()
                # z-norm M_tr like Lp
                Mz = M_tr.clone()
                for _ in range(2):
                    Mz = (Mz - Mz.mean(1, keepdim=True)) / Mz.std(1, keepdim=True).clamp(min=1e-6)
                    Mz = (Mz - Mz.mean(0, keepdim=True)) / Mz.std(0, keepdim=True).clamp(min=1e-6)
                s.init_state(M_tr=M_tr, T_succ_init=0.5)
                kw = {k: v for k, v in cfg.items() if k != "name"}
                hist = s.run(M_tr=Mz, **kw)
                Path(rf"E:\siclink_work\order_recon\unified_{cfg['name']}.json").write_text(
                    json.dumps({"cfg": cfg, "hist": hist}, indent=2), encoding="utf-8")
                bt = s.best_track
                if bt.get("P_cpu") is not None:
                    out_dict = {"P_succ": bt["P_succ"]}
                    for k in s.keys:
                        out_dict[f"P_{k[0]}_s{k[1]}"] = bt["P_cpu"][k]
                    np.savez(rf"E:\siclink_work\order_recon\unified_{cfg['name']}_beststate.npz", **out_dict)
            except Exception:
                import traceback
                traceback.print_exc()
            finally:
                if s is not None:
                    s.P_cpu = {}
                    s.mask5 = {}
                    s.P_succ = None
                s = None
                M_tr = None
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
