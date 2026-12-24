"""Resume the remaining Stream A queue after the CrossMouse import failure.

Skips M1 (already DONE_OK via retry_m1_manual.py) and runs only:
  1. CrossMouse joint T2 LOSO checkpoints -> prod CrossMouse T2 training/calibration
  2. mice1 v5 A3 / A4 T2 training (mice2 A3/A4 runs on Stream B)
  3. M2_FULL8 milestone (verify + blind inference) once all m2_deps are ready.
"""
from __future__ import annotations

import json
import time

from orchestrate_stream_a import (
    M2_OUT,
    M2_VIEWS,
    PROD_V5,
    PROD_V6,
    run_milestone,
    run_step,
)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] [STREAM-A-TAIL] {msg}", flush=True)


def try_step(tag: str, args: list[str]) -> bool:
    try:
        return run_step(tag, args, strict=True)
    except Exception as e:
        log(f"ERROR {tag} raised {type(e).__name__}: {e}; continuing independent steps")
        return False


def main():
    log("=== STREAM A TAIL START (M1 already DONE_OK) ===")
    v5_args = ["--epochs-full", "55", "--epochs-cal", "50", "--batch-size", "128"]

    ok_cm_loso = try_step("cm_t2_loso", ["train_crossmouse_t2_loso.py", "--epochs", "50", "--batch-size", "96"])
    ok_cm_prod = try_step("cm_prod", ["prod_train_v6.py", "--parts", "crossmouse", "--t2-only", "--epochs-full", "50", "--batch-size", "96"]) if ok_cm_loso else False
    ok_a34_m1 = try_step("v5_A3_A4_mice1", ["prod_t2_cnn_train.py", "--mice", "mice1", "--views", "A3_v1pro_rc12ns_ansc", "A4_v1pro_bin5_ansc"] + v5_args)

    cm_done = PROD_V6 / "V6_CrossMouse" / "done_v6.json"
    own_done = [
        cm_done,
        PROD_V5 / "mice1" / "A3_v1pro_rc12ns_ansc" / "done_v5.json",
        PROD_V5 / "mice1" / "A4_v1pro_bin5_ansc" / "done_v5.json",
    ]
    if not all(p.exists() for p in own_done):
        M2_OUT.mkdir(parents=True, exist_ok=True)
        fail_p = M2_OUT / "M_FAILED_TAIL_DEPS.json"
        fail_p.write_text(json.dumps({
            "missing": [str(p) for p in own_done if not p.exists()],
            "ok_cm_prod": ok_cm_prod, "ok_a34_m1": ok_a34_m1, "time": time.time(),
        }, indent=2), encoding="utf-8")
        log(f"M2 SKIPPED due to failed own dependencies, wrote {fail_p}")
        return

    m2_deps = [
        PROD_V6 / "mice1" / "A1_v6_eocf" / "done_v6.json",
        PROD_V6 / "mice2" / "A1_v6_eocf" / "done_v6.json",
        PROD_V6 / "mice1" / "A5_v6_eocf" / "done_v6.json",
        PROD_V6 / "mice2" / "A5_v6_eocf" / "done_v6.json",
        PROD_V6 / "mice1" / "D_white_gated_v6" / "done_v6.json",
        PROD_V6 / "mice2" / "D_white_gated_v6" / "done_v6.json",
        PROD_V5 / "mice1" / "KRR_v5" / "done_v5.json",
        PROD_V5 / "mice2" / "KRR_v5" / "done_v5.json",
        PROD_V5 / "mice1" / "C_contrastive_fine24_v5" / "done_v5.json",
        PROD_V5 / "mice2" / "C_contrastive_fine24_v5" / "done_v5.json",
        PROD_V5 / "mice1" / "A3_v1pro_rc12ns_ansc" / "done_v5.json",
        PROD_V5 / "mice2" / "A3_v1pro_rc12ns_ansc" / "done_v5.json",
        PROD_V5 / "mice1" / "A4_v1pro_bin5_ansc" / "done_v5.json",
        PROD_V5 / "mice2" / "A4_v1pro_bin5_ansc" / "done_v5.json",
    ] + [cm_done]
    run_milestone("M2_FULL8", M2_VIEWS, "full8_noa2", M2_OUT, m2_deps)
    log("=== STREAM A TAIL QUEUE FINISHED ===")


if __name__ == "__main__":
    main()
