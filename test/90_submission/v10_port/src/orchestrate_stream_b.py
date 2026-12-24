"""GPU Stream B orchestrator (Slot B; paired with orchestrate_stream_a.py on Slot A)."""
from __future__ import annotations

import time
from pathlib import Path

from orchestrate_stream_a import PROD_V5, run_step


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] [STREAM-B] {msg}", flush=True)


def main():
    log("=== STREAM B START ===")
    v5_args = ["--epochs-full", "55", "--epochs-cal", "50", "--batch-size", "128"]
    ep_args = ["--epochs-full", "55", "--epochs-cal", "50", "--batch-size", "128"]

    run_step("m1_A1_v5_mice2", ["prod_t2_cnn_train.py", "--mice", "mice2", "--views", "A1_v1pro_rc12_ansc"] + v5_args)
    run_step("m1_KRR_v5_mice2", ["prod_train_v5.py", "--mice", "mice2", "--views", "KRR_v5"])
    run_step("m1_D_white_mice2", ["prod_train_v6.py", "--parts", "dwhite", "--t2-only", "--mice", "mice2"])
    run_step("m1_C_v5_mice2", ["prod_train_v5.py", "--mice", "mice2", "--views", "C_v5", "--c-epochs", "55"])
    run_step("m1_A1_v6_eocf_mice2", ["prod_train_v6.py", "--parts", "eocf", "--eocf-views", "A1_v6_eocf", "--t2-only", "--mice", "mice2"] + ep_args)
    run_step("m1_A5_v6_eocf_mice2", ["prod_train_v6.py", "--parts", "eocf", "--eocf-views", "A5_v6_eocf", "--t2-only", "--mice", "mice2"] + ep_args)
    run_step("v5_A3_A4_mice2", ["prod_t2_cnn_train.py", "--mice", "mice2", "--views", "A3_v1pro_rc12ns_ansc", "A4_v1pro_bin5_ansc"] + v5_args)
    log("=== STREAM B ALL TRAINING QUEUE FINISHED (Stream A handles verify/blind milestones) ===")


if __name__ == "__main__":
    main()
