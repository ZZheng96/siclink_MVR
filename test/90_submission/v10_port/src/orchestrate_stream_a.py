"""GPU Stream A orchestrator for local AlexBingo v6.1-class independent T2 reproduction.

Runs one subprocess at a time on Slot A (Stream B runs on Slot B -> max 2 concurrent GPU jobs).
Training steps are strict (check=True, halt on failure; all steps checkpoint/resume safely).
Milestone verify + blind inference steps are fault-tolerant: log failure and continue training steps.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

PYTHON = r"D:\WORK\siclink\.venv\Scripts\python.exe"
SRC = Path(r"D:\WORK\siclink\test\90_submission\v10_port\src")
WORK = Path(r"D:\data\siclink\work")
PROD_V5 = WORK / "prod_v5"
PROD_V6 = WORK / "prod_v6"
PKG_DATA = r"D:\data\siclink\raw_data\participant_package_en\participant_package_en"

M1_VIEWS = "A1_v6_eocf,KRR_v5,C_v5,D_white_gated_v6"
M1_OUT = WORK / "prod_v6_blind_m1"
M2_VIEWS = "A1_v6_eocf,A3_v5,A4_v5,A5_v6_eocf,V6_CrossMouse,KRR_v5,C_v5,D_white_gated_v6"
M2_OUT = WORK / "prod_v6_blind_full8"


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] [STREAM-A] {msg}", flush=True)


def run_step(tag: str, args: list[str], strict: bool = True) -> bool:
    cmd = [PYTHON, "-B", "-u", str(SRC / args[0])] + [str(a) for a in args[1:]]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + ";" + PKG_DATA
    env.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
    log(f"START {tag}: {' '.join(args)}")
    t0 = time.time()
    try:
        subprocess.run(cmd, cwd=str(SRC), env=env, check=True)
        log(f"OK {tag} in {(time.time() - t0) / 60.0:.1f}m")
        return True
    except subprocess.CalledProcessError as e:
        log(f"ERROR {tag} exit={e.returncode} after {(time.time() - t0) / 60.0:.1f}m")
        if strict:
            raise
        return False


def wait_for_files(paths: list[Path], label: str, timeout_s: float = 12 * 3600):
    t0 = time.time()
    last_p = 0.0
    log(f"WAIT {label} ({len(paths)} files)")
    while True:
        missing = [p for p in paths if not p.exists()]
        if not missing:
            log(f"READY {label} after {(time.time() - t0) / 60.0:.1f}m")
            return
        el = time.time() - t0
        if el > timeout_s:
            raise TimeoutError(f"Timeout waiting {label}; still missing: {missing[:6]}")
        if time.time() - last_p > 300:
            log(f"  [{label}] waiting ({el/60.0:.1f}m elapsed), {len(paths)-len(missing)}/{len(paths)} ready; e.g. missing {missing[0].name} under {missing[0].parent.name}")
            last_p = time.time()
        time.sleep(20)


class FileLock:
    def __init__(self, path: Path, timeout_s: float = 6 * 3600):
        self.path = path
        self.timeout_s = timeout_s
        self.fd = None

    def __enter__(self):
        t0 = time.time()
        while True:
            try:
                self.fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(self.fd, str(os.getpid()).encode())
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > 4 * 3600:
                        self.path.unlink()
                        continue
                except OSError:
                    pass
                if time.time() - t0 > self.timeout_s:
                    raise TimeoutError("Lock acquire timeout")
                time.sleep(20)

    def __exit__(self, exc_type, exc, tb):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        try:
            self.path.unlink()
        except OSError:
            pass


def run_milestone(tag: str, active_views: str, cache_tag: str, out_dir: Path, deps: list[Path]):
    out_dir.mkdir(parents=True, exist_ok=True)
    done_marker = out_dir / "DONE_OK"
    fail_marker = out_dir / "M_FAILED.json"
    wait_for_files(deps, f"{tag} deps")
    with FileLock(PROD_V6 / "milestone_verify_blind.lock"):
        ok_v = run_step(
            f"{tag}_verify",
            ["verify_v6_t2_all8_em.py", "--four-fold-sg", "--cache-tag", cache_tag, "--active-views", active_views, "--skip-a2-cnn"],
            strict=False,
        )
        ok_p = False
        if ok_v and (PROD_V6 / "t2_v6_oof_temps.json").exists():
            ok_p = run_step(
                f"{tag}_blind",
                ["prod_task2_v6.py", "--grid", "49", "--mbr-mult", "0.65", "--active-views", active_views, "--skip-a2-cnn", "--out-dir", str(out_dir)],
                strict=False,
            )
        if ok_p and (out_dir / "preds_task2.npz").exists() and (out_dir / "t2_v6_ll_ens_mice1.npy").exists() and (out_dir / "t2_v6_ll_ens_mice2.npy").exists():
            done_marker.write_text(json.dumps({"active_views": active_views, "cache_tag": cache_tag, "time": time.time()}, indent=2), encoding="utf-8")
            log(f"{tag} BLIND+OOF ARTIFACTS COMPLETE -> {done_marker}")
        else:
            fail_marker.write_text(json.dumps({"active_views": active_views, "ok_v": ok_v, "ok_p": ok_p, "time": time.time()}, indent=2), encoding="utf-8")
            log(f"{tag} INFERENCE FAILED (recorded in {fail_marker}); continuing training queue!")


def main():
    log("=== STREAM A START ===")
    v5_args = ["--epochs-full", "55", "--epochs-cal", "50", "--batch-size", "128"]
    ep_args = ["--epochs-full", "55", "--epochs-cal", "50", "--batch-size", "128"]

    run_step("m1_A1_v5", ["prod_t2_cnn_train.py", "--mice", "mice1", "--views", "A1_v1pro_rc12_ansc"] + v5_args)
    run_step("m1_KRR_v5", ["prod_train_v5.py", "--mice", "mice1", "--views", "KRR_v5"])
    run_step("m1_D_white", ["prod_train_v6.py", "--parts", "dwhite", "--t2-only", "--mice", "mice1"])
    run_step("m1_C_v5", ["prod_train_v5.py", "--mice", "mice1", "--views", "C_v5", "--c-epochs", "55"])
    run_step("m1_A1_v6_eocf", ["prod_train_v6.py", "--parts", "eocf", "--eocf-views", "A1_v6_eocf", "--t2-only", "--mice", "mice1"] + ep_args)

    m1_deps = [
        PROD_V5 / "mice1" / "A1_v1pro_rc12_ansc" / "done_v5.json",
        PROD_V5 / "mice2" / "A1_v1pro_rc12_ansc" / "done_v5.json",
        PROD_V5 / "mice1" / "KRR_v5" / "done_v5.json",
        PROD_V5 / "mice2" / "KRR_v5" / "done_v5.json",
        PROD_V5 / "mice1" / "C_contrastive_fine24_v5" / "done_v5.json",
        PROD_V5 / "mice2" / "C_contrastive_fine24_v5" / "done_v5.json",
        PROD_V6 / "mice1" / "D_white_gated_v6" / "done_v6.json",
        PROD_V6 / "mice2" / "D_white_gated_v6" / "done_v6.json",
        PROD_V6 / "mice1" / "A1_v6_eocf" / "done_v6.json",
        PROD_V6 / "mice2" / "A1_v6_eocf" / "done_v6.json",
    ]
    run_milestone("M1_CORE4", M1_VIEWS, "m1_core4", M1_OUT, m1_deps)

    run_step("m1_A5_v6_eocf_mice1", ["prod_train_v6.py", "--parts", "eocf", "--eocf-views", "A5_v6_eocf", "--t2-only", "--mice", "mice1"] + ep_args)
    run_step("cm_t2_loso", ["train_crossmouse_t2_loso.py", "--epochs", "50", "--batch-size", "96"])
    run_step("cm_prod", ["prod_train_v6.py", "--parts", "crossmouse", "--t2-only", "--epochs-full", "50", "--batch-size", "96"])
    run_step("v5_A3_A4_mice1", ["prod_t2_cnn_train.py", "--mice", "mice1", "--views", "A3_v1pro_rc12ns_ansc", "A4_v1pro_bin5_ansc"] + v5_args)

    m2_deps = list(m1_deps) + [
        PROD_V6 / "mice1" / "A5_v6_eocf" / "done_v6.json",
        PROD_V6 / "mice2" / "A5_v6_eocf" / "done_v6.json",
        PROD_V6 / "V6_CrossMouse" / "done_v6.json",
        PROD_V5 / "mice1" / "A3_v1pro_rc12ns_ansc" / "done_v5.json",
        PROD_V5 / "mice2" / "A3_v1pro_rc12ns_ansc" / "done_v5.json",
        PROD_V5 / "mice1" / "A4_v1pro_bin5_ansc" / "done_v5.json",
        PROD_V5 / "mice2" / "A4_v1pro_bin5_ansc" / "done_v5.json",
    ]
    run_milestone("M2_FULL8", M2_VIEWS, "full8_noa2", M2_OUT, m2_deps)
    log("=== STREAM A ALL QUEUE FINISHED ===")


if __name__ == "__main__":
    main()
