"""Cross-process OS-level GPU mutex + clock lock for laptop 3080 (prevents concurrent GPU jobs / power-off).

Uses msvcrt.locking on 1 byte of a shared lock file (OS releases byte-range locks automatically on process death).
Re-entrant within the same process (nested `with gpu_session():` blocks do not deadlock).
Usage:
    from gpu_lock import gpu_session
    with gpu_session():
        ... GPU work ...
"""
from __future__ import annotations

import contextlib
import msvcrt
import os
import subprocess
import threading
import time
from pathlib import Path

LOCK_PATH = Path(r"E:\siclink_work\gpu_mutex.lock")
_PROC_LOCK = threading.RLock()
_DEPTH = 0


def _lock_clocks():
    subprocess.run(["nvidia-smi", "-lgc", "1200,1200"], capture_output=True)


def _reset_clocks():
    subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


@contextlib.contextmanager
def gpu_session(poll_s: float = 2.0, lock_clocks: bool = True, verbose: bool = True):
    global _DEPTH
    with _PROC_LOCK:
        if _DEPTH > 0:
            _DEPTH += 1
            try:
                yield
            finally:
                _DEPTH -= 1
            return

        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_RDWR)
        t0 = time.time()
        got = False
        try:
            if os.fstat(fd).st_size < 1:
                os.write(fd, b"0")
            os.lseek(fd, 0, os.SEEK_SET)
            waited_reported = False
            while True:
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    got = True
                    break
                except OSError:
                    if not waited_reported and verbose:
                        print(f"[gpu_session] waiting for GPU mutex (pid={os.getpid()})...", flush=True)
                        waited_reported = True
                    time.sleep(poll_s)
            waited = time.time() - t0
            if verbose and waited > 1.0:
                print(f"[gpu_session] acquired GPU mutex after {waited:.1f}s (pid={os.getpid()})", flush=True)
            if lock_clocks:
                _lock_clocks()
            _DEPTH = 1
            try:
                yield
            finally:
                _DEPTH = 0
        finally:
            try:
                if lock_clocks and got:
                    _reset_clocks()
            finally:
                if got:
                    try:
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
                os.close(fd)
