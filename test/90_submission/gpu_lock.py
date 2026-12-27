"""Fair FIFO cross-process OS-level GPU mutex + clock lock for laptop 3080.

Crash-safe OS byte lock (held for entire GPU critical section) + FIFO ticket queue.
Re-entrant within a process. Never deletes live tickets (own ticket self-heals if missing).
"""
from __future__ import annotations

import contextlib
import ctypes
import msvcrt
import os
import subprocess
import threading
import time
from pathlib import Path

LOCK_PATH = Path(r"E:\siclink_work\gpu_mutex.lock")
QUEUE_DIR = Path(r"E:\siclink_work\gpu_queue")
_PROC_LOCK = threading.RLock()
_DEPTH = 0
_KERNEL32 = ctypes.windll.kernel32


def _lock_clocks():
    subprocess.run(["nvidia-smi", "-lgc", "1200,1200"], capture_output=True)


def _reset_clocks():
    subprocess.run(["nvidia-smi", "-rgc"], capture_output=True)


def _pid_definitely_dead(pid: int) -> bool:
    h = _KERNEL32.OpenProcess(0x1000, False, int(pid))
    if not h:
        # Only treat access-denied (ERROR_ACCESS_DENIED=5) as alive (elevated process); invalid parameter (87) = dead
        err = _KERNEL32.GetLastError()
        return err == 87
    try:
        code = ctypes.c_ulong(0)
        ok = _KERNEL32.GetExitCodeProcess(h, ctypes.byref(code))
        return bool(ok) and (code.value != 259)
    finally:
        _KERNEL32.CloseHandle(h)


GUARD_BYTE = 1  # byte 1 = short queue guard; byte 0 = GPU mutex (never mix!)


def _lock_byte_blocking(fd):
    while True:
        try:
            os.lseek(fd, GUARD_BYTE, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return
        except OSError:
            time.sleep(0.02)


def _unlock_byte(fd):
    try:
        os.lseek(fd, GUARD_BYTE, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


def _unlock_gpu_byte(fd):
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


def _clean_stale_tickets_locked(my_name: str):
    # Must be called while holding byte-0 guard. Removes only confirmed-dead or very old (>2h) tickets, never my_name.
    now = time.time()
    for p in QUEUE_DIR.glob("*.ticket"):
        if p.name == my_name:
            continue
        try:
            parts = p.stem.split("_")
            pid = int(parts[-1])
            age = now - p.stat().st_mtime
            if age > 7200 or (age > 30 and _pid_definitely_dead(pid)):
                p.unlink(missing_ok=True)
        except Exception:
            pass


@contextlib.contextmanager
def gpu_session(poll_s: float = 0.15, lock_clocks: bool = True, verbose: bool = True):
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
        QUEUE_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        guard_fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_RDWR)
        ticket_path = None
        holding_os_lock = False
        try:
            if os.fstat(guard_fd).st_size < 2:
                os.lseek(guard_fd, 0, os.SEEK_SET)
                os.write(guard_fd, b"00")
            _lock_byte_blocking(guard_fd)
            try:
                # Clean tickets strictly older than 2h at enqueue time
                now = time.time()
                for p in QUEUE_DIR.glob("*.ticket"):
                    try:
                        if now - p.stat().st_mtime > 7200:
                            p.unlink(missing_ok=True)
                    except Exception:
                        pass
                tname = f"q_{time.time_ns():020d}_{os.getpid()}.ticket"
                my_name = tname
                ticket_path = QUEUE_DIR / tname
                ticket_path.write_text(str(os.getpid()), encoding="ascii")
            finally:
                _unlock_byte(guard_fd)

            waited_reported = False
            last_dead_clean = 0.0
            while True:
                now = time.time()
                # Periodically clean confirmed-dead PID tickets under byte-1 guard so dead head never blocks FIFO
                if now - last_dead_clean > 1.0:
                    last_dead_clean = now
                    try:
                        _lock_byte_blocking(guard_fd)
                        try:
                            for p in list(QUEUE_DIR.glob("*.ticket")):
                                try:
                                    parts = p.stem.split("_")
                                    pid = int(parts[-1])
                                    if pid != os.getpid() and (now - p.stat().st_mtime) > 5.0 and _pid_definitely_dead(pid):
                                        p.unlink(missing_ok=True)
                                except Exception:
                                    pass
                        finally:
                            _unlock_byte(guard_fd)
                    except Exception:
                        pass

                # Ensure our ticket file still exists (self-heal if anything removed it)
                if not ticket_path.exists():
                    try:
                        ticket_path.write_text(str(os.getpid()), encoding="ascii")
                    except Exception:
                        pass

                tickets = sorted(p.name for p in QUEUE_DIR.glob("*.ticket"))
                if tickets and tickets[0] == my_name:
                    try:
                        os.lseek(guard_fd, 0, os.SEEK_SET)
                        msvcrt.locking(guard_fd, msvcrt.LK_NBLCK, 1)
                        got_lock = True
                    except OSError:
                        got_lock = False

                    if got_lock:
                        holding_os_lock = True
                        try:
                            _clean_stale_tickets_locked(my_name)
                            tickets2 = sorted(p.name for p in QUEUE_DIR.glob("*.ticket"))
                            if tickets2 and tickets2[0] == my_name:
                                ticket_path.unlink(missing_ok=True)
                                break  # hold OS lock and exit loop
                        except Exception:
                            _unlock_gpu_byte(guard_fd)
                            holding_os_lock = False
                            raise
                        # Not first anymore -> release GPU byte 0 lock and continue (guard byte 1 not held here)
                        _unlock_gpu_byte(guard_fd)
                        holding_os_lock = False

                if not waited_reported and time.time() - t0 > 2.0 and verbose:
                    print(f"[gpu_session] queued for GPU FIFO mutex (queue_len={len(tickets)}, pid={os.getpid()})...", flush=True)
                    waited_reported = True
                time.sleep(poll_s)

            waited = time.time() - t0
            if verbose and waited > 1.0:
                print(f"[gpu_session] acquired GPU mutex after {waited:.1f}s FIFO wait (pid={os.getpid()})", flush=True)
            if lock_clocks:
                _lock_clocks()
            _DEPTH = 1
            try:
                yield
            finally:
                _DEPTH = 0
        finally:
            if holding_os_lock:
                try:
                    if lock_clocks:
                        _reset_clocks()
                finally:
                    _unlock_gpu_byte(guard_fd)
                    holding_os_lock = False
            if ticket_path is not None:
                try:
                    ticket_path.unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                os.close(guard_fd)
            except Exception:
                pass
