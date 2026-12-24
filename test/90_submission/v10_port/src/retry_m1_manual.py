"""Manual M1 retry under the shared milestone FileLock, without disturbing Stream A/B training queues."""
from __future__ import annotations

import json
import os
import sys
import time

from orchestrate_stream_a import M1_OUT, M1_VIEWS, PROD_V5, PROD_V6, run_milestone


def main():
    if not os.environ.get("RETRY_M1_NO_FILE_REDIRECT"):
        sys.stdout.flush()
        sys.stderr.flush()
        fd = os.open(r"D:\data\siclink\work\logs_retry_m1.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)
    t0 = time.time()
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
    print(f"[retry_m1] start t0={t0:.3f}", flush=True)
    run_milestone("M1_CORE4", M1_VIEWS, "m1_core4", M1_OUT, m1_deps)
    done_marker = M1_OUT / "DONE_OK"
    fail_marker = M1_OUT / "M_FAILED.json"
    ok = done_marker.exists() and done_marker.stat().st_mtime >= t0
    if ok and fail_marker.exists():
        fail_marker.unlink()
    print(json.dumps({"done_ok": done_marker.exists(), "fresh_done_ok": ok, "removed_old_fail": ok and not fail_marker.exists()}), flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
