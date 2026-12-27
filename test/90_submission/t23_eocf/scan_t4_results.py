"""Summarize existing T4 v5 experiment JSON results to avoid repeating tests."""
import json
from pathlib import Path

root = Path(r"E:\siclink_work")
dirs = [root / "task4_v5"] + sorted(root.glob("t4_*")) + [
    root / "task4_v5" / d for d in ("eocf_job_res", "r2_cands", "r2_p", "r3_p", "r3b_p", "cv_r3b_fold0", "cv_r3b_fold1", "cv_r3b_fold2", "t4_blend_screen", "t4_eocf_kw", "t4_post_fast", "t4_post_sweep")
]
seen = set()
for d in dirs:
    if d in seen or not d.exists() or not d.is_dir():
        continue
    seen.add(d)
    files = list(d.glob("*.json"))
    npys = list(d.glob("*.npy"))
    print(f"=== {d} ({len(files)} json, {len(npys)} npy) ===")
    for f in files[:20]:
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(j, dict):
            brief = {}
            for k in ("mean_ocf", "fold", "tag", "name", "mode", "ocf", "score", "base"):
                if k in j and not isinstance(j[k], (dict, list)):
                    brief[k] = j[k]
            for mk in ("mice1", "mice2"):
                if mk in j and isinstance(j[mk], dict) and "ocf" in j[mk]:
                    brief[mk] = round(j[mk]["ocf"], 3)
            if brief:
                print("  ", f.name, brief)
            else:
                print("  ", f.name, "keys:", list(j.keys())[:8], str(j)[:240])
        elif isinstance(j, list):
            print("  ", f.name, "list len", len(j), str(j[:2])[:240])
