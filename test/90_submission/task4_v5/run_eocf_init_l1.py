import json
from pathlib import Path

from t4_subset_val import eval_candidate

CANDS = [
    ("init_mc48_ti035", {"eocf_kw": {"m_cache": 48, "top_mask_k": 48, "T_init": 0.35, "T": 0.5}, "cache_tag": "init_mc48_ti035"}),
    ("init_mc64_ti03", {"eocf_kw": {"m_cache": 64, "top_mask_k": 64, "T_init": 0.30, "T": 0.5}, "cache_tag": "init_mc64_ti03"}),
]


def main():
    out = []
    for name, cand in CANDS:
        out.append(eval_candidate(name, cand, split_name="scr0", session_rows=32))
    Path(r"E:\siclink_work\task4_v5\subset_val_cache\run_eocf_init_l1.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
