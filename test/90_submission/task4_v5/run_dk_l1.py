import sys
from t4_subset_val import eval_candidate

ALL = {
    "dk48_t05": {"eocf_kw": {"deterministic_k": 48, "m_cache": 64, "top_mask_k": 64, "T": 0.5, "T_init": 0.5, "init_top_k": 24}, "cache_tag": "dk48_t05"},
    "dk48_t08": {"eocf_kw": {"deterministic_k": 48, "m_cache": 64, "top_mask_k": 64, "T": 0.8, "T_init": 0.5, "init_top_k": 24}, "cache_tag": "dk48_t08"},
    "dk12_t05": {"eocf_kw": {"deterministic_k": 12, "m_cache": 24, "top_mask_k": 24, "T": 0.5, "T_init": 0.5, "init_top_k": 24}, "cache_tag": "dk12_t05"},
    "dk16_t04": {"eocf_kw": {"deterministic_k": 16, "m_cache": 24, "top_mask_k": 24, "T": 0.4, "T_init": 0.5, "init_top_k": 24}, "cache_tag": "dk16_t04"},
}


def main():
    names = sys.argv[1:] or list(ALL.keys())
    for n in names:
        eval_candidate(n, ALL[n], split_name="scr0", session_rows=32)


if __name__ == "__main__":
    main()
