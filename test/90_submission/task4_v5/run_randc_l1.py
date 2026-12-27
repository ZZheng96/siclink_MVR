import sys
from t4_subset_val import eval_candidate

B = {
    "fwdvar_rcw10_aux_llw_dn192_a15": 0.35,
    "fwdvar_fg_llw_a15": 0.35,
    "mlpkt_rcw10_v1": 0.3,
}
K192 = "fwdvar_randc_llw_dn192_a15"
K256 = "fwdvar_randc_llw_dn256_a15"


def blend(w_new: dict) -> dict:
    s = sum(w_new.values())
    bs = 1.0 - s
    out = {k: v * bs for k, v in B.items()}
    out.update(w_new)
    return out


ALL = {
    "randc192_w30": {"comp_weights": blend({K192: 0.30}), "replace_base": True, "cache_tag": "randc192_w30"},
    "randc256_w30": {"comp_weights": blend({K256: 0.30}), "replace_base": True, "cache_tag": "randc256_w30"},
    "randc192_w20": {"comp_weights": blend({K192: 0.20}), "replace_base": True, "cache_tag": "randc192_w20"},
    "randc_mix_w30": {"comp_weights": blend({K192: 0.15, K256: 0.15}), "replace_base": True, "cache_tag": "randc_mix_w30"},
}


def main():
    names = sys.argv[1:] or list(ALL.keys())
    for n in names:
        eval_candidate(n, ALL[n], split_name="scr0", session_rows=32)


if __name__ == "__main__":
    main()
