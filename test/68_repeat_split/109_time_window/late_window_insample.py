"""实验109 探索性检查：50–250 ms 窗的三分支特征 + 会话标准化 + 收缩 LDA。

这是窗口扫描之后的探索性 in-sample 检查（不属于 109 预注册的主指标），
用于判断「更好的窗口 + 闭式码本」能否避免使用判别式训练码本。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "108_m2_session_aligned_codebook"))

import codebooks
import common

K = common.K
START, STOP = 10, 50  # 5ms bins: 50–250 ms
WINDOW_MS = 200


def _bin(x, units, bin_ms):
    w = STOP - START
    factor = bin_ms // 5
    sliced = x.reshape(K, units, 50)[:, :, START:STOP]
    coarse = sliced.reshape(K, units, w // factor, factor).sum(axis=-1)
    return coarse.reshape(K, units * (w // factor))


def _branch_arrays(counts, module, units, bin_ms, transform, blocks):
    return [
        module.transform_counts(_bin(np.asarray(counts[b], dtype=np.float32), units, bin_ms),
                                transform)
        for b in blocks
    ]


def build(counts, module, units, mode):
    state = {"fit_blocks": np.arange(16, dtype=np.int64)}
    per_branch = []
    for i, (bin_ms, transform) in enumerate(common.BRANCHES):
        raw = _branch_arrays(counts, module, units, bin_ms, transform, range(16))
        if mode == "global_z":
            mean, scale = common.fit_stats(raw)
            normalized = [((x - mean) / scale).astype(np.float32) for x in raw]
        else:
            normalized = [None] * 16
            for session in range(4):
                start = session * 4
                mean, scale = common.fit_stats(raw[start:start + 4])
                for b in range(start, start + 4):
                    normalized[b] = ((raw[b] - mean) / scale).astype(np.float32)
        state[f"C{i}"] = common.centroid(normalized)
        parts = []
        for b in range(16):
            q = common._normalize(normalized[b])
            tau = (q @ state[f"C{i}"].T).std(axis=1, keepdims=True) + 1e-6
            parts.append(q / (len(common.BRANCHES) * tau))
        per_branch.append(parts)
        del raw, normalized
    features = [np.concatenate([per_branch[i][b] for i in range(3)], axis=1) for b in range(16)]
    return features, state


def summarize(codes):
    consistent = np.all(codes == codes[:1], axis=0)
    consensus = codes[0]
    sessions = {}
    for s in range(4):
        part = codes[s * 4:(s + 1) * 4]
        sessions[f"s{s + 1}"] = int(np.all(part == part[:1], axis=0).sum())
    return {"all16_consistent": int(consistent.sum()),
            "unique_consensus": int(np.unique(consensus[consistent]).size),
            "sessions": sessions,
            "c100": int(np.all(codes[:, :100] == codes[:1, :100], axis=0).sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mouse", required=True, choices=("mice1", "mice2"))
    parser.add_argument("--features", default="session_z", choices=("global_z", "session_z"))
    parser.add_argument("--lda", nargs="*", type=float, default=[0.01, 0.03, 0.05, 0.1])
    args = parser.parse_args()
    counts, module = common.load_mouse(args.mouse)
    units = counts.shape[-1] // 50
    features, state = build(counts, module, units, args.features)
    print(f"[{args.mouse}] window 50-250ms features {features[0].shape}", flush=True)
    result = {"mouse": args.mouse, "window_ms": [50, 250], "features": args.features,
              "exploratory": True, "candidates": {}}
    proto = {"kind": "proto", "W": common.prototype_D(state)}
    result["candidates"]["proto"] = summarize(codebooks.codes(features, proto))
    for lam in args.lda:
        model = codebooks.fit_lda(features, lam)
        result["candidates"][f"lda_lam{lam:g}"] = summarize(codebooks.codes(features, model))
        print(args.mouse, f"lda_lam{lam:g}", result["candidates"][f"lda_lam{lam:g}"], flush=True)
    (HERE / f"LATE_WINDOW_{args.mouse}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v["all16_consistent"] for k, v in result["candidates"].items()}))


if __name__ == "__main__":
    main()
