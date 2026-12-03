"""实验108 运行入口：m1/m2 的样本内同字同码诊断。

用法：
  python run.py --mouse mice2 --compare data/derived/m2_all_sessions_identity_v1/codes.npy
  python run.py --mouse mice1 --features global_z --proto       # 基线回归
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import codebooks
import common

K = common.K
PREREG = HERE / "preregistration.json"
WORK = common.ROOT / "data/derived/session_aligned_codebook_v1"

LDA_LAMBDAS = (0.01, 0.03, 0.1, 0.3, 1.0)
RIDGE_LAMBDAS = (0.01, 0.1, 1.0)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(codes, n=K):
    sub = np.asarray(codes)[:, :n]
    consistent = np.all(sub == sub[:1], axis=0)
    consensus = sub[0]
    unique = int(np.unique(consensus[consistent]).size)
    return {
        "total": int(n),
        "consistent": int(consistent.sum()),
        "unique_consensus": unique,
        "collision_discards": int(consistent.sum()) - unique,
    }


def evaluate(codes):
    result = {
        "all16": summarize(codes),
        "c100": summarize(codes, 100),
        "sessions": {},
        "train_argmax_accuracy": float((codes == np.arange(K)).mean()),
    }
    for session in range(4):
        part = codes[session * 4:(session + 1) * 4]
        entry = summarize(part)
        entry["min_unique_codes_per_repeat"] = int(
            min(len(np.unique(row)) for row in part)
        )
        result["sessions"][f"s{session + 1}"] = entry
    return result


def _model_name(kind, lam):
    return kind if lam is None else f"{kind}_lam{lam:g}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mouse", required=True, choices=("mice1", "mice2"))
    parser.add_argument("--features", nargs="+", default=["global_z", "session_z"],
                        choices=("global_z", "session_z"))
    parser.add_argument("--proto", action="store_true")
    parser.add_argument("--lda", nargs="*", type=float, default=list(LDA_LAMBDAS))
    parser.add_argument("--ridge", nargs="*", type=float, default=list(RIDGE_LAMBDAS))
    parser.add_argument("--compare", default=None,
                        help="参考 codes.npy，用于基线回归逐值比较")
    parser.add_argument("--tag", default="")
    parser.add_argument("--save-models", action="store_true")
    args = parser.parse_args()

    started = time.time()
    counts, module = common.load_mouse(args.mouse)
    print(f"loaded {args.mouse} counts {tuple(counts.shape)}", flush=True)
    work = WORK / args.mouse
    work.mkdir(parents=True, exist_ok=True)
    results = {
        "mouse": args.mouse,
        "protocol_sha256": _sha256(PREREG),
        "counts_shape": list(counts.shape),
        "candidates": {},
        "compare": {},
    }
    reference = None
    if args.compare:
        reference = np.load(args.compare, allow_pickle=False)
        results["compare"]["reference"] = str(Path(args.compare))

    for feature_mode in args.features:
        features, state = common.build(counts, module, feature_mode)
        print(f"[{args.mouse}] built {feature_mode} features "
              f"{features[0].shape} in {time.time() - started:.1f}s", flush=True)
        specs = []
        if args.proto:
            specs.append(("proto", None))
        specs.extend(("lda", lam) for lam in args.lda)
        specs.extend(("ridge", lam) for lam in args.ridge)
        for kind, lam in specs:
            t0 = time.time()
            if kind == "proto":
                model = codebooks.fit_proto(features, state)
            elif kind == "lda":
                model = codebooks.fit_lda(features, lam)
            else:
                model = codebooks.fit_ridge(features, lam)
            codes = codebooks.codes(features, model)
            name = f"{feature_mode}/{_model_name(kind, lam)}"
            results["candidates"][name] = evaluate(codes)
            np.save(work / (name.replace("/", "__") + "__codes.npy"), codes)
            if args.save_models or (codes.shape[1] == K and summarize(codes)["consistent"] == K):
                np.savez(
                    work / (name.replace("/", "__") + "__model.npz"),
                    kind=np.asarray(kind), lam=np.asarray(-1.0 if lam is None else lam),
                    W=model["W"].astype(np.float32),
                    bias=model.get("bias", np.zeros(K, dtype=np.float32)),
                )
            if reference is not None and kind == "proto":
                rows = min(codes.shape[0], reference.shape[0])
                results["compare"][name] = {
                    "identical": bool(np.array_equal(codes[:rows], reference[:rows])),
                    "rows_compared": int(rows),
                    "candidate_rows": int(codes.shape[0]),
                    "reference_rows": int(reference.shape[0]),
                }
            print(f"[{args.mouse}] {name}: {results['candidates'][name]['all16']} "
                  f"c100={results['candidates'][name]['c100']['consistent']} "
                  f"({time.time() - t0:.1f}s)", flush=True)
            del model, codes
        del features, state

    results["elapsed_seconds"] = round(time.time() - started, 1)
    suffix = f"_{args.tag}" if args.tag else ""
    out = HERE / f"RESULTS_{args.mouse}{suffix}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v["all16"] for k, v in results["candidates"].items()},
                     indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
