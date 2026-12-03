"""实验108 第三级运行入口：判别式线性码本（softmax）。"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import codebooks
import common
import logistic
from run import PREREG, WORK, _sha256, evaluate

K = common.K


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mouse", required=True, choices=("mice1", "mice2"))
    parser.add_argument("--features", default="session_z", choices=("global_z", "session_z"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    started = time.time()
    counts, module = common.load_mouse(args.mouse)
    features, state = common.build(counts, module, args.features)
    print(f"[{args.mouse}] built {args.features} features in {time.time() - started:.1f}s",
          flush=True)
    model = logistic.fit(features, epochs=args.epochs, lr=args.lr, seed=args.seed)
    print(f"[{args.mouse}] logistic train_accuracy={model['train_accuracy']:.6f} "
          f"epochs={model['epochs_run']} ({time.time() - started:.1f}s)", flush=True)
    codes = codebooks.codes(features, model)
    result = {
        "mouse": args.mouse,
        "protocol_sha256": _sha256(PREREG),
        "feature_mode": args.features,
        "codebook": "logistic",
        "seed": args.seed,
        "lr": args.lr,
        "train_accuracy": model["train_accuracy"],
        "epochs_run": model["epochs_run"],
        "elapsed_seconds": round(time.time() - started, 1),
        "metrics": evaluate(codes),
    }
    work = WORK / args.mouse
    work.mkdir(parents=True, exist_ok=True)
    np.save(work / f"{args.features}__logistic__codes.npy", codes)
    np.savez(
        work / f"{args.features}__logistic__model.npz",
        kind=np.asarray("logistic"), W=model["W"], bias=model["bias"],
    )
    suffix = f"_{args.tag}" if args.tag else ""
    out = HERE / f"RESULTS_{args.mouse}_logistic{suffix}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"]["all16"], indent=2, ensure_ascii=False), flush=True)
    print(json.dumps(result["metrics"]["c100"], indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
