"""实验108 独立审计：只读重放基线、会话标准化与判别式码本结果。

不重训 logistic，只用保存的 W/b 复算码与指标；基线码与实验104/106
的存档逐值比较。
"""

import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import codebooks
import common
from run import evaluate

ROOT = common.ROOT
WORK = ROOT / "data/derived/session_aligned_codebook_v1"
M2_REFERENCE = ROOT / "data/derived/m2_all_sessions_identity_v1/codes.npy"
M1_REFERENCE = ROOT / "data/derived/unified_direct_cover_v1/sample_in/m1s1/codes.npy"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    checks = []

    def check(name, condition, detail=None):
        checks.append({"check": name, "passed": bool(condition), "detail": detail})
        if not condition:
            raise AssertionError(f"{name} failed: {detail}")

    protocol_hash = sha256(HERE / "preregistration.json")
    for mouse in ("mice1", "mice2"):
        result = json.loads((HERE / f"RESULTS_{mouse}_logistic_stage3.json").read_text(encoding="utf-8"))
        check(f"{mouse}/protocol_hash", result["protocol_sha256"] == protocol_hash,
              result["protocol_sha256"])
        check(f"{mouse}/train_accuracy", result["train_accuracy"] == 1.0,
              result["train_accuracy"])
        check(f"{mouse}/all16", result["metrics"]["all16"] == {
            "total": 2748, "consistent": 2748, "unique_consensus": 2748,
            "collision_discards": 0}, result["metrics"]["all16"])
        check(f"{mouse}/c100", result["metrics"]["c100"] == {
            "total": 100, "consistent": 100, "unique_consensus": 100,
            "collision_discards": 0}, result["metrics"]["c100"])

        counts, module = common.load_mouse(mouse)
        expected_dim = 6700 if mouse == "mice1" else 3900
        check(f"{mouse}/counts_shape", tuple(counts.shape) == (16, 2748, expected_dim),
              list(counts.shape))

        global_features, global_state = common.build(counts, module, "global_z")
        proto = {"kind": "proto", "W": common.prototype_D(global_state)}
        proto_codes = codebooks.codes(global_features, proto)
        reference = np.load(M2_REFERENCE if mouse == "mice2" else M1_REFERENCE,
                            allow_pickle=False)
        compared = proto_codes if mouse == "mice2" else proto_codes[:reference.shape[0]]
        check(f"{mouse}/proto_baseline_identical", np.array_equal(compared, reference),
              {"shape": list(compared.shape)})
        check(f"{mouse}/proto_metrics", evaluate(proto_codes)["all16"]["consistent"] ==
              (2280 if mouse == "mice2" else 2748), evaluate(proto_codes)["all16"])
        del global_features, global_state, proto, proto_codes

        session_features, session_state = common.build(counts, module, "session_z")
        model_path = WORK / mouse / "session_z__logistic__model.npz"
        with np.load(model_path, allow_pickle=False) as archive:
            model = {"kind": "logistic", "W": archive["W"], "bias": archive["bias"]}
        check(f"{mouse}/model_shapes", model["W"].shape == (session_features[0].shape[1], 2748)
              and model["bias"].shape == (2748,), [list(model["W"].shape), list(model["bias"].shape)])
        check(f"{mouse}/model_finite",
              bool(np.isfinite(model["W"]).all() and np.isfinite(model["bias"]).all()))
        replay = codebooks.codes(session_features, model)
        saved = np.load(WORK / mouse / "session_z__logistic__codes.npy", allow_pickle=False)
        check(f"{mouse}/logistic_codes_replay", np.array_equal(replay, saved),
              {"shape": list(replay.shape)})
        check(f"{mouse}/logistic_metrics", evaluate(replay) == result["metrics"],
              evaluate(replay)["all16"])

        for session in range(4):
            start = session * common.BLOCKS_PER_SESSION
            raw = common.branch_arrays(
                counts, module, *common.BRANCHES[0],
                list(range(start, start + common.BLOCKS_PER_SESSION)),
            )
            mean, scale = common.fit_stats(raw)
            check(f"{mouse}/session{session}_isolation",
                  np.array_equal(mean, session_state[f"mean0_s{session}"])
                  and np.array_equal(scale, session_state[f"scale0_s{session}"]))
            del raw
        del session_features, session_state

    for source in ("run.py", "run_logistic.py", "codebooks.py", "logistic.py", "common.py"):
        tree = ast.parse((HERE / source).read_text(encoding="utf-8"))
        names = {node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")
                 for node in ast.walk(tree) if isinstance(node, (ast.Attribute, ast.Name))}
        check(f"no_hungarian/{source}", "linear_sum_assignment" not in names)
        text = (HERE / source).read_text(encoding="utf-8")
        check(f"no_hungarian_text/{source}", "hungarian" not in text.lower())
    common_names = {
        node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", "")
        for node in ast.walk(ast.parse((HERE / "common.py").read_text(encoding="utf-8")))
        if isinstance(node, (ast.Attribute, ast.Name))
    }
    check("no_target_in_common", "target" not in common_names)

    report = {"protocol_sha256": protocol_hash, "passed": True, "checks": checks}
    (HERE / "AUDIT.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": True, "checks": len(checks)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
