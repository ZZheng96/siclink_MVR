"""实验114：仅将普通Poisson改为profile gain Poisson，并严格重放实验51基线。"""

import argparse
import gc
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

EXPERIMENT51 = ROOT / "test/04_representation_structure/51_hierarchical_poisson"
EXPERIMENT48 = ROOT / "test/06_fusion_transduction/48_high_capacity_generalization"
RUN_51 = EXPERIMENT51 / "run.py"
RUN_48 = EXPERIMENT48 / "run.py"
REFERENCE_RESULTS_51 = EXPERIMENT51 / "development_results.json"
PREREGISTRATION = OUT / "preregistration.json"
RESULTS = OUT / "RESULTS.json"
SELECTION = OUT / "SELECTION.json"
BASELINE = "ordinary_poisson"
CANDIDATE = "profile_gain_poisson"
REFERENCE_ARM_51 = "hierarchical_poisson"
MICE = ("mice1", "mice2")
TASKS = ("task2", "task3")
TASK2_FOLDS = ("session1", "session2", "session3")
TASK3_FOLDS = ("20261126", "20261127")
REQUIRED_NONNEGATIVE_FOLDS = {"task2": 2, "task3": 2}
METRICS = (
    "raw_top1_accuracy",
    "raw_recall_at_32",
    "raw_top1_official_ocf",
    "assigned_final_ocf",
)
REPLAY_TOLERANCE = 1e-6
N_CLASSES = 2748
BIN_MS = 25
DCT_CUTOFF = 16
TRAIN_SEED = 42
# 7fc8587 只做 test 目录重编号并改写脚本内路径，导致实验48/51源码哈希漂移。
# 历史blob哈希已用git show核对：与各自结果文件记录一致；当前哈希在预注册中冻结。
MIGRATION = {
    "commit": "7fc8587",
    "historical_51_sha256": "b4516737b40b9f37b0bfc67a9e201b1c58e08fe204379157eca9134187e87c07",
    "current_51_sha256": "af04cfeec1002a794e695331a0e1f1d410d72f1da4bb7a0e1effd7ba85915acd",
    "historical_48_sha256": "4b1ecd339df387867d00afbe3948f6dd3a2cf9300a281bf560a36a2de0d62b07",
    "current_48_sha256": "a7ad4d94acf9e1ad6cfce30292865a34a21652dc6dbc7f37befd7f1a17289035",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    """分块读取只读文件，避免把大文件一次性载入内存。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(name, path):
    """按文件路径加载冻结模块，同时记录实际执行源码的哈希。"""
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"无法加载模块: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, file_sha256(path)


# 实验51内部也会加载实验48；这里显式加载一份，统一使用本模块的OCF与聚合接口。
EXP51, EXP51_RUN_SHA256 = load_module("siclink_experiment51_for114", RUN_51)
EXP48, EXP48_RUN_SHA256 = load_module("siclink_experiment48_for114", RUN_48)


def write_json(path, value):
    """以禁止NaN的JSON原子写入结果。"""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def verify_frozen_sources(preregistration):
    """在真实运行前后核对本实验与全部只读来源。"""
    actual = {}
    for relative, expected in preregistration["frozen_sources"].items():
        path = ROOT / relative
        digest = file_sha256(path)
        require(digest == expected["sha256"], f"冻结来源SHA256改变: {relative}")
        actual[relative] = {"sha256": digest}
    return actual


def validate_preregistration():
    """真实数据或CUDA运行前，验证唯一科学改动和全部门限均已冻结。"""
    raw = PREREGISTRATION.read_bytes()
    value = json.loads(raw)
    require(value["experiment_id"] == OUT.name, "预注册实验编号不匹配")
    require(value["freeze_revision"] == 1, "预注册修订号不匹配")
    require(
        value["status"] == "frozen_before_any_candidate_real_metrics",
        "candidate真实指标计算前必须完成冻结",
    )
    require(value["data"]["cache_access"] == "read-only; never rebuild", "共享缓存必须只读")
    require(value["data"]["development_subset_size"] == 256, "开发集字数改变")
    require(value["folds"]["task2"] == list(TASK2_FOLDS), "Task2折改变")
    require(value["folds"]["task3"] == list(TASK3_FOLDS), "Task3折改变")
    change = value["single_change"]
    require(change["baseline_function"] == "EXP51.poisson_scores", "基线函数改变")
    require(
        change["candidate_formula"]
        == "x @ log(rate).T - x.sum(axis=1,keepdims=True) @ log(rate.sum(axis=1)[None,:])",
        "candidate公式改变",
    )
    require(change["other_changes"] == [], "除score外不得有其他科学改动")
    gate = value["advancement_gate"]
    require(gate["comparator"] == BASELINE, "门限比较对象必须是普通Poisson")
    require(gate["macro_assigned_ocf_delta_minimum"] == 3.0, "macro门限改变")
    require(gate["both_mouse_deltas_minimum"] == 0.0, "双鼠门限改变")
    require(
        gate["required_nonnegative_folds"] == REQUIRED_NONNEGATIVE_FOLDS,
        "折级门限改变",
    )
    require(value["hyperparameter_search"] is False, "禁止扫参")
    require(value["outputs"]["model_artifacts"] == "none", "不得保留模型文件")
    verify_frozen_sources(value)
    return value, hashlib.sha256(raw).hexdigest()


def load_reference51():
    """只读载入实验51结果；不读取production指标作为本实验门限。"""
    raw = REFERENCE_RESULTS_51.read_bytes()
    results = json.loads(raw)
    require(results["experiment"] == "51_hierarchical_poisson", "实验51来源不匹配")
    require(results["status"] == "development_results_complete", "实验51结果不完整")
    require(
        results["run"]["implementation_sha256"] == MIGRATION["historical_51_sha256"],
        "实验51结果记录的历史源码哈希偏移",
    )
    require(EXP51_RUN_SHA256 == MIGRATION["current_51_sha256"], "实验51当前源码不在冻结迁移内")
    require(
        results["reference48"]["run_code_sha256"] == MIGRATION["historical_48_sha256"],
        "实验48历史源码哈希偏移",
    )
    require(EXP48_RUN_SHA256 == MIGRATION["current_48_sha256"], "实验48当前源码不在冻结迁移内")
    require(
        results["development_picture_subset"] == EXP51.development_subset().tolist(),
        "实验51开发集图片子集改变",
    )
    require(len(results["block"]) == 22, "实验51逐块结果不完整")
    require(
        all(row["arm"] == REFERENCE_ARM_51 and row["epoch"] == 1 for row in results["block"]),
        "实验51基线臂或确定性epoch改变",
    )
    return {
        "results": results,
        "development_results_sha256": hashlib.sha256(raw).hexdigest(),
        "run_code_sha256": EXP51_RUN_SHA256,
        "experiment48_run_code_sha256": EXP48_RUN_SHA256,
        "cache_manifest_sha256": results["cache_manifest_sha256"],
    }


def profile_gain_poisson_scores(observations, rate, device, *, batch_size=256):
    """计算x@log(rate).T-x.sum(1)@log(rate.sum(1))，省略类别无关常数。"""
    observations = np.asarray(observations, dtype=np.float32)
    rate = np.asarray(rate, dtype=np.float32)
    require(
        observations.ndim == 2 and rate.ndim == 2
        and observations.shape[1] == rate.shape[1],
        "profile Poisson输入必须是特征数匹配的二维矩阵",
    )
    require(
        np.isfinite(observations).all() and np.all(observations >= 0)
        and np.isfinite(rate).all() and np.all(rate > 0),
        "profile Poisson观测必须为非负有限计数，rate必须为正有限值",
    )
    output = np.empty((len(observations), len(rate)), dtype=np.float32)
    device = torch.device(device)
    x = torch.as_tensor(np.ascontiguousarray(observations), dtype=torch.float32, device=device)
    rate_tensor = torch.as_tensor(np.ascontiguousarray(rate), dtype=torch.float32, device=device)
    log_rate = torch.log(rate_tensor)
    log_rate_sum = torch.log(rate_tensor.sum(dim=1, dtype=torch.float32)).unsqueeze(0)
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            stop = min(start + batch_size, len(x))
            score_part = torch.mm(x[start:stop], log_rate.t())
            observation_total = x[start:stop].sum(dim=1, dtype=torch.float32).unsqueeze(1)
            scores = score_part - observation_total * log_rate_sum
            require(
                scores.ndim == 2 and scores.shape == (stop - start, len(rate))
                and scores.dtype == torch.float32,
                "profile Poisson完整候选分数形状或dtype异常",
            )
            output[start:stop] = scores.cpu().numpy()
    require(np.isfinite(output).all(), "profile Poisson出现非有限分数")
    return output


def evaluate_prepared(prepared, ocf_cache, *, arm, device, batch_size=256):
    """两臂共享prepare、开发集映射、OCF、Hungarian和逐块行结构。"""
    require(arm in (BASELINE, CANDIDATE), "未知实验臂")
    rows = []
    for entry in prepared["validation"]:
        targets = entry["targets"]
        if arm == BASELINE:
            # 基线必须逐字调用实验51原函数，不能复制或改写其公式。
            full_scores = EXP51.poisson_scores(
                entry["observations"], entry["rate"], entry["repeats"], device,
                batch_size=batch_size,
            )
        else:
            full_scores = profile_gain_poisson_scores(
                entry["observations"], entry["rate"], device, batch_size=batch_size,
            )
        require(
            full_scores.shape == (len(targets), len(entry["rate"])),
            "完整query-by-class分数矩阵形状异常",
        )
        positions = EXP48.subset_positions(targets, prepared["subset"])
        logits = full_scores[positions]
        evaluation_targets = targets[positions]
        require(
            logits.shape == (len(prepared["subset"]), len(entry["rate"])),
            "开发集评价未保留全部候选列",
        )
        metrics = EXP48.evaluate_logits(logits, evaluation_targets, ocf_cache)
        rows.append({
            "task": prepared["task"],
            "arm": arm,
            "mouse": prepared["mouse"],
            "fold": prepared["fold"],
            "block": entry["block"],
            "epoch": 1,
            "n_rows": len(evaluation_targets),
            "full_score_shape": list(full_scores.shape),
            "evaluation_score_shape": list(logits.shape),
            "validation_repeats_per_row": entry["repeats"],
            "task3_repeat_aggregation": False,
            "three_dimensional_score_tensor_constructed": False,
            **metrics,
        })
    return rows


def replay_baseline_blocks(actual_rows, reference51):
    """candidate之前逐块核对四项指标；任一误差超过1e-6立即中止。"""
    identifiers = ("task", "mouse", "fold", "block")
    audits = []
    for actual in actual_rows:
        matches = [
            row for row in reference51["results"]["block"]
            if all(row[key] == actual[key] for key in identifiers)
            and row["arm"] == REFERENCE_ARM_51 and row["epoch"] == 1
        ]
        require(len(matches) == 1, f"实验51逐块基线来源不唯一: {actual}")
        expected = matches[0]
        errors = {metric: abs(float(actual[metric] - expected[metric])) for metric in METRICS}
        maximum = max(errors.values())
        require(maximum <= REPLAY_TOLERANCE, f"普通Poisson基线重放失败: {identifiers}; {errors}")
        audits.append({
            **{key: actual[key] for key in identifiers},
            "metric_absolute_errors": errors,
            "max_absolute_error": maximum,
            "passed": True,
        })
    return audits


def replay_baseline_aggregates(results, reference51):
    """对mouse_fold/mouse/fold/macro再次独立核对实验51全部聚合指标。"""
    keys_by_level = {
        "mouse_fold": ("mouse", "fold"),
        "mouse": ("mouse",),
        "fold": ("fold",),
        "macro": (),
    }
    audits = {}
    for level, extra_keys in keys_by_level.items():
        actual_rows = [row for row in results[level] if row["arm"] == BASELINE]
        expected_rows = reference51["results"][level]
        require(len(actual_rows) == len(expected_rows), f"{level}基线聚合行数改变")
        maximum = 0.0
        for actual in actual_rows:
            identifiers = {key: actual[key] for key in extra_keys}
            expected = EXP48.find_aggregate(
                expected_rows, actual["task"], REFERENCE_ARM_51, 1, **identifiers,
            )
            require(
                actual["n_source_cells"] == expected["n_source_cells"]
                and actual["n_evaluation_rows"] == expected["n_evaluation_rows"],
                f"{level}基线聚合计数改变",
            )
            errors = {metric: abs(float(actual[metric] - expected[metric])) for metric in METRICS}
            maximum = max(maximum, max(errors.values()))
            require(maximum <= REPLAY_TOLERANCE, f"{level}基线聚合重放失败: {errors}")
        audits[level] = {
            "rows_checked": len(actual_rows),
            "max_absolute_error": maximum,
            "passed": True,
        }
    return audits


def gate_decision(macro_delta, mouse_deltas, fold_deltas, required_folds):
    """严格执行预注册的绝对OCF门，不做任何事后放宽。"""
    nonnegative_folds = sum(delta >= 0 for delta in fold_deltas.values())
    gates = {
        "macro_assigned_ocf_delta_at_least_3": macro_delta >= 3.0,
        "both_mouse_deltas_nonnegative": all(delta >= 0 for delta in mouse_deltas.values()),
        "fold_deltas_nonnegative": nonnegative_folds >= required_folds,
    }
    return gates, nonnegative_folds, all(gates.values())


def build_selection(results, preregistration_hash):
    """candidate只与普通Poisson比较；production 48不参与本实验门限。"""
    tasks = {}
    for task in TASKS:
        baseline = EXP48.find_aggregate(results["macro"], task, BASELINE, 1)
        candidate = EXP48.find_aggregate(results["macro"], task, CANDIDATE, 1)
        mouse_deltas = {}
        for mouse in MICE:
            before = EXP48.find_aggregate(results["mouse"], task, BASELINE, 1, mouse=mouse)
            after = EXP48.find_aggregate(results["mouse"], task, CANDIDATE, 1, mouse=mouse)
            mouse_deltas[mouse] = float(after["assigned_final_ocf"] - before["assigned_final_ocf"])
        fold_ids = TASK2_FOLDS if task == "task2" else TASK3_FOLDS
        fold_deltas = {}
        for fold in fold_ids:
            before = EXP48.find_aggregate(results["fold"], task, BASELINE, 1, fold=fold)
            after = EXP48.find_aggregate(results["fold"], task, CANDIDATE, 1, fold=fold)
            fold_deltas[fold] = float(after["assigned_final_ocf"] - before["assigned_final_ocf"])
        macro_delta = float(candidate["assigned_final_ocf"] - baseline["assigned_final_ocf"])
        gates, nonnegative_folds, advance = gate_decision(
            macro_delta, mouse_deltas, fold_deltas, REQUIRED_NONNEGATIVE_FOLDS[task],
        )
        tasks[task] = {
            "selected_macro": {BASELINE: baseline, CANDIDATE: candidate},
            "profile_gain_poisson_minus_ordinary_poisson": {
                "macro_assigned_final_ocf": macro_delta,
                "per_mouse_assigned_final_ocf": mouse_deltas,
                "per_fold_assigned_final_ocf": fold_deltas,
            },
            "nonnegative_fold_count": nonnegative_folds,
            "required_nonnegative_fold_count": REQUIRED_NONNEGATIVE_FOLDS[task],
            "gates": gates,
            "advance": advance,
            "next_step": (
                "仅说明值得与v5做固定配对验证；不接生产，不宣称复现39.4"
                if advance else
                "停止；不接生产、不评Task2 session4/Task3 seed42、不做后续融合或扫参"
            ),
        }
    return {
        "schema": 1,
        "experiment_id": OUT.name,
        "status": "development_selection_complete",
        "development_reuse": "仅开发集复用；非pristine验证，非Kaggle结果",
        "comparator": BASELINE,
        "production_48_used_for_gate": False,
        "tasks": tasks,
        "advance": all(task["advance"] for task in tasks.values()),
        "direct_production_adoption": False,
        "task2_session4_or_task3_seed42_evaluated": False,
        "fusion_or_hyperparameter_search_performed": False,
        "claim_39_4_reproduced": False,
        "preregistration_sha256": preregistration_hash,
        "results_sha256": file_sha256(RESULTS),
    }


def reference_metadata(reference51):
    return {
        "development_results": (
            "test/04_representation_structure/51_hierarchical_poisson/development_results.json"
        ),
        "development_results_sha256": reference51["development_results_sha256"],
        "run_code_sha256": reference51["run_code_sha256"],
        "experiment48_run_code_sha256": reference51["experiment48_run_code_sha256"],
        "baseline_arm_in_reference": REFERENCE_ARM_51,
        "baseline_arm_here": BASELINE,
    }


def run_experiment():
    """前台执行完整Task2/Task3；严格先基线重放、后candidate。"""
    preregistration, preregistration_hash = validate_preregistration()
    reference51 = load_reference51()
    require(not RESULTS.exists() and not SELECTION.exists(), "真实结果已存在，拒绝未授权的重复运行")
    require(torch.cuda.is_available(), "真实开发实验要求CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")

    _, manifest_hash = EXP48.preflight_cache()
    require(manifest_hash == reference51["cache_manifest_sha256"], "共享cache manifest与实验51不一致")
    require(
        manifest_hash == preregistration["data"]["cache_manifest_sha256"],
        "共享cache manifest与预注册不一致",
    )
    subset = EXP51.development_subset()
    print("加载只读共享25ms uint16计数与公开图库", flush=True)
    blocks = EXP51.load_cached_blocks(
        ROOT / "test/.cache/shared_preprocessing_v1", split="train", bin_ms=BIN_MS,
    )
    require(tuple(block.key for block in blocks) == tuple(sorted(EXP51.BLOCKS)), "缓存块集合改变")
    require(
        all(block.features.dtype == np.uint16 and block.bin_ms == BIN_MS for block in blocks),
        "真实计数必须为共享25ms uint16",
    )
    images = (
        np.load(
            ROOT / "test/.cache/shared_preprocessing_v1/pictures.npy",
            mmap_mode="r", allow_pickle=False,
        ) >= 128
    ).astype(np.float32)
    require(images.shape == (N_CLASSES, 64, 64), "公开图库形状改变")
    bank = EXP51.dct_encode(images, DCT_CUTOFF).astype(np.float32)
    require(bank.shape == (N_CLASSES, DCT_CUTOFF * DCT_CUTOFF), "DCT16 bank形状改变")
    ocf_cache = EXP48.OcfPairCache(images, device="cuda", batch_size=32)

    block_rows = []
    fold_audits = []
    block_replay_audits = []
    started = time.perf_counter()
    models_completed = 0
    total_models = (len(TASK2_FOLDS) + len(TASK3_FOLDS)) * len(MICE)
    for task in TASKS:
        fold_ids = TASK2_FOLDS if task == "task2" else TASK3_FOLDS
        for fold in fold_ids:
            split = EXP51.make_split(
                blocks, task,
                seed=TRAIN_SEED if task == "task2" else int(fold),
                validation_session=fold if task == "task2" else "session4",
            )
            EXP51.validate_split(split, blocks)
            require(
                split.validation_session != "session4" if task == "task2" else split.seed != 42,
                "遇到禁止的最终折",
            )
            for mouse in MICE:
                mouse_blocks = [block for block in blocks if block.mouse == mouse]
                require(len(mouse_blocks) == 4, f"{mouse}缺少session")
                prepare = EXP51.prepare_task2 if task == "task2" else EXP51.prepare_task3
                prepared = prepare(mouse_blocks, split, mouse, fold, subset, bank)
                fold_audits.append(prepared["audit"])
                models_completed += 1
                print(
                    f"START {models_completed}/{total_models} task={task} fold={fold} "
                    f"mouse={mouse}：先重放普通Poisson",
                    flush=True,
                )
                baseline_rows = evaluate_prepared(
                    prepared, ocf_cache, arm=BASELINE, device=device,
                )
                replay = replay_baseline_blocks(baseline_rows, reference51)
                block_replay_audits.extend(replay)
                print(
                    f"BASELINE_REPLAY_OK max_error={max(row['max_absolute_error'] for row in replay):.3g}",
                    flush=True,
                )
                # 只有当前mouse-fold全部基线指标通过后才计算candidate真实指标。
                candidate_rows = evaluate_prepared(
                    prepared, ocf_cache, arm=CANDIDATE, device=device,
                )
                block_rows.extend(baseline_rows)
                block_rows.extend(candidate_rows)
                print(
                    f"DONE {models_completed}/{total_models} elapsed_seconds="
                    f"{time.perf_counter() - started:.1f}",
                    flush=True,
                )
                prepared.clear()
                gc.collect()

    require(models_completed == total_models and len(block_rows) == 44, "真实结果网格不完整")
    results = {
        "schema": 1,
        "experiment_id": OUT.name,
        "status": "development_results_complete",
        "data_policy": "仅公开train开发复用；未评Task2 session4或Task3 seed42；非Kaggle结果",
        "preregistration_sha256": preregistration_hash,
        "cache_manifest_sha256": manifest_hash,
        "reference51": reference_metadata(reference51),
        "development_picture_subset": subset.tolist(),
        "fold_audits": fold_audits,
        "block": block_rows,
        "mouse_fold": EXP48.aggregate_rows(block_rows, "mouse_fold"),
        "mouse": EXP48.aggregate_rows(block_rows, "mouse"),
        "fold": EXP48.aggregate_rows(block_rows, "fold"),
        "macro": EXP48.aggregate_rows(block_rows, "macro"),
    }
    require(
        len(results["mouse_fold"]) == 20 and len(results["mouse"]) == 8
        and len(results["fold"]) == 10 and len(results["macro"]) == 4,
        "双臂聚合网格不完整",
    )
    aggregate_replay = replay_baseline_aggregates(results, reference51)
    results["baseline_replay"] = {
        "tolerance": REPLAY_TOLERANCE,
        "metrics": list(METRICS),
        "block": block_replay_audits,
        "aggregate": aggregate_replay,
        "all_passed_before_candidate_at_each_mouse_fold": True,
    }

    # 结果落盘前再次核对源码、预注册及共享缓存，确保运行期间没有来源漂移。
    verify_frozen_sources(preregistration)
    _, final_manifest_hash = EXP48.preflight_cache()
    require(final_manifest_hash == manifest_hash, "运行期间cache manifest改变")
    require(file_sha256(PREREGISTRATION) == preregistration_hash, "运行期间预注册改变")
    results["run"] = {
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "implementation_sha256": file_sha256(__file__),
        "test_implementation_sha256": file_sha256(OUT / "test_run.py"),
        "bin_ms": BIN_MS,
        "raw_count_dtype": "uint16",
        "arms": [BASELINE, CANDIDATE],
        "training_epochs": 0,
        "hyperparameter_or_epoch_search": False,
        "deterministic_models_completed": models_completed,
        "block_evaluations_per_arm": 22,
        "model_artifacts_retained": False,
        "score_matmul": "两臂均CUDA float32二维torch.mm，TF32关闭；candidate仅改指定公式",
        "candidate_formula": preregistration["single_change"]["candidate_formula"],
        "ocf_pair_cache": {
            "storage": "memory only",
            "scoring_calls": ocf_cache.calls,
            "unique_pairs_scored": ocf_cache.scored_pairs,
        },
        "source_hashes_unchanged": True,
        "cache_manifest_unchanged": True,
        "elapsed_seconds": float(time.perf_counter() - started),
    }
    write_json(RESULTS, results)
    selection = build_selection(results, preregistration_hash)
    write_json(SELECTION, selection)
    summary = {
        task: {
            "macro_assigned_ocf": selection["tasks"][task]["selected_macro"][CANDIDATE][
                "assigned_final_ocf"
            ],
            "delta": selection["tasks"][task]["profile_gain_poisson_minus_ordinary_poisson"],
            "advance": selection["tasks"][task]["advance"],
        }
        for task in TASKS
    }
    print(json.dumps({"tasks": summary, "advance": selection["advance"]}, ensure_ascii=False, indent=2), flush=True)
    print(f"已写入 {RESULTS} 与 {SELECTION}；无模型文件", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="运行完整真实Task2/Task3开发实验")
    args = parser.parse_args()
    if not args.run:
        parser.error("真实实验必须显式指定--run；合成测试请运行test_run.py")
    run_experiment()


if __name__ == "__main__":
    main()
