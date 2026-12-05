"""Task1 块内唯一字形分配：冻结模型，仅将逐行 top1 改为矩形 Hungarian。"""

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT))

import src.final as prod
from src.dataloader import load_images
from src.evaluation import score_predictions
from src.features import load_feature_blocks
from src.retrieval import _retrieval_embedding
from src.splits import make_split

CACHE = ROOT / "test/.cache/113_unique_glyph_assignment"
SOURCE = ROOT / "test/.cache/evaluate_final_task1_v2"
MODELS = SOURCE / "models"
CONFIG_PATH = ROOT / "src/final_config_v5.json"
PREREGISTRATION = OUT / "preregistration.json"
RESULTS_PATH = OUT / "RESULTS.json"
FONT_PATH = Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf")
SPLIT_SEED = 42
PICTURE_SEED = 123
REPLAY_TOLERANCE = 1e-6
EXPECTED_OCF = {"tune": 16.81193114696678, "heldout": 18.437061915748913}
HELDOUT_ADVANCE_THRESHOLD = 1.0
HELDOUT_STOP_THRESHOLD = 0.3
EXPECTED_HISTORICAL_HELDOUT_DUPLICATES = {
    "mice1/session1": 108,
    "mice1/session2": 113,
    "mice1/session3": 116,
    "mice1/session4": 102,
    "mice2/session1": 121,
    "mice2/session2": 112,
    "mice2/session3": 118,
    "mice2/session4": 115,
}


def file_sha256(path):
    """分块计算只读文件哈希。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    """保存禁止 NaN 的可审计 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def frozen_source_paths():
    """列出配置、模型、官方评价与历史重放所需的全部只读文件。"""
    relative = [
        "src/final_config_v5.json",
        "src/final.py",
        "src/retrieval.py",
        "src/evaluation.py",
        "src/features.py",
        "src/splits.py",
        "src/neural.py",
        "src/ridge.py",
        "src/ocf/score.py",
        "src/ocf/ocf_cuda.py",
        "src/ocf/ocf_native.py",
        "test/.cache/evaluate_final_task1_v2/models/task1/mice1/regressor.pt",
        "test/.cache/evaluate_final_task1_v2/models/task1/mice2/regressor.pt",
        "test/.cache/evaluate_final_task1_v2/results.json",
        "test/.cache/evaluate_final_task1_v2/task1/tune_final.npz",
        "test/.cache/evaluate_final_task1_v2/task1/heldout_final.npz",
    ]
    paths = {name: ROOT / name for name in relative}
    paths[str(FONT_PATH)] = FONT_PATH
    paths[str((prod.DATA / "train/pictures.npz").resolve())] = prod.DATA / "train/pictures.npz"
    paths[str(Path(__file__).resolve())] = Path(__file__).resolve()
    return paths


def freeze_preregistration():
    """在真实 candidate 推断与 OCF 前一次性冻结实验协议。"""
    if PREREGISTRATION.exists():
        raise FileExistsError("preregistration.json 已存在，拒绝覆盖冻结协议")
    sources = {}
    for name, path in frozen_source_paths().items():
        sources[name] = {
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
    preregistration = {
        "experiment_id": "113_unique_glyph_assignment",
        "status": "frozen_before_any_candidate_real_inference_or_ocf",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "只使用公开 train；只读复用冻结 v5 模型；不得读取隐藏 GT 或做 sample_id 对齐",
        "single_change": {
            "baseline": "src.final.predict_task；原 src.retrieval.retrieve_glyphs 每行 directional2 argmax",
            "candidate": (
                "同一 src.final.predict_task，仅包装 src.final.retrieve_glyphs；以原 directional2 计算 "
                "scores[n_valid_char,6763]，先精确断言 scores.argmax 与原 retrieve_glyphs indices "
                "逐行一致，再调用 src.retrieval.unique_assignment(scores)，返回 bank[assigned]"
            ),
            "assignment": "scipy.optimize.linear_sum_assignment(scores, maximize=True)，每鼠每 session 独立整块",
            "directional2_blur": "生产 directional2 分支不调用 _blur；candidate 同样不做模糊",
            "unchanged": [
                "模型与权重", "字体与 6763 字 bank", "公开图库", "DCT32 回归与预处理", "repeat 聚合",
                "directional2 分数", "全部行与全部 6763 列", "模型/字体配置", "块边界与行顺序",
            ],
            "forbidden": ["训练", "调权", "topK 限制", "跨块分配", "跨 session 对齐", "target 参与分配"],
        },
        "public_structure_confirmed_before_freeze": {
            "split": "make_split(task1, seed=42)，RNG123 前16字 tune、跳过48字、其余211字 heldout",
            "validation_characters_per_block": 275,
            "tune_characters_per_block": 16,
            "heldout_characters_per_block": 211,
            "target_indices_unique_within_each_block": True,
            "historical_heldout_baseline_duplicate_counts": EXPECTED_HISTORICAL_HELDOUT_DUPLICATES,
            "historical_heldout_baseline_duplicate_total": 905,
            "baseline_ocf": EXPECTED_OCF,
            "assignment_scope": "完整275行公开 validation block 先分配，再按 target_indices 子集评价",
        },
        "hidden_structure_assumption_and_risk": {
            "known_from_task_description_not_from_hidden_labels": "正式 Task1 为340样本/块、20 repeats、未见字",
            "assumption_only": "假设正式每个340样本块内字也唯一；本实验不知道且不断言隐藏 GT 或真实唯一性",
            "risk": (
                "若隐藏块内存在重复字，强制唯一会错误拆散本应重复的预测并可能降低 OCF；公开275块唯一"
                "不能证明隐藏340块唯一。字体 bank 唯一也不等于预测字符正确。"
            ),
            "no_hidden_evidence_claimed": True,
        },
        "identity_metric": {
            "character_identity_accuracy": None,
            "reason": (
                "公开 target_indices 是图片编号，bank indices 是 GB2312 字体编号；没有公开逐图片汉字映射，"
                "且2748张目标图与 bank 无精确像素匹配，禁止猜测两索引空间相同"
            ),
            "reported_identity_accuracy": (
                "retrieved bank 二值图与 public target 二值图的64x64逐像素完全一致比例；这是严格图片身份指标，"
                "不是字符标签准确率，target 仅在分配完成后的最终评价使用"
            ),
        },
        "protocol_order": [
            "核对公开块内 target 唯一和历史重复数",
            "冻结本文件与 candidate 实现哈希",
            "生产 baseline 推断并精确重放 tune OCF/PNG/行配对",
            "只读源哈希不变后运行无参数 candidate，核对原 argmax 与 baseline raw top1",
            "完成 tune candidate 官方 OCF 并锁定，不改参数",
            "重放 heldout baseline，再评价 heldout candidate",
        ],
        "heldout_disclosure": {
            "historically_reused": True,
            "pristine_confirmatory": False,
            "note": "该 heldout 曾被历史实验使用；本次不以其调参，但不能称为 pristine 独立确认",
        },
        "frozen_decision_gate": {
            "evaluated_on": "heldout 八组 OCF delta；tune 不作为推进门，也不因16/211规模差异事后改门",
            "advance_only_if": "八组 macro OCF delta >= +1.0 且双鼠各自四 session 平均 delta 均严格 >0",
            "stop_if": "macro delta < +0.3 或任一鼠 delta <=0",
            "intermediate": "其余中间结果不接生产，也不直接启动新折",
            "even_if_passed": "仅说明值得新留字 seed 多折训练复核；不得直接打包或接生产",
        },
        "frozen_sources": sources,
    }
    write_json(PREREGISTRATION, preregistration)
    print(f"已冻结 {PREREGISTRATION}", flush=True)


def verify_frozen_sources(preregistration):
    """在 baseline、candidate 和结束后核对全部输入及本脚本未改变。"""
    actual = {}
    for name, expected in preregistration["frozen_sources"].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        row = {"sha256": file_sha256(path), "size_bytes": path.stat().st_size}
        if row != expected:
            raise RuntimeError(f"冻结输入改变: {name}")
        actual[name] = row
    return actual


def public_protocol(blocks):
    """重建公开留字协议，并在任何 candidate 前断言每块目标唯一。"""
    split = make_split(blocks, "task1", seed=SPLIT_SEED)
    shuffled = np.random.default_rng(PICTURE_SEED).permutation(split.validation_pictures)
    partitions = {"tune": np.sort(shuffled[:16]), "heldout": np.sort(shuffled[64:])}
    assert len(split.validation_pictures) == 275
    assert len(partitions["tune"]) == 16 and len(partitions["heldout"]) == 211
    records = {}
    for block in blocks:
        trials = split.blocks[block.key].validation_trials
        labels = block.trial_targets[trials]
        targets, counts = np.unique(labels, return_counts=True)
        if len(targets) != 275 or not np.array_equal(targets, split.validation_pictures):
            raise RuntimeError(f"公开 validation 目标并非275个唯一字: {block.key}")
        if not np.all(counts == 4):
            raise RuntimeError(f"公开 validation repeat 数异常: {block.key}")
        records[block.key] = {"validation_rows": 275, "validation_target_unique": 275, "repeats": 4}
        for name, pictures in partitions.items():
            selected = targets[np.isin(targets, pictures)]
            expected = 16 if name == "tune" else 211
            if len(selected) != expected or len(np.unique(selected)) != expected:
                raise RuntimeError(f"公开 {name} 目标不唯一: {block.key}")
            records[block.key][f"{name}_rows"] = expected
            records[block.key][f"{name}_target_unique"] = expected
    return split, partitions, records


def duplicate_count(indices):
    """重复数定义为行数减去不同 bank 预测数。"""
    indices = np.asarray(indices)
    return int(len(indices) - len(np.unique(indices)))


@torch.inference_mode()
def directional2_score_matrix(predictions, bank, device, batch_size=64):
    """逐步复刻生产 directional2 分支，但保留完整矩形分数。"""
    predictions = np.asarray(predictions, dtype=np.float32)
    bank = np.asarray(bank, dtype=np.float32)
    if predictions.ndim != 3 or bank.ndim != 3 or predictions.shape[1:] != bank.shape[1:]:
        raise ValueError("predictions/bank 图像形状不匹配")
    bank_tensor = torch.from_numpy(bank[:, None]).to(device)
    bank_embedding = F.normalize(_retrieval_embedding(bank_tensor, "directional2"), dim=1)
    output = []
    for start in range(0, len(predictions), batch_size):
        batch = torch.from_numpy(predictions[start:start + batch_size, None]).to(device)
        query = F.normalize(_retrieval_embedding(batch, "directional2"), dim=1)
        output.append((query @ bank_embedding.T).cpu().numpy())
    scores = np.concatenate(output).astype(np.float32, copy=False)
    if scores.shape != (len(predictions), len(bank)) or not np.isfinite(scores).all():
        raise RuntimeError("directional2 完整分数矩阵形状或有限值异常")
    return scores


def unique_from_scores(scores, bank, reference_indices, assignment_function=None):
    """核对原 top1 后做完整分数分配；此函数没有 target 参数。"""
    scores = np.asarray(scores)
    bank = np.asarray(bank)
    reference_indices = np.asarray(reference_indices, dtype=np.int64)
    if scores.ndim != 2 or not np.isfinite(scores).all() or scores.shape[0] > scores.shape[1]:
        raise ValueError("scores 必须是有限的 n<=K 矩形矩阵")
    if len(bank) != scores.shape[1] or reference_indices.shape != (scores.shape[0],):
        raise ValueError("bank/reference_indices 与 scores 不配对")
    raw = scores.argmax(axis=1)
    np.testing.assert_array_equal(raw, reference_indices)
    assignment_function = assignment_function or prod.unique_assignment
    assigned = np.asarray(assignment_function(scores), dtype=np.int64)
    if assigned.shape != (scores.shape[0],):
        raise RuntimeError("Hungarian 返回行数错误")
    if assigned.min(initial=0) < 0 or assigned.max(initial=-1) >= scores.shape[1]:
        raise RuntimeError("Hungarian 返回越界 bank index")
    if len(np.unique(assigned)) != len(assigned):
        raise RuntimeError("Hungarian 后仍有 bank 碰撞")
    return bank[assigned].copy(), assigned


class BaselineRetrievalCapture:
    """只观察原生产检索输出，不改变任何数值。"""

    def __init__(self, original):
        self.original = original
        self.records = []

    def __call__(self, *args, **kwargs):
        predictions, indices = self.original(*args, **kwargs)
        self.records.append({"raw_indices": np.asarray(indices, dtype=np.int64).copy()})
        return predictions, indices


class UniqueAssignmentRetriever:
    """candidate 唯一改动：完整分数原 argmax 校验后进行矩形唯一分配。"""

    def __init__(self, original, score_function=directional2_score_matrix, assignment_function=None):
        self.original = original
        self.score_function = score_function
        self.assignment_function = assignment_function
        self.records = []

    def __call__(self, predictions, bank, metric="cosine", blur_sigma=1.0, batch_size=64, device=None):
        if metric != "directional2":
            raise ValueError("本 candidate 只允许生产 directional2")
        started = time.perf_counter()
        scores = self.score_function(predictions, bank, device=device, batch_size=batch_size)
        score_seconds = time.perf_counter() - started
        reference_started = time.perf_counter()
        reference_predictions, reference_indices = self.original(
            predictions, bank, metric=metric, blur_sigma=blur_sigma,
            batch_size=batch_size, device=device,
        )
        reference_seconds = time.perf_counter() - reference_started
        assignment_started = time.perf_counter()
        output, assigned = unique_from_scores(
            scores, bank, reference_indices, assignment_function=self.assignment_function
        )
        assignment_seconds = time.perf_counter() - assignment_started
        np.testing.assert_array_equal(reference_predictions, np.asarray(bank)[reference_indices])
        self.records.append({
            "raw_indices": np.asarray(reference_indices, dtype=np.int64).copy(),
            "assigned_indices": assigned.copy(),
            "score_shape": list(scores.shape),
            "argmax_exactly_matches_original": True,
            "score_seconds": score_seconds,
            "reference_seconds": reference_seconds,
            "assignment_seconds": assignment_seconds,
        })
        return output, assigned


def run_prediction_arm(config, blocks, split, images, device, candidate):
    """两臂都走完整生产 predict_task，仅补丁观察或替换 retrieve_glyphs。"""
    original = prod.retrieve_glyphs
    retriever = UniqueAssignmentRetriever(original) if candidate else BaselineRetrievalCapture(original)
    with patch.object(prod, "retrieve_glyphs", retriever):
        prediction = prod.predict_task(
            config, "task1", MODELS, images=images, blocks=blocks, split=split, device=device
        )
    if len(retriever.records) != 8 or len(prediction["predictions"]) != 2200:
        raise RuntimeError("预期八个完整275行 validation block")
    ordered_groups = list(dict.fromkeys(prediction["groups"].tolist()))
    if len(ordered_groups) != 8:
        raise RuntimeError("生产块顺序异常")
    for group, record in zip(ordered_groups, retriever.records):
        rows = int(np.sum(prediction["groups"] == group))
        if rows != 275 or len(record["raw_indices"]) != rows:
            raise RuntimeError(f"检索捕获与生产行不配对: {group}")
        record["group"] = group
        if candidate and record["score_shape"] != [275, 6763]:
            raise RuntimeError(f"candidate 未使用完整275x6763矩阵: {group}")
    result = {
        "predictions": prediction["predictions"],
        "sample_ids": prediction["sample_ids"],
        "groups": prediction["groups"],
        "target_indices": prediction["targets"],
        "raw_indices": np.concatenate([row["raw_indices"] for row in retriever.records]),
        "records": retriever.records,
    }
    if candidate:
        result["assigned_indices"] = np.concatenate([row["assigned_indices"] for row in retriever.records])
    else:
        result["assigned_indices"] = result["raw_indices"].copy()
    return result


def assert_same_rows_and_raw(baseline, candidate):
    """证明模型重放一致且 candidate 的唯一差异发生在 top1 之后。"""
    for key in ("sample_ids", "groups", "target_indices", "raw_indices"):
        np.testing.assert_array_equal(baseline[key], candidate[key])
    for before, after in zip(baseline["records"], candidate["records"]):
        if before["group"] != after["group"] or not after["argmax_exactly_matches_original"]:
            raise RuntimeError("candidate 原 argmax 核验失败")


def quantized(images):
    """与历史 PNG 缓存一致的二值 uint8 图像。"""
    return np.rint(np.asarray(images)).astype(np.uint8) * 255


def replay_baseline_cache(partition, arm, mask, images, bank):
    """逐字节核对预测、目标、group 和 target_indices，再核对历史 OCF。"""
    path = SOURCE / "task1" / f"{partition}_final.npz"
    predictions = quantized(bank[arm["assigned_indices"][mask]])
    targets = quantized(images[arm["target_indices"][mask]])
    groups = arm["groups"][mask]
    target_indices = arm["target_indices"][mask]
    np.testing.assert_array_equal(predictions, quantized(arm["predictions"][mask]))
    with np.load(path, allow_pickle=False) as cached:
        for actual, key in (
            (predictions, "predictions"), (targets, "targets"),
            (groups, "group_ids"), (target_indices, "target_indices"),
        ):
            np.testing.assert_array_equal(actual, cached[key])
    historical = json.loads((SOURCE / "results.json").read_text(encoding="utf-8"))
    expected = historical["tasks"]["task1"][partition]["final"]
    return {
        "status": "exact_arrays_passed_pending_ocf",
        "path": path.relative_to(ROOT).as_posix(),
        "expected_ocf_mean": expected["ocf_mean"],
        "expected_groups": {key: row["ocf_mean"] for key, row in expected["groups"].items()},
    }


def official_ocf(predictions, targets, device):
    """官方 PNG parity OCF，batch16 与历史评价一致。"""
    return np.asarray(
        score_predictions(predictions, targets, device=device, batch_size=16), dtype=np.float64
    )


def check_replay_ocf(ocf, groups, replay):
    """在 candidate 对应分区评价前先完成 baseline OCF 重放门。"""
    errors = {"overall": abs(float(np.mean(ocf)) - replay["expected_ocf_mean"])}
    for group, expected in replay["expected_groups"].items():
        actual = float(np.mean(ocf[groups == group]))
        errors[group] = abs(actual - expected)
    if max(errors.values()) > REPLAY_TOLERANCE:
        raise RuntimeError(f"baseline OCF 重放失败: {errors}")
    return errors


def pixel_identity(bank_indices, target_indices, bank, images):
    """严格图片身份；不声称这是不可获得的汉字标签身份。"""
    return np.all(bank[bank_indices] == images[target_indices], axis=(1, 2))


def summarize_pair(baseline_indices, candidate_indices, raw_indices, changed, pre_identity,
                   post_identity, baseline_ocf, candidate_ocf):
    """汇总一个行集合；跨块汇总的重复数由调用者按块求和。"""
    return {
        "rows": int(len(baseline_indices)),
        "baseline_duplicate_count": duplicate_count(baseline_indices),
        "candidate_duplicate_count": duplicate_count(candidate_indices),
        "changed_predictions": int(np.sum(changed)),
        "pre_assignment_identity_accuracy": float(np.mean(pre_identity)),
        "post_assignment_identity_accuracy": float(np.mean(post_identity)),
        "identity_accuracy_delta": float(np.mean(post_identity) - np.mean(pre_identity)),
        "baseline_ocf_mean": float(np.mean(baseline_ocf)),
        "candidate_ocf_mean": float(np.mean(candidate_ocf)),
        "ocf_delta": float(np.mean(candidate_ocf) - np.mean(baseline_ocf)),
        "raw_argmax_matches_baseline": bool(np.array_equal(raw_indices, baseline_indices)),
    }


def evaluate_partition(partition, pictures, baseline, candidate, images, bank, device,
                       baseline_ocf, baseline_replay):
    """target 只在此处用于最终配对评价；先严格断言两臂行序一致。"""
    assert_same_rows_and_raw(baseline, candidate)
    mask = np.isin(baseline["target_indices"], pictures)
    groups = baseline["groups"][mask]
    target_indices = baseline["target_indices"][mask]
    baseline_indices = baseline["assigned_indices"][mask]
    candidate_indices = candidate["assigned_indices"][mask]
    raw_indices = candidate["raw_indices"][mask]
    baseline_predictions = bank[baseline_indices]
    candidate_predictions = bank[candidate_indices]
    targets = images[target_indices]
    np.testing.assert_array_equal(quantized(baseline_predictions), quantized(baseline["predictions"][mask]))
    np.testing.assert_array_equal(quantized(candidate_predictions), quantized(candidate["predictions"][mask]))
    candidate_ocf = official_ocf(candidate_predictions, targets, device)
    changed = candidate_indices != baseline_indices
    pre_identity = pixel_identity(raw_indices, target_indices, bank, images)
    post_identity = pixel_identity(candidate_indices, target_indices, bank, images)

    group_metrics = {}
    for group in sorted(set(groups.tolist())):
        selected = groups == group
        expected_rows = 16 if partition == "tune" else 211
        if int(selected.sum()) != expected_rows:
            raise RuntimeError(f"{partition}/{group} 行数异常")
        if len(np.unique(target_indices[selected])) != expected_rows:
            raise RuntimeError(f"{partition}/{group} target_indices 不唯一")
        group_metrics[group] = summarize_pair(
            baseline_indices[selected], candidate_indices[selected], raw_indices[selected],
            changed[selected], pre_identity[selected], post_identity[selected],
            baseline_ocf[selected], candidate_ocf[selected],
        )
        if group_metrics[group]["candidate_duplicate_count"] != 0:
            raise RuntimeError(f"candidate 块内出现重复 bank index: {group}")
        if partition == "heldout" and group_metrics[group]["baseline_duplicate_count"] != (
            EXPECTED_HISTORICAL_HELDOUT_DUPLICATES[group]
        ):
            raise RuntimeError(f"heldout 基线重复数与历史复核不符: {group}")
    overall = summarize_pair(
        baseline_indices, candidate_indices, raw_indices, changed,
        pre_identity, post_identity, baseline_ocf, candidate_ocf,
    )
    overall.update({
        # 不同 session 是独立分配域，跨域同名 bank 字不算重复；总数按八块求和。
        "baseline_duplicate_count": int(sum(row["baseline_duplicate_count"] for row in group_metrics.values())),
        "candidate_duplicate_count": int(sum(row["candidate_duplicate_count"] for row in group_metrics.values())),
        "baseline_ocf_macro_mean": float(np.mean([row["baseline_ocf_mean"] for row in group_metrics.values()])),
        "candidate_ocf_macro_mean": float(np.mean([row["candidate_ocf_mean"] for row in group_metrics.values()])),
        "ocf_macro_delta": float(np.mean([row["ocf_delta"] for row in group_metrics.values()])),
    })
    mice = {}
    for mouse in ("mice1", "mice2"):
        selected = np.asarray([group.startswith(mouse + "/") for group in groups])
        mice[mouse] = summarize_pair(
            baseline_indices[selected], candidate_indices[selected], raw_indices[selected],
            changed[selected], pre_identity[selected], post_identity[selected],
            baseline_ocf[selected], candidate_ocf[selected],
        )
        mouse_groups = [row for key, row in group_metrics.items() if key.startswith(mouse + "/")]
        mice[mouse]["baseline_duplicate_count"] = int(sum(
            row["baseline_duplicate_count"] for row in mouse_groups
        ))
        mice[mouse]["candidate_duplicate_count"] = int(sum(
            row["candidate_duplicate_count"] for row in mouse_groups
        ))
        mice[mouse]["session_macro_ocf_delta"] = float(np.mean([row["ocf_delta"] for row in mouse_groups]))

    replay_errors = check_replay_ocf(baseline_ocf, groups, baseline_replay)
    if abs(overall["baseline_ocf_mean"] - EXPECTED_OCF[partition]) > REPLAY_TOLERANCE:
        raise RuntimeError(f"{partition} 未精确重放指定 OCF")
    baseline_replay = {
        **baseline_replay,
        "status": "passed",
        "actual_ocf_mean": overall["baseline_ocf_mean"],
        "absolute_errors": replay_errors,
        "tolerance": REPLAY_TOLERANCE,
        "exact_arrays": ["predictions", "targets", "group_ids", "target_indices"],
    }

    row_files = {}
    for arm_name, indices, predictions, ocf, identity in (
        ("baseline", baseline_indices, baseline_predictions, baseline_ocf, pre_identity),
        ("candidate", candidate_indices, candidate_predictions, candidate_ocf, post_identity),
    ):
        arrays = {
            "predictions": quantized(predictions),
            "targets": quantized(targets),
            "group_ids": groups,
            "target_indices": target_indices.astype(np.int64),
            "bank_indices": indices.astype(np.int64),
            "pre_assignment_bank_indices": raw_indices.astype(np.int64),
            "changed_from_baseline": changed,
            "identity_correct_exact_pixels": identity,
            "official_png_ocf": ocf,
        }
        path = CACHE / f"{partition}_{arm_name}_rows.npz"
        np.savez_compressed(path, **arrays)
        row_files[arm_name] = {
            "path": path.relative_to(ROOT).as_posix(),
            "sha256": file_sha256(path),
        }
    return {
        "rows": int(mask.sum()),
        "groups": group_metrics,
        "mice": mice,
        "overall": overall,
        "baseline_replay": baseline_replay,
        "row_files": row_files,
    }


def structural_full_blocks(baseline, candidate):
    """不评价 target/OCF，仅记录完整275行分配的结构和性能。"""
    output = {}
    for before, after in zip(baseline["records"], candidate["records"]):
        group = before["group"]
        selected = baseline["groups"] == group
        baseline_indices = baseline["assigned_indices"][selected]
        candidate_indices = candidate["assigned_indices"][selected]
        output[group] = {
            "rows": 275,
            "baseline_duplicate_count": duplicate_count(baseline_indices),
            "candidate_duplicate_count": duplicate_count(candidate_indices),
            "changed_predictions": int(np.sum(candidate_indices != baseline_indices)),
            "raw_argmax_exactly_matches_original": after["argmax_exactly_matches_original"],
            "score_shape": after["score_shape"],
            "assignment_seconds": after["assignment_seconds"],
        }
        if output[group]["candidate_duplicate_count"] != 0:
            raise RuntimeError(f"完整块 candidate 不唯一: {group}")
    return output


def heldout_decision(heldout):
    """严格执行冻结的大N推进门，不根据 tune 规模修正。"""
    macro = heldout["overall"]["ocf_macro_delta"]
    mice = {mouse: heldout["mice"][mouse]["session_macro_ocf_delta"] for mouse in ("mice1", "mice2")}
    passed = macro >= HELDOUT_ADVANCE_THRESHOLD and all(value > 0 for value in mice.values())
    stop = macro < HELDOUT_STOP_THRESHOLD or any(value <= 0 for value in mice.values())
    if passed:
        action = "worth_new_seed_multifold_reconstruction_recheck_only"
        conclusion = "通过大N屏幕门；仅值得新留字 seed 多折重新训练复核，不得直接接生产或打包。"
    elif stop:
        action = "stop_no_production"
        conclusion = "macro<+0.3或任一鼠<=0，停止该方向，不接生产。"
    else:
        action = "intermediate_no_production_no_new_fold"
        conclusion = "处于冻结门的中间区，不接生产，也不直接启动新折。"
    return {
        "heldout_macro_ocf_delta": macro,
        "mouse_session_macro_ocf_delta": mice,
        "both_mice_strictly_positive": all(value > 0 for value in mice.values()),
        "advance_gate_passed": passed,
        "stop_rule_triggered": stop,
        "action": action,
        "direct_production_adoption": False,
        "direct_packaging": False,
        "tune_scale_note": "tune每块16字、heldout每块211字；仅报告规模差异，未事后修改任何阈值",
        "conclusion_zh": conclusion,
    }


def initial_results(preregistration_hash):
    return {
        "experiment_id": "113_unique_glyph_assignment",
        "status": "running",
        "preregistration_sha256": preregistration_hash,
        "preregistration_status": json.loads(PREREGISTRATION.read_text(encoding="utf-8"))["status"],
        "data_scope": "public train only; no hidden GT, no hidden sample_id alignment",
        "identity_metric": {
            "reported": "exact_binary_64x64_pixel_identity_accuracy",
            "character_identity_accuracy": None,
            "not_character_label_accuracy": True,
        },
        "heldout": {"historically_reused": True, "pristine_confirmatory": False},
        "environment": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "numpy": np.__version__,
            "scipy": __import__("scipy").__version__,
            "torch": torch.__version__,
            "device": "cuda",
            "cuda_device": torch.cuda.get_device_name(0),
        },
        "partitions": {},
    }


def execute(result):
    preregistration = json.loads(PREREGISTRATION.read_text(encoding="utf-8"))
    if preregistration["status"] != "frozen_before_any_candidate_real_inference_or_ocf":
        raise RuntimeError("预注册状态异常")
    result["source_integrity_before"] = verify_frozen_sources(preregistration)
    if not torch.cuda.is_available():
        raise RuntimeError("本实验要求 CUDA")
    device = "cuda"
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if config["task1"]["retrieval"] != "font_directional2":
        raise RuntimeError("Task1 冻结检索配置不是 font_directional2")
    images = (load_images(prod.DATA) >= 128).astype(np.float32)
    blocks = load_feature_blocks(prod.DATA, "train", bin_ms=config["task1"]["bin_ms"])
    split, partitions, public_records = public_protocol(blocks)
    result["public_structure"] = public_records
    result["protocol"] = {
        "split_seed": SPLIT_SEED,
        "picture_seed": PICTURE_SEED,
        "tune_pictures": partitions["tune"].tolist(),
        "heldout_pictures": partitions["heldout"].tolist(),
        "assignment_scope": "full 275-row block before tune/heldout subsetting",
        "target_use": "only final paired identity/OCF evaluation after assignment",
    }
    bank = prod.render_gb2312_bank(
        FONT_PATH,
        font_size=config["task1"]["font_size"],
        variation=config["task1"]["font_variation"],
    )
    if bank.shape != (6763, 64, 64):
        raise RuntimeError("字体 bank 不是6763x64x64")
    bank_keys = {np.packbits(glyph.astype(np.uint8)).tobytes() for glyph in bank}
    if len(bank_keys) != len(bank):
        raise RuntimeError("字体 bank 含重复图片，不能把索引唯一等同于图片唯一")
    exact_target_matches = int(sum(
        np.packbits(image.astype(np.uint8)).tobytes() in bank_keys for image in images
    ))
    result["identity_metric"]["font_bank_unique_images"] = len(bank_keys)
    result["identity_metric"]["exact_target_bank_matches"] = exact_target_matches
    if exact_target_matches != 0:
        raise RuntimeError("冻结身份诊断预期目标与字体 bank 无精确像素匹配")

    print("开始生产 baseline 全块推断", flush=True)
    baseline = run_prediction_arm(config, blocks, split, images, device, candidate=False)
    result["baseline"] = {"entrypoint": "src.final.predict_task", "rows": 2200, "blocks": 8}
    tune_mask = np.isin(baseline["target_indices"], partitions["tune"])
    tune_targets = images[baseline["target_indices"][tune_mask]]
    tune_predictions = bank[baseline["assigned_indices"][tune_mask]]
    tune_replay = replay_baseline_cache("tune", baseline, tune_mask, images, bank)
    tune_baseline_ocf = official_ocf(tune_predictions, tune_targets, device)
    check_replay_ocf(tune_baseline_ocf, baseline["groups"][tune_mask], tune_replay)
    print(f"baseline tune PNG/行配对/OCF精确重放，OCF={tune_baseline_ocf.mean():.12f}", flush=True)

    result["source_integrity_before_candidate"] = verify_frozen_sources(preregistration)
    if result["source_integrity_before_candidate"] != result["source_integrity_before"]:
        raise RuntimeError("candidate 前模型/配置/源码哈希改变")
    print("开始冻结 candidate：完整 directional2 + 矩形 Hungarian", flush=True)
    candidate = run_prediction_arm(config, blocks, split, images, device, candidate=True)
    assert_same_rows_and_raw(baseline, candidate)
    result["full_validation_structure"] = structural_full_blocks(baseline, candidate)

    print("评价 tune candidate；随后锁定，不再调参", flush=True)
    tune = evaluate_partition(
        "tune", partitions["tune"], baseline, candidate, images, bank, device,
        tune_baseline_ocf, tune_replay,
    )
    result["partitions"]["tune"] = tune
    result["candidate_lock"] = {
        "status": "tune_complete_candidate_unchanged_since_preregistration",
        "preregistration_sha256": file_sha256(PREREGISTRATION),
        "heldout_evaluation_started": False,
        "parameters_available_to_tune": 0,
    }
    write_json(RESULTS_PATH, result)
    print(json.dumps({"tune_overall": tune["overall"], "tune_groups": tune["groups"]},
                     ensure_ascii=False, indent=2), flush=True)

    print("重放 heldout baseline 并评价已锁定 candidate（历史复用，非 pristine）", flush=True)
    heldout_mask = np.isin(baseline["target_indices"], partitions["heldout"])
    heldout_targets = images[baseline["target_indices"][heldout_mask]]
    heldout_predictions = bank[baseline["assigned_indices"][heldout_mask]]
    heldout_replay = replay_baseline_cache("heldout", baseline, heldout_mask, images, bank)
    heldout_baseline_ocf = official_ocf(heldout_predictions, heldout_targets, device)
    check_replay_ocf(heldout_baseline_ocf, baseline["groups"][heldout_mask], heldout_replay)
    print(f"baseline heldout PNG/行配对/OCF精确重放，OCF={heldout_baseline_ocf.mean():.12f}", flush=True)
    heldout = evaluate_partition(
        "heldout", partitions["heldout"], baseline, candidate, images, bank, device,
        heldout_baseline_ocf, heldout_replay,
    )
    heldout["historical_reuse_not_pristine"] = True
    result["partitions"]["heldout"] = heldout
    result["candidate_lock"]["heldout_evaluation_started"] = True
    result["decision"] = heldout_decision(heldout)
    result["source_integrity_after"] = verify_frozen_sources(preregistration)
    result["source_models_and_config_unchanged"] = (
        result["source_integrity_after"] == result["source_integrity_before"]
    )
    if not result["source_models_and_config_unchanged"]:
        raise RuntimeError("运行前后只读源哈希不一致")
    result["status"] = "complete"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="仅冻结预注册，不运行真实 candidate")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.freeze:
        freeze_preregistration()
        return
    if not PREREGISTRATION.is_file():
        raise FileNotFoundError("必须先运行 --freeze，禁止未预注册 candidate")
    started = time.perf_counter()
    result = initial_results(file_sha256(PREREGISTRATION))
    try:
        result = execute(result)
    except Exception as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        result["elapsed_seconds"] = time.perf_counter() - started
        write_json(RESULTS_PATH, result)
        traceback.print_exc()
        raise
    result["elapsed_seconds"] = time.perf_counter() - started
    write_json(RESULTS_PATH, result)
    print(json.dumps({"heldout": result["partitions"]["heldout"], "decision": result["decision"]},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
