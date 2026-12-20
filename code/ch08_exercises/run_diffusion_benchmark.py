"""在同一独立测试集上连接第八章条件扩散演示与组内评价器。

从仓库根目录运行：
    python code/ch08_exercises/run_diffusion_benchmark.py
    python code/ch08_exercises/run_diffusion_benchmark.py --output-dir outputs/ch08_shared

只依赖 NumPy。数据、模型和指标均为教学模拟，不代表真实仪器性能。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import ch08
from evaluate import (
    BENCHMARK_SEED,
    NOISE_CONDITIONS,
    SyntheticDataset,
    evaluate_predictions,
    make_synthetic_dataset,
    run_benchmark,
    summarize_results,
)

SAMPLING_SEED = 20261220
BASELINE_MAX_TRAIN_SIGNAL = 0.01
RANK_CANDIDATES = (4, 8, 12, 16, 24)


def training_baseline_mask(dataset: SyntheticDataset) -> np.ndarray:
    """只由训练集干净谱定义无峰锚点，不读取验证/测试峰位置。"""
    train_clean = dataset.clean[dataset.indices("train")]
    mask = np.max(train_clean, axis=0) < BASELINE_MAX_TRAIN_SIGNAL
    if np.count_nonzero(mask) < 20:
        raise ValueError("训练集提供的基线锚点不足")
    return mask


def correct_observations(
    dataset: SyntheticDataset, condition: str, mask: np.ndarray
) -> np.ndarray:
    """用固定训练掩膜从每条观测拟合三次背景。"""
    axis = dataset.wavenumber
    t = 2.0 * (axis - axis[0]) / (axis[-1] - axis[0]) - 1.0
    design = np.vander(t, N=4, increasing=True)
    observed = dataset.observations[condition]
    corrected = np.empty_like(observed)
    for i, curve in enumerate(observed):
        coefficients, *_ = np.linalg.lstsq(design[mask], curve[mask], rcond=None)
        corrected[i] = curve - design @ coefficients
    return corrected


def choose_rank(
    dataset: SyntheticDataset,
    corrected: np.ndarray,
    prior: dict,
) -> tuple[int, dict[int, float]]:
    """用验证集的确定性条件均值 MSE 选择维数。"""
    indices = dataset.indices("validation")
    max_rank = min(
        prior["basis"].shape[1],
        int(np.count_nonzero(prior["eigvals"] > 1e-12)),
    )
    candidates = [rank for rank in RANK_CANDIDATES if rank <= max_rank]
    if not candidates:
        raise ValueError("训练集不足以拟合候选 PCA 维数")
    scores = {}
    for rank in candidates:
        predictions = np.stack(
            [ch08.posterior_mean_restore(corrected[i], prior, rank) for i in indices]
        )
        scores[rank] = float(np.mean((predictions - dataset.clean[indices]) ** 2))
    return min(scores, key=scores.get), scores


def run_shared_benchmark(
    *,
    dataset: SyntheticDataset | None = None,
    schedule_name: str = "cosine",
    sampling_seed: int = SAMPLING_SEED,
) -> tuple[dict, dict[str, np.ndarray]]:
    """同一数据与评价口径下运行经典基线和条件扩散。"""
    start = perf_counter()
    dataset = make_synthetic_dataset(BENCHMARK_SEED) if dataset is None else dataset
    train_indices = dataset.indices("train")
    test_indices = dataset.indices("test")
    prior = ch08.fit_pca_prior(dataset.clean[train_indices])
    mask = training_baseline_mask(dataset)
    schedule = ch08.make_schedule(schedule_name)
    baseline_summaries = run_benchmark(dataset)["summaries"]
    diffusion_summaries = []
    selected_ranks = {}
    validation_scores = {}
    predictions = {}

    for condition_index, condition in enumerate(NOISE_CONDITIONS):
        corrected = correct_observations(dataset, condition, mask)
        rank, scores = choose_rank(dataset, corrected, prior)
        selected_ranks[condition] = rank
        validation_scores[condition] = scores
        restored = np.stack(
            [
                ch08.restore_conditional_diffusion(
                    corrected[i],
                    prior,
                    rank,
                    schedule,
                    seed=sampling_seed + 100_003 * condition_index + int(i),
                )
                for i in test_indices
            ]
        )
        if restored.shape != dataset.test_observations(condition).shape:
            raise AssertionError("恢复谱与评价器测试集形状不一致")
        predictions[condition] = restored
        results = evaluate_predictions(
            dataset,
            restored,
            method="conditional_diffusion",
            condition=condition,
        )
        diffusion_summaries.append(summarize_results(results))

    report = {
        "scope": "参数化合成谱上的组内共享教学基准，非实测",
        "dataset_seed": dataset.seed,
        "sampling_seed": sampling_seed,
        "schedule": schedule_name,
        "train_validation_test": {
            split: int(dataset.indices(split).size)
            for split in ("train", "validation", "test")
        },
        "axis_points": int(dataset.wavenumber.size),
        "baseline_mask": "训练集干净谱最大信号低于 0.01 a.u. 的点",
        "baseline_anchor_count": int(np.count_nonzero(mask)),
        "rank_selected_on_validation": selected_ranks,
        "validation_mse_by_rank": validation_scores,
        "summaries": baseline_summaries + diffusion_summaries,
        "runtime_seconds": round(perf_counter() - start, 3),
    }
    return report, predictions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", choices=("cosine", "linear"), default="cosine")
    parser.add_argument("--seed", type=int, default=SAMPLING_SEED)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    report, predictions = run_shared_benchmark(
        schedule_name=args.schedule, sampling_seed=args.seed
    )
    columns = (
        "condition", "method", "n_detected", "n_missed", "n_weak_detected",
        "position_abs_error_mean_cm1", "fwhm_abs_rel_error_mean_pct",
        "area_abs_rel_error_mean_pct", "false_peaks_total", "accepted_spectra",
    )
    print("同一独立测试集：48 条谱 × 两种噪声；各方法使用相同评价器")
    print("噪声 | 方法 | 检出/漏检 | 弱峰检出 | 峰位MAE | FWHM% | 面积% | 虚假峰 | 整谱通过")
    for row in report["summaries"]:
        values = {key: row[key] for key in columns}
        print(
            f"{values['condition']} | {values['method']} | "
            f"{values['n_detected']}/{values['n_missed']} | "
            f"{values['n_weak_detected']} | "
            f"{values['position_abs_error_mean_cm1']:.2f} | "
            f"{values['fwhm_abs_rel_error_mean_pct']:.1f} | "
            f"{values['area_abs_rel_error_mean_pct']:.1f} | "
            f"{values['false_peaks_total']} | {values['accepted_spectra']}"
        )
    print(f"验证集选出的维数：{report['rank_selected_on_validation']}")
    print(f"运行时间：{report['runtime_seconds']:.1f} 秒")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for condition, restored in predictions.items():
            np.save(args.output_dir / f"conditional_diffusion_{condition}.npy", restored)
        (args.output_dir / "shared_benchmark.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"已写出：{args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
