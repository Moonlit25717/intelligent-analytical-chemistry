"""第 8 章弱光谱恢复：数据、经典基线、峰形指标与失败样本。

默认任务不依赖外部数据文件：生成带样品/批次分组的参数化一维合成谱，
只在验证集上选择移动平均和 Savitzky-Golay 平滑窗口，再在独立测试批次上
评价峰位、FWHM、去基线峰面积和虚假峰。合成数据仅用于教学接口与统计核验，
不能替代真实仪器、真实样品和跨批次实验验证。

从仓库根目录运行::

    python code/ch08_exercises/evaluate.py
    python code/ch08_exercises/evaluate.py --output-dir outputs/ch08_evaluation

评价条件扩散等外部恢复结果时，预测数组的形状必须为
``(len(dataset.test_indices()), len(dataset.wavenumber))``，行顺序与
``dataset.test_indices()`` 一致::

    python code/ch08_exercises/evaluate.py ^
        --predictions recovered_strong.npy --condition strong ^
        --method conditional_diffusion --output-dir outputs/my_eval

也可在 Python 中导入本文件所在目录后调用 ``make_synthetic_dataset`` 和
``evaluate_predictions``。评价器只读取测试预测，不训练模型、不修改输入。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


SCHEMA_VERSION = "1.0"
BENCHMARK_SEED = 20261108
AXIS_START_CM1 = 700.0
AXIS_STOP_CM1 = 1800.0
AXIS_POINTS = 1101
WEAK_PEAK_HEIGHT = 0.10


@dataclass(frozen=True)
class NoiseCondition:
    """合成观测中的随机噪声设定；背景漂移另由每张谱的系数决定。"""

    name: str
    sigma: float
    description: str


NOISE_CONDITIONS: dict[str, NoiseCondition] = {
    "mild": NoiseCondition(
        name="mild",
        sigma=0.006,
        description="轻度：零均值独立高斯噪声，sigma=0.006 a.u.",
    ),
    "strong": NoiseCondition(
        name="strong",
        sigma=0.022,
        description="较强：零均值独立高斯噪声，sigma=0.022 a.u.",
    ),
}


@dataclass(frozen=True)
class PeakTruth:
    """一条合成谱中一个参考峰的解析真值。面积是高斯峰的解析积分。"""

    name: str
    center_cm1: float
    fwhm_cm1: float
    height: float
    area: float

    @property
    def is_weak(self) -> bool:
        return self.height < WEAK_PEAK_HEIGHT


@dataclass(frozen=True)
class SyntheticDataset:
    """带独立批次划分和两种噪声条件的合成弱光谱基准。"""

    wavenumber: np.ndarray
    clean: np.ndarray
    observations: Mapping[str, np.ndarray]
    peaks: tuple[tuple[PeakTruth, ...], ...]
    sample_ids: tuple[str, ...]
    batch_ids: tuple[str, ...]
    splits: tuple[str, ...]
    seed: int

    def indices(self, split: str) -> np.ndarray:
        if split not in {"train", "validation", "test"}:
            raise ValueError("split 必须是 train、validation 或 test")
        return np.flatnonzero(np.asarray(self.splits) == split)

    def test_observations(self, condition: str) -> np.ndarray:
        """返回测试谱观测矩阵，行顺序即外部预测数组必须遵循的顺序。"""
        if condition not in self.observations:
            raise ValueError(f"未知噪声条件 {condition!r}；可选 {tuple(self.observations)}")
        return self.observations[condition][self.indices("test")]


def gaussian_peak(
    wavenumber: np.ndarray, center: float, fwhm: float, height: float
) -> np.ndarray:
    """以峰高和半高全宽参数化的高斯峰。"""
    z = (np.asarray(wavenumber, dtype=float) - center) / fwhm
    return height * np.exp(-4.0 * math.log(2.0) * z * z)


def gaussian_area(height: float, fwhm: float) -> float:
    """高斯峰在实数轴上的解析面积。"""
    return float(height * fwhm * math.sqrt(math.pi / (4.0 * math.log(2.0))))


def _make_truth_peaks(rng: np.random.Generator) -> tuple[PeakTruth, ...]:
    """参数只用于可核查的教学模拟，不代表某一种真实化学样品。"""
    raw = [
        ("strong_1", rng.uniform(965.0, 1015.0), rng.uniform(22.0, 30.0), rng.uniform(0.50, 0.68)),
        ("medium_2", rng.uniform(1220.0, 1285.0), rng.uniform(15.0, 20.0), rng.uniform(0.24, 0.34)),
        ("weak_3", rng.uniform(1435.0, 1495.0), rng.uniform(10.0, 15.0), rng.uniform(0.050, 0.075)),
    ]
    if rng.random() < 0.55:
        raw.append(
            ("weak_4_satellite", rng.uniform(1600.0, 1680.0), rng.uniform(7.0, 11.0), rng.uniform(0.035, 0.055))
        )
    return tuple(
        PeakTruth(
            name=name,
            center_cm1=float(center),
            fwhm_cm1=float(fwhm),
            height=float(height),
            area=gaussian_area(float(height), float(fwhm)),
        )
        for name, center, fwhm, height in raw
    )


def _sample_layout() -> tuple[list[str], list[str], list[str]]:
    """训练、验证、测试来自互不重叠的批次；边界在生成数据前固定。"""
    sample_ids: list[str] = []
    batch_ids: list[str] = []
    splits: list[str] = []
    layout = [
        ("train", ("T01", "T02", "T03")),
        ("validation", ("V01", "V02")),
        ("test", ("U01", "U02", "U03", "U04")),
    ]
    for split, batches in layout:
        for batch in batches:
            for member in range(1, 13):
                sample_ids.append(f"{batch}-S{member:02d}")
                batch_ids.append(batch)
                splits.append(split)
    return sample_ids, batch_ids, splits


def make_synthetic_dataset(seed: int = BENCHMARK_SEED) -> SyntheticDataset:
    """生成 108 条合成谱：36 训练、24 验证、48 独立测试。

    每条干净参考谱是若干对称高斯带的叠加；观测谱再叠加一个三次多项式
    仪器漂移和轻度或较强高斯噪声。两条弱带的高度为 0.035–0.075 a.u.，
    低于合成轴上的强带。测试批次 U01–U04 不参与任何窗口选择。
    固定 seed 后数组可逐元素复现；不同 NumPy 版本仍建议核对数据摘要。
    """
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed 必须是整数")
    seed = int(seed)
    axis = np.linspace(AXIS_START_CM1, AXIS_STOP_CM1, AXIS_POINTS)
    sample_ids, batch_ids, splits = _sample_layout()
    n_samples = len(sample_ids)
    clean = np.empty((n_samples, AXIS_POINTS), dtype=float)
    all_peaks: list[tuple[PeakTruth, ...]] = []

    clean_rng = np.random.default_rng(seed)
    for i in range(n_samples):
        peaks = _make_truth_peaks(clean_rng)
        all_peaks.append(peaks)
        signal = np.zeros(AXIS_POINTS, dtype=float)
        for peak in peaks:
            signal += gaussian_peak(axis, peak.center_cm1, peak.fwhm_cm1, peak.height)
        clean[i] = signal

    across = (axis - axis[0]) / (axis[-1] - axis[0])
    t = 2.0 * across - 1.0
    observations: dict[str, np.ndarray] = {}
    for condition_index, (name, condition) in enumerate(NOISE_CONDITIONS.items()):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 8008, condition_index]))
        observed = np.empty_like(clean)
        for i in range(n_samples):
            # 同一噪声条件下每条独立样品有不同漂移；系数尺度远小于分辨率。
            c0 = rng.normal(0.0, 0.020)
            c1 = rng.normal(0.0, 0.045)
            c2 = rng.normal(0.0, 0.040)
            c3 = rng.normal(0.0, 0.030)
            background = c0 + c1 * t + c2 * t**2 + c3 * t**3
            noise = rng.normal(0.0, condition.sigma, size=AXIS_POINTS)
            observed[i] = clean[i] + background + noise
        observations[name] = observed

    return SyntheticDataset(
        wavenumber=axis,
        clean=clean,
        observations=observations,
        peaks=tuple(all_peaks),
        sample_ids=tuple(sample_ids),
        batch_ids=tuple(batch_ids),
        splits=tuple(splits),
        seed=seed,
    )


ArrayLike = np.ndarray | Sequence[Sequence[float]]


def _as_curve_matrix(curves: ArrayLike) -> np.ndarray:
    array = np.asarray(curves, dtype=float)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2:
        raise ValueError("谱矩阵必须是二维 (样品数, 波数点数)")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("谱矩阵不能为空")
    if not np.all(np.isfinite(array)):
        raise ValueError("谱矩阵包含 NaN 或 Inf")
    return array


def identity_baseline(curves: ArrayLike) -> np.ndarray:
    """不恢复，直接把观测谱作为候选；这是必要的最低参照。"""
    return _as_curve_matrix(curves).copy()


def moving_average(curves: ArrayLike, window: int = 15) -> np.ndarray:
    """对称、等权、边界复制的一维移动平均；窗口必须是正奇数。"""
    array = _as_curve_matrix(curves)
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise TypeError("window 必须是奇数整数")
    window = int(window)
    if window < 1 or window % 2 != 1:
        raise ValueError("window 必须是正奇数")
    if window > array.shape[1]:
        raise ValueError("window 不能超过波数点数")
    half = window // 2
    padded = np.pad(array, ((0, 0), (half, half)), mode="edge")
    kernel = np.full(window, 1.0 / window)
    return np.vstack([np.convolve(row, kernel, mode="valid") for row in padded])


def savgol_coefficients(window_length: int, polyorder: int) -> np.ndarray:
    """返回居中 Savitzky-Golay 平滑的脉冲响应，不依赖 SciPy。"""
    if isinstance(window_length, bool) or isinstance(polyorder, bool):
        raise TypeError("窗口和阶数必须是整数")
    if not isinstance(window_length, (int, np.integer)) or not isinstance(polyorder, (int, np.integer)):
        raise TypeError("窗口和阶数必须是整数")
    window_length, polyorder = int(window_length), int(polyorder)
    if window_length < 1 or window_length % 2 != 1:
        raise ValueError("window_length 必须是正奇数")
    if polyorder < 0 or polyorder >= window_length:
        raise ValueError("polyorder 必须满足 0 <= polyorder < window_length")
    half = window_length // 2
    offsets = np.arange(-half, half + 1, dtype=float)
    design = np.vander(offsets, N=polyorder + 1, increasing=True)
    coefficients = np.linalg.pinv(design)[0]
    # 理论系数左右对称；显式对称化只消除浮点舍入差。
    return 0.5 * (coefficients + coefficients[::-1])


def savitzky_golay(
    curves: ArrayLike, window_length: int = 21, polyorder: int = 3
) -> np.ndarray:
    """逐条多项式平滑；边界用等长 edge padding，不跨样品卷积。"""
    array = _as_curve_matrix(curves)
    coefficients = savgol_coefficients(window_length, polyorder)
    if coefficients.size > array.shape[1]:
        raise ValueError("window_length 不能超过波数点数")
    half = coefficients.size // 2
    padded = np.pad(array, ((0, 0), (half, half)), mode="edge")
    return np.vstack([np.convolve(row, coefficients, mode="valid") for row in padded])


def apply_baseline(
    curves: ArrayLike, family: str, parameters: Mapping[str, int] | None = None
) -> np.ndarray:
    """按统一签名调用经典基线；family 为 identity/moving_average/savgol。"""
    params = dict(parameters or {})
    if family == "identity":
        if params:
            raise ValueError("identity 不接受参数")
        return identity_baseline(curves)
    if family == "moving_average":
        return moving_average(curves, **params)
    if family == "savgol":
        return savitzky_golay(curves, **params)
    raise ValueError(f"未知基线族 {family!r}")


@dataclass(frozen=True)
class AcceptanceCriteria:
    """在查看测试指标之前固定的峰形判据与检测规则。"""

    peak_window_fwhm: float = 3.0
    search_half_window_fwhm: float = 1.5
    baseline_polynomial_degree: int = 4
    presence_fraction: float = 0.25
    position_abs_tolerance_cm1: float = 1.5
    position_fwhm_tolerance: float = 0.10
    fwhm_rel_tolerance: float = 0.20
    area_rel_tolerance: float = 0.25
    false_peak_height_fraction: float = 0.50
    false_peak_min_separation_cm1: float = 12.0
    false_peak_edge_margin_cm1: float = 24.0

    def search_radius(self, peak: PeakTruth) -> float:
        return min(self.search_half_window_fwhm, self.peak_window_fwhm) * peak.fwhm_cm1

    def position_tolerance(self, peak: PeakTruth) -> float:
        return max(
            self.position_abs_tolerance_cm1,
            self.position_fwhm_tolerance * peak.fwhm_cm1,
        )


@dataclass(frozen=True)
class DetectedPeak:
    position_cm1: float
    height: float


@dataclass(frozen=True)
class PeakResult:
    sample_id: str
    batch_id: str
    split: str
    method: str
    condition: str
    peak_name: str
    is_weak: bool
    truth_center_cm1: float
    truth_fwhm_cm1: float
    truth_height: float
    truth_area: float
    status: str
    measured_center_cm1: float | None
    measured_height: float | None
    measured_fwhm_cm1: float | None
    measured_area: float | None
    position_error_cm1: float | None
    fwhm_error_cm1: float | None
    fwhm_rel_error_pct: float | None
    area_rel_error_pct: float | None
    flags: tuple[str, ...]


@dataclass(frozen=True)
class SpectrumResult:
    sample_id: str
    batch_id: str
    split: str
    method: str
    condition: str
    profile_rmse: float
    peaks: tuple[PeakResult, ...]
    false_peaks: tuple[DetectedPeak, ...]
    flags: tuple[str, ...]

    @property
    def accepted(self) -> bool:
        return not self.flags


def _design_matrix(wavenumber: np.ndarray, degree: int) -> np.ndarray:
    t = 2.0 * (wavenumber - wavenumber[0]) / (wavenumber[-1] - wavenumber[0]) - 1.0
    return np.vander(t, N=degree + 1, increasing=True)


def estimate_baseline(
    wavenumber: np.ndarray,
    curve: np.ndarray,
    peaks: Sequence[PeakTruth],
    *,
    degree: int = 4,
    exclusion_fwhm: float = 3.0,
) -> np.ndarray:
    """只从已知参考峰以外的点拟合慢变多项式基线。

    候选可以是含背景的观测/平滑谱，也可以是已去背景的模型输出，二者均
    返回同一总信号尺度下的基线预测。已知参考峰的信息用于定义评价掩膜，
    不用于生成或校正候选谱。
    """
    axis = np.asarray(wavenumber, dtype=float)
    values = np.asarray(curve, dtype=float)
    if axis.ndim != 1 or values.ndim != 1 or axis.size != values.size:
        raise ValueError("wavenumber 与 curve 必须是等长一维数组")
    if axis.size < degree + 2 or not np.all(np.isfinite(values)):
        raise ValueError("曲线无效或点数不足以拟合基线")
    baseline_mask = np.ones(axis.size, dtype=bool)
    for peak in peaks:
        baseline_mask &= np.abs(axis - peak.center_cm1) > exclusion_fwhm * peak.fwhm_cm1
    if np.count_nonzero(baseline_mask) < degree + 2:
        raise ValueError("参考峰外没有足够的基线锚点")
    design = _design_matrix(axis, degree)
    coefficients, *_ = np.linalg.lstsq(design[baseline_mask], values[baseline_mask], rcond=None)
    return design @ coefficients


def _parabolic_position(axis: np.ndarray, residual: np.ndarray, index: int) -> float:
    if index <= 0 or index >= axis.size - 1:
        return float(axis[index])
    left, middle, right = residual[index - 1 : index + 2]
    denominator = left - 2.0 * middle + right
    if denominator >= 0.0 or not np.isfinite(denominator):
        return float(axis[index])
    offset = 0.5 * (left - right) / denominator
    offset = float(np.clip(offset, -0.5, 0.5))
    spacing = 0.5 * (axis[index + 1] - axis[index - 1])
    return float(axis[index] + offset * spacing)


def _half_maximum_crossings(
    axis: np.ndarray, residual: np.ndarray, apex: int, lo: int, hi: int
) -> tuple[float, float] | None:
    half = 0.5 * float(residual[apex])
    if half <= 0.0:
        return None

    j = apex
    while j > lo and residual[j - 1] >= half:
        j -= 1
    if j == lo:
        return None
    v_high, v_low = residual[j], residual[j - 1]
    if v_high < half or v_low >= half or v_high == v_low:
        return None
    left = axis[j] - (v_high - half) / (v_high - v_low) * (axis[j] - axis[j - 1])

    k = apex
    while k < hi and residual[k + 1] >= half:
        k += 1
    if k == hi:
        return None
    v_high, v_low = residual[k], residual[k + 1]
    if v_high < half or v_low >= half or v_high == v_low:
        return None
    right = axis[k] + (v_high - half) / (v_high - v_low) * (axis[k + 1] - axis[k])
    if right <= left:
        return None
    return float(left), float(right)


def search_apex(
    axis: np.ndarray, residual: np.ndarray, peak: PeakTruth, criteria: AcceptanceCriteria
) -> int:
    """返回搜索窗内最高采样点的索引，供峰形评价和教学图共用。"""
    radius = criteria.search_radius(peak)
    candidates = np.flatnonzero(
        (axis >= peak.center_cm1 - radius) & (axis <= peak.center_cm1 + radius)
    )
    if candidates.size == 0:
        raise ValueError("评价窗口内没有谱轴采样点")
    return int(candidates[np.argmax(residual[candidates])])


def _measure_reference_peak(
    base: PeakResult,
    axis: np.ndarray,
    residual: np.ndarray,
    peak: PeakTruth,
    criteria: AcceptanceCriteria,
) -> PeakResult:
    half_window = criteria.peak_window_fwhm * peak.fwhm_cm1
    lo = int(np.searchsorted(axis, peak.center_cm1 - half_window, side="left"))
    hi = int(np.searchsorted(axis, peak.center_cm1 + half_window, side="right") - 1)
    apex = search_apex(axis, residual, peak, criteria)
    apex_height = float(residual[apex])

    # 峰高低于参考高度的 25% 视为化学上未检出；不能用微小噪声凸起计算峰形。
    if apex_height < criteria.presence_fraction * peak.height:
        return PeakResult(
            **{
                **asdict(base),
                "status": "missed",
                "measured_center_cm1": None,
                "measured_height": apex_height,
                "measured_fwhm_cm1": None,
                "measured_area": None,
                "position_error_cm1": None,
                "fwhm_error_cm1": None,
                "fwhm_rel_error_pct": None,
                "area_rel_error_pct": None,
                "flags": ("missed",),
            }
        )

    center = _parabolic_position(axis, residual, apex)
    position_error = center - peak.center_cm1
    crossings = _half_maximum_crossings(axis, residual, apex, lo, hi)
    fwhm = None if crossings is None else crossings[1] - crossings[0]
    area = float(np.trapezoid(residual[lo : hi + 1], axis[lo : hi + 1]))

    fwhm_error = None if fwhm is None else fwhm - peak.fwhm_cm1
    fwhm_rel_pct = None if fwhm_error is None else 100.0 * fwhm_error / peak.fwhm_cm1
    area_rel_pct = 100.0 * (area - peak.area) / peak.area
    flags: list[str] = []
    if abs(position_error) > criteria.position_tolerance(peak):
        flags.append("position_shift")
    if fwhm is None:
        flags.append("fwhm_not_evaluable")
    elif abs(fwhm_error / peak.fwhm_cm1) > criteria.fwhm_rel_tolerance:
        flags.append("fwhm_bias")
    if abs(area - peak.area) / peak.area > criteria.area_rel_tolerance:
        flags.append("area_bias")

    return PeakResult(
        **{
            **asdict(base),
            "status": "detected",
            "measured_center_cm1": center,
            "measured_height": apex_height,
            "measured_fwhm_cm1": fwhm,
            "measured_area": area,
            "position_error_cm1": position_error,
            "fwhm_error_cm1": fwhm_error,
            "fwhm_rel_error_pct": fwhm_rel_pct,
            "area_rel_error_pct": area_rel_pct,
            "flags": tuple(flags),
        }
    )


def detect_false_peaks(
    axis: np.ndarray,
    residual: np.ndarray,
    peaks: Sequence[PeakTruth],
    criteria: AcceptanceCriteria,
) -> tuple[DetectedPeak, ...]:
    """在参考峰证据窗以外寻找超过弱峰幅度门槛的局部极大值。

    幅度门槛是最弱参考峰高度的 50%，再做 12 cm^-1 非极大值抑制，避免把
    一条白噪声凸起上的多个相邻采样点重复计数。两端各留 24 cm^-1 边界余量，
    不把平滑的边界延拓当峰。参考峰 ±3 FWHM 内属于已知谱带证据窗，不另算
    “额外峰”；窗口内部的异常由峰位/宽度/面积标志报告。
    """
    threshold = criteria.false_peak_height_fraction * min(p.height for p in peaks)
    # 两端留出两倍最小峰间距，避免把平滑的边界延拓或多项式杠杆效应当峰。
    edge = criteria.false_peak_edge_margin_cm1
    outside = (axis >= axis[0] + edge) & (axis <= axis[-1] - edge)
    for peak in peaks:
        reach = criteria.peak_window_fwhm * peak.fwhm_cm1
        outside &= np.abs(axis - peak.center_cm1) > reach
    interior = (residual[1:-1] > residual[:-2]) & (residual[1:-1] >= residual[2:])
    candidates = np.flatnonzero(interior & (residual[1:-1] >= threshold)) + 1
    candidates = candidates[outside[candidates]]
    order = sorted(candidates.tolist(), key=lambda i: (-float(residual[i]), float(axis[i])))
    accepted: list[int] = []
    for index in order:
        if all(
            abs(float(axis[index]) - float(axis[other]))
            >= criteria.false_peak_min_separation_cm1
            for other in accepted
        ):
            accepted.append(index)
    return tuple(
        DetectedPeak(position_cm1=float(axis[i]), height=float(residual[i]))
        for i in sorted(accepted, key=lambda i: float(axis[i]))
    )


def evaluate_spectrum(
    wavenumber: np.ndarray,
    reference: np.ndarray,
    candidate: np.ndarray,
    peaks: Sequence[PeakTruth],
    *,
    sample_id: str = "sample",
    batch_id: str = "batch",
    split: str = "test",
    method: str = "method",
    condition: str = "condition",
    criteria: AcceptanceCriteria = AcceptanceCriteria(),
) -> SpectrumResult:
    """评价一条候选恢复谱；面积用数值梯形积分，缺失指标保留为 None。"""
    axis = np.asarray(wavenumber, dtype=float)
    reference = np.asarray(reference, dtype=float)
    candidate = np.asarray(candidate, dtype=float)
    if axis.ndim != 1 or reference.shape != axis.shape or candidate.shape != axis.shape:
        raise ValueError("wavenumber、reference、candidate 必须是同长度一维数组")
    if axis.size < 3 or not np.all(np.isfinite(axis)) or np.any(np.diff(axis) <= 0):
        raise ValueError("wavenumber 必须严格递增且至少包含三个点")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(candidate)):
        raise ValueError("reference 或 candidate 包含 NaN/Inf")
    if not peaks:
        raise ValueError("至少需要一个参考峰")

    baseline = estimate_baseline(
        axis,
        candidate,
        peaks,
        degree=criteria.baseline_polynomial_degree,
        exclusion_fwhm=criteria.peak_window_fwhm,
    )
    residual = candidate - baseline
    peak_results: list[PeakResult] = []
    for peak in peaks:
        base = PeakResult(
            sample_id=sample_id,
            batch_id=batch_id,
            split=split,
            method=method,
            condition=condition,
            peak_name=peak.name,
            is_weak=peak.is_weak,
            truth_center_cm1=peak.center_cm1,
            truth_fwhm_cm1=peak.fwhm_cm1,
            truth_height=peak.height,
            truth_area=peak.area,
            status="pending",
            measured_center_cm1=None,
            measured_height=None,
            measured_fwhm_cm1=None,
            measured_area=None,
            position_error_cm1=None,
            fwhm_error_cm1=None,
            fwhm_rel_error_pct=None,
            area_rel_error_pct=None,
            flags=(),
        )
        peak_results.append(_measure_reference_peak(base, axis, residual, peak, criteria))

    false_peaks = detect_false_peaks(axis, residual, peaks, criteria)
    flags: list[str] = []
    for values in (
        [flag for result in peak_results for flag in result.flags],
        ["false_peak"] if false_peaks else [],
    ):
        for value in values:
            if value not in flags:
                flags.append(value)
    rmse = float(np.sqrt(np.mean((candidate - reference) ** 2)))
    return SpectrumResult(
        sample_id=sample_id,
        batch_id=batch_id,
        split=split,
        method=method,
        condition=condition,
        profile_rmse=rmse,
        peaks=tuple(peak_results),
        false_peaks=false_peaks,
        flags=tuple(flags),
    )


def evaluate_predictions(
    dataset: SyntheticDataset,
    predictions: ArrayLike,
    *,
    method: str,
    condition: str,
    split: str = "test",
    criteria: AcceptanceCriteria = AcceptanceCriteria(),
) -> list[SpectrumResult]:
    """评价指定划分的预测；数组行必须与该划分的样品顺序一一对应。

    对测试集的外部模型，只提交按 ``dataset.test_indices()`` 排列的 48 行。
    对验证集的调用只供本文件的超参数选择使用；测试真值不参与选参。
    """
    if condition not in dataset.observations:
        raise ValueError(f"未知噪声条件 {condition!r}")
    indices = dataset.indices(split)
    predicted = _as_curve_matrix(predictions)
    expected = (indices.size, dataset.wavenumber.size)
    if predicted.shape != expected:
        raise ValueError(f"predictions 形状应为 {expected}，实际为 {predicted.shape}")
    results: list[SpectrumResult] = []
    for local_row, dataset_index in enumerate(indices):
        results.append(
            evaluate_spectrum(
                dataset.wavenumber,
                dataset.clean[dataset_index],
                predicted[local_row],
                dataset.peaks[dataset_index],
                sample_id=dataset.sample_ids[dataset_index],
                batch_id=dataset.batch_ids[dataset_index],
                split=dataset.splits[dataset_index],
                method=method,
                condition=condition,
                criteria=criteria,
            )
        )
    return results


def _validation_loss(results: Sequence[SpectrumResult], criteria: AcceptanceCriteria) -> float:
    """验证集目标：弱峰加权峰形损失 + 虚假峰惩罚；越小越好。

    检出峰的三项误差先取绝对值（长度比例），未检出或无法测宽时该项记 1。
    弱峰权重为 2，其余为 1；每张验证谱每个虚假峰另加 0.10。
    """
    weighted_loss = 0.0
    total_weight = 0.0
    false_peak_counts: list[int] = []
    for spectrum in results:
        false_peak_counts.append(len(spectrum.false_peaks))
        for peak in spectrum.peaks:
            weight = 2.0 if peak.is_weak else 1.0
            if peak.status == "missed":
                loss = 1.0
            else:
                position_loss = min(abs(peak.position_error_cm1) / peak.truth_fwhm_cm1, 1.0)
                if peak.fwhm_rel_error_pct is None:
                    width_loss = 1.0
                else:
                    width_loss = min(abs(peak.fwhm_rel_error_pct) / 100.0, 1.0)
                area_loss = min(abs(peak.area_rel_error_pct) / 100.0, 1.0)
                loss = (position_loss + width_loss + area_loss) / 3.0
            weighted_loss += weight * loss
            total_weight += weight
    return float(weighted_loss / total_weight + 0.10 * float(np.mean(false_peak_counts)))


def hyperparameter_grid() -> list[tuple[str, dict[str, int]]]:
    """经典基线的候选窗口；只在这个预定集合内按验证目标选择。"""
    grid: list[tuple[str, dict[str, int]]] = []
    for window in (3, 5, 7, 9, 11, 15, 19, 25, 31, 41, 51):
        grid.append(("moving_average", {"window": window}))
    for window in (7, 9, 11, 15, 21, 31, 41, 51, 61):
        for polyorder in (2, 3):
            if polyorder < window:
                grid.append(("savgol", {"window_length": window, "polyorder": polyorder}))
    return grid


def tune_classical_baselines(
    dataset: SyntheticDataset,
    criteria: AcceptanceCriteria = AcceptanceCriteria(),
    conditions: Iterable[str] = tuple(NOISE_CONDITIONS),
) -> tuple[dict[str, dict[str, dict[str, int]]], list[dict[str, Any]]]:
    """仅用验证批次（V01–V02）选择每个经典基线族的参数。"""
    conditions = tuple(conditions)
    validation_indices = dataset.indices("validation")
    selected: dict[str, dict[str, dict[str, int]]] = {}
    audit_rows: list[dict[str, Any]] = []
    for family in ("moving_average", "savgol"):
        family_rows: list[dict[str, Any]] = []
        for grid_family, parameters in hyperparameter_grid():
            if grid_family != family:
                continue
            condition_scores: list[float] = []
            for condition in conditions:
                observed_validation = dataset.observations[condition][validation_indices]
                predicted = apply_baseline(observed_validation, family, parameters)
                results = evaluate_predictions(
                    dataset,
                    predicted,
                    method=family,
                    condition=condition,
                    split="validation",
                    criteria=criteria,
                )
                condition_scores.append(_validation_loss(results, criteria))
            score = float(np.mean(condition_scores))
            row = {
                "family": family,
                "parameters": json.dumps(parameters, sort_keys=True),
                **{f"loss_{condition}": value for condition, value in zip(conditions, condition_scores)},
                "objective_mean_loss": score,
            }
            family_rows.append(row)
            audit_rows.append(row)
        best = min(family_rows, key=lambda row: (row["objective_mean_loss"], row["parameters"]))
        selected[family] = json.loads(best["parameters"])
    return selected, audit_rows


def summarize_results(results: Sequence[SpectrumResult]) -> dict[str, Any]:
    """把逐谱、逐峰结果压缩为可比较的分组指标；缺失值不按 0 计算。"""
    if not results:
        raise ValueError("没有可汇总的结果")
    peaks = [peak for spectrum in results for peak in spectrum.peaks]
    detected = [peak for peak in peaks if peak.status == "detected"]
    weak = [peak for peak in peaks if peak.is_weak]
    weak_detected = [peak for peak in weak if peak.status == "detected"]
    position_abs = [abs(float(peak.position_error_cm1)) for peak in detected]
    fwhm_abs = [
        abs(float(peak.fwhm_error_cm1))
        for peak in detected
        if peak.fwhm_error_cm1 is not None
    ]
    fwhm_rel_abs = [
        abs(float(peak.fwhm_rel_error_pct))
        for peak in detected
        if peak.fwhm_rel_error_pct is not None
    ]
    area_rel_abs = [abs(float(peak.area_rel_error_pct)) for peak in detected]
    flag_spectra: dict[str, int] = {}
    peak_flag_counts: dict[str, int] = {}
    weak_peak_flag_counts: dict[str, int] = {}
    for spectrum in results:
        for flag in spectrum.flags:
            flag_spectra[flag] = flag_spectra.get(flag, 0) + 1
    for peak in peaks:
        for flag in peak.flags:
            peak_flag_counts[flag] = peak_flag_counts.get(flag, 0) + 1
            if peak.is_weak:
                weak_peak_flag_counts[flag] = weak_peak_flag_counts.get(flag, 0) + 1

    def mean(values: Sequence[float]) -> float | None:
        return None if not values else float(np.mean(values))

    false_total = sum(len(spectrum.false_peaks) for spectrum in results)
    accepted = sum(spectrum.accepted for spectrum in results)
    return {
        "method": results[0].method,
        "condition": results[0].condition,
        "split": results[0].split,
        "n_spectra": len(results),
        "n_reference_peaks": len(peaks),
        "n_detected": len(detected),
        "n_missed": len(peaks) - len(detected),
        "detection_rate": len(detected) / len(peaks),
        "n_weak_reference_peaks": len(weak),
        "n_weak_detected": len(weak_detected),
        "weak_detection_rate": None if not weak else len(weak_detected) / len(weak),
        "position_abs_error_mean_cm1": mean(position_abs),
        "fwhm_abs_error_mean_cm1": mean(fwhm_abs),
        "fwhm_abs_rel_error_mean_pct": mean(fwhm_rel_abs),
        "area_abs_rel_error_mean_pct": mean(area_rel_abs),
        "profile_rmse_mean": float(np.mean([spectrum.profile_rmse for spectrum in results])),
        "false_peaks_total": int(false_total),
        "false_peaks_mean_per_spectrum": false_total / len(results),
        "spectra_with_false_peak": sum(bool(spectrum.false_peaks) for spectrum in results),
        "accepted_spectra": int(accepted),
        "acceptance_rate": accepted / len(results),
        "spectra_with_flag": dict(sorted(flag_spectra.items())),
        "peak_flag_counts": dict(sorted(peak_flag_counts.items())),
        "weak_peak_flag_counts": dict(sorted(weak_peak_flag_counts.items())),
    }


def run_benchmark(
    dataset: SyntheticDataset | None = None,
    criteria: AcceptanceCriteria = AcceptanceCriteria(),
) -> dict[str, Any]:
    """调参后在同一独立测试集上运行 raw、移动平均和 Savitzky-Golay。"""
    dataset = make_synthetic_dataset() if dataset is None else dataset
    selected, validation_audit = tune_classical_baselines(dataset, criteria)
    specifications: dict[str, tuple[str, dict[str, int]]] = {
        "observed": ("identity", {}),
        "moving_average": ("moving_average", selected["moving_average"]),
        "savgol": ("savgol", selected["savgol"]),
    }
    test_indices = dataset.indices("test")
    predictions: dict[tuple[str, str], np.ndarray] = {}
    results: dict[tuple[str, str], list[SpectrumResult]] = {}
    summaries: list[dict[str, Any]] = []
    for method, (family, parameters) in specifications.items():
        for condition in NOISE_CONDITIONS:
            full_prediction = apply_baseline(dataset.observations[condition], family, parameters)
            predictions[(method, condition)] = full_prediction
            method_results = evaluate_predictions(
                dataset,
                full_prediction[test_indices],
                method=method,
                condition=condition,
                split="test",
                criteria=criteria,
            )
            results[(method, condition)] = method_results
            summaries.append(summarize_results(method_results))
    return {
        "dataset": dataset,
        "criteria": criteria,
        "specifications": specifications,
        "selected": selected,
        "validation_audit": validation_audit,
        "predictions": predictions,
        "results": results,
        "summaries": summaries,
    }


def select_failure_examples(
    benchmark: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """为复现记录挑选能直接展示的虚假峰和弱峰丢失样本。"""
    all_results = [result for group in benchmark["results"].values() for result in group]
    examples: list[dict[str, Any]] = []

    with_false = [result for result in all_results if result.false_peaks]
    if with_false:
        # 先看未处理观测中的虚假峰；若生成/平滑输出也有，再优先平滑输出。
        false_result = max(
            with_false,
            key=lambda result: (
                result.method != "observed",
                result.condition == "strong",
                len(result.false_peaks),
            ),
        )
        examples.append(
            {
                "role": "false_peak",
                "result": false_result,
                "peak": None,
                "focus_false_peak": max(false_result.false_peaks, key=lambda peak: peak.height),
            }
        )

    missed = [
        (result, peak)
        for result in all_results
        for peak in result.peaks
        if peak.is_weak and peak.status == "missed"
    ]
    if missed:
        # 优先展示经过经典平滑后仍丢失的、信噪条件较差的较高弱峰。
        method_rank = {"savgol": 3, "moving_average": 2, "observed": 1}
        missed_result, missed_peak = max(
            missed,
            key=lambda pair: (
                method_rank.get(pair[0].method, 0),
                pair[0].condition == "strong",
                pair[1].truth_height,
                -pair[1].truth_fwhm_cm1,
            ),
        )
        examples.append(
            {
                "role": "missed_weak_peak",
                "result": missed_result,
                "peak": missed_peak,
                "focus_false_peak": None,
            }
        )
    else:
        detected_weak = [
            (result, peak)
            for result in all_results
            for peak in result.peaks
            if peak.is_weak and peak.status == "detected" and peak.fwhm_rel_error_pct is not None
        ]
        if detected_weak:
            result, peak = max(
                detected_weak,
                key=lambda pair: (
                    pair[0].method != "observed",
                    abs(pair[1].fwhm_rel_error_pct),
                ),
            )
            examples.append(
                {
                    "role": "weak_peak_distortion",
                    "result": result,
                    "peak": peak,
                    "focus_false_peak": None,
                }
            )
    return examples


def _sha256_array(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit() -> str | None:
    repository = Path(__file__).resolve().parents[2]
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if row.get(key) is None else row.get(key)) for key in fieldnames})


def _spectrum_row(result: SpectrumResult) -> dict[str, Any]:
    return {
        "method": result.method,
        "condition": result.condition,
        "sample_id": result.sample_id,
        "batch_id": result.batch_id,
        "n_reference_peaks": len(result.peaks),
        "n_detected": sum(peak.status == "detected" for peak in result.peaks),
        "n_missed": sum(peak.status == "missed" for peak in result.peaks),
        "false_peak_count": len(result.false_peaks),
        "false_peak_positions_cm1": ";".join(
            f"{peak.position_cm1:.3f}" for peak in result.false_peaks
        ),
        "profile_rmse": result.profile_rmse,
        "accepted": str(result.accepted).lower(),
        "flags": ";".join(result.flags),
    }


def _peak_row(peak: PeakResult) -> dict[str, Any]:
    return asdict(peak) | {"flags": ";".join(peak.flags)}


SPECTRUM_FIELDS = (
    "method",
    "condition",
    "sample_id",
    "batch_id",
    "n_reference_peaks",
    "n_detected",
    "n_missed",
    "false_peak_count",
    "false_peak_positions_cm1",
    "profile_rmse",
    "accepted",
    "flags",
)

PEAK_FIELDS = (
    "method",
    "condition",
    "sample_id",
    "batch_id",
    "split",
    "peak_name",
    "is_weak",
    "truth_center_cm1",
    "truth_fwhm_cm1",
    "truth_height",
    "truth_area",
    "status",
    "measured_center_cm1",
    "measured_height",
    "measured_fwhm_cm1",
    "measured_area",
    "position_error_cm1",
    "fwhm_error_cm1",
    "fwhm_rel_error_pct",
    "area_rel_error_pct",
    "flags",
)


def _failure_record(example: Mapping[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {
        "role": example["role"],
        "spectrum": asdict(example["result"]),
        "peak": None if example["peak"] is None else asdict(example["peak"]),
        "focus_false_peak": (
            None if example["focus_false_peak"] is None else asdict(example["focus_false_peak"])
        ),
    }
    return record


def plot_failure_examples(
    benchmark: Mapping[str, Any], examples: Sequence[Mapping[str, Any]], path: Path
) -> None:
    """绘制两个确定性教学样本：虚假峰与弱峰丢失；图中只含合成数据。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset: SyntheticDataset = benchmark["dataset"]
    criteria: AcceptanceCriteria = benchmark["criteria"]
    predictions: Mapping[tuple[str, str], np.ndarray] = benchmark["predictions"]
    axis = dataset.wavenumber
    figure, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), constrained_layout=True)
    for axis_handle in axes:
        axis_handle.set_xlabel("Wavenumber / cm$^{-1}$")
        axis_handle.set_ylabel("Baseline-removed signal / a.u.")
        axis_handle.grid(alpha=0.18, linewidth=0.6)

    false_example = next((item for item in examples if item["role"] == "false_peak"), None)
    if false_example is not None:
        result: SpectrumResult = false_example["result"]
        focus: DetectedPeak = false_example["focus_false_peak"]
        row = dataset.sample_ids.index(result.sample_id)
        peaks = dataset.peaks[row]
        candidate = predictions[(result.method, result.condition)][row]
        baseline = estimate_baseline(
            axis,
            candidate,
            peaks,
            degree=criteria.baseline_polynomial_degree,
            exclusion_fwhm=criteria.peak_window_fwhm,
        )
        residual = candidate - baseline
        handle = axes[0]
        xmin, xmax = max(axis[0], focus.position_cm1 - 70.0), min(axis[-1], focus.position_cm1 + 70.0)
        shown = (axis >= xmin) & (axis <= xmax)
        handle.plot(axis[shown], dataset.clean[row, shown], color="#111827", linewidth=1.8, label="Clean reference")
        handle.plot(
            axis[shown],
            residual[shown],
            color="#2563EB",
            linewidth=1.05,
            alpha=0.9,
            label=f"{result.method}, {result.condition}",
        )
        near_false = [
            peak for peak in result.false_peaks if xmin <= peak.position_cm1 <= xmax
        ]
        if near_false:
            handle.scatter(
                [peak.position_cm1 for peak in near_false],
                [peak.height for peak in near_false],
                s=36,
                marker="x",
                color="#DC2626",
                linewidths=1.6,
                zorder=5,
                label="Flagged false peak",
            )
        for peak in peaks:
            if xmin <= peak.center_cm1 <= xmax:
                handle.axvline(peak.center_cm1, color="#9CA3AF", linestyle=":", linewidth=1.0)
        handle.set_xlim(xmin, xmax)
        handle.set_title(
            f"(a) False peak: {result.sample_id}, {result.method}\n"
            f"{result.condition} noise; {len(result.false_peaks)} flagged outside reference bands"
        )
        handle.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92)
    else:
        axes[0].text(0.5, 0.5, "No flagged false peak", ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_title("(a) False-peak check")

    missed_example = next(
        (
            item
            for item in examples
            if item["role"] in {"missed_weak_peak", "weak_peak_distortion"}
        ),
        None,
    )
    if missed_example is not None:
        result = missed_example["result"]
        measured_peak: PeakResult = missed_example["peak"]
        row = dataset.sample_ids.index(result.sample_id)
        peaks = dataset.peaks[row]
        truth = next(peak for peak in peaks if peak.name == measured_peak.peak_name)
        candidate = predictions[(result.method, result.condition)][row]
        observed = dataset.observations[result.condition][row]
        candidate_baseline = estimate_baseline(
            axis,
            candidate,
            peaks,
            degree=criteria.baseline_polynomial_degree,
            exclusion_fwhm=criteria.peak_window_fwhm,
        )
        observed_baseline = estimate_baseline(
            axis,
            observed,
            peaks,
            degree=criteria.baseline_polynomial_degree,
            exclusion_fwhm=criteria.peak_window_fwhm,
        )
        half = max(5.0 * truth.fwhm_cm1, 45.0)
        xmin, xmax = max(axis[0], truth.center_cm1 - half), min(axis[-1], truth.center_cm1 + half)
        shown = (axis >= xmin) & (axis <= xmax)
        handle = axes[1]
        handle.plot(
            axis[shown],
            (observed - observed_baseline)[shown],
            color="#9CA3AF",
            linewidth=0.9,
            alpha=0.68,
            label=f"Observed, {result.condition}",
        )
        handle.plot(axis[shown], dataset.clean[row, shown], color="#111827", linewidth=2.0, label="Clean reference")
        handle.plot(
            axis[shown],
            (candidate - candidate_baseline)[shown],
            color="#D97706",
            linewidth=1.9,
            label=f"{result.method}, {result.condition}",
        )
        handle.axvline(truth.center_cm1, color="#DC2626", linestyle="--", linewidth=1.2)
        ymax = max(float(np.max(dataset.clean[row, shown])), truth.height) * 1.45
        ymin = min(float(np.min((observed - observed_baseline)[shown])), 0.0) - 0.15 * truth.height
        ymin = max(ymin, -0.035)
        handle.set_xlim(xmin, xmax)
        handle.set_ylim(ymin, max(ymax, 0.08))
        if missed_example["role"] == "missed_weak_peak":
            caption = f"Missed {truth.name}: height {truth.height:.3f} a.u.; lower bound 0.25 × truth"
        else:
            caption = f"Distorted {truth.name}: FWHM error {measured_peak.fwhm_rel_error_pct:+.1f}%"
        handle.set_title(
            f"(b) Weak-band failure: {result.sample_id}, {result.method}\n{caption}"
        )
        handle.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.92)
    else:
        axes[1].text(0.5, 0.5, "No missed weak peak", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_title("(b) Weak-peak preservation")

    figure.suptitle(
        "Synthetic spectral-recovery stress test: deterministic failure samples (not measured data)",
        fontsize=11,
    )
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def environment_record() -> dict[str, Any]:
    try:
        import matplotlib

        matplotlib_version: str | None = matplotlib.__version__
    except ImportError:
        matplotlib_version = None
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib_version,
        "platform": platform.platform(),
        "git_commit": _git_commit(),
    }


def write_benchmark_outputs(benchmark: Mapping[str, Any], output_dir: str | Path) -> list[Path]:
    """写出机器可读指标、失败样本图和验证网格，返回生成文件路径。"""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset: SyntheticDataset = benchmark["dataset"]
    criteria: AcceptanceCriteria = benchmark["criteria"]
    examples = select_failure_examples(benchmark)

    summary_payload = {
        "schema_version": SCHEMA_VERSION,
        "scope": "synthetic teaching benchmark; not real instrument validation",
        "environment": environment_record(),
        "criteria": asdict(criteria),
        "selected_parameters": benchmark["selected"],
        "test_summaries": benchmark["summaries"],
        "failure_examples": [_failure_record(example) for example in examples],
    }
    summary_path = output / "summary.json"
    summary_path.write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    spectrum_rows = [
        _spectrum_row(result)
        for method_condition in benchmark["results"].values()
        for result in method_condition
    ]
    spectrum_path = output / "spectrum_metrics.csv"
    _write_csv(spectrum_path, spectrum_rows, SPECTRUM_FIELDS)

    peak_rows = [
        _peak_row(peak)
        for method_condition in benchmark["results"].values()
        for spectrum in method_condition
        for peak in spectrum.peaks
    ]
    peak_path = output / "peak_metrics.csv"
    _write_csv(peak_path, peak_rows, PEAK_FIELDS)

    validation_path = output / "validation_grid.csv"
    validation_fields = (
        "family",
        "parameters",
        *[f"loss_{condition}" for condition in NOISE_CONDITIONS],
        "objective_mean_loss",
    )
    _write_csv(validation_path, benchmark["validation_audit"], validation_fields)

    figure_path = output / "ch08_failure_examples.png"
    plot_failure_examples(benchmark, examples, figure_path)

    manifest = {
        "seed": dataset.seed,
        "axis": {
            "start_cm1": float(dataset.wavenumber[0]),
            "stop_cm1": float(dataset.wavenumber[-1]),
            "points": int(dataset.wavenumber.size),
            "step_cm1": float(dataset.wavenumber[1] - dataset.wavenumber[0]),
        },
        "splits": {
            split: {
                "batches": sorted({dataset.batch_ids[i] for i in dataset.indices(split)}),
                "n_spectra": int(dataset.indices(split).size),
            }
            for split in ("train", "validation", "test")
        },
        "noise_conditions": {name: asdict(condition) for name, condition in NOISE_CONDITIONS.items()},
        "external_prediction_contract": {
            "shape": [int(dataset.indices("test").size), int(dataset.wavenumber.size)],
            "dtype": "finite floating-point values",
            "unit": "same total-signal scale as observations, a.u.",
            "row_order": [
                {
                    "row": row,
                    "sample_id": dataset.sample_ids[index],
                    "batch_id": dataset.batch_ids[index],
                }
                for row, index in enumerate(dataset.indices("test"))
            ],
        },
    }
    manifest_path = output / "interface_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    reproducibility = {
        "schema_version": SCHEMA_VERSION,
        "seed": dataset.seed,
        "code_sha256": _sha256_file(Path(__file__).resolve()),
        "array_sha256": {
            "wavenumber": _sha256_array(dataset.wavenumber),
            "clean": _sha256_array(dataset.clean),
            **{
                f"observed_{condition}": _sha256_array(values)
                for condition, values in dataset.observations.items()
            },
            **{
                f"test_observed_{condition}": _sha256_array(dataset.test_observations(condition))
                for condition in dataset.observations
            },
        },
        "environment": environment_record(),
    }
    reproducibility_path = output / "reproducibility.json"
    reproducibility_path.write_text(
        json.dumps(reproducibility, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return [
        summary_path,
        spectrum_path,
        peak_path,
        validation_path,
        manifest_path,
        reproducibility_path,
        figure_path,
    ]


def _format_table(summaries: Sequence[Mapping[str, Any]]) -> str:
    headers = [
        "method",
        "cond",
        "detect",
        "weak",
        "posAbs",
        "fwhmAbs",
        "fwhmAbs%",
        "areaAbs%",
        "rmse",
        "false",
        "accept",
    ]
    rows: list[list[str]] = []
    for item in summaries:
        weak = item["weak_detection_rate"]
        rows.append(
            [
                str(item["method"]),
                str(item["condition"]),
                f"{item['n_detected']}/{item['n_reference_peaks']}",
                "n/a" if weak is None else f"{item['n_weak_detected']}/{item['n_weak_reference_peaks']}",
                f"{item['position_abs_error_mean_cm1']:.3f}",
                f"{item['fwhm_abs_error_mean_cm1']:.3f}",
                f"{item['fwhm_abs_rel_error_mean_pct']:.2f}",
                f"{item['area_abs_rel_error_mean_pct']:.2f}",
                f"{item['profile_rmse_mean']:.4f}",
                str(item["false_peaks_total"]),
                f"{item['accepted_spectra']}/{item['n_spectra']}",
            ]
        )
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(value)) for width, value in zip(widths, row)]
    format_row = lambda values: "  ".join(value.ljust(width) for value, width in zip(values, widths))
    return "\n".join([format_row(headers), format_row(["-" * width for width in widths]), *[format_row(row) for row in rows]])


def _print_run(benchmark: Mapping[str, Any], output_paths: Sequence[Path] | None = None) -> None:
    dataset: SyntheticDataset = benchmark["dataset"]
    print(f"合成基准 seed={dataset.seed}；划分 train/validation/test = "
          f"{dataset.indices('train').size}/{dataset.indices('validation').size}/{dataset.indices('test').size}")
    print("验证集选择：", json.dumps(benchmark["selected"], ensure_ascii=False, sort_keys=True))
    print("只汇总独立测试批次（缺失的峰形指标不按 0 计）：")
    print(_format_table(benchmark["summaries"]))
    print("列：detect=检出参考峰；weak=弱峰检出；posAbs/FWHM 单位 cm^-1；% 为绝对相对误差；false 为虚假峰总数。")
    if output_paths:
        print("已生成复现文件：")
        for path in output_paths:
            print(f"  {path}")


def _run_external_prediction(args: argparse.Namespace) -> int:
    dataset = make_synthetic_dataset()
    predictions = np.load(args.predictions, allow_pickle=False)
    results = evaluate_predictions(
        dataset,
        predictions,
        method=args.method,
        condition=args.condition,
        split="test",
    )
    summary = summarize_results(results)
    benchmark_like = {"summaries": [summary]}
    print(f"外部预测：method={args.method}, condition={args.condition}, shape={predictions.shape}")
    print(_format_table([summary]))
    if args.output_dir is not None:
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        summary_path = output / "summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "scope": "external predictions on independent synthetic test batches",
                    "environment": environment_record(),
                    "criteria": asdict(AcceptanceCriteria()),
                    "test_summaries": [summary],
                },
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )
        spectrum_path = output / "spectrum_metrics.csv"
        _write_csv(spectrum_path, [_spectrum_row(result) for result in results], SPECTRUM_FIELDS)
        peak_path = output / "peak_metrics.csv"
        _write_csv(
            peak_path,
            [_peak_row(peak) for result in results for peak in result.peaks],
            PEAK_FIELDS,
        )
        print(f"已写出：{summary_path}")
        print(f"已写出：{spectrum_path}")
        print(f"已写出：{peak_path}")
    return 0


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="第8章弱光谱恢复评价器（合成教学基准）")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="写出 summary.json、CSV、接口清单、可复现摘要和失败样本图",
    )
    parser.add_argument("--predictions", type=Path, default=None, help="外部模型测试集预测 .npy 文件")
    parser.add_argument("--method", default="external_recovery", help="外部预测的方法名（仅写入报告）")
    parser.add_argument(
        "--condition",
        choices=tuple(NOISE_CONDITIONS),
        default="strong",
        help="外部预测所针对的噪声条件（默认 strong）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # Windows 管道或重定向时也固定写出 UTF-8，避免中文表格因代码页而乱码。
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
    args = build_argument_parser().parse_args(argv)
    if args.predictions is not None:
        try:
            return _run_external_prediction(args)
        except (OSError, ValueError, EOFError) as error:
            print(f"错误：{error}", file=sys.stderr)
            return 2
    benchmark = run_benchmark()
    outputs = write_benchmark_outputs(benchmark, args.output_dir) if args.output_dir is not None else None
    _print_run(benchmark, outputs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
