"""第8章代码练习：生成式模型与扩散模型——一维弱光谱的条件扩散去噪

任务：构造带已知峰位、峰宽和峰面积的一维弱光谱，演示前向扩散与以观测谱 y 为条件的
反向去噪，并在同一独立测试集上与简单平滑基线比较峰形指标和失败样本。

最短运行命令（在仓库根目录执行）：
    python code/ch08.py
可选：
    python code/ch08.py --schedule linear      # 换用线性噪声调度
    python code/ch08.py --rank 8               # 手动指定 PCA 先验维数（默认由验证集选择）
    python code/ch08.py --plot ch08_demo.png   # 另存对照图（需要 matplotlib）
同组共享数据与评价口径：
    python code/ch08_exercises/run_diffusion_benchmark.py
这条命令在何谦的 48 条独立测试谱上调用本文件的条件扩散函数；下方默认命令
仍是肖茏桢原有的 12 条测试样品演示，两组数字不能跨数据集直接比较。

依赖：仅 numpy（绘图可选 matplotlib）。
数据来源：全部为参数化合成谱（非实测）。峰形为高斯，观测 = 干净谱 + 线性背景漂移 + 高斯噪声。
划分方式：按“样品”分组，同一样品的 3 次扫描只属于一个划分（训练 24 / 验证 8 / 测试 12 个样品）。
随机种子：20261220（数据生成、观测噪声与反向采样均可复现）。

教学定位与限制（重要）：
- 为了让练习只用 numpy 也能在几秒内跑完，去噪器采用训练集 PCA 高斯先验下的闭式条件期望
  ε̂ = (u_t - √ᾱ_t E[u_0 | u_t, y]) / √(1-ᾱ_t)，不是神经网络 εθ；
  前向加噪和反向采样仍按 DDPM 方程逐步执行。真实研究应把这一步替换为在训练集上训练的 εθ。
- 合成谱只用于验证接口和评价指标，不能替代真实仪器、真实背景与跨批次验证。
- 线性背景由谱图两端无峰区拟合后扣除；真实数据中背景区选择不当会改变峰面积（见正文 8.6.4）。
- 生成谱更平滑或整体 MSE 更小，不等于弱峰信息已恢复；必须单独报告峰位、峰宽、峰面积与虚假峰。

对组内评价脚本（code/ch08_exercises/evaluate.py）可复用的接口：
    make_synthetic_dataset(seed), fit_pca_prior(clean_matrix), make_schedule(name),
    restore_conditional_diffusion(observed, prior, rank, schedule, seed),
    baseline_correct(x, y), estimate_noise_sigma(y), sg_smooth(y),
    detect_peaks(x, y, min_prominence), measure_peak(x, y, center_guess, half_window),
    evaluate_spectrum(x, recovered, peaks)
"""

from __future__ import annotations

import argparse

import numpy as np

# ---------------------------------------------------------------------------
# 全局配置（固定数据边界）
# ---------------------------------------------------------------------------
SEED = 20261220
AXIS = np.linspace(700.0, 1300.0, 301)
RARE_TRAIN_PROB = 0.25
RARE_TEST_PROB = 2.0 / 3.0
SCANS_PER_SAMPLE = 3
TRAIN_SAMPLES, VAL_SAMPLES, TEST_SAMPLES = 24, 8, 12
RANK_CANDIDATES = (4, 6, 8, 10, 12)
T_STEPS = 50
MIN_RELATIVE_HEIGHT = 0.35   # 恢复峰高低于真实峰高的 35% 记为未检出
FALSE_PEAK_PROMINENCE = 0.05 # 虚假峰的绝对显著度阈值（与含噪弱峰同一量级）
SG_WINDOW, SG_ORDER = 15, 3

CONDITIONS = {
    "中等噪声": {"noise_sigma": 0.02, "drift_scale": 0.02},
    "低信噪比": {"noise_sigma": 0.06, "drift_scale": 0.06},
}


# ---------------------------------------------------------------------------
# 1. 合成光谱与观测
# ---------------------------------------------------------------------------
def gaussian_peak(x, center, fwhm, area):
    """按中心、半高宽（FWHM）和面积构造高斯峰。"""
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return area / (sigma * np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def generate_clean_spectrum(rng, include_rare=True, rare_area=None):
    """生成一条干净合成谱，返回 (clean, peaks)；peaks 为 (名称, 中心, FWHM, 面积)。"""
    peaks = [
        ("主分析峰", 905.0 + rng.uniform(-2, 2), 12.0 * rng.uniform(0.9, 1.1),
         float(rng.lognormal(np.log(8.0), 0.25))),
        ("基质强峰", 1010.0 + rng.uniform(-3, 3), 22.0 * rng.uniform(0.9, 1.1),
         float(rng.lognormal(np.log(18.0), 0.25))),
        ("次要峰", 1095.0 + rng.uniform(-2, 2), 9.0 * rng.uniform(0.9, 1.1),
         float(rng.lognormal(np.log(3.0), 0.25))),
    ]
    if include_rare:
        area = float(rng.uniform(0.4, 1.6)) if rare_area is None else float(rare_area)
        peaks.append(("罕见弱峰", 1195.0 + rng.uniform(-1, 1), 14.0, area))
    clean = np.zeros_like(AXIS)
    for _, center, fwhm, area in peaks:
        clean += gaussian_peak(AXIS, center, fwhm, area)
    return clean, peaks


def make_observation(rng, clean, noise_sigma, drift_scale):
    """观测 y = x + 背景漂移 + 高斯噪声（教学模拟，非仪器实测噪声模型）。"""
    half_range = 0.5 * (AXIS.max() - AXIS.min())
    drift = drift_scale * (AXIS - AXIS.mean()) / half_range
    drift += rng.normal(0.0, drift_scale * 0.3)
    return clean + drift + rng.normal(0.0, noise_sigma, size=AXIS.shape)


def make_synthetic_dataset(seed=SEED):
    """按样品分组建立训练/验证/独立测试集；每个样品每个噪声条件含 3 次扫描。"""
    rng = np.random.default_rng(seed)
    dataset = []
    specs = [("train", TRAIN_SAMPLES, RARE_TRAIN_PROB),
             ("val", VAL_SAMPLES, 0.5),
             ("test", TEST_SAMPLES, RARE_TEST_PROB)]
    for split, count, rare_prob in specs:
        for k in range(count):
            include_rare = bool(rng.random() < rare_prob)
            rare_area = 0.55 if (split == "test" and k == TEST_SAMPLES - 1) else None
            if rare_area is not None:
                include_rare = True  # 固定留一条弱峰很弱的挑战样品
            clean, peaks = generate_clean_spectrum(rng, include_rare, rare_area)
            scans = {name: [] for name in CONDITIONS}
            for _ in range(SCANS_PER_SAMPLE):
                for name, cfg in CONDITIONS.items():
                    scans[name].append(
                        make_observation(rng, clean, cfg["noise_sigma"], cfg["drift_scale"]))
            dataset.append({"id": f"{split}-{k:02d}", "split": split, "clean": clean,
                            "peaks": peaks, "scans": scans})
    return dataset


# ---------------------------------------------------------------------------
# 2. 基线校正、噪声估计与简单去噪基线
# ---------------------------------------------------------------------------
def baseline_correct(x, y, edge_fraction=0.08):
    """用谱图两端无峰区的线性拟合估计背景；返回扣背景后的观测。

    本教学数据的背景是线性漂移；用两端点簇拟合二次项会在中间产生不稳定外推，
    因此这里只拟合一次多项式。真实数据应另选空白区与背景阶数并检查对峰面积的影响。
    """
    n = len(y)
    k = max(5, int(n * edge_fraction))
    idx = np.r_[0:k, n - k:n]
    coef = np.polyfit(x[idx] - x.mean(), y[idx], 1)
    return y - np.polyval(coef, x - x.mean())


def estimate_noise_sigma(y):
    """由一阶差分的中位绝对偏差稳健估计高频噪声标准差（对线性漂移近似不敏感）。"""
    d = np.diff(y)
    mad = np.median(np.abs(d - np.median(d)))
    return float(1.4826 * mad / np.sqrt(2.0))


def sg_smooth(y, window=SG_WINDOW, order=SG_ORDER):
    """Savitzky–Golay 局部多项式平滑基线（窗口内拟合多项式并取中心点）。"""
    h = window // 2
    grid = np.arange(-h, h + 1, dtype=float)
    vander = np.vander(grid, order + 1, increasing=True)
    weights = np.linalg.pinv(vander)[0]  # 窗口内拟合多项式在中心点的系数
    padded = np.pad(y, h, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    return windows @ weights


# ---------------------------------------------------------------------------
# 3. 噪声调度、PCA 先验与条件扩散
# ---------------------------------------------------------------------------
def make_schedule(name="cosine", t_steps=T_STEPS):
    """返回 DDPM 调度：abar[t] = ᾱ_t，alpha[t-1]/beta[t-1] 对应第 t 步。"""
    if name == "cosine":
        s = 0.008
        idx = np.arange(t_steps + 1, dtype=float)
        f = np.cos(0.5 * np.pi * (idx / t_steps + s) / (1.0 + s)) ** 2
        abar = np.clip(f / f[0], 1e-6, 0.9999)
    elif name == "linear":
        beta = np.linspace(1e-4, 2e-2, t_steps)
        abar = np.concatenate([[1.0], np.cumprod(1.0 - beta)])
    else:
        raise ValueError(f"未知噪声调度：{name}")
    alpha = abar[1:] / abar[:-1]
    beta = 1.0 - alpha
    return {"name": name, "t_steps": t_steps, "abar": abar, "alpha": alpha, "beta": beta}


def fit_pca_prior(clean_matrix):
    """仅在训练集干净谱上拟合 PCA 高斯先验 x ≈ μ + U diag(√λ) u，u ~ N(0, I)。"""
    mean = clean_matrix.mean(axis=0)
    centered = clean_matrix - mean
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    eigvals = singular ** 2 / (len(clean_matrix) - 1)
    basis = vt.T  # n × R，按方差从大到小
    return {"mean": mean, "basis": basis, "eigvals": eigvals, "n_train": len(clean_matrix)}


def _prior_rank(prior, rank):
    max_rank = min(len(prior["eigvals"]), prior["basis"].shape[1])
    if not 1 <= rank <= max_rank:
        raise ValueError(f"rank 必须在 1..{max_rank} 之间")
    return prior["eigvals"][:rank], prior["basis"][:, :rank]


def posterior_mean_restore(observed_corrected, prior, rank, sigma_obs=None):
    """条件期望 E[x_0 | y]（确定性），用于验证集选择先验维数并作为扩散采样的核验参照。"""
    eigvals, basis = _prior_rank(prior, rank)
    if sigma_obs is None:
        sigma_obs = estimate_noise_sigma(observed_corrected)
    obs_coeff = basis.T @ (observed_corrected - prior["mean"])
    u_y = obs_coeff / np.sqrt(eigvals)
    shrink = eigvals / (eigvals + sigma_obs ** 2)
    u0 = shrink * u_y
    return prior["mean"] + basis @ (np.sqrt(eigvals) * u0)


def restore_conditional_diffusion(observed_corrected, prior, rank, schedule, seed=0,
                                  sigma_obs=None):
    """以观测谱 y 为条件，在 PCA 白化潜空间执行 DDPM 反向采样。

    去噪器使用线性高斯先验下的闭式条件期望：
        p(u_0 | u_t, y) ∝ p(u_0 | y) · N(u_t; √ᾱ_t u_0, (1-ᾱ_t) I)
        E[u_0 | u_t, y] = (m_y / V_y + √ᾱ_t u_t / (1-ᾱ_t)) / (1/V_y + ᾱ_t / (1-ᾱ_t))
        ε̂ = (u_t - √ᾱ_t E[u_0 | u_t, y]) / √(1-ᾱ_t)
    其中 p(u_0 | y) 为 N(m_y, V_y)，m_y = λ/(λ+σ_obs²)·u_y，V_y = σ_obs²/(λ+σ_obs²)。
    它对应高斯先验下的最优 Tweedie 去噪器，不是神经网络；反向步骤使用条件方差
    Var(u_{t-1}|u_t,y) = β̃_t + c_0² Var(u_0|u_t,y)，与 DDPM 转移同构。
    """
    eigvals, basis = _prior_rank(prior, rank)
    if sigma_obs is None:
        sigma_obs = estimate_noise_sigma(observed_corrected)
    obs_coeff = basis.T @ (observed_corrected - prior["mean"])
    u_y = obs_coeff / np.sqrt(eigvals)
    shrink = eigvals / (eigvals + sigma_obs ** 2)
    m_y = shrink * u_y
    V_y = sigma_obs ** 2 / (eigvals + sigma_obs ** 2)
    abar, alpha, beta = schedule["abar"], schedule["alpha"], schedule["beta"]
    rng = np.random.default_rng(seed)
    u_t = rng.normal(size=rank)  # 从先验 u_T ~ N(0, I) 出发
    for t in range(schedule["t_steps"], 0, -1):
        ab = abar[t]
        one_minus_ab = 1.0 - ab
        if one_minus_ab <= 1e-8:
            continue
        precision = 1.0 / V_y + ab / one_minus_ab
        V0 = 1.0 / precision  # Var(u_0 | u_t, y)
        m0 = (m_y / V_y + np.sqrt(ab) * u_t / one_minus_ab) / precision
        eps_hat = (u_t - np.sqrt(ab) * m0) / np.sqrt(one_minus_ab)
        a, b = alpha[t - 1], beta[t - 1]
        mean = (u_t - b / np.sqrt(one_minus_ab) * eps_hat) / np.sqrt(a)
        c0 = np.sqrt(abar[t - 1]) * b / one_minus_ab
        beta_tilde = b * (1.0 - abar[t - 1]) / one_minus_ab
        var = beta_tilde + c0 ** 2 * V0
        u_t = mean + np.sqrt(np.maximum(var, 0.0)) * rng.normal(size=rank)
    return prior["mean"] + basis @ (np.sqrt(eigvals) * u_t)


def select_rank_on_validation(dataset, prior):
    """只用验证集（中等噪声）的确定性条件均值 MSE 选择先验维数 rank。"""
    val = [s for s in dataset if s["split"] == "val"]
    max_rank = min(len(prior["eigvals"]), prior["basis"].shape[1])
    scores = {}
    for rank in RANK_CANDIDATES:
        if rank > max_rank:
            continue
        errors = []
        for sample in val:
            for scan in sample["scans"]["中等噪声"]:
                corrected = baseline_correct(AXIS, scan)
                restored = posterior_mean_restore(corrected, prior, rank)
                errors.append(np.mean((restored - sample["clean"]) ** 2))
        scores[rank] = float(np.mean(errors))
    best = min(scores, key=scores.get)
    return best, scores


# ---------------------------------------------------------------------------
# 4. 峰检测与峰形指标
# ---------------------------------------------------------------------------
def detect_peaks(x, y, min_prominence):
    """简化峰检测：局部极大值 + 左右边界高度差（显著度）阈值。"""
    idx = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    peaks = []
    for i in idx:
        left, right = i, i
        while left > 0 and y[left - 1] <= y[i]:
            left -= 1
        while right < len(y) - 1 and y[right + 1] <= y[i]:
            right += 1
        prominence = y[i] - max(y[left], y[right])
        if prominence >= min_prominence:
            peaks.append({"x": float(x[i]), "height": float(y[i]),
                          "prominence": float(prominence), "index": int(i)})
    return peaks


def _parabolic_center(x, y, i):
    if i <= 0 or i >= len(y) - 1:
        return float(x[i])
    denom = y[i - 1] - 2.0 * y[i] + y[i + 1]
    if abs(denom) < 1e-12:
        return float(x[i])
    return float(x[i] + 0.5 * (y[i - 1] - y[i + 1]) / denom * (x[1] - x[0]))


def measure_peak(x, y, center_guess, half_window):
    """在 center_guess ± half_window 内量取峰位、FWHM、面积；无法可靠量取时返回 None。"""
    mask = (x >= center_guess - half_window) & (x <= center_guess + half_window)
    xs, ys = x[mask], y[mask]
    i = int(np.argmax(ys))
    if i == 0 or i == len(ys) - 1:
        return None
    center = _parabolic_center(xs, ys, i)
    band = np.r_[0:5, len(ys) - 5:len(ys)]
    coef = np.polyfit(xs[band] - center_guess, ys[band], 1)
    base = np.polyval(coef, xs - center_guess)
    height = float(ys[i] - base[i])
    if height <= 0:
        return None
    half = base[i] + 0.5 * height
    j = i
    while j > 0 and ys[j] > half:
        j -= 1
    if ys[j] > half:
        return None
    xl = xs[j] + (half - ys[j]) / (ys[j + 1] - ys[j]) * (xs[j + 1] - xs[j])
    k = i
    while k < len(ys) - 1 and ys[k] > half:
        k += 1
    if ys[k] > half:
        return None
    xr = xs[k - 1] + (half - ys[k - 1]) / (ys[k] - ys[k - 1]) * (xs[k] - xs[k - 1])
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    area = float(trapezoid(np.clip(ys - base, 0.0, None), xs))
    return {"center": center, "fwhm": float(xr - xl), "area": area, "height": height}


def evaluate_spectrum(x, recovered, peaks, min_relative_height=MIN_RELATIVE_HEIGHT):
    """对一条恢复谱逐峰评价；低于相对峰高阈值的峰记为未检出（不填零误差）。"""
    rows = []
    for name, center, fwhm, area in peaks:
        sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        true_height = area / (sigma * np.sqrt(2.0 * np.pi))
        measured = measure_peak(x, recovered, center, 3.0 * fwhm)
        if measured is None or measured["height"] < min_relative_height * true_height:
            rows.append({"name": name, "detected": False})
            continue
        rows.append({
            "name": name, "detected": True,
            "center": measured["center"],
            "fwhm": measured["fwhm"],
            "area": measured["area"],
            "pos_err": abs(measured["center"] - center),
            "fwhm_rel_err": abs(measured["fwhm"] - fwhm) / fwhm,
            "area_rel_err": abs(measured["area"] - area) / area,
        })
    return rows


def find_false_peaks(x, recovered, peaks, threshold=FALSE_PEAK_PROMINENCE):
    """统计不在任何真实峰附近（容差 max(12 cm^-1, 0.8 FWHM)）的额外峰。"""
    detected = detect_peaks(x, recovered, threshold)
    return [p["x"] for p in detected
            if all(abs(p["x"] - c) > max(12.0, 0.8 * w) for _, c, w, _ in peaks)]


# ---------------------------------------------------------------------------
# 5. 评价、输出与可选绘图
# ---------------------------------------------------------------------------
def _summarize(records, false_counts):
    detected = [r for r in records if r["detected"]]
    return {
        "total": len(records),
        "missed": len(records) - len(detected),
        "pos_mae": float(np.mean([r["pos_err"] for r in detected])) if detected else float("nan"),
        "fwhm_mae": float(np.mean([r["fwhm_rel_err"] for r in detected])) if detected else float("nan"),
        "area_mae": float(np.mean([r["area_rel_err"] for r in detected])) if detected else float("nan"),
        "false_mean": float(np.mean(false_counts)) if false_counts else 0.0,
    }


def _select_plot_sample(dataset):
    for sample in dataset:
        if sample["split"] == "test" and any(p[0] == "罕见弱峰" for p in sample["peaks"]):
            return sample
    return next(s for s in dataset if s["split"] == "test")


def save_plot(path, dataset, prior, rank, schedule, seed=SEED):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - 仅用于可选绘图
        print(f"[绘图跳过] 未安装 matplotlib：{exc}")
        return
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    sample = _select_plot_sample(dataset)
    obs = sample["scans"]["低信噪比"][0]
    corrected = baseline_correct(AXIS, obs)
    sg = sg_smooth(corrected)
    diff = restore_conditional_diffusion(corrected, prior, rank, schedule, seed=seed + 11)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(AXIS, sample["clean"], color="#1f77b4", lw=1.6, label="参考谱（合成真值）")
    axes[0].plot(AXIS, obs, color="#999999", lw=0.8, alpha=0.8, label="观测谱（低信噪比）")
    axes[0].set_ylabel("强度")
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"样品 {sample['id']}：含噪观测 vs 参考谱")
    axes[1].plot(AXIS, sample["clean"], color="#1f77b4", lw=1.6, label="参考谱")
    axes[1].plot(AXIS, sg, color="#d62728", lw=1.2, label="SG 平滑基线")
    axes[1].plot(AXIS, diff, color="#2ca02c", lw=1.4, label="条件扩散（教学近似）")
    axes[1].set_xlabel("波数 / cm$^{-1}$")
    axes[1].set_ylabel("强度")
    axes[1].legend(fontsize=8)
    axes[1].set_title("同一观测下的两种恢复结果")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[绘图] 已保存对照图：{path}")


def run(seed=SEED, schedule_name="cosine", rank_override=None, plot_path=None, verbose=True):
    dataset = make_synthetic_dataset(seed)
    train_clean = np.stack([s["clean"] for s in dataset if s["split"] == "train"])
    prior = fit_pca_prior(train_clean)
    schedule = make_schedule(schedule_name)
    selected_rank, rank_scores = select_rank_on_validation(dataset, prior)
    rank = selected_rank if rank_override is None else rank_override
    max_rank = min(len(prior["eigvals"]), prior["basis"].shape[1])
    if not 1 <= rank <= max_rank:
        raise ValueError(f"rank 必须在 1..{max_rank} 之间")
    explained = float(np.sum(prior["eigvals"][:rank]) / np.sum(prior["eigvals"]))

    if verbose:
        print("== 第8章 条件扩散去噪教学示例 ==")
        print(f"数据：参数化合成一维高斯峰谱（非实测）；轴 {AXIS[0]:.0f}-{AXIS[-1]:.0f} cm^-1，"
              f"{len(AXIS)} 点；随机种子 {seed}")
        print(f"划分：按样品分组，同一样品 {SCANS_PER_SAMPLE} 次扫描只进一个划分；"
              f"训练/验证/独立测试 = {TRAIN_SAMPLES}/{VAL_SAMPLES}/{TEST_SAMPLES} 个样品")
        print("噪声条件：" + "；".join(
            f"{k}（sigma={v['noise_sigma']}, 漂移={v['drift_scale']}）" for k, v in CONDITIONS.items()))
        print(f"噪声调度：{schedule_name}（T={T_STEPS}）；验证集选择 rank={selected_rank}"
              f"（候选 {RANK_CANDIDATES}）；本次使用 rank={rank}，训练集解释方差 {100 * explained:.3f}%")
        score_text = "，".join(f"r={r}:{v:.2e}" for r, v in sorted(rank_scores.items()))
        print(f"验证集确定性条件均值 MSE：{score_text}")
        print()

    test = [s for s in dataset if s["split"] == "test"]
    methods = ("仅基线校正", "SG平滑", "条件扩散")
    results = {}
    failures = []

    for cond_name in CONDITIONS:
        records = {m: [] for m in methods}
        false_counts = {m: [] for m in methods}
        per_peak = {m: {} for m in methods}
        for sidx, sample in enumerate(test):
            for scan_idx, obs in enumerate(sample["scans"][cond_name]):
                corrected = baseline_correct(AXIS, obs)
                recovered = {
                    "仅基线校正": corrected,
                    "SG平滑": sg_smooth(corrected),
                    "条件扩散": restore_conditional_diffusion(
                        corrected, prior, rank, schedule,
                        seed=seed + 7919 * sidx + 31 * scan_idx),
                }
                for method in methods:
                    rows = evaluate_spectrum(AXIS, recovered[method], sample["peaks"])
                    false_x = find_false_peaks(AXIS, recovered[method], sample["peaks"])
                    false_counts[method].append(len(false_x))
                    records[method].extend(rows)
                    for row in rows:
                        bucket = per_peak[method].setdefault(
                            row["name"], {"total": 0, "missed": 0, "rows": []})
                        bucket["total"] += 1
                        if row["detected"]:
                            bucket["rows"].append(row)
                        else:
                            bucket["missed"] += 1
                            truth = next(p for p in sample["peaks"] if p[0] == row["name"])
                            failures.append({
                                "sample_id": sample["id"], "scan": scan_idx + 1,
                                "condition": cond_name, "method": method, "kind": "未检出",
                                "detail": f"{row['name']}（真实峰位 {truth[1]:.1f} cm^-1，面积 {truth[3]:.2f}）",
                            })
                    if false_x:
                        positions = ", ".join(f"{v:.1f}" for v in false_x)
                        failures.append({
                            "sample_id": sample["id"], "scan": scan_idx + 1,
                            "condition": cond_name, "method": method, "kind": "虚假峰",
                            "detail": f"额外峰位 {positions} cm^-1",
                        })
        results[cond_name] = {m: _summarize(records[m], false_counts[m]) for m in methods}
        results[cond_name]["_per_peak"] = per_peak

    if verbose:
        print("[1] 独立测试集总体结果（12 样品 × 3 扫描；误差仅对成功检出的峰统计，未检出单列）")
        header = (f"{'噪声条件':<8}{'方法':<12}{'峰数':>5}{'未检出':>6}{'峰位MAE':>9}"
                  f"{'FWHM相对MAE':>12}{'面积相对MAE':>12}{'虚假峰/谱':>9}")
        print(header)
        print("-" * 78)
        for cond_name in CONDITIONS:
            for method in methods:
                r = results[cond_name][method]
                print(f"{cond_name:<8}{method:<12}{r['total']:>5}{r['missed']:>6}"
                      f"{r['pos_mae']:>9.2f}{100 * r['fwhm_mae']:>11.1f}%"
                      f"{100 * r['area_mae']:>11.1f}%{r['false_mean']:>9.2f}")
        print()

        print("[2] 按峰型分层（重点看罕见弱峰是否被生成先验抹掉）")
        for cond_name in CONDITIONS:
            print(f"  {cond_name}：")
            for method in ("SG平滑", "条件扩散"):
                parts = []
                for name in ("主分析峰", "基质强峰", "次要峰", "罕见弱峰"):
                    b = results[cond_name]["_per_peak"][method].get(name)
                    if not b:
                        continue
                    area = (np.mean([r["area_rel_err"] for r in b["rows"]])
                            if b["rows"] else float("nan"))
                    parts.append(f"{name} 检出{b['total'] - b['missed']}/{b['total']} "
                                 f"面积误差{100 * area:.0f}%")
                print(f"    {method}：" + "；".join(parts))
        print()

        print("[3] 失败/边界样本（真实测试集记录，按方法筛选）")
        shown = 0
        for f in failures:
            if f["method"] == "条件扩散":
                print(f"  - {f['sample_id']} 扫描{f['scan']}，{f['condition']}，"
                      f"条件扩散：{f['kind']} {f['detail']}")
                shown += 1
                if shown >= 3:
                    break
        if shown == 0:
            for f in failures:
                if f["method"] == "SG平滑":
                    print(f"  - {f['sample_id']} 扫描{f['scan']}，{f['condition']}，"
                          f"SG平滑：{f['kind']} {f['detail']}")
                    shown += 1
                    if shown >= 3:
                        break
        if shown == 0:
            print("  - 本次阈值下未记录到失败样本")
        print()

        print("[4] 说明与限制")
        print("  - 表中误差只统计成功检出的峰；未检出峰单列，不能当作零误差。")
        print("  - 条件扩散在训练集 PCA 潜空间运行，去噪器是线性高斯闭式条件期望而非神经网络 εθ；")
        print("    训练集样本少或罕见峰占比低时，先验会压缩弱峰（见上方罕见弱峰一行）。")
        print("  - 合成谱仅用于教学接口核验，不能替代真实光谱、真实仪器噪声与跨批次独立验证。")

    if plot_path:
        save_plot(plot_path, dataset, prior, rank, schedule, seed)
    return results


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="第8章 一维弱光谱条件扩散去噪教学示例")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子")
    parser.add_argument("--schedule", choices=("cosine", "linear"), default="cosine",
                        help="前向噪声调度")
    parser.add_argument("--rank", type=int, default=None, help="PCA 先验维数（默认由验证集选择）")
    parser.add_argument("--plot", type=str, default=None, help="保存对照图的路径（需要 matplotlib）")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run(seed=args.seed, schedule_name=args.schedule, rank_override=args.rank, plot_path=args.plot)
