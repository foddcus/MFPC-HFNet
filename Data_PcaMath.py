"""Structural screening and streaming PCA (Sections 2.3.1–2.3.2, Appendix C).
按频层处理完整空间网格，低频不做筛选。统计量只能由调用方提供的训练折构造。"""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import chi2

DEFAULT_SNR_DB = 5.0
DEFAULT_CHI2_QUANTILE = 0.999
DEFAULT_FDR_Q = 0.01
DEFAULT_SELECTION_MIN_KEEP_RATIO = 0.01
DEFAULT_SELECTION_MIN_KEEP_CHANNEL_MULTIPLIER = 8
DEFAULT_SELECTION_MIN_KEEP_ABS = 32
DEFAULT_BACKGROUND_MIN_COUNT = 64
DEFAULT_BACKGROUND_MIN_CHANNEL_MULTIPLIER = 4
DEFAULT_BACKGROUND_FALLBACK_BASE = 512
DEFAULT_BACKGROUND_FALLBACK_CHANNEL_MULTIPLIER = 32
DEFAULT_MAX_BACKGROUND_FOR_COV = 200000
DEFAULT_COV_SHRINKAGE_ALPHA = 0.1
DEFAULT_COV_SHRINKAGE_EPS = 1e-06
DEFAULT_ETA_HIGH = 0.99
DEFAULT_ETA_LOW = 0.995
DEFAULT_MAX_COMPONENTS = None
DEFAULT_NORM_EPS = 1e-06
DEFAULT_SEED = 20260317


def robust_center_median(X):
    """用逐通道中位数估计背景分布中心。

    输入:
        X: [N, C] 向量矩阵。
    输出:
        [C] 鲁棒中心向量。"""
    return np.median(X, axis=0)


def shrinkage_covariance(X, eps=1e-06, alpha=0.1):
    """逻辑：
    1. alpha 越大，协方差越向各向同性单位阵收缩，背景模型越保守；
    2. eps 仅用于数值稳定，通常不应作为“调筛选数量”的主旋钮；
    3. 这两个参数不会像 P1 参数那样直接决定 kept_count，
       但会通过改变背景协方差估计，间接影响马氏距离与 FDR 结果。"""
    if X.shape[0] <= 1:
        c = X.shape[1]
        return np.eye(c, dtype=np.float32)
    cov = np.cov(X, rowvar=False).astype(np.float64)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    c = cov.shape[0]
    trace_avg = np.trace(cov) / max(c, 1)
    shrunk = (1.0 - alpha) * cov + alpha * np.eye(c, dtype=np.float64) * trace_avg
    shrunk += np.eye(c, dtype=np.float64) * eps
    return shrunk.astype(np.float32)


def mahalanobis_squared(X, mu, cov):
    """计算每个向量相对于背景分布的马氏距离平方。

    输入:
        X: [N, C] 待检验向量。
        mu: [C] 背景中心。
        cov: [C, C] 背景协方差。
    输出:
        [N] 马氏距离平方。"""
    diff = X - mu[None, :]
    inv_cov = np.linalg.pinv(cov).astype(np.float64)
    d2 = np.einsum("nc,cd,nd->n", diff, inv_cov, diff)
    return d2.astype(np.float64)


def benjamini_hochberg_threshold(pvals, q=DEFAULT_FDR_Q):
    """执行 Benjamini-Hochberg FDR 多重校正。

    输入:
        pvals: 每个向量的 p-value。
        q: 允许的 FDR 水平。
    输出:
        p_cut: 通过校正的最大 p-value；无通过项时为 None。
        mask: 与 pvals 同长度的 bool 保留掩膜。"""
    m = len(pvals)
    if m == 0:
        return (None, np.zeros((0,), dtype=bool))
    order = np.argsort(pvals)
    sorted_p = pvals[order]
    thresh = q * (np.arange(1, m + 1) / m)
    passed = sorted_p <= thresh
    if not np.any(passed):
        return (None, np.zeros((m,), dtype=bool))
    k = np.max(np.where(passed)[0])
    p_cut = float(sorted_p[k])
    mask = pvals <= p_cut
    return (p_cut, mask)


def select_structural_vectors(
    feat_chw,
    snr_db=DEFAULT_SNR_DB,
    chi2_quantile=DEFAULT_CHI2_QUANTILE,
    fdr_q=DEFAULT_FDR_Q,
    min_keep_ratio=0.01,
    min_keep_channel_multiplier=8,
    min_keep_abs=32,
    background_min_count=64,
    background_min_channel_multiplier=4,
    background_fallback_base=512,
    background_fallback_channel_multiplier=32,
    max_background_for_cov=200000,
    cov_shrinkage_alpha=0.1,
    cov_shrinkage_eps=1e-06,
    background_rng=None,
):
    """从标准化 CHW 频层中返回 N×C 候选向量子集，不裁剪前向特征图。
    Fit a robust background, screen Mahalanobis distances and apply the retention floor."""
    c, h, w = feat_chw.shape
    X = feat_chw.reshape(c, -1).T.astype(np.float32)
    n = X.shape[0]
    snr_lin = 10.0 ** (snr_db / 10.0)
    sigma_n2 = 1.0 / snr_lin
    energy = np.sum(X**2, axis=1) / (sigma_n2 + 1e-12)
    chi2_th = float(chi2.ppf(chi2_quantile, df=c))
    structure_candidate = energy > chi2_th
    background_candidate = ~structure_candidate
    bg_count = int(background_candidate.sum())
    background_min_required = max(int(background_min_count), int(c * background_min_channel_multiplier))
    background_fallback_take = min(
        max(int(background_fallback_base), int(c * background_fallback_channel_multiplier)), n
    )
    if bg_count < background_min_required:
        order = np.argsort(energy)
        bg_idx = order[:background_fallback_take]
        background_candidate = np.zeros(n, dtype=bool)
        background_candidate[bg_idx] = True
    X_bg = X[background_candidate]
    if X_bg.shape[0] > max_background_for_cov:
        choice = np.random.choice if background_rng is None else background_rng.choice
        idx = choice(X_bg.shape[0], max_background_for_cov, replace=False)
        X_bg = X_bg[idx]
    mu_hat = robust_center_median(X_bg)
    cov_hat = shrinkage_covariance(X_bg, eps=cov_shrinkage_eps, alpha=cov_shrinkage_alpha)
    d2 = mahalanobis_squared(X, mu_hat, cov_hat)
    pvals = 1.0 - chi2.cdf(d2, df=c)
    fdr_threshold_p, structure_mask = benjamini_hochberg_threshold(pvals, q=fdr_q)
    keep_count_before_floor = int(structure_mask.sum())
    min_keep = max(int(n * min_keep_ratio), int(c * min_keep_channel_multiplier), int(min_keep_abs))
    used_min_keep_floor = keep_count_before_floor < min_keep
    if used_min_keep_floor:
        order = np.argsort(d2)[::-1]
        chosen = order[: min(min_keep, n)]
        structure_mask = np.zeros(n, dtype=bool)
        structure_mask[chosen] = True
    kept_vectors = X[structure_mask].astype(np.float32)
    return kept_vectors


class RunningChannelNormStats:
    """在完整训练频层上累计逐通道一、二阶矩。 / Streaming per-channel moments on training grids."""

    def __init__(self, channel_dim: int):
        """初始化通道统计量容器。

        输入:
            channel_dim: 频层向量的通道数，本工程固定为 8。"""
        self.channel_dim = int(channel_dim)
        self.count = 0
        self.sum_vec = np.zeros((self.channel_dim,), dtype=np.float64)
        self.sum_sq_vec = np.zeros((self.channel_dim,), dtype=np.float64)

    def update(self, X: np.ndarray):
        """累计一个批次向量的通道求和与平方和。

        输入:
            X: [N, C] 向量矩阵；空值或空矩阵会被忽略。"""
        if X is None:
            return
        X = np.asarray(X)
        if X.size == 0:
            return
        if X.ndim != 2:
            raise ValueError(f"RunningChannelNormStats.update 要求二维输入 [N, C]，当前维度为 {X.ndim}")
        if X.shape[1] != self.channel_dim:
            raise ValueError(f"通道数不一致，期望 {self.channel_dim}，当前为 {X.shape[1]}")
        X32 = X.astype(np.float32, copy=False)
        self.count += int(X32.shape[0])
        self.sum_vec += X32.sum(axis=0, dtype=np.float64)
        self.sum_sq_vec += np.square(X32, dtype=np.float64).sum(axis=0, dtype=np.float64)

    def get_mean(self) -> np.ndarray:
        """输出累计样本的逐通道均值。"""
        if self.count <= 0:
            raise ValueError("当前没有任何样本，无法计算通道均值")
        return (self.sum_vec / float(self.count)).astype(np.float64)

    def get_std(self, eps: float = 1e-06) -> np.ndarray:
        """输出累计样本的逐通道标准差。

        输入:
            eps: 数值稳定项和最小标准差下限。"""
        if self.count <= 0:
            raise ValueError("当前没有任何样本，无法计算通道标准差")
        mean = self.get_mean()
        second_moment = self.sum_sq_vec / float(self.count)
        var = np.maximum(second_moment - np.square(mean), 0.0)
        std = np.sqrt(var + float(eps))
        std = np.maximum(std, float(eps))
        return std.astype(np.float64)


def vectorize_feature_map(feat_chw: np.ndarray) -> np.ndarray:
    """将 [C, H, W] 特征图展平为 [N, C] 向量矩阵。"""
    feat = np.asarray(feat_chw, dtype=np.float32)
    c = int(feat.shape[0])
    return feat.reshape(c, -1).T.astype(np.float32)


def normalize_feature_map_channels(
    feat_chw: np.ndarray, center: np.ndarray, scale: np.ndarray, eps: float = 1e-06
) -> np.ndarray:
    """逐通道使用训练折的固定归一化。 / Standardize with training-only channel statistics."""
    feat = np.asarray(feat_chw, dtype=np.float32)
    center = np.asarray(center, dtype=np.float32).reshape(-1, 1, 1)
    scale = np.asarray(scale, dtype=np.float32).reshape(-1, 1, 1)
    return ((feat - center) / (scale + float(eps))).astype(np.float32)


class RunningPCAStats:
    """逻辑：
    1. 仅累计 PCA 所需的充分统计量：样本数、按通道求和、按通道外积和；
    2. 对于本工程的 8 通道输入，最终只需要 8×8 协方差矩阵，
       因此完全没有必要把数亿行向量整体拼接进内存；
    3. 这样可显著降低峰值内存占用，尤其适合 low 频层全量保留的情况。"""

    def __init__(self, channel_dim: int):
        """初始化 PCA 充分统计量容器。

        输入:
            channel_dim: PCA 向量通道数，本工程固定为 8。"""
        self.channel_dim = int(channel_dim)
        self.count = 0
        self.sum_vec = np.zeros((self.channel_dim,), dtype=np.float64)
        self.sum_outer = np.zeros((self.channel_dim, self.channel_dim), dtype=np.float64)

    def update(self, X: np.ndarray):
        """累计一批进入 PCA 的向量。

        输入:
            X: [N, C] 向量矩阵，高频层为筛选后的结构向量，低频层为全量向量。"""
        if X is None:
            return
        X = np.asarray(X)
        if X.size == 0:
            return
        if X.ndim != 2:
            raise ValueError(f"RunningPCAStats.update 要求二维输入 [N, C]，当前维度为 {X.ndim}")
        if X.shape[1] != self.channel_dim:
            raise ValueError(f"通道数不一致，期望 {self.channel_dim}，当前为 {X.shape[1]}")
        X32 = X.astype(np.float32, copy=False)
        self.count += int(X32.shape[0])
        self.sum_vec += X32.sum(axis=0, dtype=np.float64)
        self.sum_outer += np.einsum("ni,nj->ij", X32, X32, dtype=np.float64)

    def get_mean(self) -> np.ndarray:
        """从累计充分统计量计算 PCA 均值向量。"""
        if self.count <= 0:
            raise ValueError("当前没有任何样本，无法计算均值")
        return (self.sum_vec / float(self.count)).astype(np.float64)

    def get_covariance(self, eps: float = 1e-08) -> np.ndarray:
        """从累计充分统计量计算协方差矩阵。

        输入:
            eps: 对角线数值稳定项。
        输出:
            [C, C] 对称协方差矩阵。"""
        if self.count < 2:
            raise ValueError(f"PCA 样本数不足，当前 N={self.count}")
        mu = self.get_mean()
        centered_outer = self.sum_outer - float(self.count) * np.outer(mu, mu)
        cov = centered_outer / max(self.count - 1, 1)
        cov = 0.5 * (cov + cov.T)
        cov += np.eye(self.channel_dim, dtype=np.float64) * eps
        return cov.astype(np.float64)


def fit_pca_from_running_stats(stats: RunningPCAStats, eta=0.99, max_components=None, eps=1e-08):
    """基于流式累计得到的充分统计量进行 PCA。"""
    if not isinstance(stats, RunningPCAStats):
        raise TypeError("stats 必须为 RunningPCAStats 实例")
    n = int(stats.count)
    c = int(stats.channel_dim)
    if n < 2:
        raise ValueError(f"PCA 样本数不足，当前 N={n}")
    mu = stats.get_mean()
    cov = stats.get_covariance(eps=eps)
    eigvals_full, eigvecs_full = np.linalg.eigh(cov)
    order = np.argsort(eigvals_full)[::-1]
    eigvals_full = eigvals_full[order]
    eigvecs_full = eigvecs_full[:, order]
    eigvals_full = np.clip(eigvals_full, a_min=0.0, a_max=None)
    total = np.sum(eigvals_full) + eps
    explained_ratio_full = eigvals_full / total
    cumulative_ratio_full = np.cumsum(explained_ratio_full)
    k = int(np.searchsorted(cumulative_ratio_full, eta) + 1)
    k = max(1, min(k, c))
    if max_components is not None:
        k = min(k, int(max_components))
    components = eigvecs_full[:, :k].T.astype(np.float32)
    eigvals = eigvals_full[:k].astype(np.float32)
    explained_ratio = explained_ratio_full[:k].astype(np.float32)
    cumulative_ratio = cumulative_ratio_full[:k].astype(np.float32)
    mean = mu.astype(np.float32)
    weight = components.copy()
    bias = (-components @ mean).astype(np.float32)
    component_loadings = components.copy()
    return {
        "mean": mean,
        "components": components,
        "eigvals": eigvals,
        "explained_variance_ratio": explained_ratio,
        "cumulative_explained_variance": cumulative_ratio,
        "eigvals_full": eigvals_full.astype(np.float32),
        "explained_variance_ratio_full": explained_ratio_full.astype(np.float32),
        "cumulative_explained_variance_full": cumulative_ratio_full.astype(np.float32),
        "selected_k": int(k),
        "full_dim": int(c),
        "weight": weight,
        "bias": bias,
        "covariance": cov.astype(np.float32),
        "component_loadings": component_loadings.astype(np.float32),
        "sample_count": int(n),
    }


def pack_band_pca_prior(result: dict, normalization: dict, vector_stats: dict) -> dict:
    """将一个频层的 PCA、归一化和有效向量统计打包为模型可直接加载的先验。
    Pack the PCA projection, normalization and vector counts into the model's prior format."""
    return {
        "mean": torch.from_numpy(result["mean"]),
        "components": torch.from_numpy(result["components"]),
        "eigvals": torch.from_numpy(result["eigvals"]),
        "explained_variance_ratio": torch.from_numpy(result["explained_variance_ratio"]),
        "cumulative_explained_variance": torch.from_numpy(result["cumulative_explained_variance"]),
        "eigvals_full": torch.from_numpy(result["eigvals_full"]),
        "explained_variance_ratio_full": torch.from_numpy(result["explained_variance_ratio_full"]),
        "cumulative_explained_variance_full": torch.from_numpy(
            result["cumulative_explained_variance_full"]
        ),
        "weight": torch.from_numpy(result["weight"]),
        "bias": torch.from_numpy(result["bias"]),
        "covariance": torch.from_numpy(result["covariance"]),
        "component_loadings": torch.from_numpy(result["component_loadings"]),
        "norm_method": normalization["norm_method"],
        "norm_center": torch.from_numpy(normalization["norm_center"]),
        "norm_scale": torch.from_numpy(normalization["norm_scale"]),
        "norm_eps": float(normalization["norm_eps"]),
        "selected_k": int(result["selected_k"]),
        "full_dim": int(result["full_dim"]),
        "total_candidate_vectors": int(vector_stats["total_candidate_vectors"]),
        "effective_vector_count": int(vector_stats["effective_vector_count"]),
        "effective_feature_vector_ratio": float(vector_stats["effective_feature_vector_ratio"]),
        "feature_vector_ratio_source": vector_stats["feature_vector_ratio_source"],
    }
