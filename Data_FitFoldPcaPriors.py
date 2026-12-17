"""Training-only fold priors. First normalize, then screen and fit in that coordinate system.
对照试验匹配投影维数，未筛选的 H3 与筛选 H3 均使用完整 256 × 256 候选网格。"""

from time import perf_counter
from typing import Sequence

import Data_PcaMath as prior_math
import numpy as np
import torch
from Model_MFPCHFNet import (
    IMAGE_CHANNELS,
    build_structure_laplacian_pyramid,
    normalize_mfpchf_structure,
)

STRUCTURE_SCREENING = {
    "snr_db": prior_math.DEFAULT_SNR_DB,
    "chi2_quantile": prior_math.DEFAULT_CHI2_QUANTILE,
    "fdr_q": prior_math.DEFAULT_FDR_Q,
    "min_keep_ratio": prior_math.DEFAULT_SELECTION_MIN_KEEP_RATIO,
    "min_keep_channel_multiplier": prior_math.DEFAULT_SELECTION_MIN_KEEP_CHANNEL_MULTIPLIER,
    "min_keep_abs": prior_math.DEFAULT_SELECTION_MIN_KEEP_ABS,
    "background_min_count": prior_math.DEFAULT_BACKGROUND_MIN_COUNT,
    "background_min_channel_multiplier": prior_math.DEFAULT_BACKGROUND_MIN_CHANNEL_MULTIPLIER,
    "background_fallback_base": prior_math.DEFAULT_BACKGROUND_FALLBACK_BASE,
    "background_fallback_channel_multiplier": prior_math.DEFAULT_BACKGROUND_FALLBACK_CHANNEL_MULTIPLIER,
    "max_background_for_cov": prior_math.DEFAULT_MAX_BACKGROUND_FOR_COV,
    "cov_shrinkage_alpha": prior_math.DEFAULT_COV_SHRINKAGE_ALPHA,
    "cov_shrinkage_eps": prior_math.DEFAULT_COV_SHRINKAGE_EPS,
}


def iter_training_band_maps(dataset, train_indices: Sequence[int], bands: tuple[str, ...]):
    """按训练索引逐个分解，保留各频层的完整空间范围。 / Yield full grids for one training specimen at a time."""
    for index in train_indices:
        image = torch.as_tensor(dataset[index]["image"], dtype=torch.float32, device="cpu")
        with torch.no_grad():
            pyramid = build_structure_laplacian_pyramid(image.unsqueeze(0), bands)
        yield {band: pyramid[band][0].numpy() for band in bands}


def fit_fold_pca_priors(
    dataset, train_indices: Sequence[int], structure: str, *, paired_high3: bool = False
) -> dict:
    """只用训练集图像，先拟合逐通道归一化，再筛选并估计投影。
    Use the screened H3 rank and channel budget for paired trials, with an independent random stream for background subsampling."""
    if len(train_indices) == 0:
        raise ValueError("当前折训练集为空，无法拟合图像 PCA 先验。")
    started = perf_counter()
    all_h3 = prior_math.RunningPCAStats(IMAGE_CHANNELS) if paired_high3 else None
    all_seconds = screened_seconds = screening_only_seconds = 0.0
    bands = normalize_mfpchf_structure(structure)
    norm_eps = prior_math.DEFAULT_NORM_EPS
    normalization_stats = {band: prior_math.RunningChannelNormStats(IMAGE_CHANNELS) for band in bands}
    for maps in iter_training_band_maps(dataset, train_indices, bands):
        for band, feature_map in maps.items():
            normalization_stats[band].update(prior_math.vectorize_feature_map(feature_map))
    normalizations = {}
    for band, stats in normalization_stats.items():
        normalizations[band] = {
            "norm_method": "zscore_mean_std",
            "norm_center": stats.get_mean().astype(np.float32),
            "norm_scale": stats.get_std(eps=norm_eps).astype(np.float32),
            "norm_eps": norm_eps,
        }
    pca_stats = {band: prior_math.RunningPCAStats(IMAGE_CHANNELS) for band in bands}
    background_rng = np.random.RandomState(prior_math.DEFAULT_SEED)
    for maps in iter_training_band_maps(dataset, train_indices, bands):
        for band, feature_map in maps.items():
            normalization = normalizations[band]
            normalized = prior_math.normalize_feature_map_channels(
                feature_map, normalization["norm_center"], normalization["norm_scale"], eps=norm_eps
            )
            if paired_high3 and band == "high3":
                tick = perf_counter()
                all_h3.update(prior_math.vectorize_feature_map(normalized))
                all_seconds += perf_counter() - tick
                tick = perf_counter()
            if band == "low":
                vectors = prior_math.vectorize_feature_map(normalized)
            else:
                vectors = prior_math.select_structural_vectors(
                    normalized, **STRUCTURE_SCREENING, background_rng=background_rng
                )
                if paired_high3 and band == "high3":
                    # The screen timer is nested in the H3 screen-and-fit interval.
                    # 筛选单独计时，到保留向量产生为止，不能再与筛选拟合总耗时相加。
                    screening_only_seconds += perf_counter() - tick
            pca_stats[band].update(vectors)
            if paired_high3 and band == "high3":
                screened_seconds += perf_counter() - tick
    priors = {}
    for band, stats in pca_stats.items():
        tick = perf_counter()
        eta = prior_math.DEFAULT_ETA_LOW if band == "low" else prior_math.DEFAULT_ETA_HIGH
        result = prior_math.fit_pca_from_running_stats(
            stats, eta=eta, max_components=prior_math.DEFAULT_MAX_COMPONENTS
        )
        candidates = normalization_stats[band].count
        vector_stats = {
            "total_candidate_vectors": candidates,
            "effective_vector_count": stats.count,
            "effective_feature_vector_ratio": stats.count / candidates,
            "feature_vector_ratio_source": "fixed_low_no_vector_screening"
            if band == "low"
            else "offline_structural_vector_screening",
        }
        priors[band] = prior_math.pack_band_pca_prior(result, normalizations[band], vector_stats)
        if paired_high3 and band == "high3":
            screened_seconds += perf_counter() - tick
    if paired_high3:
        tick = perf_counter()
        k = priors["high3"]["selected_k"]
        raw = prior_math.fit_pca_from_running_stats(all_h3, eta=1.0, max_components=k)
        if raw["selected_k"] != k:
            raise ValueError("全量 H3 的投影维数与本折参考结构不一致。")
        priors["unscreened_high3"] = prior_math.pack_band_pca_prior(
            raw,
            normalizations["high3"],
            {
                "total_candidate_vectors": all_h3.count,
                "effective_vector_count": all_h3.count,
                "effective_feature_vector_ratio": 1.0,
                "feature_vector_ratio_source": "all_high3_vectors",
            },
        )
        all_seconds += perf_counter() - tick
        priors["paired_fit_seconds"] = {
            "joint_total": perf_counter() - started,
            "high3_all_only": all_seconds,
            "high3_screen_and_fit_only": screened_seconds,
            "high3_screen_only": screening_only_seconds,
        }
    return priors
