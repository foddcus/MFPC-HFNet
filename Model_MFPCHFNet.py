"""MFPC-HFNet | PyTorch implementation of Sections 2.3.1–2.3.3 and Appendix C.
图像分支按层计算局部响应，光谱分支使用连续光谱和五路 SWIR 强度。"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_CHANNELS = 8


def build_gaussian_kernel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """构建与离线先验一致的固定 5×5 Gaussian kernel。
    Build the fixed 5×5 Gaussian kernel used by the Laplacian pyramid."""
    kernel = torch.tensor(
        [
            [1.0, 4.0, 6.0, 4.0, 1.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [6.0, 24.0, 36.0, 24.0, 6.0],
            [4.0, 16.0, 24.0, 16.0, 4.0],
            [1.0, 4.0, 6.0, 4.0, 1.0],
        ],
        device=device,
        dtype=dtype,
    )
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, 5, 5).repeat(IMAGE_CHANNELS, 1, 1, 1)


def smooth_image(img_bchw: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """对 8 通道图像执行 depthwise Gaussian smoothing。"""
    return F.conv2d(img_bchw, kernel, stride=1, padding=2, groups=IMAGE_CHANNELS)


def pyramid_down(img_bchw: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Gaussian smoothing + 2× downsampling."""
    smoothed = smooth_image(img_bchw, kernel)
    return smoothed[:, :, ::2, ::2]


def pyramid_up(img_bchw: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
    """Upsample to target spatial size."""
    return F.interpolate(img_bchw, size=target_hw, mode="bilinear", align_corners=False)


def build_laplacian_pyramid(img_bchw: torch.Tensor, num_levels: int = 3) -> Dict[str, torch.Tensor]:
    """构建 3 层拉普拉斯金字塔。
    Build a 3-level Laplacian pyramid.

    Output:
        high1: [B, 8, 1024, 1024]
        high2: [B, 8, 512, 512]
        high3: [B, 8, 256, 256]
        low:   [B, 8, 128, 128]"""
    if int(num_levels) != 3:
        raise ValueError(f"MFPC-HFNet 当前固定使用 3 个高频层级，num_levels={num_levels} 不支持。")
    if img_bchw.dim() != 4:
        raise ValueError(f"image 必须为 [B, C, H, W]，当前 shape={tuple(img_bchw.shape)}。")
    if img_bchw.shape[1] != IMAGE_CHANNELS:
        raise ValueError(f"图像输入固定为 {IMAGE_CHANNELS} 通道，当前为 {img_bchw.shape[1]}。")
    current = img_bchw
    kernel = build_gaussian_kernel(current.device, current.dtype)
    highs = []
    for _ in range(3):
        down = pyramid_down(current, kernel)
        up = pyramid_up(down, current.shape[-2:])
        highs.append(current - up)
        current = down
    return {"high1": highs[0], "high2": highs[1], "high3": highs[2], "low": current}


VALID_MFPCHF_STRUCTURE_BANDS = ("high1", "high2", "high3", "low")
SUPPORTED_MFPCHF_STRUCTURES = {
    "full": ("high1", "high2", "high3", "low"),
    "3hf": ("high1", "high2", "high3", "low"),
    "high1+high2+high3+low": ("high1", "high2", "high3", "low"),
    "h1+h2+h3+low": ("high1", "high2", "high3", "low"),
    "h2h3low": ("high2", "high3", "low"),
    "h2h3_low": ("high2", "high3", "low"),
    "2hf": ("high2", "high3", "low"),
    "high2+high3+low": ("high2", "high3", "low"),
    "h2+h3+low": ("high2", "high3", "low"),
    "h3low": ("high3", "low"),
    "h3_low": ("high3", "low"),
    "1hf": ("high3", "low"),
    "high3+low": ("high3", "low"),
    "h3+low": ("high3", "low"),
    "low": ("low",),
    "lowonly": ("low",),
    "low_only": ("low",),
}


def normalize_mfpchf_structure(structure: Optional[Union[str, Sequence[str]]]) -> Tuple[str, ...]:
    """将菜单传入的结构标签规范化为频层元组。
    Normalize menu structure labels to a tuple of active frequency bands.

    逻辑 / Logic:
    1. 菜单只声明 Full、H2H3Low、H3Low 和 LowOnly 四类连续后缀结构；
    2. 模型层只按菜单标签构造对应频层，不在训练引擎中推断隐藏结构；"""
    if structure is None or structure == "":
        return SUPPORTED_MFPCHF_STRUCTURES["full"]
    if isinstance(structure, (list, tuple)):
        bands = tuple((str(item).strip().lower() for item in structure if str(item).strip()))
        if bands in set(SUPPORTED_MFPCHF_STRUCTURES.values()):
            return bands
        raise ValueError(f"不支持的 MFPC-HFNet 结构频层组合: {bands}。")
    key = str(structure).strip().lower()
    key = key.replace(" ", "")
    key = key.replace("-", "_")
    key = key.replace("/", "+")
    if key in SUPPORTED_MFPCHF_STRUCTURES:
        return SUPPORTED_MFPCHF_STRUCTURES[key]
    parts = tuple((part for part in key.split("+") if part))
    alias = {"h1": "high1", "h2": "high2", "h3": "high3"}
    bands = tuple((alias.get(part, part) for part in parts))
    if bands in set(SUPPORTED_MFPCHF_STRUCTURES.values()):
        return bands
    raise ValueError(f"structure 仅支持 Full/H2H3Low/H3Low/LowOnly，当前为 {structure!r}。")


def build_structure_laplacian_pyramid(
    img_bchw: torch.Tensor, structure: Sequence[str]
) -> Dict[str, torch.Tensor]:
    """按结构消融口径构建频层输入。
    Build the active pyramid bands for structural ablation.

    物理意义 / Physical meaning:
    - Full: 1024 输入生成 high1/high2/high3/low；
    - H2H3Low: 512 输入生成 high2/high3/low；
    - H3Low: 256 输入生成 high3/low；
    - LowOnly: 128 输入直接作为 low。"""
    bands = normalize_mfpchf_structure(tuple(structure))
    if img_bchw.dim() != 4:
        raise ValueError(f"image 必须为 [B, C, H, W]，当前 shape={tuple(img_bchw.shape)}。")
    if img_bchw.shape[1] != IMAGE_CHANNELS:
        raise ValueError(f"图像输入固定为 {IMAGE_CHANNELS} 通道，当前为 {img_bchw.shape[1]}。")
    high_bands = [band for band in bands if band != "low"]
    pyramid: Dict[str, torch.Tensor] = {}
    current = img_bchw
    if high_bands:
        kernel = build_gaussian_kernel(current.device, current.dtype)
        for band_name in high_bands:
            down = pyramid_down(current, kernel)
            up = pyramid_up(down, current.shape[-2:])
            pyramid[band_name] = current - up
            current = down
    pyramid["low"] = current
    return pyramid


def _get_first_available(d: Dict, keys: List[str], band_name: str):
    """从频层先验字典中读取第一个存在的候选字段。

    输入:
        d: 单个频层的 prior 字典。
        keys: 兼容字段名候选列表。
        band_name: 频层名，用于报错定位。
    输出:
        命中的字段值。"""
    for key in keys:
        if key in d:
            return d[key]
    raise KeyError(f"pca_priors['{band_name}'] 缺少字段，候选名为 {keys}。")


def _get_optional_prior_float(d: Dict, keys: List[str], default=None):
    """读取当前频层的可选数值字段。 / Read a scalar from a band prior."""
    for key in keys:
        if key not in d:
            continue
        value = d[key]
        if value is None:
            continue
        if torch.is_tensor(value):
            value = value.detach().cpu().flatten()[0].item()
        try:
            return float(value)
        except Exception:
            continue
    return default


def _normalize_prior_root(priors: Dict) -> Dict:
    """兼容可能的外层封装。
    Compatible with a possible outer wrapper in the prior file."""
    if not isinstance(priors, dict):
        raise TypeError("fold PCA prior 读取结果必须为 dict。")
    for wrapper_key in ("pca_priors", "priors", "bands", "layers"):
        if wrapper_key in priors and isinstance(priors[wrapper_key], dict):
            candidate = priors[wrapper_key]
            if all((k in candidate for k in ("high1", "high2", "high3", "low"))):
                return candidate
    return priors


class FixedChannelNormalizer(nn.Module):
    """固定通道归一化层。
    Fixed channel normalization layer."""

    def __init__(self, center: torch.Tensor, scale: torch.Tensor, eps: float = 1e-06):
        """初始化固定逐通道 z-score 归一化参数。

        输入:
            center: [8] 离线统计均值。
            scale: [8] 离线统计标准差。
            eps: 数值稳定项。"""
        super().__init__()
        center = torch.as_tensor(center, dtype=torch.float32).flatten()
        scale = torch.as_tensor(scale, dtype=torch.float32).flatten()
        if center.numel() != IMAGE_CHANNELS:
            raise ValueError(f"norm_center 应为 {IMAGE_CHANNELS} 维，当前为 {center.numel()}。")
        if scale.numel() != IMAGE_CHANNELS:
            raise ValueError(f"norm_scale 应为 {IMAGE_CHANNELS} 维，当前为 {scale.numel()}。")
        self.register_buffer("center", center.view(1, -1, 1, 1))
        self.register_buffer("scale", torch.clamp(scale, min=float(eps)).view(1, -1, 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对输入频层特征执行固定归一化。

        输入:
            x: [B, 8, H, W] 频层特征图。
        输出:
            与 x 同尺寸的归一化结果。"""
        return (x - self.center) / (self.scale + self.eps)


class FixedPCAProjection(nn.Module):
    """固定 PCA 1×1 投影层。
    Fixed PCA 1×1 projection layer.

    权重来自离线 PCA 先验，默认冻结。"""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor, freeze: bool = True):
        """初始化固定 PCA 1x1 卷积投影。

        输入:
            weight: [K, 8] PCA 主成分方向。
            bias: [K] PCA 均值折算偏置。
            freeze: True 时不参与反向传播更新。"""
        super().__init__()
        weight = torch.as_tensor(weight, dtype=torch.float32)
        bias = torch.as_tensor(bias, dtype=torch.float32).flatten()
        if weight.dim() != 2:
            raise ValueError(f"PCA weight 必须为 [K, C]，当前 shape={tuple(weight.shape)}。")
        out_channels, in_channels = weight.shape
        if in_channels != IMAGE_CHANNELS:
            raise ValueError(f"PCA weight 输入维度必须为 {IMAGE_CHANNELS}，当前为 {in_channels}。")
        if bias.numel() != out_channels:
            raise ValueError(f"PCA bias 长度必须为 {out_channels}，当前为 {bias.numel()}。")
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)
        with torch.no_grad():
            self.proj.weight.copy_(weight.view(out_channels, in_channels, 1, 1))
            self.proj.bias.copy_(bias)
        if freeze:
            for p in self.proj.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """将 8 通道频层特征投影到 K 个固定 PCA 主成分图。

        输入:
            x: [B, 8, H, W]。
        输出:
            [B, K, H, W]。"""
        return self.proj(x)


class BandPriorProjection(nn.Module):
    """频层固定先验投影模块。
    Band-wise fixed prior projection.

    Pipeline:
        raw pyramid band -> fixed channel normalization -> fixed PCA 1×1 projection

    额外保存：
        effective_feature_vector_ratio:
            由离线先验构建阶段统计得到的频层有效特征向量占比 r_l，
            用于 PCASE 决定尺度压缩后的总通道容量。"""

    def __init__(self, band_prior: Dict, band_name: str, freeze_pca: bool = True):
        """根据单个频层 prior 构造“固定归一化 + 固定 PCA”模块。

        输入:
            band_name: high1/high2/high3/low。
            freeze_pca: 是否冻结 PCA 1x1 卷积参数。"""
        super().__init__()
        center = _get_first_available(band_prior, ["norm_center", "center"], band_name)
        scale = _get_first_available(band_prior, ["norm_scale", "scale"], band_name)
        weight = _get_first_available(band_prior, ["weight", "pca_weight"], band_name)
        bias = _get_first_available(band_prior, ["bias", "pca_bias"], band_name)
        eigvals = _get_first_available(band_prior, ["eigvals", "eigenvalues"], band_name)
        evr = _get_first_available(
            band_prior, ["explained_variance_ratio", "explained_ratio", "evr"], band_name
        )
        self.band_name = str(band_name)
        self.normalizer = FixedChannelNormalizer(
            center=center, scale=scale, eps=float(band_prior.get("norm_eps", 1e-06))
        )
        self.pca = FixedPCAProjection(weight=weight, bias=bias, freeze=freeze_pca)
        eigvals = torch.as_tensor(eigvals, dtype=torch.float32).flatten()
        evr = torch.as_tensor(evr, dtype=torch.float32).flatten()
        if eigvals.numel() != self.pca.proj.out_channels:
            raise ValueError(f"{band_name}: eigvals 数量与 PCA 输出通道数不一致。")
        if evr.numel() != self.pca.proj.out_channels:
            raise ValueError(f"{band_name}: explained_variance_ratio 数量与 PCA 输出通道数不一致。")
        self.register_buffer("eigvals", eigvals, persistent=False)
        self.register_buffer("explained_variance_ratio", evr, persistent=False)
        self.effective_feature_vector_ratio = _get_optional_prior_float(
            band_prior,
            [
                "effective_feature_vector_ratio",
                "feature_vector_ratio",
                "structural_kept_ratio",
                "kept_ratio",
            ],
            default=None,
        )
        self.total_candidate_vectors = _get_optional_prior_float(
            band_prior,
            ["total_candidate_vectors", "candidate_vector_count", "vector_count"],
            default=None,
        )
        self.effective_vector_count = _get_optional_prior_float(
            band_prior, ["effective_vector_count", "kept_count", "merged_vector_count"], default=None
        )

    @property
    def num_components(self) -> int:
        """返回当前频层保留的 PCA 主成分数量 K_l。"""
        return int(self.eigvals.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行频层固定先验投影。

        输入:
            x: [B, 8, H, W] 原始拉普拉斯频层。
        输出:
            [B, K_l, H, W] PCA 主成分特征图。"""
        return self.pca(self.normalizer(x))


def _ceil_int(x: float) -> int:
    """对浮点数执行向上取整并返回 int。"""
    return int(math.ceil(float(x)))


def _safe_log2_int(scale: int) -> int:
    """校验空间压缩倍率是否为 2 的整数次幂，并返回 log2(scale)。

    输入:
        scale: 空间边长压缩倍率。
    输出:
        整数下采样次数。"""
    scale = int(scale)
    n = int(round(math.log2(scale)))
    if 2**n != scale:
        raise ValueError(f"空间压缩倍率必须为 2 的整数次幂，当前 scale={scale}。")
    return n


def calculate_effective_pca_rank(eigvals: torch.Tensor, eps: float = 1e-12) -> float:
    """计算由 PCA 特征值分布决定的有效主成分秩。
    Calculate the effective PCA rank from the eigenvalue distribution.

    逻辑：
    1. K_l 只表示累计解释方差阈值下保留了多少个 PC 分支；
    2. 若直接用 K_l 放大 PCASE 总容量，低贡献 PC 也会线性抬高通道数；
    3. 因此使用 participation-ratio 形式的有效秩：
       K_eff = (sum(lambda))^2 / sum(lambda^2)；
    4. 当各 PC 贡献接近时 K_eff 接近 K_l；当少数 PC 主导时 K_eff 接近实际主导维数。"""
    eigvals = torch.as_tensor(eigvals, dtype=torch.float32).flatten().clamp_min(0)
    if eigvals.numel() <= 0:
        raise ValueError("eigvals 不能为空，无法计算 effective PCA rank。")
    eig_sum = float(eigvals.sum().item())
    eig_sq_sum = float(torch.sum(eigvals * eigvals).item())
    if eig_sum <= 0.0 or eig_sq_sum <= 0.0:
        return 1.0
    effective_rank = eig_sum * eig_sum / max(eig_sq_sum, float(eps))
    return float(max(1.0, min(effective_rank, float(eigvals.numel()))))


def allocate_pc_channels(weights: torch.Tensor, total_channels: int, min_dim: int = 1) -> List[int]:
    """按 PCA 权重分配每个 PC 分支的输出通道。
    Allocate output channels for PC branches.

    规则：
    1. 每个 PC 至少 min_dim 个通道；
    2. 剩余通道按 eigvals 或 explained_variance_ratio 比例分配；
    3. 最大余数法补齐，严格保证 sum(alloc) == total_channels。"""
    weights = torch.as_tensor(weights, dtype=torch.float32).flatten().clamp_min(0)
    num_pc = int(weights.numel())
    total_channels = int(total_channels)
    min_dim = int(min_dim)
    if num_pc <= 0:
        raise ValueError("weights 不能为空。")
    if total_channels < num_pc * min_dim:
        raise ValueError(f"total_channels={total_channels} 小于 num_pc×min_dim={num_pc * min_dim}。")
    if float(weights.sum().item()) <= 0:
        weights = torch.ones_like(weights) / float(num_pc)
    else:
        weights = weights / weights.sum()
    alloc = torch.full((num_pc,), min_dim, dtype=torch.int64)
    remaining = total_channels - int(alloc.sum().item())
    if remaining <= 0:
        return [int(x) for x in alloc.tolist()]
    ideal_extra = remaining * weights
    floor_extra = torch.floor(ideal_extra).to(torch.int64)
    alloc = alloc + floor_extra
    leftover = total_channels - int(alloc.sum().item())
    if leftover > 0:
        remainders = (ideal_extra - floor_extra.to(ideal_extra.dtype)).tolist()
        order = sorted(range(num_pc), key=lambda i: remainders[i], reverse=True)
        for idx in range(leftover):
            alloc[order[idx % num_pc]] += 1
    if int(alloc.sum().item()) != total_channels:
        raise RuntimeError("PC 通道分配失败。")
    return [int(x) for x in alloc.tolist()]


def make_channel_safe_norm2d(num_channels: int, max_groups: int = 8) -> nn.BatchNorm2d:
    """二维特征图使用批归一化。单样本尾批使用已有统计量。 / Batch normalization for spatial maps."""
    num_channels = int(num_channels)
    if num_channels <= 0:
        raise ValueError(f"num_channels 必须为正整数，当前为 {num_channels}。")
    return nn.BatchNorm2d(num_channels)


class ConvBNAct(nn.Module):
    """Conv + BN + activation."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 1, stride: int = 1, groups: int = 1):
        """构建 Conv2d + BatchNorm2d + SiLU 基础块。

        输入:
            in_ch / out_ch: 输入输出通道。
            kernel_size / stride / groups: 卷积核、步长和分组参数。"""
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(
                in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=False
            ),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行基础卷积块前向传播。"""
        return self.net(x)


EFFICIENTNETV2_PCASE_BASE_RESOLUTION = 224
EFFICIENTNETV2_PCASE_TARGET_RESOLUTION = 128
EFFICIENTNETV2_PCASE_ALPHA = 1.2
EFFICIENTNETV2_PCASE_BETA = 1.1
EFFICIENTNETV2_PCASE_GAMMA = 1.15
EFFICIENTNETV2_PCASE_BASE_STAGE_CHANNELS = (24, 48, 64, 128)
EFFICIENTNETV2_PCASE_BASE_STAGE_REPEATS = (2, 4, 4, 6)
EFFICIENTNETV2_PCASE_STAGE_TYPES = ("fused", "fused", "fused", "mbconv_se")
EFFICIENTNETV2_PCASE_STAGE_EXPAND_RATIOS = (1, 4, 4, 4)


def get_pcase_efficientnetv2_128_scaling() -> Tuple[float, float, float]:
    """计算 PCASE 内部 128×128 EfficientNetV2-style 压缩结构的复合缩放系数。
    Calculate compound scaling factors for the 128×128 PCASE EfficientNetV2-style compressor.

    物理/算法含义：
    1. 以 224 作为 EfficientNet 系列常用基准分辨率；
    2. 通过 128 = 224 × gamma^phi 反推 phi；
    3. width_mult = beta^phi，depth_mult = alpha^phi；"""
    phi = math.log(
        EFFICIENTNETV2_PCASE_TARGET_RESOLUTION / EFFICIENTNETV2_PCASE_BASE_RESOLUTION
    ) / math.log(EFFICIENTNETV2_PCASE_GAMMA)
    width_mult = EFFICIENTNETV2_PCASE_BETA**phi
    depth_mult = EFFICIENTNETV2_PCASE_ALPHA**phi
    return (float(phi), float(width_mult), float(depth_mult))


def _make_divisible_channels(channels: float, divisor: int = 8) -> int:
    """按 EfficientNet 常用 8 通道粒度对齐 stage 宽度。"""
    channels = float(channels)
    divisor = int(divisor)
    new_channels = max(divisor, int(channels + divisor / 2) // divisor * divisor)
    if new_channels < 0.9 * channels:
        new_channels += divisor
    return int(new_channels)


def get_pcase_efficientnetv2_128_stage_summary() -> Dict:
    """生成表 C4 的压缩器规格。 / Calculate stage widths and depths."""
    phi, width_mult, depth_mult = get_pcase_efficientnetv2_128_scaling()
    stage_channels = [
        _make_divisible_channels(base_ch * width_mult)
        for base_ch in EFFICIENTNETV2_PCASE_BASE_STAGE_CHANNELS
    ]
    stage_repeats = [
        max(1, int(math.ceil(base_repeat * depth_mult)))
        for base_repeat in EFFICIENTNETV2_PCASE_BASE_STAGE_REPEATS
    ]
    return {
        "compression_block": "EfficientNetV2-style 128x128 compound-scaled PCASE branch",
        "base_resolution": int(EFFICIENTNETV2_PCASE_BASE_RESOLUTION),
        "target_resolution": int(EFFICIENTNETV2_PCASE_TARGET_RESOLUTION),
        "phi": float(phi),
        "width_mult": float(width_mult),
        "depth_mult": float(depth_mult),
        "stage_types": list(EFFICIENTNETV2_PCASE_STAGE_TYPES),
        "stage_expand_ratios": [int(x) for x in EFFICIENTNETV2_PCASE_STAGE_EXPAND_RATIOS],
        "base_stage_channels": [int(x) for x in EFFICIENTNETV2_PCASE_BASE_STAGE_CHANNELS],
        "scaled_stage_channels": [int(x) for x in stage_channels],
        "base_stage_repeats": [int(x) for x in EFFICIENTNETV2_PCASE_BASE_STAGE_REPEATS],
        "scaled_stage_repeats": [int(x) for x in stage_repeats],
        "stage_strides": [2, 2, 2, 2],
    }


class SqueezeExcitation2d(nn.Module):
    """EfficientNet MBConv 使用的轻量通道注意力。"""

    def __init__(self, in_ch: int, squeeze_ch: int):
        """初始化 SE 通道重标定模块。

        输入:
            in_ch: 输入通道数。
            squeeze_ch: 全局池化后瓶颈通道数。"""
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, squeeze_ch, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(squeeze_ch, in_ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输出通道注意力加权后的特征图。"""
        return x * self.net(x)


class EfficientNetV2FusedBlock(nn.Module):
    """EfficientNetV2 Fused-MBConv 风格块。

    1. 用于 PCASE 分支内 128×128 口径压缩；
    2. stride=2 时完成空间下采样，stride=1 且通道一致时保留残差；"""

    def __init__(self, in_ch: int, out_ch: int, stride: int, expand_ratio: int):
        """初始化 Fused-MBConv 风格卷积块。

        输入:
            in_ch / out_ch: 输入输出通道。
            stride: 1 表示保留空间尺寸，2 表示下采样。
            expand_ratio: 中间扩展通道倍率。"""
        super().__init__()
        self.use_residual = int(stride) == 1 and int(in_ch) == int(out_ch)
        expanded_ch = int(in_ch) * int(expand_ratio)
        if int(expand_ratio) == 1:
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
            )
        else:
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, expanded_ch, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(expanded_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(expanded_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行 Fused-MBConv 前向传播，并在尺寸/通道一致时叠加残差。"""
        out = self.net(x)
        if self.use_residual:
            out = out + x
        return out


class EfficientNetV2MBConvSEBlock(nn.Module):
    """EfficientNetV2 MBConv+SE 风格块。

    1. 用于 PCASE 分支的后段压缩，补充深度可分离卷积与 SE 通道重标定；
    2. 输出投影后只在 stride=1 且通道一致时使用残差；"""

    def __init__(self, in_ch: int, out_ch: int, stride: int, expand_ratio: int):
        """初始化 MBConv+SE 风格卷积块。

        输入:
            in_ch / out_ch: 输入输出通道。
            stride: stage 首块通常为 2，用于下采样。
            expand_ratio: 倒残差扩展倍率。"""
        super().__init__()
        self.use_residual = int(stride) == 1 and int(in_ch) == int(out_ch)
        expanded_ch = int(in_ch) * int(expand_ratio)
        squeeze_ch = max(1, int(in_ch) // 4)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, expanded_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(expanded_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                expanded_ch,
                expanded_ch,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=expanded_ch,
                bias=False,
            ),
            nn.BatchNorm2d(expanded_ch),
            nn.SiLU(inplace=True),
            SqueezeExcitation2d(expanded_ch, squeeze_ch),
            nn.Conv2d(expanded_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行 MBConv+SE 前向传播，并在允许时使用残差连接。"""
        out = self.net(x)
        if self.use_residual:
            out = out + x
        return out


class PCASEBranch(nn.Module):
    """每个主成分独立通过四级降采样，最后用 1×1 卷积映射到分配的通道数。
    Compress one projected component to its allocated width (Table C4)."""

    def __init__(self, final_dim: int, num_downsamples: int):
        """初始化单个 PCA 主成分对应的 PCASE 压缩分支。

        输入:
            final_dim: 该 PC 分支最终分配的输出通道数。
            num_downsamples: 空间下采样次数；当前 128->8 固定为 4。"""
        super().__init__()
        self.final_dim = int(final_dim)
        self.num_downsamples = int(num_downsamples)
        if self.num_downsamples != 4:
            raise ValueError(
                f"MFPC-HFNet 的 PCASEBranch 当前按 128×128 -> 8×8 口径设计，要求 num_downsamples=4，当前为 {self.num_downsamples}。"
            )
        self.compression_summary = get_pcase_efficientnetv2_128_stage_summary()
        self.channel_schedule = [int(x) for x in self.compression_summary["scaled_stage_channels"]]
        self.stage_repeats = [int(x) for x in self.compression_summary["scaled_stage_repeats"]]
        self.stage_types = [str(x) for x in self.compression_summary["stage_types"]]
        self.stage_expand_ratios = [int(x) for x in self.compression_summary["stage_expand_ratios"]]
        blocks = []
        in_ch = 1
        for stage_type, out_ch, repeats, expand_ratio in zip(
            self.stage_types, self.channel_schedule, self.stage_repeats, self.stage_expand_ratios
        ):
            for repeat_idx in range(int(repeats)):
                stride = 2 if repeat_idx == 0 else 1
                if stage_type == "fused":
                    blocks.append(
                        EfficientNetV2FusedBlock(
                            in_ch, out_ch, stride=stride, expand_ratio=expand_ratio
                        )
                    )
                elif stage_type == "mbconv_se":
                    blocks.append(
                        EfficientNetV2MBConvSEBlock(
                            in_ch, out_ch, stride=stride, expand_ratio=expand_ratio
                        )
                    )
                else:
                    raise ValueError(f"不支持的 EfficientNetPCASE stage_type={stage_type}。")
                in_ch = out_ch
        blocks.append(ConvBNAct(in_ch, self.final_dim, kernel_size=1, stride=1))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """将单个 PC map 压缩为目标 source map 分支特征。

        输入:
            x: [B, 1, H, W]。
        输出:
            [B, final_dim, H_out, W_out]。"""
        return self.blocks(x)


class PrincipalComponentAdaptiveScaleEmbedding(nn.Module):
    """容量由本折特征值的有效秩、空间压缩倍率与保留率共同确定。
    High bands use area compensation, Low uses side-length compensation (C1–C3)."""

    def __init__(
        self,
        num_components: int,
        eigvals: torch.Tensor,
        input_size: int,
        target_size: int,
        min_dim: int = 1,
        allocation_source: str = "eigvals",
        explained_variance_ratio: Optional[torch.Tensor] = None,
        prior_feature_vector_ratio: Optional[float] = None,
        capacity_mode: str = "area_compensated",
    ):
        super().__init__()
        self.num_components = int(num_components)
        self.input_size = int(input_size)
        self.target_size = int(target_size)
        self.min_dim = int(min_dim)
        if self.input_size % self.target_size != 0:
            raise ValueError(f"input_size={input_size} 必须能整除 target_size={target_size}。")
        self.scale = self.input_size // self.target_size
        self.scale_squared = int(self.scale**2)
        self.num_downsamples = _safe_log2_int(self.scale)
        if prior_feature_vector_ratio is not None:
            self.effective_feature_vector_ratio = float(prior_feature_vector_ratio)
            self.feature_vector_ratio_source = "prior_effective_feature_vector_ratio"
        else:
            raise ValueError("A training-fold retention ratio is required")
        if self.effective_feature_vector_ratio <= 0:
            raise ValueError(
                f"effective_feature_vector_ratio 必须为正数，当前为 {self.effective_feature_vector_ratio}。"
            )
        self.effective_feature_vector_ratio = min(float(self.effective_feature_vector_ratio), 1.0)
        self.capacity_mode = str(capacity_mode).lower().strip()
        self.effective_pca_rank = calculate_effective_pca_rank(eigvals)
        self.effective_pca_rank_source = "participation_ratio_from_eigvals"
        self.area_compensated_channel_scale_factor = float(
            self.scale_squared * self.effective_feature_vector_ratio
        )
        self.conv_like_channel_scale_factor = float(self.scale * self.effective_feature_vector_ratio)
        if self.capacity_mode in ("area_compensated", "area", "scale_squared", "s2"):
            self.raw_channel_scale_factor = self.area_compensated_channel_scale_factor
            self.channel_scale_factor_source = "effective_rank_times_scale_squared_times_nl"
        elif self.capacity_mode in ("conv_like_channel_doubling", "conv_like", "scale", "s"):
            self.raw_channel_scale_factor = self.conv_like_channel_scale_factor
            self.channel_scale_factor_source = "effective_rank_times_scale_times_nl"
        else:
            raise ValueError(
                f"capacity_mode 仅支持 area_compensated 或 conv_like_channel_doubling，当前为 {capacity_mode}。"
            )
        self.raw_total_channels = float(self.effective_pca_rank * self.raw_channel_scale_factor)
        self.min_total_channels = int(self.num_components * self.min_dim)
        self.total_out_channels = max(self.min_total_channels, _ceil_int(self.raw_total_channels))
        self.realized_channel_scale_factor = float(
            self.total_out_channels / max(self.num_components, 1)
        )
        self.realized_capacity_multiplier = float(
            self.total_out_channels / max(self.raw_channel_scale_factor, 1e-12)
        )
        allocation_source = str(allocation_source).lower().strip()
        if allocation_source == "eigvals":
            weights = eigvals
        elif allocation_source == "equal":
            weights = torch.ones_like(eigvals)
        elif allocation_source in ("evr", "explained_variance_ratio"):
            if explained_variance_ratio is None:
                raise ValueError("allocation_source='evr' 时必须传入 explained_variance_ratio。")
            weights = explained_variance_ratio
        else:
            raise ValueError(f"不支持的 allocation_source: {allocation_source}")
        self.allocation_source = allocation_source
        self.branch_dims = allocate_pc_channels(weights, self.total_out_channels, self.min_dim)
        self.pcase_branch_compression_summary = get_pcase_efficientnetv2_128_stage_summary()
        self.branches = nn.ModuleList(
            [PCASEBranch(final_dim=d, num_downsamples=self.num_downsamples) for d in self.branch_dims]
        )

    def forward(self, pc_maps: torch.Tensor) -> torch.Tensor:
        """对每个 PCA 主成分图分别执行 PCASE 分支压缩后拼接。

        输入:
            pc_maps: [B, K_l, H, W]。
        输出:
            [B, total_out_channels, target_size, target_size]。"""
        if pc_maps.dim() != 4:
            raise ValueError(f"pc_maps 必须为 [B, K, H, W]，当前 shape={tuple(pc_maps.shape)}。")
        if pc_maps.shape[1] != self.num_components:
            raise ValueError(f"PC 通道数不一致：期望 {self.num_components}，实际 {pc_maps.shape[1]}。")
        outs = []
        for pc_idx, branch in enumerate(self.branches):
            outs.append(branch(pc_maps[:, pc_idx : pc_idx + 1]))
        return torch.cat(outs, dim=1)


PCScaleStem = PrincipalComponentAdaptiveScaleEmbedding
PCASE = PrincipalComponentAdaptiveScaleEmbedding


def ceil_to_multiple(value: float, multiple: int) -> int:
    """将数值向上取整到指定倍数。

    输入:
        value: 待取整数值。
        multiple: 对齐倍数；小于等于 1 时退化为普通 ceil。"""
    multiple = int(multiple)
    if multiple <= 1:
        return int(math.ceil(float(value)))
    return int(math.ceil(float(value) / float(multiple)) * multiple)


def derive_token_dim_from_patch_capacity(
    pcase_channels: int,
    patch_size: int,
    token_compression_ratio: float,
    token_dim_min: int = 96,
    token_dim_round_multiple: int = 16,
) -> int:
    """根据 PCASE source patch 的标量容量自适应推导 token 宽度。
    Derive token width from the scalar capacity of one PCASE source patch.

    Formula:
        source_flat_dim = patch_size * patch_size * pcase_channels
        token_dim = ceil_to_multiple(source_flat_dim / token_compression_ratio, token_dim_round_multiple)
        token_dim = max(token_dim, token_dim_min)"""
    pcase_channels = int(pcase_channels)
    patch_size = int(patch_size)
    token_dim_min = int(token_dim_min)
    token_dim_round_multiple = int(token_dim_round_multiple)
    token_compression_ratio = float(token_compression_ratio)
    if pcase_channels <= 0:
        raise ValueError(f"pcase_channels 必须为正整数，当前为 {pcase_channels}。")
    if patch_size <= 0:
        raise ValueError(f"patch_size 必须为正整数，当前为 {patch_size}。")
    if token_compression_ratio <= 0:
        raise ValueError(f"token_compression_ratio 必须为正数，当前为 {token_compression_ratio}。")
    if token_dim_min <= 0:
        raise ValueError(f"token_dim_min 必须为正整数，当前为 {token_dim_min}。")
    if token_dim_round_multiple <= 0:
        raise ValueError(f"token_dim_round_multiple 必须为正整数，当前为 {token_dim_round_multiple}。")
    source_flat_dim = int(patch_size * patch_size * pcase_channels)
    raw_token_dim = float(source_flat_dim) / float(token_compression_ratio)
    rounded_token_dim = ceil_to_multiple(raw_token_dim, token_dim_round_multiple)
    return int(max(token_dim_min, rounded_token_dim))


def summarize_token_dim_derivation(
    pcase_channels: int, patch_size: int, token_dim: int, token_compression_ratio: float
) -> Dict[str, Union[int, float]]:
    """记录 token 宽度自适应推导的中间量。

    输入:
        pcase_channels: PCASE source map 通道数。
        patch_size: LD Encoder 的局部块尺寸。
        token_dim: 最终解析得到的 token 宽度。
        token_compression_ratio: 目标压缩倍率。
    输出:
        可写入 manifest 的推导摘要字典。"""
    source_flat_dim = int(int(patch_size) * int(patch_size) * int(pcase_channels))
    token_dim = int(token_dim)
    return {
        "pcase_channels": int(pcase_channels),
        "patch_size": int(patch_size),
        "source_flat_dim": int(source_flat_dim),
        "target_token_compression_ratio": float(token_compression_ratio),
        "raw_token_dim_before_round": float(source_flat_dim) / float(token_compression_ratio),
        "resolved_token_dim": int(token_dim),
        "realized_token_compression_ratio": float(source_flat_dim) / float(token_dim),
    }


def split_to_nonoverlap_patches(x: torch.Tensor, patch_size: int = 8) -> Tuple[torch.Tensor, int, int]:
    """Split [B, C, H, W] into [B×Gh×Gw, C, patch_size, patch_size]."""
    if x.dim() != 4:
        raise ValueError(f"x 必须为 [B, C, H, W]，当前 shape={tuple(x.shape)}。")
    b, c, h, w = x.shape
    if h % patch_size != 0 or w % patch_size != 0:
        raise ValueError(f"H/W 必须能被 patch_size={patch_size} 整除，当前 H={h}, W={w}。")
    gh, gw = (h // patch_size, w // patch_size)
    x = x.view(b, c, gh, patch_size, gw, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
    return (x.view(b * gh * gw, c, patch_size, patch_size), gh, gw)


def restore_patch_tokens_to_grid(
    tokens: torch.Tensor, batch_size: int, gh: int, gw: int
) -> torch.Tensor:
    """Restore [B×Gh×Gw, D] to [B, D, Gh, Gw]."""
    d = tokens.shape[1]
    grid = tokens.view(batch_size, gh, gw, d)
    return grid.permute(0, 3, 1, 2).contiguous()


class SimpleTokenSelfAttention(nn.Module):
    """低秩 token self-attention。
    Low-rank token self-attention.

    Input / output:
        [B, N, C]"""

    def __init__(
        self, dim: int, attn_dim: Optional[int] = None, num_heads: int = 2, dropout: float = 0.0
    ):
        """初始化低秩 self-attention。

        输入:
            dim: 输入 token 宽度。
            attn_dim: QKV 内部注意力宽度；None 时按 dim 自动压缩。
            num_heads: 注意力头数，会自动调整到能整除 attn_dim。
            dropout: 注意力权重 dropout。"""
        super().__init__()
        self.dim = int(dim)
        if attn_dim is None:
            attn_dim = min(64, max(16, self.dim // 2))
        attn_dim = int(attn_dim)
        num_heads = int(num_heads)
        if attn_dim < num_heads:
            num_heads = 1
        while num_heads > 1 and attn_dim % num_heads != 0:
            num_heads -= 1
        self.attn_dim = attn_dim
        self.num_heads = num_heads
        self.head_dim = self.attn_dim // self.num_heads
        self.scale = self.head_dim ** (-0.5)
        self.qkv = nn.Linear(self.dim, self.attn_dim * 3, bias=False)
        self.proj = nn.Linear(self.attn_dim, self.dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """对同一局部块或同一网格内的 token 执行 self-attention。

        输入:
            tokens: [B, N, C]。
        输出:
            [B, N, C]。"""
        b, n, _ = tokens.shape
        qkv = self.qkv(tokens)
        qkv = qkv.view(b, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = (qkv[0], qkv[1], qkv[2])
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(b, n, self.attn_dim)
        return self.proj(out)


class GatedConvFFN(nn.Module):
    """使用带门控的卷积前馈层处理局部特征。 / Gated convolutional feed-forward block."""

    def __init__(self, dim: int, ffn_ratio: float = 1.5):
        """初始化门控卷积前馈网络。

        输入:
            dim: 输入输出通道。
            ffn_ratio: 隐藏通道相对 dim 的倍率。"""
        super().__init__()
        dim = int(dim)
        hidden = max(dim, int(round(dim * float(ffn_ratio))))
        self.expand = nn.Conv2d(dim, hidden * 2, kernel_size=1, bias=False)
        self.dw = nn.Conv2d(
            hidden * 2, hidden * 2, kernel_size=3, padding=1, groups=hidden * 2, bias=False
        )
        self.bn = make_channel_safe_norm2d(hidden * 2)
        self.project = nn.Conv2d(hidden, dim, kernel_size=1, bias=False)
        self.project_bn = make_channel_safe_norm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行空间卷积增强和门控特征选择。

        输入:
            x: [B, C, H, W]。
        输出:
            与 x 同形状的残差分支输出。"""
        x = self.bn(self.dw(self.expand(x)))
        a, gate = torch.chunk(x, 2, dim=1)
        x = a * torch.sigmoid(gate)
        return self.project_bn(self.project(x))


class LDEncoder(nn.Module):
    """LD Encoder: Local-Dynamic Encoder.

    输入一个 8×8 局部块，输出一个 block token。
    Encode one local 8×8 block into one token."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        attn_dim: Optional[int] = 64,
        num_heads: int = 2,
        ffn_ratio: float = 1.5,
        dropout: float = 0.0,
    ):
        """初始化单个局部块 LD Encoder。

        输入:
            in_dim: 局部块输入通道。
            out_dim: 输出 token 宽度。
            attn_dim / num_heads: 块内 self-attention 配置。
            ffn_ratio / dropout: 前馈网络和注意力 dropout 配置。"""
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
        )
        self.pos_dw = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
        )
        self.norm1 = nn.LayerNorm(out_dim)
        self.attn = SimpleTokenSelfAttention(
            out_dim, attn_dim=attn_dim, num_heads=num_heads, dropout=dropout
        )
        self.ffn = GatedConvFFN(out_dim, ffn_ratio=ffn_ratio)
        self.pool_score = nn.Linear(out_dim, 1)

    def forward(self, patch: torch.Tensor) -> torch.Tensor:
        """将一个局部 patch 编码成一个 token。

        输入:
            patch: [B_patch, C, patch_size, patch_size]。
        输出:
            [B_patch, out_dim]。"""
        x = self.input_proj(patch)
        x = x + self.pos_dw(x)
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        tokens = tokens + self.attn(self.norm1(tokens))
        x = tokens.transpose(1, 2).contiguous().view(b, c, h, w)
        x = x + self.ffn(x)
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        score = torch.softmax(self.pool_score(tokens), dim=1)
        return torch.sum(tokens * score, dim=1)


class PatchGridLDEncoder(nn.Module):
    """Source map -> 8×8 patches -> shared LD Encoder -> token grid."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        patch_size: int = 8,
        attn_dim: Optional[int] = 64,
        num_heads: int = 2,
        ffn_ratio: float = 1.5,
        dropout: float = 0.0,
    ):
        """初始化 source map 到 token grid 的共享 LD 编码器。

        输入:
            in_dim: PCASE source map 通道。
            out_dim: 每个 patch token 宽度。
            patch_size: 非重叠局部块尺寸。"""
        super().__init__()
        self.patch_size = int(patch_size)
        self.encoder = LDEncoder(
            in_dim=in_dim,
            out_dim=out_dim,
            attn_dim=attn_dim,
            num_heads=num_heads,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
        )

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        """将 source map 切成非重叠 patch 并恢复为 token grid。

        输入:
            source: [B, C, H, W]，H/W 必须能被 patch_size 整除。
        输出:
            [B, out_dim, H/patch_size, W/patch_size]。"""
        b = source.shape[0]
        patches, gh, gw = split_to_nonoverlap_patches(source, patch_size=self.patch_size)
        tokens = self.encoder(patches)
        return restore_patch_tokens_to_grid(tokens, batch_size=b, gh=gh, gw=gw)


class FusionBlock(nn.Module):
    """对已对齐特征进行通道混合。 / Channel mixing after spatial alignment."""

    def __init__(self, in_dim: int, out_dim: int):
        """初始化高低频融合卷积块。

        输入:
            in_dim: 拼接后的输入通道。
            out_dim: 融合后的输出通道。"""
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False),
            make_channel_safe_norm2d(out_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim, bias=False),
            make_channel_safe_norm2d(out_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, kernel_size=1, bias=False),
            make_channel_safe_norm2d(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行局部卷积融合。"""
        return self.net(x)


class CrossPatchEncoder(nn.Module):
    """深度卷积位置编码、低秩注意力和门控前馈。 / Cross-patch encoding on the coarser grid."""

    def __init__(
        self,
        dim: int,
        attn_dim: Optional[int] = 64,
        num_heads: int = 2,
        ffn_ratio: float = 1.5,
        dropout: float = 0.0,
    ):
        """初始化跨 patch 位置交互编码器。

        输入:
            dim: 输入输出 token 通道。
            attn_dim / num_heads: 位置 token attention 配置。
            ffn_ratio / dropout: 卷积 FFN 和 dropout 配置。"""
        super().__init__()
        self.dim = int(dim)
        self.pos_dw = nn.Sequential(
            nn.Conv2d(self.dim, self.dim, kernel_size=3, padding=1, groups=self.dim, bias=False),
            make_channel_safe_norm2d(self.dim),
            nn.SiLU(inplace=True),
        )
        self.norm1 = nn.LayerNorm(self.dim)
        self.attn = SimpleTokenSelfAttention(
            self.dim, attn_dim=attn_dim, num_heads=num_heads, dropout=dropout
        )
        self.ffn = GatedConvFFN(self.dim, ffn_ratio=ffn_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """在 [H, W] 网格上执行位置交互和卷积前馈增强。

        输入:
            x: [B, C, H, W]。
        输出:
            [B, C, H, W]。"""
        x = x + self.pos_dw(x)
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        tokens = tokens + self.attn(self.norm1(tokens))
        x = tokens.transpose(1, 2).contiguous().view(b, c, h, w)
        x = x + self.ffn(x)
        return x


class HighFrequencySummaryAggregation(nn.Module):
    """HFSA:
    High-Frequency Summary Aggregation.

    H1 8×8 -> H2 4×4 -> H3 2×2 的单向高频摘要聚合。"""

    def __init__(
        self,
        d1: int,
        d2: int,
        d3: int,
        dh2: int,
        dhf: int,
        cpe_attn_dim: Optional[int] = 64,
        cpe_heads: int = 2,
        cpe_ffn_ratio: float = 1.5,
        dropout: float = 0.0,
    ):
        """初始化高频摘要聚合模块。

        输入:
            d1/d2/d3: high1/high2/high3 token 宽度。
            dh2: H1 汇入 H2 后的中间摘要宽度。
            dhf: H2 汇入 H3 后的高频摘要宽度。
            cpe_*: 跨 patch 编码器配置。"""
        super().__init__()
        self.h1_to_h2 = nn.PixelUnshuffle(downscale_factor=2)
        self.fuse_h1_h2 = FusionBlock(4 * d1 + d2, dh2)
        self.cpe_hf2 = CrossPatchEncoder(dh2, cpe_attn_dim, cpe_heads, cpe_ffn_ratio, dropout)
        self.hf2_to_h3 = nn.PixelUnshuffle(downscale_factor=2)
        self.fuse_hf2_h3 = FusionBlock(4 * dh2 + d3, dhf)
        self.cpe_hf = CrossPatchEncoder(dhf, cpe_attn_dim, cpe_heads, cpe_ffn_ratio, dropout)

    def forward(
        self, h1: torch.Tensor, h2: torch.Tensor, h3: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """按 H1 -> H2 -> H3 的父子路径聚合高频 token。

        输入:
            h1: [B, d1, 8, 8]。
            h2: [B, d2, 4, 4]。
            h3: [B, d3, 2, 2]。
        输出:
            hf_summary: [B, dhf, 2, 2]。
            aux: 中间高频摘要，供调试和可视化使用。"""
        h1_parent = self.h1_to_h2(h1)
        hf2 = self.fuse_h1_h2(torch.cat([h1_parent, h2], dim=1))
        hf2 = self.cpe_hf2(hf2)
        hf2_parent = self.hf2_to_h3(hf2)
        hf_summary = self.fuse_hf2_h3(torch.cat([hf2_parent, h3], dim=1))
        hf_summary = self.cpe_hf(hf_summary)
        aux = {"h1_parent": h1_parent, "hf2": hf2, "hf2_parent": hf2_parent, "hf_summary": hf_summary}
        return (hf_summary, aux)


class StructureAwareHighFrequencyAggregation(nn.Module):
    """结构消融高频摘要聚合模块。
    Structure-aware high-frequency aggregation for ablation variants.

    逻辑 / Logic:
    1. Full 沿用 high1 -> high2 -> high3 的完整父子聚合；
    2. H2H3Low 从 high2 -> high3 开始聚合；
    3. H3Low 直接把 high3 token 作为高频摘要；
    4. LowOnly 不实例化本模块，图像分支直接使用 low token。"""

    def __init__(
        self,
        active_high_bands: Sequence[str],
        d1: int,
        d2: int,
        d3: int,
        dh2: int,
        dhf: int,
        cpe_attn_dim: Optional[int] = 64,
        cpe_heads: int = 2,
        cpe_ffn_ratio: float = 1.5,
        dropout: float = 0.0,
    ):
        """初始化按结构裁剪后的高频聚合路径。

        输入:
            active_high_bands: 当前启用的高频层，例如 high2/high3。
            d1/d2/d3/dh2/dhf: 对应频层和摘要 token 宽度。"""
        super().__init__()
        self.active_high_bands = tuple(active_high_bands)
        if self.active_high_bands == ("high1", "high2", "high3"):
            self.mode = "high1_high2_high3"
            self.full_hfsa = HighFrequencySummaryAggregation(
                d1=d1,
                d2=d2,
                d3=d3,
                dh2=dh2,
                dhf=dhf,
                cpe_attn_dim=cpe_attn_dim,
                cpe_heads=cpe_heads,
                cpe_ffn_ratio=cpe_ffn_ratio,
                dropout=dropout,
            )
        elif self.active_high_bands == ("high2", "high3"):
            self.mode = "high2_high3"
            self.h2_to_h3 = nn.PixelUnshuffle(downscale_factor=2)
            self.fuse_h2_h3 = FusionBlock(4 * d2 + d3, dhf)
            self.cpe_hf = CrossPatchEncoder(dhf, cpe_attn_dim, cpe_heads, cpe_ffn_ratio, dropout)
        elif self.active_high_bands == ("high3",):
            self.mode = "high3_only"
            self.h3_project = (
                nn.Identity() if int(d3) == int(dhf) else nn.Conv2d(int(d3), int(dhf), kernel_size=1)
            )
        else:
            raise ValueError(f"不支持的高频结构组合: {self.active_high_bands}。")

    def forward(
        self, h1: Optional[torch.Tensor], h2: Optional[torch.Tensor], h3: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """按启用结构生成 2x2 高频摘要。"""
        if self.mode == "high1_high2_high3":
            if h1 is None or h2 is None or h3 is None:
                raise ValueError("Full 高频聚合需要 high1/high2/high3 token。")
            return self.full_hfsa(h1, h2, h3)
        if self.mode == "high2_high3":
            if h2 is None or h3 is None:
                raise ValueError("H2H3Low 高频聚合需要 high2/high3 token。")
            h2_parent = self.h2_to_h3(h2)
            hf_summary = self.fuse_h2_h3(torch.cat([h2_parent, h3], dim=1))
            hf_summary = self.cpe_hf(hf_summary)
            return (hf_summary, {"h2_parent": h2_parent, "hf_summary": hf_summary})
        if self.mode == "high3_only":
            if h3 is None:
                raise ValueError("H3Low 高频聚合需要 high3 token。")
            hf_summary = self.h3_project(h3)
            return (hf_summary, {"hf_summary": hf_summary})
        raise RuntimeError(f"未知高频聚合模式: {self.mode}。")


class HighToLowAlignedFusion(nn.Module):
    """高频摘要折叠到低频尺度，再与低频特征拼接、混合和编码。
    Fold the 2×2 high-frequency grid before fusion with the Low token (Eq. 19)."""

    def __init__(
        self,
        dhf: int,
        dlow: int,
        dimg: int,
        cpe_attn_dim: Optional[int] = 64,
        cpe_heads: int = 2,
        cpe_ffn_ratio: float = 1.5,
        dropout: float = 0.0,
    ):
        """初始化高频到低频的 1x1 对齐融合模块。

        输入:
            dhf: 高频摘要通道。
            dlow: low token 通道。
            dimg: 最终图像 token 通道。
            cpe_*: 最终 CrossPatchEncoder 配置。"""
        super().__init__()
        self.hf_to_low = nn.PixelUnshuffle(downscale_factor=2)
        self.fuse = FusionBlock(4 * dhf + dlow, dimg)
        self.final_cpe = CrossPatchEncoder(dimg, cpe_attn_dim, cpe_heads, cpe_ffn_ratio, dropout)

    def forward(self, hf_summary: torch.Tensor, low_token: torch.Tensor) -> torch.Tensor:
        """将 2x2 高频摘要折叠到 1x1，并与 low token 融合。

        输入:
            hf_summary: [B, Dhf, 2, 2]。
            low_token: [B, Dlow, 1, 1]。
        输出:
            [B, Dimg, 1, 1] 图像融合 token。"""
        if hf_summary.shape[-2:] != (2, 2):
            raise ValueError(f"HF summary 应为 2×2，当前为 {tuple(hf_summary.shape[-2:])}。")
        if low_token.shape[-2:] != (1, 1):
            raise ValueError(f"low token 应为 1×1，当前为 {tuple(low_token.shape[-2:])}。")
        hf_parent = self.hf_to_low(hf_summary)
        x = torch.cat([hf_parent, low_token], dim=1)
        x = self.fuse(x)
        x = self.final_cpe(x)
        return x


class PCHFNetImageBranch(nn.Module):
    """MFPC-HFNet 图像分支。
    Image branch of MFPC-HFNet."""

    def __init__(
        self,
        pca_priors: Dict,
        freeze_pca: bool = True,
        expected_image_hw: Optional[Tuple[int, int]] = (1024, 1024),
        allocation_source: str = "eigvals",
        patch_size: int = 8,
        token_compression_ratio: float = 8.0,
        token_dim_min: int = 96,
        token_dim_round_multiple: int = 16,
        d1: Optional[int] = None,
        d2: Optional[int] = None,
        d3: Optional[int] = None,
        dh2: Optional[int] = None,
        dhf: Optional[int] = None,
        dlow: Optional[int] = None,
        dimg: Optional[int] = None,
        image_embed_dim: int = 24,
        ld_attn_dim: Optional[int] = 64,
        ld_heads: int = 2,
        cpe_attn_dim: Optional[int] = 64,
        cpe_heads: int = 2,
        ffn_ratio: float = 1.5,
        dropout: float = 0.0,
        structure: Optional[Union[str, Sequence[str]]] = "high1+high2+high3+low",
    ):
        """初始化 MFPC-HFNet 图像分支完整拓扑。

        输入:
            freeze_pca: 是否冻结固定 PCA 投影。
            expected_image_hw: 期望图像尺寸；None 时不检查。
            allocation_source: 固定容量下各主成分的通道分配规则。
            patch_size / token_compression_ratio / token_dim_*: LD token 宽度自适应控制。
            d1/d2/d3/dh2/dhf/dlow/dimg: 可选显式覆盖的 token 宽度。
            image_embed_dim: 图像分支最终嵌入维度。
            ld_* / cpe_* / ffn_ratio / dropout: LD Encoder 和跨 patch 编码器配置。
            structure: 菜单传入的结构消融标签，控制启用 high1/high2/high3/low 中哪些频层。

        输出:
            构造完成后，forward(image) 输出 [B, image_embed_dim]。"""
        super().__init__()
        self.expected_image_hw = expected_image_hw
        self.patch_size = int(patch_size)
        self.token_compression_ratio = float(token_compression_ratio)
        self.token_dim_min = int(token_dim_min)
        self.token_dim_round_multiple = int(token_dim_round_multiple)
        self.structure_bands = normalize_mfpchf_structure(structure)
        self.active_high_bands = tuple((band for band in self.structure_bands if band != "low"))
        self.has_high_frequency = bool(self.active_high_bands)
        if self.token_compression_ratio <= 0:
            raise ValueError(f"token_compression_ratio 必须为正数，当前为 {token_compression_ratio}。")
        if self.token_dim_min <= 0:
            raise ValueError(f"token_dim_min 必须为正整数，当前为 {token_dim_min}。")
        if self.token_dim_round_multiple <= 0:
            raise ValueError(
                f"token_dim_round_multiple 必须为正整数，当前为 {token_dim_round_multiple}。"
            )
        pca_priors = _normalize_prior_root(pca_priors)
        self._validate_priors(pca_priors)
        self.high1_prior = (
            BandPriorProjection(pca_priors["high1"], "high1", freeze_pca=freeze_pca)
            if "high1" in self.structure_bands
            else None
        )
        self.high2_prior = (
            BandPriorProjection(pca_priors["high2"], "high2", freeze_pca=freeze_pca)
            if "high2" in self.structure_bands
            else None
        )
        self.high3_prior = (
            BandPriorProjection(pca_priors["high3"], "high3", freeze_pca=freeze_pca)
            if "high3" in self.structure_bands
            else None
        )
        self.low_prior = BandPriorProjection(pca_priors["low"], "low", freeze_pca=freeze_pca)
        self.high1_pcase = None
        if self.high1_prior is not None:
            self.high1_pcase = PrincipalComponentAdaptiveScaleEmbedding(
                self.high1_prior.num_components,
                self.high1_prior.eigvals,
                input_size=1024,
                target_size=64,
                min_dim=1,
                allocation_source=allocation_source,
                explained_variance_ratio=self.high1_prior.explained_variance_ratio,
                prior_feature_vector_ratio=self.high1_prior.effective_feature_vector_ratio,
            )
        self.high2_pcase = None
        if self.high2_prior is not None:
            self.high2_pcase = PrincipalComponentAdaptiveScaleEmbedding(
                self.high2_prior.num_components,
                self.high2_prior.eigvals,
                input_size=512,
                target_size=32,
                min_dim=1,
                allocation_source=allocation_source,
                explained_variance_ratio=self.high2_prior.explained_variance_ratio,
                prior_feature_vector_ratio=self.high2_prior.effective_feature_vector_ratio,
            )
        self.high3_pcase = None
        if self.high3_prior is not None:
            self.high3_pcase = PrincipalComponentAdaptiveScaleEmbedding(
                self.high3_prior.num_components,
                self.high3_prior.eigvals,
                input_size=256,
                target_size=16,
                min_dim=1,
                allocation_source=allocation_source,
                explained_variance_ratio=self.high3_prior.explained_variance_ratio,
                prior_feature_vector_ratio=self.high3_prior.effective_feature_vector_ratio,
            )
        self.low_pcase = PrincipalComponentAdaptiveScaleEmbedding(
            self.low_prior.num_components,
            self.low_prior.eigvals,
            input_size=128,
            target_size=8,
            min_dim=1,
            allocation_source=allocation_source,
            explained_variance_ratio=self.low_prior.explained_variance_ratio,
            prior_feature_vector_ratio=1.0,
            capacity_mode="conv_like_channel_doubling",
        )
        self.low_pcase.feature_vector_ratio_source = "fixed_low_no_vector_screening"
        derived_d1 = (
            None
            if self.high1_pcase is None
            else derive_token_dim_from_patch_capacity(
                self.high1_pcase.total_out_channels,
                self.patch_size,
                self.token_compression_ratio,
                self.token_dim_min,
                self.token_dim_round_multiple,
            )
        )
        derived_d2 = (
            None
            if self.high2_pcase is None
            else derive_token_dim_from_patch_capacity(
                self.high2_pcase.total_out_channels,
                self.patch_size,
                self.token_compression_ratio,
                self.token_dim_min,
                self.token_dim_round_multiple,
            )
        )
        derived_d3 = (
            None
            if self.high3_pcase is None
            else derive_token_dim_from_patch_capacity(
                self.high3_pcase.total_out_channels,
                self.patch_size,
                self.token_compression_ratio,
                self.token_dim_min,
                self.token_dim_round_multiple,
            )
        )
        derived_dlow = derive_token_dim_from_patch_capacity(
            self.low_pcase.total_out_channels,
            self.patch_size,
            self.token_compression_ratio,
            self.token_dim_min,
            self.token_dim_round_multiple,
        )
        self.d1 = int(derived_d1 if d1 is None else d1) if derived_d1 is not None else 0
        self.d2 = int(derived_d2 if d2 is None else d2) if derived_d2 is not None else 0
        self.d3 = int(derived_d3 if d3 is None else d3) if derived_d3 is not None else 0
        self.dlow = int(derived_dlow if dlow is None else dlow)
        self.dh2 = int(self.d2 if dh2 is None else dh2)
        self.dhf = int(self.d3 if dhf is None else dhf)
        self.dimg = int(self.dlow if dimg is None else dimg)
        self.token_dim_derivation = {
            "h1": {"enabled": False, "status": "not_instantiated_in_this_ablation_mode"}
            if self.high1_pcase is None
            else summarize_token_dim_derivation(
                self.high1_pcase.total_out_channels,
                self.patch_size,
                self.d1,
                self.token_compression_ratio,
            ),
            "h2": {"enabled": False, "status": "not_instantiated_in_this_ablation_mode"}
            if self.high2_pcase is None
            else summarize_token_dim_derivation(
                self.high2_pcase.total_out_channels,
                self.patch_size,
                self.d2,
                self.token_compression_ratio,
            ),
            "h3": {"enabled": False, "status": "not_instantiated_in_this_ablation_mode"}
            if self.high3_pcase is None
            else summarize_token_dim_derivation(
                self.high3_pcase.total_out_channels,
                self.patch_size,
                self.d3,
                self.token_compression_ratio,
            ),
            "low": summarize_token_dim_derivation(
                self.low_pcase.total_out_channels,
                self.patch_size,
                self.dlow,
                self.token_compression_ratio,
            ),
        }
        self.token_dim_override_flags = {
            "d1": d1 is not None,
            "d2": d2 is not None,
            "d3": d3 is not None,
            "dh2": dh2 is not None,
            "dhf": dhf is not None,
            "dlow": dlow is not None,
            "dimg": dimg is not None,
        }
        self.h1_encoder = None
        if self.high1_pcase is not None:
            self.h1_encoder = PatchGridLDEncoder(
                self.high1_pcase.total_out_channels,
                self.d1,
                patch_size=patch_size,
                attn_dim=ld_attn_dim,
                num_heads=ld_heads,
                ffn_ratio=ffn_ratio,
                dropout=0.05,
            )
        self.h2_encoder = None
        if self.high2_pcase is not None:
            self.h2_encoder = PatchGridLDEncoder(
                self.high2_pcase.total_out_channels,
                self.d2,
                patch_size=patch_size,
                attn_dim=ld_attn_dim,
                num_heads=ld_heads,
                ffn_ratio=ffn_ratio,
                dropout=0.025,
            )
        self.h3_encoder = None
        if self.high3_pcase is not None:
            self.h3_encoder = PatchGridLDEncoder(
                self.high3_pcase.total_out_channels,
                self.d3,
                patch_size=patch_size,
                attn_dim=ld_attn_dim,
                num_heads=ld_heads,
                ffn_ratio=ffn_ratio,
                dropout=0.0125,
            )
        self.low_encoder = PatchGridLDEncoder(
            self.low_pcase.total_out_channels,
            self.dlow,
            patch_size=patch_size,
            attn_dim=ld_attn_dim,
            num_heads=ld_heads,
            ffn_ratio=ffn_ratio,
            dropout=0.0,
        )
        self.hfsa = None
        self.hlaf = None
        if self.has_high_frequency:
            self.hfsa = StructureAwareHighFrequencyAggregation(
                active_high_bands=self.active_high_bands,
                d1=self.d1,
                d2=self.d2,
                d3=self.d3,
                dh2=self.dh2,
                dhf=self.dhf,
                cpe_attn_dim=cpe_attn_dim,
                cpe_heads=cpe_heads,
                cpe_ffn_ratio=ffn_ratio,
                dropout=0.0,
            )
            self.hlaf = HighToLowAlignedFusion(
                dhf=self.dhf,
                dlow=self.dlow,
                dimg=self.dimg,
                cpe_attn_dim=cpe_attn_dim,
                cpe_heads=cpe_heads,
                cpe_ffn_ratio=ffn_ratio,
                dropout=0.0,
            )
            self.low_only_project = nn.Identity()
        else:
            self.low_only_project = (
                nn.Identity()
                if self.dimg == self.dlow
                else nn.Conv2d(self.dlow, self.dimg, kernel_size=1)
            )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        hidden = max(image_embed_dim * 2, image_embed_dim)
        self.image_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.dimg, hidden),
            nn.ReLU(inplace=True),
            nn.LayerNorm(hidden),
            nn.Dropout(0.0),
            nn.Linear(hidden, image_embed_dim),
            nn.ReLU(inplace=True),
        )

    def _validate_priors(self, pca_priors: Dict):
        """检查先验字典是否包含当前结构启用的频层。
        Require a fitted prior for every active band. Full models still need all four."""
        missing = [band for band in self.structure_bands if band not in pca_priors]
        if missing:
            raise KeyError(f"pca_priors 缺少频层: {missing}")

    def _check_image_size(self, image: torch.Tensor):
        """校验输入图像空间尺寸是否符合当前菜单/模型预期。

        输入:
            image: [B, 8, H, W]。"""
        if self.expected_image_hw is None:
            return
        expected_h, expected_w = (int(self.expected_image_hw[0]), int(self.expected_image_hw[1]))
        cur_h, cur_w = (int(image.shape[-2]), int(image.shape[-1]))
        if (cur_h, cur_w) != (expected_h, expected_w):
            raise ValueError(
                f"MFPC-HFNet 期望图像尺寸 {(expected_h, expected_w)}，实际 {(cur_h, cur_w)}。"
            )

    def forward(
        self, image: torch.Tensor, return_aux: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """执行图像分支前向传播。

        输入:
            image: [B, 8, H, W]。
            return_aux: True 时额外返回 PCA、PCASE、token grid 和融合中间量。
        输出:
            return_aux=False: [B, image_embed_dim]。
            return_aux=True: (image embedding, aux dict)。"""
        self._check_image_size(image)
        pyramid = build_structure_laplacian_pyramid(image, self.structure_bands)
        high1_pc = self.high1_prior(pyramid["high1"]) if self.high1_prior is not None else None
        high2_pc = self.high2_prior(pyramid["high2"]) if self.high2_prior is not None else None
        high3_pc = self.high3_prior(pyramid["high3"]) if self.high3_prior is not None else None
        low_pc = self.low_prior(pyramid["low"])
        f1 = self.high1_pcase(high1_pc) if self.high1_pcase is not None else None
        f2 = self.high2_pcase(high2_pc) if self.high2_pcase is not None else None
        f3 = self.high3_pcase(high3_pc) if self.high3_pcase is not None else None
        low_source = self.low_pcase(low_pc)
        h1 = self.h1_encoder(f1) if self.h1_encoder is not None else None
        h2 = self.h2_encoder(f2) if self.h2_encoder is not None else None
        h3 = self.h3_encoder(f3) if self.h3_encoder is not None else None
        low_token = self.low_encoder(low_source)
        hfsa_aux: Dict[str, torch.Tensor] = {}
        hf_summary = None
        if self.has_high_frequency:
            hf_summary, hfsa_aux = self.hfsa(h1, h2, h3)
            enhanced_tokens = self.hlaf(hf_summary, low_token)
        else:
            enhanced_tokens = self.low_only_project(low_token)
        img_feat = self.image_head(self.global_pool(enhanced_tokens))
        if not return_aux:
            return img_feat
        aux = {
            "low_pc": low_pc,
            "low_source": low_source,
            "low_token": low_token,
            "enhanced_tokens": enhanced_tokens,
        }
        if high1_pc is not None:
            aux["high1_pc"] = high1_pc
            aux["f1_source"] = f1
            aux["h1_grid"] = h1
        if high2_pc is not None:
            aux["high2_pc"] = high2_pc
            aux["f2_source"] = f2
            aux["h2_grid"] = h2
        if high3_pc is not None:
            aux["high3_pc"] = high3_pc
            aux["f3_source"] = f3
            aux["h3_grid"] = h3
        if hf_summary is not None:
            aux["hf_summary"] = hf_summary
        aux.update(hfsa_aux)
        return (img_feat, aux)


class VisNIRBranch(nn.Module):
    """高光谱分支，输入 [B, 681]。"""

    def __init__(self, in_dim: int = 681, embed_dim: int = 32):
        """初始化 Vis–NIR 数值分支。

        输入:
            in_dim: Vis–NIR 输入维度，默认 681。
            embed_dim: 输出嵌入维度。"""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.LayerNorm(128),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.LayerNorm(64),
            nn.Linear(64, embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """将 Vis–NIR 特征映射为低维嵌入。"""
        return self.net(x)


class SWIRBranch(nn.Module):
    """SWIR 低维特征分支，输入 [B, 5]。"""

    def __init__(self, in_dim: int = 5, embed_dim: int = 16):
        """初始化 SWIR 数值分支。

        输入:
            in_dim: SWIR 输入维度，默认 5。
            embed_dim: 输出嵌入维度。"""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.ReLU(inplace=True),
            nn.LayerNorm(16),
            nn.Linear(16, embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """将 SWIR 特征映射为低维嵌入。"""
        return self.net(x)


VALID_ACTIVE_INPUTS = ("image", "hyper", "nir")


def normalize_active_inputs(active_inputs: Optional[Sequence[str]]) -> Tuple[str, ...]:
    """规范化输入端消融启用分支。

    物理/工程意义：
    - 菜单中的 active_inputs 是本次训练模型的输入组成；
    - 该函数只负责清洗和校验，不自行增删菜单没有声明的输入源；"""
    if active_inputs is None:
        return VALID_ACTIVE_INPUTS
    normalized: List[str] = []
    for item in active_inputs:
        name = str(item).strip().lower()
        if not name:
            continue
        if name not in VALID_ACTIVE_INPUTS:
            raise ValueError(f"active_inputs 仅支持 {VALID_ACTIVE_INPUTS}，当前包含: {item!r}")
        if name not in normalized:
            normalized.append(name)
    if not normalized:
        raise ValueError("active_inputs 至少需要包含一个输入源。")
    return tuple(normalized)


def split_transformer_fusion_optimizer_groups(model: nn.Module) -> list[dict]:
    """单独对高频层级融合和高低频合并使用较低学习率。
    Separate the hierarchy and fusion units for the scaled AdamW group."""
    fusion_keywords = ("image_branch.hfsa.", "image_branch.hlaf.")
    base_params = []
    fusion_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any((keyword in name for keyword in fusion_keywords)):
            fusion_params.append(param)
        else:
            base_params.append(param)
    groups = []
    if base_params:
        groups.append({"name": "base", "lr_role": "default", "params": base_params})
    if fusion_params:
        groups.append(
            {"name": "transformer_fusion", "lr_role": "transformer_fusion", "params": fusion_params}
        )
    return groups


class SOCRegressionModel(nn.Module):
    """三源模型。图像、Vis–NIR、SWIR 以 24、32、16 维特征拼接。
    Three-source regression with a shared late-fusion head."""

    def __init__(
        self,
        feature_dim_hyper: int = 681,
        feature_dim_nir: int = 5,
        output_dim: int = 1,
        pca_priors: Optional[Dict] = None,
        freeze_pca: bool = True,
        expected_image_hw: Optional[Tuple[int, int]] = (1024, 1024),
        allocation_source: str = "eigvals",
        image_embed_dim: int = 24,
        hyper_embed_dim: int = 32,
        nir_embed_dim: int = 16,
        fusion_hidden_dim: int = 48,
        token_compression_ratio: float = 8.0,
        token_dim_min: int = 96,
        token_dim_round_multiple: int = 16,
        d1: Optional[int] = None,
        d2: Optional[int] = None,
        d3: Optional[int] = None,
        dh2: Optional[int] = None,
        dhf: Optional[int] = None,
        dlow: Optional[int] = None,
        dimg: Optional[int] = None,
        ld_attn_dim: Optional[int] = 64,
        ld_heads: int = 2,
        cpe_attn_dim: Optional[int] = 64,
        cpe_heads: int = 2,
        ffn_ratio: float = 1.5,
        dropout: float = 0.0,
        laplacian_levels: int = 3,
        base_channels: Optional[int] = None,
        structure: Optional[Union[str, Sequence[str]]] = "high1+high2+high3+low",
    ):
        super().__init__()
        self.output_dim = int(output_dim)
        if self.output_dim not in (1, 2):
            raise ValueError(f"output_dim 仅支持 1 或 2，当前为 {self.output_dim}。")
        if int(laplacian_levels) != 3:
            raise ValueError("MFPC-HFNet 当前固定使用 laplacian_levels=3。")
        priors = _normalize_prior_root(pca_priors)
        self.image_branch = PCHFNetImageBranch(
            pca_priors=priors,
            freeze_pca=freeze_pca,
            expected_image_hw=expected_image_hw,
            allocation_source=allocation_source,
            d1=d1,
            d2=d2,
            d3=d3,
            dh2=dh2,
            dhf=dhf,
            dlow=dlow,
            dimg=dimg,
            image_embed_dim=image_embed_dim,
            token_compression_ratio=token_compression_ratio,
            token_dim_min=token_dim_min,
            token_dim_round_multiple=token_dim_round_multiple,
            ld_attn_dim=ld_attn_dim,
            ld_heads=ld_heads,
            cpe_attn_dim=cpe_attn_dim,
            cpe_heads=cpe_heads,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
            structure=structure,
        )
        self.hyper_branch = VisNIRBranch(in_dim=feature_dim_hyper, embed_dim=hyper_embed_dim)
        self.nir_branch = SWIRBranch(in_dim=feature_dim_nir, embed_dim=nir_embed_dim)
        fusion_in_dim = int(image_embed_dim) + int(hyper_embed_dim) + int(nir_embed_dim)
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_in_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(fusion_hidden_dim),
            nn.Dropout(0.0),
            nn.Linear(fusion_hidden_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, self.output_dim),
        )

    def get_optimizer_parameter_groups(self) -> list[dict]:
        """返回 MFPC-HFNet 全输入模型的 optimizer 参数分组。"""
        return split_transformer_fusion_optimizer_groups(self)

    def forward(self, hyper: torch.Tensor, nir: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """执行 Full 多模态回归前向传播。

        输入:
            hyper: [B, 681] Vis–NIR 特征。
            nir: [B, 5] SWIR 特征。
            image: [B, 8, H, W] 图像。
        输出:
            单目标 SOC 输出为 [B]，单位为 g/kg。"""
        img_feat = self.image_branch(image, return_aux=False)
        hyper_feat = self.hyper_branch(hyper)
        nir_feat = self.nir_branch(nir)
        fused = torch.cat([img_feat, hyper_feat, nir_feat], dim=1)
        out = self.fusion_head(fused)
        if self.output_dim == 1:
            return out.view(-1)
        return out


class InputAblationSOCRegressionModel(nn.Module):
    """只实例化指定的传感分支。 / Retrain a reduced-input network from scratch (Table 4)."""

    def __init__(
        self,
        active_inputs: Sequence[str],
        feature_dim_hyper: int = 681,
        feature_dim_nir: int = 5,
        output_dim: int = 1,
        pca_priors: Optional[Dict] = None,
        freeze_pca: bool = True,
        expected_image_hw: Optional[Tuple[int, int]] = (1024, 1024),
        allocation_source: str = "eigvals",
        image_embed_dim: int = 24,
        hyper_embed_dim: int = 32,
        nir_embed_dim: int = 16,
        fusion_hidden_dim: int = 48,
        token_compression_ratio: float = 8.0,
        token_dim_min: int = 96,
        token_dim_round_multiple: int = 16,
        d1: Optional[int] = None,
        d2: Optional[int] = None,
        d3: Optional[int] = None,
        dh2: Optional[int] = None,
        dhf: Optional[int] = None,
        dlow: Optional[int] = None,
        dimg: Optional[int] = None,
        ld_attn_dim: Optional[int] = 64,
        ld_heads: int = 2,
        cpe_attn_dim: Optional[int] = 64,
        cpe_heads: int = 2,
        ffn_ratio: float = 1.5,
        dropout: float = 0.0,
        laplacian_levels: int = 3,
        structure: Optional[Union[str, Sequence[str]]] = "high1+high2+high3+low",
    ):
        """初始化输入端消融模型。

        输入:
            其余参数与 SOCRegressionModel 保持同名含义，用于构造启用的分支和融合头。
            structure: 启用 image 分支时使用的 MFPC-HFNet 结构标签。

        关键约束:
            未启用分支不会实例化，因此 checkpoint 中不会出现无效分支参数。"""
        super().__init__()
        self.active_inputs = normalize_active_inputs(active_inputs)
        self.output_dim = int(output_dim)
        if self.output_dim not in (1, 2):
            raise ValueError(f"output_dim 仅支持 1 或 2，当前为 {self.output_dim}。")
        if int(laplacian_levels) != 3:
            raise ValueError("MFPC-HFNet 当前固定使用 laplacian_levels=3。")
        fusion_in_dim = 0
        self.image_branch = None
        self.hyper_branch = None
        self.nir_branch = None
        if "image" in self.active_inputs:
            priors = _normalize_prior_root(pca_priors)
            self.image_branch = PCHFNetImageBranch(
                pca_priors=priors,
                freeze_pca=freeze_pca,
                expected_image_hw=expected_image_hw,
                allocation_source=allocation_source,
                d1=d1,
                d2=d2,
                d3=d3,
                dh2=dh2,
                dhf=dhf,
                dlow=dlow,
                dimg=dimg,
                image_embed_dim=image_embed_dim,
                token_compression_ratio=token_compression_ratio,
                token_dim_min=token_dim_min,
                token_dim_round_multiple=token_dim_round_multiple,
                ld_attn_dim=ld_attn_dim,
                ld_heads=ld_heads,
                cpe_attn_dim=cpe_attn_dim,
                cpe_heads=cpe_heads,
                ffn_ratio=ffn_ratio,
                dropout=dropout,
                structure=structure,
            )
            fusion_in_dim += int(image_embed_dim)
        if "hyper" in self.active_inputs:
            self.hyper_branch = VisNIRBranch(in_dim=feature_dim_hyper, embed_dim=hyper_embed_dim)
            fusion_in_dim += int(hyper_embed_dim)
        if "nir" in self.active_inputs:
            self.nir_branch = SWIRBranch(in_dim=feature_dim_nir, embed_dim=nir_embed_dim)
            fusion_in_dim += int(nir_embed_dim)
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_in_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm(fusion_hidden_dim),
            nn.Dropout(0.0),
            nn.Linear(fusion_hidden_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, self.output_dim),
        )

    def get_optimizer_parameter_groups(self) -> list[dict]:
        """返回输入端消融模型的 optimizer 参数分组。

        说明：若当前输入组合启用了 image 分支，则融合层低 LR 策略仍可复用；无 image 分支时只返回 base 组。"""
        return split_transformer_fusion_optimizer_groups(self)

    def forward(self, hyper: torch.Tensor, nir: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """按 active_inputs 收集启用分支特征并完成回归。

        输入:
            hyper/nir/image: 为保持训练引擎统一接口仍全部保留；未启用分支不会读取对应输入。
        输出:
            单目标 SOC 输出为 [B]，单位为 g/kg。"""
        features: List[torch.Tensor] = []
        if "image" in self.active_inputs:
            if image is None:
                raise ValueError("当前 active_inputs 启用了 image，但 forward 未收到 image。")
            features.append(self.image_branch(image, return_aux=False))
        if "hyper" in self.active_inputs:
            if hyper is None:
                raise ValueError("当前 active_inputs 启用了 hyper，但 forward 未收到 hyper。")
            features.append(self.hyper_branch(hyper))
        if "nir" in self.active_inputs:
            if nir is None:
                raise ValueError("当前 active_inputs 启用了 nir，但 forward 未收到 nir。")
            features.append(self.nir_branch(nir))
        fused = torch.cat(features, dim=1)
        out = self.fusion_head(fused)
        if self.output_dim == 1:
            return out.view(-1)
        return out
