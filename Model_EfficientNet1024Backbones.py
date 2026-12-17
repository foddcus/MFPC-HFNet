"""Custom 1024-pixel MBConv and Fused-MBConv encoders (Appendix B.5).
两种定制主干均从随机参数开始。"""

from __future__ import annotations

import math
from functools import partial
from typing import List, Tuple, Union

from torchvision.models.efficientnet import (
    EfficientNet,
    FusedMBConvConfig,
    MBConvConfig,
)

EFFICIENTNET_V1_ALPHA = 1.2
EFFICIENTNET_V1_BETA = 1.1
EFFICIENTNET_V1_GAMMA = 1.15
EFFICIENTNET_V1_BASE_RESOLUTION = 224
EFFICIENTNET_1024_RESOLUTION = 1024


def get_efficientnet_v1_1024_scaling() -> Tuple[float, float, float]:
    """Calculate EfficientNet V1 compound scaling for 1024 input.

    物理/算法含义：
    - phi 由目标分辨率和基准分辨率决定：1024 = 224 * gamma^phi；
    - width_mult = beta^phi，同步增加每个 stage 的通道宽度；
    - depth_mult = alpha^phi，同步增加每个 stage 的重复层数；
    - 返回值用于 torchvision 的 MBConvConfig，实际通道数仍会按 8 对齐。

    Returns:
        (phi, width_mult, depth_mult)"""
    phi = math.log(EFFICIENTNET_1024_RESOLUTION / EFFICIENTNET_V1_BASE_RESOLUTION) / math.log(
        EFFICIENTNET_V1_GAMMA
    )
    width_mult = EFFICIENTNET_V1_BETA**phi
    depth_mult = EFFICIENTNET_V1_ALPHA**phi
    return (float(phi), float(width_mult), float(depth_mult))


def build_efficientnet_v1_1024(num_classes: int = 1000) -> EfficientNet:
    """Build a custom EfficientNet V1 backbone for 1024x1024 input.

    说明：
    - 该结构不是 torchvision 官方预训练型号，因此不加载预训练权重；
    - 层操作仍保持 EfficientNet-B0 的 MBConv stage 设计，只按论文复合缩放放大深度和宽度；
    - dropout 沿用 B7/B8/L2 一类大模型常用的 0.5，训练脚本外部会替换分类头；
    - 1024 模型保留 EfficientNet 默认 BatchNorm；训练脚本在 micro-batch 很小时冻结
      BatchNorm running statistics，避免小批次反复污染统计量；"""
    _, width_mult, depth_mult = get_efficientnet_v1_1024_scaling()
    bneck_conf = partial(MBConvConfig, width_mult=width_mult, depth_mult=depth_mult)
    inverted_residual_setting = [
        bneck_conf(1, 3, 1, 32, 16, 1),
        bneck_conf(6, 3, 2, 16, 24, 2),
        bneck_conf(6, 5, 2, 24, 40, 2),
        bneck_conf(6, 3, 2, 40, 80, 3),
        bneck_conf(6, 5, 1, 80, 112, 3),
        bneck_conf(6, 5, 2, 112, 192, 4),
        bneck_conf(6, 3, 1, 192, 320, 1),
    ]
    return EfficientNet(
        inverted_residual_setting,
        dropout=0.5,
        stochastic_depth_prob=0.2,
        num_classes=int(num_classes),
        last_channel=None,
    )


EFFICIENTNET_V2_XL_REFERENCE_RESOLUTION = 512
EFFICIENTNET_V2_1024_WIDTH_MULT = 1.0
EFFICIENTNET_V2_1024_DEPTH_MULT_BY_STAGE = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)


def _scaled_channels(channels: int, width_mult: float) -> int:
    """Scale channel width and keep torchvision EfficientNet's 8-channel divisibility."""
    return int(MBConvConfig.adjust_channels(int(channels), float(width_mult)))


def _scaled_layers(num_layers: int, depth_mult: float) -> int:
    """Scale repeat count with ceil, matching EfficientNet depth scaling behavior."""
    return int(math.ceil(int(num_layers) * float(depth_mult)))


def _scaled_fused_conf(
    expand_ratio: float,
    kernel: int,
    stride: int,
    input_channels: int,
    out_channels: int,
    num_layers: int,
    width_mult: float,
    depth_mult: float,
) -> FusedMBConvConfig:
    """Create a scaled Fused-MBConv stage for early EfficientNetV2 layers."""
    return FusedMBConvConfig(
        expand_ratio,
        kernel,
        stride,
        _scaled_channels(input_channels, width_mult),
        _scaled_channels(out_channels, width_mult),
        _scaled_layers(num_layers, depth_mult),
    )


def _scaled_mbconv_conf(
    expand_ratio: float,
    kernel: int,
    stride: int,
    input_channels: int,
    out_channels: int,
    num_layers: int,
    width_mult: float,
    depth_mult: float,
) -> MBConvConfig:
    """Create a scaled MBConv+SE stage for later EfficientNetV2 layers."""
    return MBConvConfig(
        expand_ratio,
        kernel,
        stride,
        _scaled_channels(input_channels, width_mult),
        _scaled_channels(out_channels, width_mult),
        _scaled_layers(num_layers, depth_mult),
    )


def build_efficientnet_v2_1024(num_classes: int = 1000) -> EfficientNet:
    """Build a custom EfficientNetV2 backbone for 1024x1024 input.

    说明：
    - 前三段继续使用 Fused-MBConv，保持 V2 对早期层训练速度的优化；
    - 后四段使用 MBConv+SE，并采用官方 V2-XL 相对 V2-L 更深更宽的非均匀 stage 配置；
    - 该结构是 1024 输入实验用外推模型，不加载 ImageNet 预训练权重；
    - 结构保留 EfficientNet 默认 BatchNorm；训练时由外层冻结 BN running statistics 处理小批次稳定性；"""
    width_mult = float(EFFICIENTNET_V2_1024_WIDTH_MULT)
    depth_mults = EFFICIENTNET_V2_1024_DEPTH_MULT_BY_STAGE
    inverted_residual_setting: List[Union[MBConvConfig, FusedMBConvConfig]] = [
        _scaled_fused_conf(1, 3, 1, 32, 32, 4, width_mult, depth_mults[0]),
        _scaled_fused_conf(4, 3, 2, 32, 64, 8, width_mult, depth_mults[1]),
        _scaled_fused_conf(4, 3, 2, 64, 96, 8, width_mult, depth_mults[2]),
        _scaled_mbconv_conf(4, 3, 2, 96, 192, 16, width_mult, depth_mults[3]),
        _scaled_mbconv_conf(6, 3, 1, 192, 256, 24, width_mult, depth_mults[4]),
        _scaled_mbconv_conf(6, 3, 2, 256, 512, 32, width_mult, depth_mults[5]),
        _scaled_mbconv_conf(6, 3, 1, 512, 640, 8, width_mult, depth_mults[6]),
    ]
    last_channel = _scaled_channels(1280, width_mult)
    return EfficientNet(
        inverted_residual_setting,
        dropout=0.5,
        stochastic_depth_prob=0.2,
        num_classes=int(num_classes),
        last_channel=last_channel,
    )
