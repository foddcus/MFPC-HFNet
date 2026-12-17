"""Three-input comparison models. See Table 5 and Appendix B.5–B.6.
仅改变图像编码器与分辨率。两路光谱特征和回归头与主模型相同。"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from Model_MFPCHFNet import SWIRBranch, VisNIRBranch

BACKBONE_ALIAS = {
    "baseline_resnet50": "resnet50",
    "baseline_resnext101_64x4d": "resnext101_64x4d",
    "baseline_efficientnet_b0": "efficientnet_b0",
    "baseline_efficientnet_b4": "efficientnet_b4",
    "baseline_efficientnet_b7": "efficientnet_b7",
    "baseline_efficientnet_v1_1024": "efficientnet_v1_1024",
    "baseline_efficientnet_v2_b0": "efficientnet_v2_b0",
    "baseline_efficientnet_v2_s": "efficientnet_v2_s",
    "baseline_efficientnet_v2_l": "efficientnet_v2_l",
    "baseline_efficientnet_v2_1024": "efficientnet_v2_1024",
    "baseline_vit_l_16": "vit_l_16",
    "baseline_swin_transformer_v2_small": "swin_transformer_v2_small",
    "baseline_swin_transformer_v2_base": "swin_transformer_v2_base",
    "baseline_convnext_small": "convnext_small",
    "baseline_convnext_large": "convnext_large",
    "baseline_convnext_xlarge": "convnext_xlarge",
    "baseline_mobilenetv4_conv_small": "mobilenetv4_conv_small",
    "baseline_mobilenetv4_conv_medium": "mobilenetv4_conv_medium",
    "baseline_mobilenetv4_conv_large": "mobilenetv4_conv_large",
}


def normalize_backbone_name(backbone_name: str) -> str:
    """规范化菜单传入的 backbone 名称。

    输入:
        backbone_name: `Train_config.py` 中声明的 backbone_name。
    输出:
        本文件内部使用的短名称。"""
    name = str(backbone_name).strip()
    if not name:
        raise ValueError("Compare 模型必须提供 backbone_name。")
    return BACKBONE_ALIAS.get(name, name)


def replace_first_conv_in_channels(module: nn.Module, in_channels: int) -> None:
    """将图像 backbone 的第一个 RGB Conv2d 改为本项目 8 通道输入。

    物理/工程意义:
    - 此函数只处理从头训练的 torchvision 分支，Swin 由 timm 适配输入通道；
    - 因此第一个卷积只需要保持原输出通道、kernel、stride、padding 等结构参数，并把 in_channels 改为 8；
    - 只替换遇到的第一个 Conv2d，避免误改中间卷积层。"""
    target_channels = int(in_channels)
    for child_name, child in module.named_children():
        if isinstance(child, nn.Conv2d) and int(child.in_channels) != target_channels:
            replacement = nn.Conv2d(
                in_channels=target_channels,
                out_channels=child.out_channels,
                kernel_size=child.kernel_size,
                stride=child.stride,
                padding=child.padding,
                dilation=child.dilation,
                groups=child.groups,
                bias=child.bias is not None,
                padding_mode=child.padding_mode,
            )
            setattr(module, child_name, replacement)
            return
        replace_first_conv_in_channels(child, target_channels)
        first_conv = next(
            (
                m
                for m in child.modules()
                if isinstance(m, nn.Conv2d) and int(m.in_channels) == target_channels
            ),
            None,
        )
        if first_conv is not None:
            return


def disable_stochastic_regularization(module: nn.Module) -> None:
    """可选关闭 baseline backbone 内部 dropout / stochastic depth。

    注意:
    - 默认不调用该函数，保留菜单中的 `disable_dropout_droppath=False` 行为；
    - 该函数只在菜单显式要求关闭时使用，不影响 Vis–NIR/SWIR/fusion 分支设计。"""
    for submodule in module.modules():
        if isinstance(submodule, nn.Dropout):
            submodule.p = 0.0
        if hasattr(submodule, "stochastic_depth_prob"):
            submodule.stochastic_depth_prob = 0.0
        if hasattr(submodule, "drop_prob"):
            submodule.drop_prob = 0.0


def _replace_classifier_with_identity(model: nn.Module, classifier_name: str) -> int:
    """将常见 torchvision 分类头替换为 Identity 并返回特征维度。"""
    classifier = getattr(model, classifier_name)
    if isinstance(classifier, nn.Linear):
        feature_dim = int(classifier.in_features)
    elif isinstance(classifier, nn.Sequential):
        linear_layers = [layer for layer in classifier.modules() if isinstance(layer, nn.Linear)]
        if not linear_layers:
            raise ValueError(f"{classifier_name} 中未找到 Linear 分类层，无法判断特征维度。")
        feature_dim = int(linear_layers[-1].in_features)
    else:
        raise ValueError(f"暂不支持的分类头类型: {type(classifier).__name__}")
    setattr(model, classifier_name, nn.Identity())
    return feature_dim


def build_torchvision_feature_backbone(
    backbone_name: str, image_channels: int, expected_image_hw: Sequence[int]
) -> tuple[nn.Module, int]:
    """构建 torchvision / 项目自定义 EfficientNet 图像特征主干。

    输入:
        backbone_name: 规范化后的 backbone 短名称。
        image_channels: 输入图像通道数，当前为 8。
        expected_image_hw: 菜单声明的输入图像尺寸，用于 ViT 等固定位置编码模型。
    输出:
        (backbone, feature_dim)，backbone 输出 [B, feature_dim] 或可展平为该维度。"""
    from torchvision import models

    if backbone_name == "resnet50":
        model = models.resnet50(weights=None)
        feature_dim = _replace_classifier_with_identity(model, "fc")
    elif backbone_name == "resnext101_64x4d":
        model = models.resnext101_64x4d(weights=None)
        feature_dim = _replace_classifier_with_identity(model, "fc")
    elif backbone_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        feature_dim = _replace_classifier_with_identity(model, "classifier")
    elif backbone_name == "efficientnet_b4":
        model = models.efficientnet_b4(weights=None)
        feature_dim = _replace_classifier_with_identity(model, "classifier")
    elif backbone_name == "efficientnet_b7":
        model = models.efficientnet_b7(weights=None)
        feature_dim = _replace_classifier_with_identity(model, "classifier")
    elif backbone_name == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=None)
        feature_dim = _replace_classifier_with_identity(model, "classifier")
    elif backbone_name == "efficientnet_v2_l":
        model = models.efficientnet_v2_l(weights=None)
        feature_dim = _replace_classifier_with_identity(model, "classifier")
    elif backbone_name == "efficientnet_v1_1024":
        from Model_EfficientNet1024Backbones import build_efficientnet_v1_1024

        model = build_efficientnet_v1_1024(num_classes=1000)
        feature_dim = _replace_classifier_with_identity(model, "classifier")
    elif backbone_name == "efficientnet_v2_1024":
        from Model_EfficientNet1024Backbones import build_efficientnet_v2_1024

        model = build_efficientnet_v2_1024(num_classes=1000)
        feature_dim = _replace_classifier_with_identity(model, "classifier")
    elif backbone_name == "vit_l_16":
        side = int(expected_image_hw[0])
        model = models.vit_l_16(weights=None, image_size=side)
        feature_dim = _replace_classifier_with_identity(model, "heads")
    elif backbone_name == "convnext_small":
        model = models.convnext_small(weights=None)
        feature_dim = _replace_classifier_with_identity(model, "classifier")
    elif backbone_name == "convnext_large":
        model = models.convnext_large(weights=None)
        feature_dim = _replace_classifier_with_identity(model, "classifier")
    else:
        raise ValueError(f"未知 torchvision Compare backbone: {backbone_name}")
    replace_first_conv_in_channels(model, int(image_channels))
    return (model, int(feature_dim))


def build_timm_feature_backbone(backbone_name: str, image_channels: int) -> tuple[nn.Module, int]:
    """读取 MobileNetV4 池化后、分类器之前的实际宽度。 / Use the pre-classifier head width."""
    import timm

    candidates = {
        "mobilenetv4_conv_small": ("mobilenetv4_conv_small.e2400_r224_in1k", "mobilenetv4_conv_small"),
        "mobilenetv4_conv_medium": (
            "mobilenetv4_conv_medium.e500_r256_in1k",
            "mobilenetv4_conv_medium",
        ),
        "mobilenetv4_conv_large": ("mobilenetv4_conv_large.e600_r384_in1k", "mobilenetv4_conv_large"),
    }[backbone_name]
    last_error: Optional[Exception] = None
    for model_name in candidates:
        try:
            model = timm.create_model(
                model_name,
                pretrained=False,
                in_chans=int(image_channels),
                num_classes=0,
                global_pool="avg",
            )
            return (model, int(getattr(model, "head_hidden_size", model.num_features)))
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"无法构建 timm backbone {backbone_name}: {last_error}")


class ImageBackboneFeatureExtractor(nn.Module):
    """Compare baseline 图像主干特征提取器。

    输入:
        image: [B, 8, H, W] 多通道土壤图像。
    输出:
        [B, feature_dim] 图像 backbone 特征。"""

    def __init__(
        self,
        backbone_name: str,
        image_channels: int = 8,
        expected_image_hw: Sequence[int] = (256, 256),
        disable_dropout_droppath: bool = False,
        swin_weights=True,
    ):
        super().__init__()
        self.backbone_name = normalize_backbone_name(backbone_name)
        self.expected_image_hw = (int(expected_image_hw[0]), int(expected_image_hw[1]))
        if self.backbone_name in SPECIAL:
            import timm

            use_weights = bool(swin_weights) and self.backbone_name.startswith("swin_")
            self.backbone = timm.create_model(
                SPECIAL[self.backbone_name],
                pretrained=use_weights,
                in_chans=image_channels,
                num_classes=0,
                global_pool="avg",
            )
            self.feature_dim = int(self.backbone.num_features)
        elif self.backbone_name.startswith("mobilenetv4_"):
            self.backbone, self.feature_dim = build_timm_feature_backbone(
                self.backbone_name, int(image_channels)
            )
        else:
            self.backbone, self.feature_dim = build_torchvision_feature_backbone(
                self.backbone_name, int(image_channels), self.expected_image_hw
            )
        if bool(disable_dropout_droppath):
            disable_stochastic_regularization(self.backbone)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """提取并展平图像 backbone 特征。"""
        if image.shape[-2:] != self.expected_image_hw:
            image = F.interpolate(
                image, size=self.expected_image_hw, mode="bilinear", align_corners=False
            )
        feat = self.backbone(image)
        if isinstance(feat, (list, tuple)):
            feat = feat[-1]
        if feat.ndim > 2:
            feat = torch.flatten(feat, 1)
        return feat


class CompareBackboneMultiModalRegressor(nn.Module):
    """AllBackbones Compare 多模态回归模型。

    结构:
        image -> image backbone -> image_proj -> image_embed_dim
        hyper -> VisNIRBranch -> hyper_embed_dim
        nir   -> SWIRBranch   -> nir_embed_dim
        concat -> fusion_head -> output_dim"""

    def __init__(
        self,
        backbone_name: str,
        output_dim: int,
        feature_dim_hyper: int = 681,
        feature_dim_nir: int = 5,
        image_channels: int = 8,
        expected_image_hw: Sequence[int] = (256, 256),
        image_embed_dim: int = 24,
        hyper_embed_dim: int = 32,
        nir_embed_dim: int = 16,
        fusion_hidden_dim: int = 48,
        image_head_dropout: float = 0.1,
        fusion_dropout: float = 0.0,
        disable_dropout_droppath: bool = False,
        swin_weights=True,
    ):
        super().__init__()
        self.output_dim = int(output_dim)
        if self.output_dim not in (1, 2):
            raise ValueError(f"output_dim 仅支持 1 或 2，当前为 {self.output_dim}。")
        self.image_branch = ImageBackboneFeatureExtractor(
            backbone_name=backbone_name,
            image_channels=image_channels,
            expected_image_hw=expected_image_hw,
            disable_dropout_droppath=disable_dropout_droppath,
            swin_weights=swin_weights,
        )
        self.image_proj = nn.Sequential(
            nn.Linear(self.image_branch.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.LayerNorm(128),
            nn.Dropout(float(image_head_dropout)),
            nn.Linear(128, int(image_embed_dim)),
            nn.ReLU(inplace=True),
        )
        self.hyper_branch = VisNIRBranch(in_dim=int(feature_dim_hyper), embed_dim=int(hyper_embed_dim))
        self.nir_branch = SWIRBranch(in_dim=int(feature_dim_nir), embed_dim=int(nir_embed_dim))
        fusion_in_dim = int(image_embed_dim) + int(hyper_embed_dim) + int(nir_embed_dim)
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_in_dim, int(fusion_hidden_dim)),
            nn.ReLU(inplace=True),
            nn.LayerNorm(int(fusion_hidden_dim)),
            nn.Dropout(float(fusion_dropout)),
            nn.Linear(int(fusion_hidden_dim), 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, self.output_dim),
        )

    def get_optimizer_parameter_groups(self) -> list[dict]:
        """返回 Compare 微调策略使用的参数分组。

        逻辑 / Logic:
        1. `backbone` 组仅包含图像 backbone 原始主干参数，对应SwinV2 微调中的低学习率/冻结预热对象；
        2. `head` 组包含 image projection、Vis–NIR、SWIR 和 fusion head，对应较高学习率的任务适配层；
        3. 本函数只声明模型内部参数语义，不创建 optimizer，也不决定具体学习率数值。"""
        return [
            {
                "name": "head",
                "lr_role": "head",
                "params": [
                    *self.image_proj.parameters(),
                    *self.hyper_branch.parameters(),
                    *self.nir_branch.parameters(),
                    *self.fusion_head.parameters(),
                ],
            },
            {
                "name": "backbone",
                "lr_role": "backbone",
                "params": self.image_branch.backbone.parameters(),
            },
        ]

    def forward(self, hyper: torch.Tensor, nir: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """执行 Compare baseline 多模态回归前向传播。"""
        img_feat = self.image_proj(self.image_branch(image))
        hyper_feat = self.hyper_branch(hyper)
        nir_feat = self.nir_branch(nir)
        fused = torch.cat([img_feat, hyper_feat, nir_feat], dim=1)
        out = self.fusion_head(fused)
        if self.output_dim == 1:
            return out.view(-1)
        return out


def build_compare_backbone_model(
    backbone_name: str,
    output_dim: int,
    feature_dim_hyper: int = 681,
    feature_dim_nir: int = 5,
    image_channels: int = 8,
    expected_image_hw: Sequence[int] = (256, 256),
    image_embed_dim: int = 24,
    hyper_embed_dim: int = 32,
    nir_embed_dim: int = 16,
    fusion_hidden_dim: int = 48,
    disable_dropout_droppath: bool = False,
) -> CompareBackboneMultiModalRegressor:
    """Compare baseline 模型工厂函数。"""
    return CompareBackboneMultiModalRegressor(
        backbone_name=backbone_name,
        output_dim=output_dim,
        feature_dim_hyper=feature_dim_hyper,
        feature_dim_nir=feature_dim_nir,
        image_channels=image_channels,
        expected_image_hw=expected_image_hw,
        image_embed_dim=image_embed_dim,
        hyper_embed_dim=hyper_embed_dim,
        nir_embed_dim=nir_embed_dim,
        fusion_hidden_dim=fusion_hidden_dim,
        disable_dropout_droppath=disable_dropout_droppath,
    )


__all__ = [
    "CompareBackboneMultiModalRegressor",
    "ImageBackboneFeatureExtractor",
    "build_compare_backbone_model",
    "normalize_backbone_name",
]
SPECIAL = {
    "efficientnet_v2_b0": "tf_efficientnetv2_b0",
    "convnext_xlarge": "convnext_xlarge",
    "swin_transformer_v2_small": "swinv2_small_window8_256.ms_in1k",
    "swin_transformer_v2_base": "swinv2_base_window12to24_192to384.ms_in22k_ft_in1k",
}
