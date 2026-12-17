"""Appendix I. Match capacity to the screened reference within each fold.
保持网络容量和随机流不变，单独改变拟合向量、初始化、冻结、分配策略。"""

from __future__ import annotations

import torch
from Model_MFPCHFNet import (
    VALID_ACTIVE_INPUTS,
    SOCRegressionModel,
    normalize_active_inputs,
)


class MatchedProjectionModel(SOCRegressionModel):
    """只替换 1×1 投影和分支分配，沿用原图像编码与多源融合。
    Keep the original spatial encoders and multimodal head."""

    def __init__(self, recipe: dict, *, pca_priors, active_inputs, **kwargs):
        """从同折双份统计创建 A 至 E 中的一组。输入为菜单规格和本折先验路径。
        Build one variant from the shared fold archive and the menu recipe."""
        if normalize_active_inputs(active_inputs) != VALID_ACTIVE_INPUTS:
            raise ValueError("1HF 组件对照要求 image、hyper、nir 三源输入。")
        bundle = pca_priors
        reference = bundle["high3"]
        unscreened = bundle["unscreened_high3"]
        source = recipe["projection"]
        kwargs["freeze_pca"] = recipe["freeze"]
        kwargs["allocation_source"] = recipe["allocation"]
        super().__init__(pca_priors=bundle, **kwargs)
        branch = self.image_branch
        high = branch.high3_prior.pca.proj
        low = branch.low_prior.pca.proj
        if source == "random":
            with torch.random.fork_rng(devices=[]):
                high.reset_parameters()
                low.reset_parameters()
        elif source == "all":
            with torch.no_grad():
                high.weight.copy_(unscreened["weight"][:, :, None, None])
                high.bias.copy_(unscreened["bias"])
        elif source != "screened":
            raise ValueError(f"未知投影初始化方式 {source!r}")
        actual = {"all": unscreened, "screened": reference, "random": None}[source]
        self.pca_ablation = {
            **recipe,
            "high3_fit_ratio": actual["effective_feature_vector_ratio"] if actual else None,
            "high3_fit_vector_count": actual["effective_vector_count"] if actual else None,
            "high3_candidate_count": reference["total_candidate_vectors"],
            "high3_fit_eigenvalues": actual["eigvals"].tolist() if actual else None,
            "high3_reference_ratio": reference["effective_feature_vector_ratio"],
            "high3_reference_rank": branch.high3_pcase.effective_pca_rank,
            "low_projection": "random" if source == "random" else "all",
            "projection_widths": [high.out_channels, low.out_channels],
            "band_channels": [
                branch.high3_pcase.total_out_channels,
                branch.low_pcase.total_out_channels,
            ],
            "branch_channels": [branch.high3_pcase.branch_dims, branch.low_pcase.branch_dims],
            "token_widths": [branch.d3, branch.dlow],
            "paired_fit_seconds": bundle["paired_fit_seconds"],
        }

    def get_optimizer_parameter_groups(self) -> list[dict]:
        """永久冻结的投影不进入每轮调节 requires_grad 的参数组。其余角色和学习率不变。
        Exclude fixed projections from the epoch-wise trainability updates in Train_optimizer."""
        groups = super().get_optimizer_parameter_groups()
        for group in groups:
            group["params"] = [param for param in group["params"] if param.requires_grad]
        return groups
