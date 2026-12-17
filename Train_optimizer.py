"""AdamW policies and validation-driven learning rate changes (Appendix B).
不同学习率的参数组按比例衰减。固定的 PCA 核不加入优化器。
"""

import math
from dataclasses import dataclass

import torch

WARMUP_ENCODER = "swin_transformer_v2_base"


def optimizer_for(model, spec):
    """Use one optimizer across warm-up and unfreezing to preserve Adam moments.
    Swin V2 Base 在第 31 轮解冻，预先创建参数组以保留回归头动量。
    """
    if spec.encoder == WARMUP_ENCODER:
        backbone = list(model.image_branch.backbone.parameters())
        ids = set(map(id, backbone))
        head = [p for p in model.parameters() if id(p) not in ids and p.requires_grad]
        groups = [dict(params=backbone, lr=1e-5), dict(params=head, lr=1e-4)]
    elif spec.encoder:
        groups = [dict(params=[p for p in model.parameters() if p.requires_grad])]
    else:
        groups = []
        for group in model.get_optimizer_parameter_groups():
            rate = 0.1 if group["lr_role"] == "transformer_fusion" else 1.0
            groups.append(
                dict(
                    params=[p for p in group["params"] if p.requires_grad], lr=spec.learning_rate * rate
                )
            )
    return torch.optim.AdamW(groups, lr=spec.learning_rate, weight_decay=spec.weight_decay)


def train_mode(model, spec, epoch):
    model.train()
    if spec.encoder == WARMUP_ENCODER:
        backbone = model.image_branch.backbone
        backbone.requires_grad_(epoch > 30)
        backbone.train(epoch > 30)


@dataclass
class Schedule:
    """Section B.1. Improvement resets both counters for the full network.
    验证集改善时清零。连续两次下调后再等待一段完整的耐心周期。
    """

    patience: int = 10
    factor: float = 0.2
    reductions: int = 2
    best: float = math.inf
    waiting: int = 0
    drops: int = 0
    train_best: float = math.inf
    allowance: int = 0
    matched: bool = False

    def step(self, rmse, optimizer, train_loss=math.inf):
        if not math.isfinite(rmse):
            raise ValueError("Non-finite validation error")
        train_improved = train_loss < self.train_best
        self.train_best = min(self.train_best, train_loss)
        if rmse < self.best:
            self.best = rmse
            self.waiting = self.allowance = 0
            if not self.matched:
                self.drops = 0
            return True, False
        self.waiting += 1
        if self.matched and train_improved:
            self.allowance = min(self.patience, self.allowance + 3)
        if self.waiting < self.patience + self.allowance:
            return False, False
        if self.drops >= self.reductions:
            return False, True
        for g in optimizer.param_groups:
            g["lr"] *= self.factor
        self.drops += 1
        self.waiting = self.allowance = 0
        return False, False


def schedule_for(spec):
    # Use the matched 1HF schedule for every projection control, including D in Table 5.
    # 同一组 1HF 对照沿用相同的优化策略，避免混入投影之外的差异。
    if spec.variant == "1HF" and not spec.lofo:
        return Schedule(patience=15, factor=0.1, reductions=1, matched=True)
    return Schedule()
