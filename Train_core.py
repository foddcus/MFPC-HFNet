"""Train one model per held-out split and evaluate only the selected checkpoint.
各折从头独立初始化。默认不写权重、缓存、预测表或实验目录。
"""

import random
import time

import numpy as np
import torch
from Data_FitFoldPcaPriors import fit_fold_pca_priors
from Data_PublicSampleDatabase import IMAGE_NM, SEED, SWIR_NM, SoilSamples
from torch.utils.data import DataLoader, Subset
from Train_config import ALL, build_model
from Train_optimizer import optimizer_for, schedule_for, train_mode


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(dataset, indices, batch, training, workers):
    """Share one sample order across configurations. Keep incomplete batches.
    严格按索引子集装载，不丢弃最后一批土样。
    """
    return DataLoader(
        Subset(dataset, indices),
        batch_size=batch,
        shuffle=training,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=workers,
        drop_last=False,
    )


def prediction(net, batch, device, mask=()):
    """Forward pass. Zero selected corrected channels only for the sensitivity test.
    置零只用于固定模型的测量通道敏感性分析。连续光谱保持不变。
    """
    x = {key: batch[key].to(device) if key in batch else None for key in ALL}
    for name, waves in [("image", IMAGE_NM), ("nir", SWIR_NM)]:
        if any(w in waves for w in mask):
            x[name] = x[name].clone()
            for w in mask:
                if w in waves:
                    x[name][:, waves.index(w)] = 0
    return net(**x).reshape(-1)


@torch.inference_mode()
def evaluate(net, loader, device, mask=()):
    net.eval()
    truth = []
    est = []
    for batch in loader:
        truth.extend(batch["label"].tolist())
        est.extend(prediction(net, batch, device, mask).cpu().tolist())
    return np.asarray(truth), np.asarray(est)


def fit(
    spec, dataset, parts, prior, *, device, epochs=1000, batch_size=None, workers=0, pretrained=True
):
    """Select on validation RMSE without loading the test partition.
    训练样本等权计算 MSE，仅使用验证误差选择权重；最优状态在内存保存。
    """
    seed_all(SEED)
    net = build_model(spec, prior, pretrained=pretrained).to(device)
    batch_size = batch_size or spec.batch
    train = make_loader(dataset, parts.train, batch_size, True, workers)
    val = make_loader(dataset, parts.validation, batch_size, False, workers)
    opt = optimizer_for(net, spec)
    schedule = schedule_for(spec)
    best = None
    for epoch in range(1, epochs + 1):
        train_mode(net, spec, epoch)
        loss_sum = 0.0
        for batch in train:
            # When B=1 at a 1×1 grid, variance cannot be estimated. Keep the specimen.
            # 不丢弃尾批土样。仅在单样本批次暂停 BN 均值方差的更新。
            if len(batch["label"]) == 1:
                for module in net.modules():
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                        module.eval()
            opt.zero_grad(set_to_none=True)
            y = batch["label"].to(device)
            loss = torch.nn.functional.mse_loss(prediction(net, batch, device), y)
            loss.backward()
            opt.step()
            loss_sum += loss.detach().item() * len(y)
        y, p = evaluate(net, val, device)
        improved, stop = schedule.step(
            float(np.sqrt(np.mean((p - y) ** 2))), opt, loss_sum / len(parts.train)
        )
        if improved:
            best = {key: v.detach().to("cpu", copy=True) for key, v in net.state_dict().items()}
        if stop:
            break
    if best is None:
        raise ValueError("A positive epoch count is required")
    net.load_state_dict(best)
    return net.eval()


def fit_prior(spec, dataset, parts):
    """Fitting data are limited to train indices even when all IDs are available.
    每折先验置于内存，所有对照共用同折图像统计量。下一折重新拟合。
    """
    if not spec.prior:
        return None
    return fit_fold_pca_priors(dataset, parts.train, spec.variant, paired_high3=spec.matched)


def train_one(
    spec,
    parts,
    samples,
    root,
    *,
    device,
    epochs,
    batch_size,
    workers,
    pretrained,
    priors,
    masking=False,
    export=None,
):
    ds = SoilSamples(root, samples, spec.side, spec.inputs)
    key = (spec.variant, spec.side, spec.matched, parts.train)
    if spec.prior and key not in priors:
        priors[key] = fit_prior(spec, ds, parts)
    model = fit(
        spec,
        ds,
        parts,
        priors.get(key) if spec.prior else None,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        workers=workers,
        pretrained=pretrained,
    )
    test = make_loader(ds, parts.test, batch_size or spec.batch, False, workers)
    y, p = evaluate(model, test, device)
    outputs = {spec.name: p}
    if masking:
        for mask in [(n,) for n in IMAGE_NM + SWIR_NM] + [(1350, 1450)]:
            _, estimate = evaluate(model, test, device, mask)
            outputs["mask_" + "_".join(map(str, mask))] = estimate
    if export is not None:
        from Train_export_onnx import export_model

        export_model(model, spec, device, export)
    return y, outputs


@torch.inference_mode()
def profile(net, side, device, repeats=30):
    """Batch-one MACs and latency. Exclude file reading, host transfer and offline PCA.
    单样本前向，计时前预热。每次乘加记为一 MAC。仅对独立的测试模型调用。
    """
    import thop

    net = net.to(device).eval()
    tensors = (
        torch.zeros(1, 681, device=device),
        torch.zeros(1, 5, device=device),
        torch.zeros(1, 8, side, side, device=device),
    )
    gpu = torch.device(device).type == "cuda"
    for _ in range(5):
        net(*tensors)
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(repeats):
        net(*tensors)
    if gpu:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if gpu else None
    macs = thop.profile(net, inputs=tensors, verbose=False)[0]
    return dict(
        parameters=sum(p.numel() for p in net.parameters()),
        GMACs=macs / 1e9,
        mean_ms=elapsed * 1000 / repeats,
        peak_allocated_MiB=peak,
    )
