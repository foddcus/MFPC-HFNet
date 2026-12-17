"""Equations 20–25, specimen pairing and field-level uncertainty.
区分折均值、地块均值和逐样本合并结果。预测 R² 使用残差平方和，不使用相关系数平方。
"""

from collections import Counter
from itertools import combinations_with_replacement
from math import factorial, prod

import numpy as np
from Data_PublicSampleDatabase import FIELD_ORDER, SEED, s1_rows


def metrics(y, pred):
    """Errors are predicted minus observed in g/kg. Only EV and MAPE are percentages.
    不对单个土样或各折结果提前舍入。常数标签和零分母的指标保留为空值。
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    pred = np.asarray(pred, dtype=float).reshape(-1)
    if y.shape != pred.shape or y.size == 0 or not np.all(np.isfinite([y, pred])):
        raise ValueError("Expected equally sized finite labels and predictions")
    r = pred - y
    mse = np.mean(r * r)
    var = np.var(y)
    return dict(
        R2=float(1 - mse / var) if var else None,
        RMSE=float(np.sqrt(mse)),
        MSE=float(mse),
        MAE=float(np.mean(abs(r))),
        MAPE_percent=float(100 * np.mean(abs(r / y))) if np.all(y != 0) else None,
        EV_percent=float(100 * (1 - np.var(r) / var)) if var else None,
        bias=float(r.mean()),
    )


def summarize(y, pred, group):
    """Calculate each metric independently in each group, then arithmetic mean and sample SD.
    每个测试折或留出地块等权。合并结果另算，不能直接平均分组 RMSE。
    """
    y, pred, g = map(np.asarray, (y, pred, group))
    if len(y) != len(g):
        raise ValueError("Group count differs from label count")
    individual = {str(v): metrics(y[g == v], pred[g == v]) for v in np.unique(g)}
    averages = {}
    sd = {}
    for key in next(iter(individual.values())):
        x = [z[key] for z in individual.values()]
        averages[key] = None if None in x else float(np.mean(x))
        sd[key] = None if None in x or len(x) < 2 else float(np.std(x, ddof=1))
    return {
        "n": len(y),
        "by_group": individual,
        "group_mean": averages,
        "group_sample_sd": sd,
        "pooled": metrics(y, pred),
    }


def check_s1(path):
    """Publication table only. Values are truncated, so rederived metrics are approximate.
    不读取传感文件。各折预测各出现一次。按地块分组这些预测不会产生 LOFO 结果。
    """
    data = list(s1_rows(path))
    keys, fields, folds, _, _, y, pred = zip(*data)
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate specimen")
    return {
        "source": "truncated eight-fold out-of-fold SOC (g/kg)",
        "field_counts": dict(Counter(fields)),
        "fold_counts": dict(Counter(folds)),
        **summarize(y, pred, folds),
    }


def field_bootstrap(y, baseline, candidate, fields, *, exact=True, draws=10000, seed=SEED):
    """Paired RMSE and MAE reductions. Exact multinomial weights (D) or resampling (F5).
    同一地块内的样本成组重复抽取；用地块内平方误差、绝对误差及样本数累加。
    """
    y, base, alt, g = map(np.asarray, (y, baseline, candidate, fields))
    if not y.shape == base.shape == alt.shape == g.shape or y.ndim != 1:
        raise ValueError("Pair samples by ID first")
    if set(g) != set(FIELD_ORDER):
        raise ValueError("Expected fields A–G")
    err = np.column_stack([base - y, alt - y])
    data = []
    for f in FIELD_ORDER:
        e = err[g == f]
        data.append([len(e), *np.square(e).sum(0), *np.abs(e).sum(0)])
    data = np.asarray(data)

    def gain(rows):
        rmse = np.sqrt(rows[:, 1:3] / rows[:, 0:1])
        mae = rows[:, 3:5] / rows[:, 0:1]
        return np.column_stack([rmse[:, 0] - rmse[:, 1], mae[:, 0] - mae[:, 1]])

    if exact:
        counts = np.array(
            [np.bincount(seq, minlength=7) for seq in combinations_with_replacement(range(7), 7)]
        )
        w = np.array([factorial(7) // prod(factorial(int(c)) for c in row) for row in counts])
        delta = gain(counts @ data)

        def interval(x):
            order = np.argsort(x)
            return x[
                order[np.searchsorted(np.cumsum(w[order]), np.array([0.025, 0.975]) * w.sum())]
            ].tolist()
    else:
        ix = np.random.default_rng(seed).integers(0, 7, size=(draws, 7))
        delta = gain(data[ix].sum(1))

        def interval(x):
            return np.quantile(x, [0.025, 0.975]).tolist()

    return {
        name: {"reduction": float(value), "ci95": interval(delta[:, j])}
        for j, (name, value) in enumerate(zip(("RMSE", "MAE"), gain(data.sum(0, keepdims=True))[0]))
    }


def paired_backbones(y, reference, alternatives, folds, draws=10000, seed=SEED):
    """Table D1. Pair by specimen, bootstrap within folds and correct all tests jointly.
    按比较模型绝对误差减去参考模型绝对误差，计算配对差。符号翻转的检验逐样本进行。
    """
    from scipy.stats import false_discovery_control

    rng = np.random.default_rng(seed)
    y, reference, folds = map(np.asarray, (y, reference, folds))
    if y.ndim != 1 or y.shape != reference.shape or y.shape != folds.shape:
        raise ValueError("Check pairing")
    output = {}
    for name, values in alternatives.items():
        if np.shape(values) != y.shape:
            raise ValueError("Mismatched prediction count")
        delta = abs(np.asarray(values) - y) - abs(reference - y)
        means = np.zeros(draws)
        for label in np.unique(folds):
            x = delta[folds == label]
            for i in range(0, draws, 256):
                size = min(draws - i, 256)
                means[i : i + size] += rng.choice(x, size=(size, len(x))).sum(1) / len(y)
        hits = 0
        for i in range(0, draws, 256):
            signs = rng.integers(2, size=(min(draws - i, 256), len(y)), dtype=np.int8) * 2 - 1
            hits += int((np.abs(signs @ delta) >= abs(delta.sum()) - 1e-12).sum())
        output[name] = dict(
            mean=float(delta.mean()),
            ci95=np.quantile(means, [0.025, 0.975]).tolist(),
            p=(1 + hits) / (1 + draws),
        )
    if output:
        for rec, q in zip(
            output.values(), false_discovery_control([d["p"] for d in output.values()], method="bh")
        ):
            rec["q"] = float(q)
    return output


def moisture_errors(y, pred, water):
    """Appendix E. Use full-precision cutoffs and include each upper endpoint.
    最高含水率与最高 SOC 联合子集来自同一固定八折的配对样本。
    """
    y, pred, water = map(np.asarray, (y, pred, water))
    edges = np.quantile(water, [0.25, 0.5, 0.75])
    group = np.searchsorted(edges, water, side="left")
    out = summarize(y, pred, group + 1)
    out["swc_cutoffs"] = edges.tolist()
    high = y > np.quantile(y, 0.75)
    for name, mask in [("high_soc", high), ("both_high", high & (group == 3))]:
        if mask.any():
            out[name] = {"n": int(mask.sum()), **metrics(y[mask], pred[mask])}
    return out
