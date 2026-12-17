"""Appendix I: H3 vector retention and offline fit times, counted once per training fold.
附录 I 的 H3 筛选统计。五组使用同一次拟合，汇总时每个训练折仅计一次。
"""

import csv
from statistics import mean, stdev


def fold_record(part, prior):
    """Keep scalar diagnostics only. No projections, features, labels or identifiers.
    全量与筛选路径共用候选网格。筛选本身的时间是筛选加拟合时间的子集。
    """
    screened = prior["high3"]
    full = prior["unscreened_high3"]
    total = int(screened["total_candidate_vectors"])
    kept = int(screened["effective_vector_count"])
    if total != int(full["effective_vector_count"]) or not 0 < kept <= total:
        raise ValueError("The two H3 fits must use the same candidate grid")
    times = prior["paired_fit_seconds"]
    joint = float(times["joint_total"])
    all_only = float(times["high3_all_only"])
    screen_fit = float(times["high3_screen_and_fit_only"])
    screening = float(times["high3_screen_only"])
    shared = joint - all_only - screen_fit
    if min(shared, screening, screen_fit - screening, all_only) < -1e-8:
        raise ValueError("Inconsistent offline fit timers")
    return {
        "fold": part.held_out,
        "train_n": len(part.train),
        "h3_candidates": total,
        "h3_retained": kept,
        "retention_ratio": kept / total,
        "retention_pct": 100 * kept / total,
        "all_fit_s": all_only,
        "screen_only_s": screening,
        "screen_and_fit_s": screen_fit,
        "extra_s": screen_fit - all_only,
        "shared_s": max(0.0, shared),
        "joint_s": joint,
    }


def report(records, path=None):
    """Return unweighted per-fold summaries and an optional CSV of the individual folds.
    以折为统计单位计算均值、样本标准差和范围，另按候选向量计数给出合并比例。
    """
    if not records or len({r["fold"] for r in records}) != len(records):
        raise ValueError("Expected one offline measurement per distinct training fold")
    columns = ["retention_pct", *(k for k in records[0] if k.endswith("_s"))]
    stats = {}
    for key in columns:
        values = [r[key] for r in records]
        stats[key] = {
            "mean": mean(values),
            "sample_sd": stdev(values) if len(values) > 1 else None,
            "min": min(values),
            "max": max(values),
        }
    if path is not None:
        from Train_export_onnx import external_folder

        external_folder(path.parent)
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return {
        "fold_count": len(records),
        "per_fold": records,
        "fold_summary": stats,
        "pooled_retention_pct": 100
        * sum(r["h3_retained"] for r in records)
        / sum(r["h3_candidates"] for r in records),
    }
