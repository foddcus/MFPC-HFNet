"""Figure 11: specimen-paired changes in absolute SOC prediction error.

Run on the wide held-out prediction CSV from Run_Table4.py. All numeric inputs
are in g/kg. The seven predictions must refer to the same specimen in each row.
图 11 按行配对同一土样。全部统计量基于未舍入的折外预测；横轴只折叠变化的幅度。
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

# In each tuple the baseline comes first. The printed heading is candidate vs baseline.
# 每组顺序固定为基准、候选；标题沿用论文的“候选 vs 基准”顺序。
PANELS = (
    ("a", "spectrum", "spectrum-swir"),
    ("b", "image", "spectrum-swir"),
    ("c", "spectrum", "image-spectrum"),
    ("d", "image", "image-swir"),
    ("e", "image", "image-spectrum"),
    ("f", "image", "3HF"),
    ("g", "spectrum-swir", "3HF"),
    ("h", "image-swir", "3HF"),
    ("i", "image-spectrum", "3HF"),
)
LABELS = {
    "spectrum": "Spectrum curve",
    "swir": "SWIR intensity",
    "image": "MS image",
    "spectrum-swir": "Spectrum curve + SWIR intensity",
    "image-swir": "MS image + SWIR intensity",
    "image-spectrum": "MS image + Spectrum curve",
    "3HF": "All inputs",
}
BIN_WIDTH = 0.1
IMPROVED, WORSENED = "#4030A3", "#F1A7B8"
POS_LINE, NEG_LINE = "#111111", "#D62728"
GRAY, HATCH = "#D7D7D7", "#7A7A7A"


def load_predictions(path, manifest_path=None):
    """Use one complete Table 4 record per ID. Reject duplicate rows, missing folds or non-finite cells.
    一行对应一份土样的全部七种输入预测。提供清单时额外核对编号、地块与测试折。
    """
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        required = {"Sample ID", "Field", "Test group", "SOC_g_kg", *LABELS}
        if len(columns) != len(set(columns)) or not required.issubset(columns):
            raise ValueError("Supply the wide prediction CSV from a full Run_Table4.py run")
        samples, values = {}, []
        for row in reader:
            key = (row["Sample ID"] or "").strip()
            if not key or key in samples:
                raise ValueError("Expected unique nonempty specimen IDs")
            fold = (row["Test group"] or "").strip().lower().removeprefix("fold")
            if not fold.isdigit() or int(fold) not in range(1, 9):
                raise ValueError("Use the eight specimen test folds, not LOFO predictions")
            samples[key] = (row["Field"], int(fold))
            try:
                values.append([float(row[name]) for name in ("SOC_g_kg", *LABELS)])
            except (ValueError, TypeError) as exc:
                raise ValueError("Every label and prediction must be numeric") from exc
    if {f for _, f in samples.values()} != set(range(1, 9)):
        raise ValueError("Figure 11 requires predictions from all eight test folds")
    if manifest_path is not None:
        from Data_PublicSampleDatabase import manifest

        if samples != {s.key: (s.field, s.fold) for s in manifest(manifest_path)}:
            raise ValueError("Specimen, field or fold differs from the manifest")
    data = np.asarray(values, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("Non-finite Table 4 observations or predictions")
    return data[:, 0], {key: data[:, j] for j, key in enumerate(LABELS, 1)}


def analyze(y, predictions):
    """Build all nine comparisons, retaining zero changes in the denominator and signed mean.
    正值表示绝对误差减小。零变化只计入总样本数和总体统计，不分配到两侧柱中。
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not y.size or not np.isfinite(y).all():
        raise ValueError("Expected a finite vector of measured SOC")
    errors = {}
    for name in LABELS:
        p = np.asarray(predictions[name], dtype=float)
        if p.shape != y.shape or not np.isfinite(p).all():
            raise ValueError("Each input configuration needs a prediction for every specimen")
        errors[name] = np.abs(p - y)
    deltas = {panel: errors[base] - errors[candidate] for panel, base, candidate in PANELS}
    # Shared display limit from the pooled 99th percentile. Do not trim statistics.
    # 共用上限向上取整到 0.1 g/kg。超出显示区的尾部仍计入统计。
    upper = max(0.5, float(np.quantile(np.abs(np.concatenate(list(deltas.values()))), 0.99)))
    edges = np.arange(math.ceil(upper / BIN_WIDTH) + 1, dtype=float) * BIN_WIDTH
    summaries = []
    histograms = {}
    for panel, base, candidate in PANELS:
        delta = deltas[panel]
        pos = delta[delta > 0]
        neg = -delta[delta < 0]
        improved = np.histogram(pos, bins=edges)[0]
        worsened = np.histogram(neg, bins=edges)[0]
        histograms[panel] = (improved, worsened)
        summaries.append(
            {
                "panel": panel,
                "baseline": base,
                "candidate": candidate,
                "n": int(delta.size),
                "improved": int(pos.size),
                "worsened": int(neg.size),
                "unchanged": int(delta.size - pos.size - neg.size),
                "improved_pct": float(100 * pos.size / delta.size),
                "mean_signed_delta_g_kg": float(delta.mean()),
                "median_signed_delta_g_kg": float(np.median(delta)),
                "q25_g_kg": float(np.quantile(delta, 0.25)),
                "q75_g_kg": float(np.quantile(delta, 0.75)),
                "mean_improved_magnitude_g_kg": float(pos.mean()) if pos.size else None,
                "mean_worsened_magnitude_g_kg": float(neg.mean()) if neg.size else None,
                "baseline_mae_g_kg": float(errors[base].mean()),
                "candidate_mae_g_kg": float(errors[candidate].mean()),
                "baseline_rmse_g_kg": float(np.sqrt(np.mean(errors[base] ** 2))),
                "candidate_rmse_g_kg": float(np.sqrt(np.mean(errors[candidate] ** 2))),
                "above_display_improved": int(pos.size - improved.sum()),
                "above_display_worsened": int(neg.size - worsened.sum()),
            }
        )
    return summaries, edges, histograms


def distribution_rows(edges, histograms):
    """Fold positive and negative magnitudes into shared and directional excess counts.
    灰色为两类较小计数，斜线上方仅绘制较多一方超出的部分。
    """
    for label, (pos, neg) in histograms.items():
        for j, (x, y) in enumerate(zip(pos, neg, strict=True)):
            yield dict(
                panel=label,
                lower_g_kg=round(edges[j], 1),
                upper_g_kg=round(edges[j + 1], 1),
                improved=int(x),
                worsened=int(y),
                shared=int(min(x, y)),
                net_improved=int(max(0, x - y)),
                net_worsened=int(max(0, y - x)),
            )


def plot(summaries, edges, histograms, out):
    """Match the paper's order, color coding and conditional means. Render without a display.
    图例、九幅子图和两条条件均值线与正文一致。无图形桌面的机器也可运行。
    """
    import matplotlib as mpl
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    style = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 15,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "axes.unicode_minus": True,
    }
    with mpl.rc_context(style):
        fig = Figure(figsize=(17.8, 12.15))
        axes = fig.subplots(3, 3, sharex=True)
        centers = (edges[1:] + edges[:-1]) / 2
        for ax, s in zip(axes.flat, summaries, strict=True):
            panel = s["panel"]
            pos, neg = histograms[panel]
            overlap = np.minimum(pos, neg)
            ax.set_axisbelow(True)
            ax.grid(True, color="#D9D9D9", lw=0.45, alpha=0.72)
            ax.bar(
                centers,
                overlap,
                width=BIN_WIDTH,
                color=GRAY,
                edgecolor=HATCH,
                lw=0.35,
                hatch="///",
                alpha=0.58,
            )
            for counts, color, alpha in [(pos, IMPROVED, 0.68), (neg, WORSENED, 0.58)]:
                mask = counts > overlap
                ax.bar(
                    centers[mask],
                    (counts - overlap)[mask],
                    bottom=overlap[mask],
                    width=BIN_WIDTH,
                    color=color,
                    edgecolor="white",
                    lw=0.35,
                    alpha=alpha,
                )
            for key, color in [
                ("mean_improved_magnitude_g_kg", POS_LINE),
                ("mean_worsened_magnitude_g_kg", NEG_LINE),
            ]:
                if s[key] is not None:
                    ax.axvline(s[key], color=color, lw=1.15, ls="--")
            ax.set_xlim(0, edges[-1])
            ax.set_ylim(0, max(1, int(max(pos.max(), neg.max())) * 1.07))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            for spine in ax.spines.values():
                spine.set_linewidth(0.7)
                spine.set_color("#4F4F4F")
            ax.tick_params(length=2.5, width=0.65, labelsize=13)
            ax.text(
                -0.02, 1.035, f"({panel})", transform=ax.transAxes, ha="left", va="bottom", fontsize=14
            )
            title = f"{LABELS[s['candidate']]} vs {LABELS[s['baseline']]}"
            ax.text(
                0.525, 1.035, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=13.5
            )
            ax.text(
                0.985,
                0.968,
                f"Improved: {s['improved_pct']:.1f}%\nMean signed Δ={s['mean_signed_delta_g_kg']:.2f} g/kg",
                ha="right",
                va="top",
                transform=ax.transAxes,
                fontsize=13,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=1.5),
            )
        handles = [
            Patch(facecolor=GRAY, edgecolor=HATCH, hatch="///", alpha=0.58, label="Shared count"),
            Patch(facecolor=IMPROVED, alpha=0.68, label="Net improved"),
            Patch(facecolor=WORSENED, alpha=0.58, label="Net worsened"),
            Line2D([], [], color=POS_LINE, ls="--", label="Mean improved magnitude"),
            Line2D([], [], color=NEG_LINE, ls="--", label="Mean worsened magnitude"),
        ]
        fig.subplots_adjust(left=0.058, right=0.982, bottom=0.105, top=0.958, wspace=0.155, hspace=0.25)
        fig.text(0.52, 0.056, "Magnitude of Δ|Error| (g/kg)", ha="center", va="center")
        fig.text(0.012, 0.53, "Sample count", ha="center", va="center", rotation=90)
        fig.legend(
            handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.52, 0.001)
        )
        for ext in ("png", "pdf", "svg"):
            fig.savefig(
                out / f"Figure11.{ext}", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.06
            )
        fig.clear()


def validate_dir(path):
    """Require a separate output location. Do not replace any existing report.
    输出放在源码目录之外，避免图像和统计表进入发布版本。
    """
    out = Path(path).expanduser().resolve()
    if out.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Choose an output folder outside this repository")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError("Use a new or empty figure directory")
    return out


def export(y, predictions, path):
    out = validate_dir(path)
    summaries, edges, bins = analyze(y, predictions)
    out.mkdir(parents=True, exist_ok=True)
    plot(summaries, edges, bins, out)
    for name, seq in [("summary", summaries), ("bins", list(distribution_rows(edges, bins)))]:
        with (out / f"Figure11_{name}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(seq[0]))
            writer.writeheader()
            writer.writerows(seq)
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions", type=Path, required=True, help="Wide CSV from Run_Table4.py --predictions"
    )
    parser.add_argument("--manifest", type=Path, help="Optional exact ID, field and test fold check")
    parser.add_argument(
        "--out", type=Path, required=True, help="New or empty directory outside the repository"
    )
    args = parser.parse_args(argv)
    validate_dir(args.out)
    y, predictions = load_predictions(args.predictions, args.manifest)
    export(y, predictions, args.out)


if __name__ == "__main__":
    import sys

    sys.dont_write_bytecode = True
    main()
