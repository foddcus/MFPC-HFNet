"""MFPC-HFNet | Soil organic carbon prediction in field-moist soils.

Quick start (Python 3.12)
    python -m pip install numpy scipy openpyxl torch torchvision timm pillow
    python -B Train_main.py audit
    python -B -m unittest test_protocol
    python -B Train_main.py list
    python -B Train_main.py split --menu lofo
    python -B Train_main.py train --data /path/to/npz --menu main --model 3HF
    python -B Train_main.py train --data /path/to/npz --menu inputs --model all
    python -B Train_main.py train --data /path/to/npz --menu lofo-inputs --model all
    python -B Train_main.py train --data /path/to/npz --menu pca --model all
    python -B Train_main.py train --data /path/to/npz --menu backbones --model "resnet50@256"
    python -B Train_main.py train --data /path/to/npz --menu main --model 3HF --mask

Supplementary Table S1 supports split checks and approximate recalculation of
published out-of-fold errors. It is deliberately excluded from model fitting
except for the public IDs, field codes and original fold assignments.
Reading S1 requires numpy and openpyxl only. Training requires separately
supplied sensor files and unrounded SOC in g/kg. See Data_PublicSampleDatabase.py.
Custom data use --manifest with a CSV containing Sample ID, Field and Test fold.
The NPZ field names hyper and nir denote the Vis–NIR spectrum and the five
SWIR ratios. Labels are read from NPZ, never fitted from truncated S1 values.
LOFO reproduces the field assignment and sample counts. The random validation
draw also depends on specimen order. Use the original order when available.
Menus: inputs = Table 4, backbones = Table 5, pca = Appendix I,
lofo = F1–F3, lofo-inputs = F4–F5. For any menu, --model all fits all rows.
Use --predictions with a new CSV path outside the checkout to export predictions.
Modules Metrics_core and Spatial_validation expose paired tests, moisture groups,
spatial autocorrelation and kriging. Those analyses require the corresponding
extra inputs (e.g. water contents or field-image coordinates and masks).
Optional packages: thop for profiling, pillow for maps and onnx for export.
Use compatible torch/torchvision builds. The reference stack used torch
2.11.0.dev20260205+cu128, torchvision 0.25.0.dev20260205+cu128, timm 1.0.27,
NumPy 2.4.2 and SciPy 1.17.0. Swin uses timm pretrained
weights by default. Use --no-pretraining for offline architecture checks only.

复核可直接使用公开的 S1。训练时另行提供与清单编号相同的 NPZ，样本文件名为
编号加 .npz。默认只向终端输出；导出路径须位于仓库之外。图像按八个波段排列，
Vis–NIR 按波长升序，SWIR 按五次独立照明排列。特殊输入格式见数据模块。
"""

import argparse
import json
from pathlib import Path

import numpy as np
from Data_PublicSampleDatabase import S1, manifest, split
from Metrics_core import check_s1, field_bootstrap, metrics, paired_backbones, summarize
from Train_config import experiments


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["list", "audit", "split", "train", "profile"])
    parser.add_argument("--menu", choices=experiments(), default="main")
    parser.add_argument("--model", help="Name from list, or all for an entire menu")
    parser.add_argument("--manifest", type=Path, default=S1)
    parser.add_argument("--data", type=Path, help="External specimen directory")
    parser.add_argument(
        "--round", type=int, help="Only one 1-based round. Defaults to all for training."
    )
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, help="Override the model-specific batch size")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-pretraining", action="store_true")
    parser.add_argument(
        "--mask", action="store_true", help="Appendix H sensitivity tests on the full eight-fold model"
    )
    parser.add_argument(
        "--onnx-dir", type=Path, help="Optional external directory for one selected graph per round"
    )
    parser.add_argument("--predictions", type=Path, help="Optional new CSV outside this repository")
    args = parser.parse_args(argv)
    if args.action in ("train", "profile") and not args.data:
        parser.error("Sensor data required. Use audit for the public table alone.")
    if not 1 <= args.epochs <= 1000 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("Invalid epochs or batch size")
    if args.mask and (args.menu != "main" or args.model not in (None, "3HF")):
        parser.error("Use --menu main --model 3HF for masking")
    return args


def compare(samples, y, outputs, menu):
    """Compare only complete paired predictions. / 所有差值使用同一观测清单，正数表示候选模型更优。"""
    fields = np.array([s.field for s in samples])
    folds = np.array([s.fold for s in samples])
    out = {}
    if menu == "inputs":
        out["image_to_full"] = field_bootstrap(y, outputs["image"], outputs["3HF"], fields)
    if menu == "lofo-inputs":
        for left, right in [("image", "image-swir"), ("image", "3HF"), ("image-swir", "3HF")]:
            out[left + "_to_" + right] = field_bootstrap(
                y, outputs[left], outputs[right], fields, exact=False
            )
    if menu == "pca":
        for left, right in ("AB", "BC", "CD", "DE", "AE"):
            s1 = summarize(y, outputs[left], folds)
            s2 = summarize(y, outputs[right], folds)
            values = {m: s1["pooled"][m] - s2["pooled"][m] for m in ("RMSE", "MAE")}
            values["folds_lower_rmse"] = sum(
                s1["by_group"][f]["RMSE"] > s2["by_group"][f]["RMSE"] for f in s1["by_group"]
            )
            out[left + "_to_" + right] = values
    if menu == "backbones":
        out = paired_backbones(
            y, outputs["3HF"], {n: z for n, z in outputs.items() if n != "3HF"}, folds
        )
    return out


def dispatch(args):
    menus = experiments()
    if args.action == "list":
        return {k: list(v) for k, v in menus.items()}
    if args.action == "audit":
        return check_s1(args.manifest)
    rows = manifest(args.manifest)
    menu = menus[args.menu]
    name = args.model or next(iter(menu))
    if name != "all" and name not in menu:
        raise ValueError("Unknown configuration. Run list for names.")
    jobs = list(menu.values()) if name == "all" else [menu[name]]
    lofo = jobs[0].lofo
    rounds = range(1, jobs[0].rounds + 1) if args.round is None else [args.round]
    if args.action == "profile" and args.round is None:
        rounds = [1]
    splits = [split(rows, r, lofo) for r in rounds]
    if args.action == "split":
        return {
            s.held_out: dict(training=len(s.train), validation=len(s.validation), test=len(s.test))
            for s in splits
        }
    import torch
    from Train_config import build_model
    from Train_core import SoilSamples, fit_prior, profile, train_one
    from Train_export_onnx import external_folder

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.onnx_dir:
        external_folder(args.onnx_dir)
    if args.predictions:
        external_folder(args.predictions.parent)
        if args.predictions.exists():
            raise FileExistsError("Use a new CSV name")
    if args.action == "profile":
        out = {}
        for spec in jobs:
            data = SoilSamples(args.data, rows, spec.side, spec.inputs)
            prior = fit_prior(spec, data, splits[0])
            model = build_model(spec, prior, pretrained=False)
            out[spec.name] = profile(model, spec.side, device)
            del model
        return out
    y = np.full(len(rows), np.nan)
    predictions = {}
    for s in splits:
        # One training-only prior per resolution per round. No reuse across folds.
        # 各输入对照在同一轮内共享训练图像先验，换折即清空。
        priors = {}
        test = np.array(s.test)
        for spec in jobs:
            dest = None
            if args.onnx_dir:
                dest = args.onnx_dir / f"{args.menu}_{spec.name}_{s.held_out}.onnx"
            values, outputs = train_one(
                spec,
                s,
                rows,
                args.data,
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                workers=args.workers,
                pretrained=not args.no_pretraining,
                priors=priors,
                masking=args.mask,
                export=dest,
            )
            if not np.isnan(y[test]).all() and not np.array_equal(y[test], values):
                raise ValueError("Reference mismatch")
            y[test] = values
            for key, estimate in outputs.items():
                p = predictions.setdefault(key, np.full(len(rows), np.nan))
                if np.isfinite(p[test]).any():
                    raise ValueError("Repeated test prediction")
                p[test] = estimate
    ix = np.array(sorted(i for s in splits for i in s.test))
    if args.round is None and len(ix) != len(rows):
        raise ValueError("Incomplete test coverage")
    g = np.array([s.field if lofo else s.fold for s in rows])[ix]
    result = {k: summarize(y[ix], v[ix], g) for k, v in predictions.items()}
    if name == "all" and args.round is None:
        result["paired"] = compare(rows, y, predictions, args.menu)
    if args.mask:
        ref = predictions["3HF"][ix]
        base = metrics(y[ix], ref)
        for k, v in predictions.items():
            if k == "3HF":
                continue
            difference = v[ix] - ref
            result[k]["sensitivity"] = {
                "higher": int((difference > 0).sum()),
                "mean_shift": float(difference.mean()),
                **{m: result[k]["pooled"][m] - base[m] for m in ("RMSE", "MAE")},
            }
    if args.predictions:
        import csv

        with args.predictions.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Sample ID", "Field", "Test group", "SOC_g_kg", *predictions])
            for j, i in enumerate(ix):
                writer.writerow(
                    [rows[i].key, rows[i].field, g[j], y[i], *[v[i] for v in predictions.values()]]
                )
    return result


def main(argv=None):
    print(json.dumps(dispatch(arguments(argv)), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
