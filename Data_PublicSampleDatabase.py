"""Public specimen IDs, optical correction and held-out partitions.

公开表只定义编号和测试折。训练输入必须另外提供，绝不以预测列或位置为特征。
Use one NPZ per specimen with the same public ID as the manifest, e.g. A-0001.npz.
The 'image', 'hyper', 'nir' keys contain corrected CHW images, Vis–NIR and SWIR.
Alternatively supply raw arrays as PREFIX_sample, PREFIX_white, PREFIX_dark.
'labels' contains a single unrounded laboratory SOC value in g/kg.
"""

import csv
import random
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

SEED = 20260317
IMAGE_NM = (485, 545, 585, 655, 770, 875, 940, 1000)
SWIR_NM = (1140, 1220, 1350, 1450, 1700)
VIS_NIR_NM = tuple(range(350, 1031))
S1 = Path(__file__).resolve().with_name("Table_S1.xlsx")
FIELD_ORDER = tuple("GFEDCAB")


@dataclass(frozen=True)
class Sample:
    key: str
    field: str
    fold: int  # 1-based test fold


@dataclass(frozen=True)
class Split:
    run: int
    held_out: str
    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]


def stable_fold(identifier, seed=SEED):
    """Original-ID protocol for independent collections only. Do not rehash S1 IDs.
    新数据按稳定编号划分；表 S1 的编号经过重排，必须直接读取公布的折号。
    """
    text = f"{seed}::sample::{identifier.strip().upper()}"
    return int(sha256(text.encode("utf-8")).hexdigest()[:16], 16) % 8 + 1


def s1_rows(path=S1):
    """Read the seven public columns without evaluating formulas. / 仅读取公开列。"""
    from openpyxl import load_workbook

    wb = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = wb["Samples"]
        rows = sheet.iter_rows(min_row=6, min_col=2, max_col=8, values_only=True)
        if next(rows)[:3] != ("Sample ID", "Field", "Test fold"):
            raise ValueError("Expected the public S1 header in B6:H6")
        yield from (r for r in rows if r[0] is not None)
    finally:
        wb.close()


def manifest(path=S1):
    """Use S1 or a separate CSV with Sample ID, Field and optional Test fold.
    独立数据的 CSV 只允许整列给出折号或整列省略。输入行顺序应保持固定。
    """
    path = Path(path)
    if path.suffix.lower() == ".xlsx":
        data = [(key, field, fold) for key, field, fold, *_ in s1_rows(path)]
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            data = [(r["Sample ID"], r["Field"], r.get("Test fold", "")) for r in csv.DictReader(f)]
    if not data or len({str(row[0]) for row in data}) != len(data):
        raise ValueError("Manifest is empty or specimen IDs are not unique")
    hash_ids = all(not str(row[2] or "").strip() for row in data)
    result = []
    for key, field, fold in data:
        key = str(key).strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or not field:
            raise ValueError("Use an anonymous, unique alphanumeric sample key and a field")
        if hash_ids:
            if path.suffix.lower() == ".xlsx" or re.fullmatch(r"[A-G]-\d{4}", key):
                raise ValueError("Supply the published test folds for renumbered specimens")
            run = stable_fold(key)
        else:
            match = re.fullmatch(r"(?:fold)?0?([1-8])", str(fold).strip(), flags=re.I)
            if not match:
                raise ValueError("Each test fold must be Fold01 through Fold08")
            run = int(match.group(1))
        result.append(Sample(key, str(field).strip(), run))
    if len({s.key.casefold() for s in result}) != len(result):
        raise ValueError("Duplicate sample ID after normalization")
    return result


def split(samples, run, lofo=False):
    """Fixed test fold and cyclic validation, or a complete held-out field.
    地块按附录 F 顺序留出，验证只抽自其余地块。抽样顺序依赖清单行序。
    """
    if not 1 <= run <= (7 if lofo else 8):
        raise ValueError("Round out of range")
    if lofo:
        groups = {f: [i for i, s in enumerate(samples) if s.field == f] for f in FIELD_ORDER}
        if not all(groups.values()) or sum(map(len, groups.values())) != len(samples):
            raise ValueError("LOFO requires all seven field codes A–G")
        name = FIELD_ORDER[run - 1]
        test = groups[name]
        pool = [i for f in FIELD_ORDER if f != name for i in groups[f]]
        random.Random(SEED + 7919 * run).shuffle(pool)
        n = max(1, min(len(pool) - 1, round(0.25 * len(pool))))
        val, train = sorted(pool[:n]), sorted(pool[n:])
    else:
        name = f"Fold{run:02d}"
        test = [i for i, s in enumerate(samples) if s.fold == run]
        val = [i for i, s in enumerate(samples) if s.fold == run % 8 + 1]
        excluded = set(test + val)
        train = sorted(
            (i for i in range(len(samples)) if i not in excluded), key=lambda i: samples[i].fold
        )
    if not train or not val or not test:
        raise ValueError("Empty partition")
    return Split(run, name, tuple(train), tuple(val), tuple(test))


def correct(sample, white, dark):
    """Appendix A. Apply the corresponding white/dark readings before resizing.
    扣暗后按采集组的白参考校正，偏移只用于分母；不对光谱波长另行筛选。
    """
    x, w, d = (np.asarray(a, dtype=np.float64) for a in (sample, white, dark))
    return ((x - d) / (w - d + 1e-8)).astype(np.float32)


def _read_signal(data, name):
    if name in data.files:
        return np.asarray(data[name], dtype=np.float32)
    signals = [data[name + "_" + k] for k in ("sample", "white", "dark")]
    if name == "nir":
        # Five sequential SWIR channels, optionally ten ADC readings per channel.
        # 十次 ADC 的无符号整数均值先于暗白校正，不构成独立样本。
        signals = [
            np.asarray(a, dtype=np.uint32).sum(-1) // 10 if a.shape == (5, 10) else a for a in signals
        ]
    return correct(*signals)


class SoilSamples:
    """Load only the active signals. S1 predictions and coordinates never enter the network.
    使用模型对应的整幅图像尺寸，样本标签来自独立 NPZ 的未截断化验值。
    """

    def __init__(self, root, samples, side, inputs):
        self.root = Path(root)
        if (self.root / "samples").is_dir():
            self.root = self.root / "samples"
        self.samples = samples
        self.side = side
        self.inputs = tuple(inputs)
        if not self.root.is_dir():
            raise FileNotFoundError("An external directory of specimen NPZ files is required")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        import torch
        from torch.nn import functional as F

        key = self.samples[index].key
        with np.load(self.root / (key + ".npz"), allow_pickle=False) as data:
            if "sample_id" in data.files and str(data["sample_id"].item()) != key:
                raise ValueError("Specimen ID mismatch")
            if "target_names" in data.files and list(data["target_names"].reshape(-1)) != ["SOC"]:
                raise ValueError("Only SOC in g/kg is supported")
            label = np.asarray(data["labels"], dtype=np.float32).reshape(-1)
            if label.size != 1 or not np.isfinite(label).all():
                raise ValueError("Expected one finite laboratory SOC label")
            result = {"label": torch.tensor(label[0], dtype=torch.float32)}
            for name in self.inputs:
                x = _read_signal(data, name)
                if not np.isfinite(x).all():
                    raise ValueError("Non-finite optical signal")
                if name == "image":
                    if x.ndim != 3 or x.shape[0] != 8:
                        raise ValueError("Expected eight full frames, CHW")
                    z = torch.from_numpy(x)
                    if z.shape[-2:] != (self.side, self.side):
                        z = F.interpolate(
                            z[None], size=(self.side, self.side), mode="bilinear", align_corners=False
                        )[0]
                else:
                    if x.size != {"hyper": 681, "nir": 5}[name]:
                        raise ValueError("Expected 681 Vis–NIR values or five SWIR intensities")
                    z = torch.from_numpy(x.reshape(-1))
                result[name] = z
        return result
