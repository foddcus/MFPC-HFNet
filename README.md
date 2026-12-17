# MFPC-HFNet

MFPC-HFNet predicts soil organic carbon (SOC) from multispectral images, Vis–NIR spectra and five SWIR measurements of field-moist soil. This repository contains the model, training and evaluation code, and Supplementary Table S1. 原始传感器数据和未截断化验值不随本仓库发布。

## 快速检查 / Quick start

Python 3.12 is recommended. Install compatible PyTorch and torchvision builds for your CPU or CUDA environment.

```bash
python -m pip install numpy scipy openpyxl torch torchvision timm pillow
python -B Train_main.py audit
python -B Train_main.py list
python -B Train_main.py split --menu lofo
python -B -m unittest test_protocol
```

`audit` recalculates approximate SOC errors from the values archived in [Table S1](Table_S1.xlsx). The table contains measured and out-of-fold predicted SOC in g/kg, actual sampling coordinates as displayed in the table, public specimen IDs, field codes and test folds. Training uses only the public IDs, field codes and fold assignments from S1. Coordinates and predictions are not features, and the truncated SOC values in S1 are not training labels.

## 训练与复现 / Training and reproduction

Supply an external directory with one NPZ per specimen, named after its manifest ID (for example, `A-0001.npz`). Each file contains the unrounded laboratory SOC label (`labels`, g/kg) and the active sensor arrays. See [Data_PublicSampleDatabase.py](Data_PublicSampleDatabase.py) for the corrected array keys (`image`, `hyper`, `nir`), channel order and the raw sample/white/dark alternative.

```bash
python -B Train_main.py train --data /path/to/npz --menu main --model 3HF --round 1
python -B Train_main.py train --data /path/to/npz --menu lofo-inputs --model all
python -B Train_main.py --help
```

- Eight-fold runs use the S1 test folds, the next fold for validation and the six remaining folds for training. Leave-one-field-out (LOFO) holds out an entire field for testing, with validation drawn from the other fields; the exact validation draw depends on specimen order.
- For a separate collection, use `--manifest /path/to/manifest.csv` with `Sample ID`, `Field` and optional `Test fold`. Do not rehash the renumbered S1 IDs.
- PCA priors are fitted on the training partition of each run. The image branch uses a Laplacian pyramid with fold-fitted PCA, PCASE, a shared low-dimensional encoder, and child-to-parent fusion; the full model combines image features with the Vis–NIR and SWIR branches.
- Use `list` for the architecture, backbone, input, PCA and LOFO menus. Optional prediction CSV and ONNX exports must go outside this checkout. ONNX export requires `onnx`; profiling requires `thop`. Some backbone configurations require pretrained weights; see `--no-pretraining` for offline architecture checks.

## 历史版本 / Previous package

The previous training entry points, database-rebuild scripts, PCA artifact and guide remain available in the [previous revision](https://github.com/foddcus/MFPC-HFNet/tree/64dffba3fc50cd0e60fe37ed1b871659407166ff). Use that revision for the older workflow; its CLI, data contract and PCA artifacts are not interchangeable with this package.
