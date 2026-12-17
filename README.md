# MFPC-HFNet

This repository implements the experiments in *Low-Cost Multisource Image and Spectral Sensing for Soil Organic Carbon Prediction in Fresh Black Soil Samples*. The model estimates soil organic carbon (SOC, g/kg) from field-moist soil measured in the laboratory.

**Start with the split checks** if you only have this repository. [Table S1](Table_S1.xlsx) contains public specimen IDs, field codes, fixed test folds, sampling coordinates, measured SOC and a single column of out-of-fold predictions for the full model. The S1 prediction column supports auditing the full model only. It cannot reconstruct the reduced-input models, masking experiments or PCA fits.

## Installation and checks

Use Python 3.12. Run the commands from the repository root. The examples use sibling directories for external inputs and outputs. The `-B` flag keeps bytecode caches out of the checkout.

```sh
python -m pip install numpy openpyxl
python -B Train_main.py audit
python -B Train_main.py split --menu main
python -B Train_main.py split --menu lofo
python -B Train_main.py list
python -B Run_Table4.py --dry-run
```

The audit recalculates approximate eight-fold and pooled metrics from the truncated S1 values. It never fits a model. The split commands print partition sizes. Each launcher accepts `--help` and `--dry-run` without loading sensor files.

For training and the offline tests, install compatible PyTorch and torchvision builds for your hardware. The reference software versions are given in Appendix B.6. The following commands cover a standard environment.

```sh
python -m pip install torch torchvision timm scipy pillow matplotlib
python -B -m unittest test_protocol test_ablations
```

Use `python -m pip install thop onnx` for optional operation counts and ONNX export. Figure 11 uses Times New Roman when available, with a serif fallback. Swin training requests pretrained weights through timm. An offline architecture check can use `--no-pretraining`, which changes the training protocol.

## Experiment launchers

The launchers call [the same training engine](Train_core.py) and [configuration registry](Train_config.py). Each runs all the listed configurations and rounds by default. Select an individual configuration with `--model` or one round with `--round`. A single round cannot produce a complete paired comparison.

| Paper | Command | Comparison |
| --- | --- | --- |
| Table 4 | `python -B Run_Table4.py --data ../sensor_data` | Seven combinations of images, Vis–NIR and SWIR |
| Table 5 | `python -B Run_Table5.py --data ../sensor_data` | Low, 1HF, 2HF and 3HF with their corresponding input resolutions |
| Table 5 and Table D1 | `python -B Run_Table5.py --include-backbones --data ../sensor_data` | Four variants and twenty image-backbone configurations with the same three inputs |
| Tables F1–F3 | `python -B Run_TablesF1_F3.py --data ../sensor_data` | Eighteen configurations evaluated on entire held-out fields |
| Tables F4–F5 | `python -B Run_TablesF4_F5.py --data ../sensor_data` | Images, images plus SWIR, and all inputs under leave-one-field-out validation |
| Table H1 | `python -B Run_TableH1.py --data ../sensor_data` | Unmasked reference, thirteen individual channel masks and the joint 1350/1450 nm mask |
| Tables I1–I2 | `python -B Run_TablesI1_I2.py --data ../sensor_data` | Five capacity-matched PCA configurations at 256 × 256 pixels |

The Table 5 variants use image side lengths of 128, 256, 512 and 1024 pixels for Low through 3HF. Their resolution, frequency content and model size vary together. Appendix I holds the resolution and capacity fixed. Table H1 changes one or two corrected channels at inference with the fitted weights fixed. Table 4 trains each input combination independently.

Training prints JSON to standard output. The optional `--predictions`, `--pca-stats`, `--figure11-dir` and `--onnx-dir` arguments write outside the source tree. Choose fresh paths for every run. No weights, cached priors, logs or experiment outputs are included in the release.

## Inputs

Place one NPZ archive per specimen under `../sensor_data` or its `samples` subdirectory. The filename must be the manifest's `Sample ID` followed by `.npz`. The [loader](Data_PublicSampleDatabase.py) reads only the active sensor branches and the unrounded reference label.

| NPZ key | Shape | Contents |
| --- | --- | --- |
| `labels` | one value | Measured SOC in g/kg, on the oven-dry soil basis |
| `image` | 8 × H × W | Corrected images ordered by 485, 545, 585, 655, 770, 875, 940 and 1000 nm |
| `hyper` | 681 | Corrected Vis–NIR spectrum, 350 through 1030 nm inclusive at 1 nm intervals |
| `nir` | 5 | Corrected SWIR readings ordered by 1140, 1220, 1350, 1450 and 1700 nm |
| `sample_id`, `target_names` | optional | A matching string ID and a single target named `SOC` |

For uncorrected measurements, replace a signal key with three arrays using its suffixes `_sample`, `_white` and `_dark`. The loader applies (sample − dark) / (white − dark + 10⁻⁸) before image resizing. For SWIR, it also accepts five rows of ten ADC readings per array and averages each row using integer division before correction. Store numeric arrays and strings without Python objects.

By default, the loader uses the assignments in S1. The complete Table 4 comparison and the field-resampling menus expect field codes A–G. For the input ablation, the paired field bootstrap is separate from the nine specimen comparisons in Figure 11. For an independent collection, append `--manifest ../sensor_data/manifest.csv`. Use the columns `Sample ID`, `Field` and `Test fold`. Each anonymous ID must occur once. Fold labels may be integers 1–8 or Fold01–Fold08. Independent data with their original stable IDs can omit the fold column and use the seeded hash. **Do not rehash the renumbered IDs in S1.**

## Figure 11

The [paired error analysis](Figure11.py) reads one wide row per specimen. It accepts the full eight-fold Table 4 output in g/kg. To train once and generate the figure directly, run

```sh
python -B Run_Table4.py --data ../sensor_data --predictions ../study_outputs/table4.csv --figure11-dir ../study_outputs/figure11
```

To redraw from the same CSV without retraining, run

```sh
python -B Figure11.py --predictions ../study_outputs/table4.csv --manifest Table_S1.xlsx --out ../study_outputs/figure11_redraw
```

For independent data, replace `Table_S1.xlsx` with the matching manifest. The optional manifest check verifies IDs, fields and test folds. The CSV header is

```text
Sample ID,Field,Test group,SOC_g_kg,spectrum,swir,image,spectrum-swir,image-swir,image-spectrum,3HF
```

For each specimen, signed change equals the baseline absolute error minus the candidate absolute error. A positive value means improvement. Ties contribute to the denominator and signed mean. Only nonzero changes enter the directional histograms.

| Panel | Baseline | Candidate |
| --- | --- | --- |
| a | Vis–NIR | Vis–NIR + SWIR |
| b | Image | Vis–NIR + SWIR |
| c | Vis–NIR | Image + Vis–NIR |
| d | Image | Image + SWIR |
| e | Image | Image + Vis–NIR |
| f | Image | All inputs |
| g | Vis–NIR + SWIR | All inputs |
| h | Image + SWIR | All inputs |
| i | Image + Vis–NIR | All inputs |

The horizontal axis uses 0.1 g/kg bins. Its common upper limit is the 99th percentile of pooled absolute changes, rounded up to a bin boundary with a minimum of 0.5 g/kg. The summary includes the full tails. Gray hatching marks the smaller directional count. Purple and pink show the excess count of improved and worsened specimens, respectively. Black and red dashed lines mark the two conditional mean magnitudes.

The output directory receives the nine-panel figure in PNG, PDF and SVG, a summary CSV with full-sample statistics and tail counts, and a bin-level CSV with the two counts, their overlap and the directional excesses.

## Appendix I

All five groups share H3 and Low, all three sensor inputs, the same split, and projection dimensions, channel budgets and token widths fitted to the screened training subset in each fold. H3 fitting uses the full 256 × 256 candidate grid. The Low layer uses all normalized vectors.

| Group | Projection initialization | Projection updates | Allocation within each layer |
| --- | --- | --- | --- |
| A | Random for H3 and Low | Trainable | Near-equal |
| B | PCA on all H3 and Low vectors | Trainable | Near-equal |
| C | PCA on all H3 and Low vectors | Frozen | Near-equal |
| D | PCA on screened H3 and all Low vectors | Frozen | Near-equal |
| E | PCA on screened H3 and all Low vectors | Frozen | Eigenvalue-weighted |

Group D corresponds to the Table 5 1HF row. The four successive contrasts change initialization, trainability, screening and allocation, respectively. The A-to-E contrast combines these changes. Table I1 uses fold means and sample SDs. Table I2 subtracts the candidate's pooled error from the baseline's pooled error before rounding and counts folds with lower candidate RMSE.

```sh
python -B Run_TablesI1_I2.py --data ../sensor_data --pca-stats ../study_outputs/h3_by_fold.csv
python -B Run_TablesI1_I2.py --data ../sensor_data --fit-only --pca-stats ../study_outputs/h3_fit_only.csv
```

The second command runs only the shared prior fits. The `pca_fit` JSON section reports each fold once, the arithmetic mean, sample SD, minimum and maximum across folds, and the pooled fraction retained. The optional CSV has one row per training fold. A single-fold check reports a null sample SD. The retention percentage uses the screened reference even if a selected group fits all vectors or initializes the projection at random.

| Field | Definition |
| --- | --- |
| `h3_candidates`, `h3_retained` | Counts before and after structural screening |
| `retention_ratio`, `retention_pct` | Retained count divided by candidates, as a fraction and a percentage |
| `all_fit_s` | H3 accumulation and fitting on all vectors |
| `screen_only_s` | The screening call alone, included in `screen_and_fit_s` |
| `screen_and_fit_s` | H3 screening, accumulation and fitting on retained vectors |
| `extra_s` | Screened path time minus all-vector path time |
| `shared_s` | Shared preparation, data access, normalization, Low processing and common overhead |
| `joint_s` | Total elapsed time for the shared work and both H3 paths together |

These offline wall-clock timings depend on hardware and I/O. They exclude training and inference. Do not add the nested screening time to the screened path or multiply shared fits by the number of groups.

## Validation and interpretation

The base seed is 20260317. The eight-fold protocol holds out one test fold and uses the next cyclic fold for validation. All other specimens are used for training. Leave-one-field-out validation holds out G, F, E, D, C, A and B in turn and selects 25% of the remaining specimens for validation. Exact validation membership depends on the input order. Fold-specific normalization and PCA use only training images.

The training loss is the mean squared error with equal specimen weights. Validation RMSE selects the checkpoint. [Metrics_core.py](Metrics_core.py) separates predictive R² from explained variance, reports both pooled and equally weighted group summaries, and implements the paired comparisons. Table F5 uses 10,000 paired whole-field resamples. [Spatial_validation.py](Spatial_validation.py) requires pixel coordinates and field masks for raster maps. S1 longitude and latitude cannot be used directly as image pixels.
