# AdaTAC

**Adaptive Temporal Aggregation and Compression for Crop Mapping from Satellite Image Time Series**

[Quick start](#quick-start) · [Data](data/README.md) · [Weights](weights/README.md) · [Training](docs/training.md) · [Post-training](docs/posttraining.md) · [Evaluation](docs/evaluation.md) · [Results](results/current/README.md)

AdaTAC compresses a season of Sentinel-2 observations into one feature map before running a spatial U-Net. In each of 24 ordered windows, the model estimates a pixel's feature level and local trend. This preserves the difference between rising and falling trajectories with similar means.

![Workflow showing two independent datasets, single-model inference, optional candidate reranking and evaluation](assets/workflow.png)

[Workflow PDF](assets/workflow.pdf) · [Network architecture PDF](assets/architecture.pdf)

## Results

Each dataset has its own trained models. PASTIS uses test fold 1. MTLCC uses split 0 and the fixed evaluation set. GFLOPs and latency refer to one map with 46 and 36 observations, respectively.

| Method | PASTIS mIoU (%) | GFLOPs | ms | MTLCC mIoU (%) | GFLOPs | ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| U-TAE | 64.850 | 140.49 | 32.49 | 87.113 | 3.96 | 4.12 |
| TSViT | 66.215 | 710.42 | 96.17 | 85.389 | 17.24 | 2.03 |
| VistaFormer | 66.605 | 59.90 | 21.75 | 87.432 | 1.41 | **1.93** |
| Exchanger + U-Net | 68.469 | 849.66 | 146.32 | 91.055 | 24.26 | 4.58 |
| Exchanger + Mask2Former | 66.403 | 907.11 | 156.50 | 88.621 | 26.36 | 11.51 |
| AdaTAC | 67.386 | **16.06** | **9.18** | 89.700 | **0.54** | 2.00 |
| AdaTAC (post-trained) | **71.032** | 215.97 | 53.77 | **91.260** | 7.05 | 11.32 |

**AdaTAC** has the lowest computation of the seven methods on both datasets. Each additional observation costs roughly one fortieth as many operations as in U-TAE. This ratio describes the [per-date increment](docs/computation.md).

**AdaTAC (post-trained)** uses probability maps from AdaTAC and four structural variants. It ranks three candidate classes per pixel. On the main tests, mIoU increases by 3.65 and 1.56 percentage points at an extra 44.59 and 9.32 ms per map. [Fit the reranker](docs/posttraining.md) or use its [released parameters](weights/posttrained/README.md).

[Dataset splits](results/current/table1_datasets.csv) · [Ablations](results/current/table2_ablations.csv) · [Accuracy, time and compute](results/current/table3_performance.csv) · [Extensions](results/current/table4_extensions.csv) · [Missing observations](results/current/table5_gaps.csv)

## Quick start

Run these commands from the repository root. Use Python 3.9+ and a compatible [PyTorch build](https://pytorch.org/get-started/locally/). The result checks only need NumPy.

```bash
git clone https://github.com/xiaoyuyuyu114514/AdaTAC.git
cd AdaTAC
python -m pip install -r requirements.txt
python scripts/check_current.py
python -m unittest discover -s tests
```

### Run a small example

This downloads one independently readable part of the PASTIS extension and the five PASTIS checkpoints. The scores here cover only that part.

```bash
python -m adatac.fetch weights pastis:posttrained
python -m adatac.fetch france --year 2019 --site Angers --part 1
python -m adatac.evaluate france --data downloads/france --site Angers --year 2019 --partial --post-trained --save-maps runs/angers
```

### Reproduce the main tests

The original datasets are large. Use `--list` with any download command to preview file sizes. Point `--data` to an existing archive to skip the corresponding download.

```bash
python -m adatac.fetch weights posttrained
python -m adatac.fetch pastis
python -m adatac.fetch mtlcc
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --output runs/pastis.json
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --post-trained --output runs/pastis-post.json
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --output runs/mtlcc.json
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --post-trained --output runs/mtlcc-post.json
```

CPU and CUDA inference are supported. For accelerated PASTIS inference on a compatible CUDA installation, follow the [backend notes](docs/posttraining.md). To train the single model or its variants, see [training](docs/training.md).

## Architecture

The **adaptive window aggregator** combines a patch-level date prior with pixel-level content scores. The **temporal compressor** uses convolutions over neighboring windows and projects the result to 64 channels. The **regional prototype classifier** pools class-specific features within each patch and corrects the initial pixel scores.

![AdaTAC architecture for PASTIS, including date-aware aggregation, temporal compression and prototype correction](assets/architecture.png)

## Data and code

| Resource | Access |
| --- | --- |
| PASTIS | [Zenodo](https://zenodo.org/records/5012942) |
| MTLCC and the MTLCC extension | [Zenodo](https://zenodo.org/records/5712933) |
| PASTIS extension | [Sentinel-2 imagery and annual crop labels, 2019–2024](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/tag/france-v1.0) from ten additional French study areas |
| Base and ablation models | [Release](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/tag/weights-v1.0) and [checkpoint registry](weights/README.md) |
| Reranker weights | [PASTIS](weights/posttrained/pastis) and [MTLCC](weights/posttrained/mtlcc), included in this checkout |
| Other methods | [Upstream implementations and comparison settings](docs/baselines.md) |

Cite [the software](CITATION.cff) and the data providers. The original code is distributed under the [MIT license](LICENSE). The figures include PASTIS and MTLCC examples. The PASTIS extension contains modified Copernicus Sentinel data and annual labels derived from the French RPG. See [data attribution and terms](DATA_NOTICES.md).
