# AdaTAC

**Adaptive Temporal Aggregation and Compression for Crop Mapping from Satellite Image Time Series**

[Model weights](weights/README.md) · [Datasets](data/README.md) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Results](results/README.md)

AdaTAC summarizes a season of Sentinel-2 observations before running a spatial encoder–decoder. Each patch has 24 ordered time windows. For each pixel the model estimates a weighted feature mean and a local change within each window. Temporal convolutions combine adjacent windows into a single feature map.

![The adaptive time windows, temporal compression and regional correction in AdaTAC](assets/architecture.png)

## Main results

Test mIoU and network computation for one complete map. PASTIS uses test fold 1. MTLCC uses the fixed 2016 evaluation set after training on split 0.

| Model | PASTIS mIoU (%) | 46 dates (GFLOPs) | MTLCC mIoU (%) | 36 dates (GFLOPs) |
| --- | ---: | ---: | ---: | ---: |
| AdaTAC | 67.386 | 16.06 | 89.70 | 0.54 |
| VistaFormer | 66.605 | 59.90 | 87.43 | 1.41 |
| U-TAE | 64.850 | 140.49 | 87.11 | 3.96 |
| TSViT | 66.215 | 710.42 | 85.39 | 17.24 |
| Exchanger + U-Net | **68.469** | 849.66 | **91.06** | 24.26 |
| Exchanger + Mask2Former | 66.403 | 907.11 | 88.62 | 26.36 |

AdaTAC uses 128 × 128 inputs on PASTIS and 24 × 24 on MTLCC here. Doubling the number of observations from 23 to 46 and from 18 to 36 increases its computation by 11.8% and 9.7%, respectively. [How cost scales with sequence length](docs/computation.md) · [All five PASTIS tile sizes, OA and measured times](results/single_models.csv)

The validation-selected class-weighted ensembles reach **70.251%** on PASTIS and **91.176%** on MTLCC. The model count, selection rule and inference cost are in [Table 5](results/ensembles.csv). The paper reports the separate eight- and nine-member combinations used for the observation-gap and transfer experiments.

## Quick start

Use Python 3.9 or newer with a [PyTorch build for your device](https://pytorch.org/get-started/locally/). Run commands from the repository root. CPU inference is supported.

```bash
git clone https://github.com/xiaoyuyuyu114514/AdaTAC.git
cd AdaTAC
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

### Try a French site

The following commands download one checkpoint and one independently readable part of the 2019 Angers data. The example scores only that part. Predicted class maps are written as NumPy arrays.

```bash
python -m adatac.fetch weights pastis-f1-adatac-128
python -m adatac.fetch france --year 2019 --site Angers --part 1
python -m adatac.evaluate france --data downloads/france --year 2019 --site Angers --partial --save-maps runs/angers --output runs/angers.json
```

### Reproduce the two single-model scores

Download the original datasets from their maintainers. To preview file sizes, add `--list` to the download commands. The readers accept the original ZIPs.

```bash
python -m adatac.fetch weights main
python -m adatac.fetch pastis
python -m adatac.fetch mtlcc
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --output runs/pastis.json
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --output runs/mtlcc.json
```

## Data and models

| Resource | Contents | Download |
| --- | --- | --- |
| PASTIS | 2,433 French patches, Sentinel-2, 2018–2019 | [Original archive](https://zenodo.org/records/5012942) |
| MTLCC | Bavarian land cover, 2016 and 2017 | [Original archive](https://zenodo.org/records/5712933) |
| French extension | 3,686 image sequences with annual crop labels, ten areas, 2019–2024 | [France v1.0](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/tag/france-v1.0) |
| AdaTAC | 22 checkpoints used in the paper, 13 additional fold checkpoints and class weights | [Weights v1.0](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/tag/weights-v1.0) |

[Scene links](data/scenes.csv) · [French crop codes](data/rpg_classes.csv) · [Data splits and observation masks](data/splits) · [Class names, input bands and normalization](configs) · [Third-party baseline sources](docs/baselines.md)

## Citation and terms

Use [CITATION.cff](CITATION.cff) for the software. The original implementation is available under the [MIT license](LICENSE). Please cite the data providers independently. The illustration includes PASTIS data. The French extension contains modified Copernicus Sentinel data 2018–2024 and labels derived from the French RPG. See [data attribution and terms](DATA_NOTICES.md).
