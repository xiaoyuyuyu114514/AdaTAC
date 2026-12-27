# AdaTAC

**Adaptive Temporal Aggregation and Compression for Crop Mapping from Satellite Image Time Series**

AdaTAC learns a sequence of ordered time windows for each image patch. Within each window, an individual pixel has its own observation weights. Weighted feature means and local changes are compressed before one spatial encoder–decoder pass.

## Study datasets

| Dataset | Task | Source |
| --- | --- | --- |
| PASTIS | French crop segmentation, test fold 1 | [Zenodo](https://doi.org/10.5281/zenodo.5012942) |
| MTLCC | Transfer from 2016 to 2017 in Bavaria, split 0 | [Zenodo](https://doi.org/10.5281/zenodo.5712933) |
| French extension | Ten new areas, six crop years | [Dataset documentation](data/README.md) |

See [data sources and attribution](DATA_NOTICES.md). Original software is available under the [MIT license](LICENSE).
