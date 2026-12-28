# Datasets

## Original benchmarks

| Dataset | Official files | Input |
| --- | --- | --- |
| [PASTIS](https://zenodo.org/records/5012942) | [PASTIS.zip](https://zenodo.org/records/5012942/files/PASTIS.zip?download=1) | 2,433 Sentinel-2 time series, 10 bands, 128 × 128 |
| [MTLCC](https://zenodo.org/records/5712933) | [data_IJGI18.zip](https://zenodo.org/records/5712933/files/data_IJGI18.zip?download=1) | Bavaria, 13 bands, 24 × 24 and 48 × 48, 2016–2017 |

Use `python -m adatac.fetch pastis` or `python -m adatac.fetch mtlcc`. The downloader checks archive sizes and the publishers' MD5 values in [benchmarks.json](benchmarks.json). Pass the original ZIP to `--data`. PASTIS also works with the extracted folder containing `DATA_S2`, `ANNOTATIONS` and `metadata.geojson`. For MTLCC, `test_fold0` in the original tile list is the validation set. `eval` is the held-out test set. Raw label 0 is ignored. [Class maps and normalization](../configs) use the channel groups in the original order.

| Study | Training | Validation | Testing |
| --- | ---: | ---: | ---: |
| PASTIS fold 1 | 1,450 | 496 | 487 |
| MTLCC 2016 split 0, 24 × 24 | 27,053 | 8,519 | 8,391 |
| MTLCC extension, 48 × 48 | — | — | 1,540 |

The MTLCC extension uses the same year and model weights as the main test. Both grids cover overlapping areas. The missing-observation study uses the 1,290 extension patches with 36 dates. The 2017 data in the archive are outside the current comparison.

[PASTIS splits](splits/pastis.json) use the author's metadata fold IDs. [MTLCC splits](splits/mtlcc.json) list the fixed evaluation IDs and the validation groups. The supplementary groups 2, 4, 6 and 8 partition the rest of the original development set into disjoint validation areas. They retain the same test IDs. Labels are mapped in the order of the published `classes.txt`. MTLCC channel groups at 20 m and 60 m are bilinearly aligned to the 10 m grid. PASTIS uses the mean of the supplied fold-wise means and standard deviations for each split. The PASTIS extension uses the statistics of training folds 2, 3 and 4.

## PASTIS extension

[Release](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/tag/france-v1.0) · [ZIP inventory](archives.json) · [Patch index](patches.csv) · [Scene IDs and calibration](calendar.json) · [Archive checksums](SHA256SUMS) · [Sample checksums](patches.sha256)

The release contains 347 independent ZIPs totalling 39.85 GiB. A single part is sufficient to inspect examples. Annual labels are stored in the same file as the corresponding imagery. No concatenation is needed. Use unaccented site keys in commands, e.g. `Chalons` and `Loudeac`.

```bash
python -m adatac.fetch france --list
python -m adatac.fetch france --site Angers --year 2019 --part 1
python -m adatac.fetch france --site Beauce
python -m adatac.fetch france
```

| Crop year | Patch sequences |
| --- | ---: |
| 2019 | 618 |
| 2020 | 615 |
| 2021 | 615 |
| 2022 | 616 |
| 2023 | 611 |
| 2024 | 611 |
| **Total** | **3,686** |

The French extension covers Angers, Arras, Beauce, Châlons, Fleurance, Loudéac, Marmande, Pauillac, Uzerche and Valence. Each observation sequence and its annual label raster refer to one 128 × 128 patch. Year-by-year map scores use the same 606 locations and the intersection of valid pixels across all six years. Crop labels are specific to each year. A common location can change crop.

### Imagery and reference labels

- [Study extents and selection settings](sites.csv) list the WGS84 bounding box, source layer and catalogue counts for each site and crop year.
- [Scene inventory](scenes.csv) links every selected site-date record to its original [Earth Search Sentinel-2 L2A item](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a). The 3,000 selections refer to 2,814 distinct items because seasons can overlap.
- [RPG code mapping](rpg_classes.csv) provides the processed class ID for each crop code. The annual [French RPG data](https://www.data.gouv.fr/datasets/rpg) are indexed in the [IGN WFS catalogue](https://data.geopf.fr/wfs/ows?service=WFS&version=2.0.0&request=GetCapabilities). The layers are `RPG.2019:parcelles_graphiques` through `RPG.2024:parcelles_graphiques`.

**Acquisition calendar.** The search period runs from September of the preceding year through October of the labelled year. The download stage selected 50 scenes for each site and crop year. Where documented, it screened the catalogue using the scene-wide cloud percentage. A limit of 101 denotes no exclusion on this criterion. Two early site-year records have no stored limit and are left blank. Reported cloud percentages refer to an entire Sentinel-2 scene, not an individual 128 × 128 patch.

**Patch preparation.** A date is retained when valid imagery covers at least 99% of the patch footprint. At this step no further local cloud threshold or cloud mask was applied. Published sequences have 46–50 observations paired with annual labels.

**Classes.** The mapping uses the overlap between annual crop codes and PASTIS classes. A code receives the predominant crop class only when it has at least 100 matching pixels, at least 98% agreement among crop pixels, and at least 60% agreement when pixels labelled void are included. Unsupported codes are assigned 19. Labels are rasterized on the image grid. Overlapping parcels, parcels with less than half their area inside the patch, and pixels outside the valid extent are excluded. Areas outside registered parcels are background. Annual labels can change even at matched locations.

## NPZ fields

| Array | Meaning |
| --- | --- |
| `s2` | Unsigned 16-bit Sentinel-2 values in T × 10 × 128 × 128 order |
| `labels` | Year-specific class map. Background 0, crops 1–18, ignore 19 |
| `dates` | ISO acquisition dates, sorted |
| `bands` | B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12 |
| `transform` | Six coefficients of the pixel-to-map affine transform |
| `crs` | Projected coordinate system |

The calendar supplies per-date and per-band multiplicative and additive corrections. Apply these to the stored values in floating point before standardizing. The model's time origin is September 1 of the preceding year.

The [common pixel mask](splits/france_support.npz) contains the patch stems in `ids` and Boolean arrays of shape 606 × 120 × 120 in `valid`. Each pixel is true only if its reference label was available in every crop year. This allows one-year evaluations on the common footprint without downloading the other five years.

## Observation protocols

[PASTIS date masks](splits/pastis_gaps.json) and [MTLCC date masks](splits/mtlcc_gaps.json) store the retained zero-based indices, acquisition dates, calendar membership and continuous-gap pooling weights. For PASTIS, the four-month calendar experiment removes dates only in the specified months of 2019. [Reproduction commands](../docs/evaluation.md) · [Provenance and terms](../DATA_NOTICES.md)
