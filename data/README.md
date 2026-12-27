# Data for AdaTAC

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

The input dates span the previous September to October of the labelled year. Each site and year has 50 selected scenes. Patch sequences retain 46–50 dates after spatial coverage checks. No additional patch-level cloud fraction threshold is applied to the retained dates.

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

[Provenance and terms](../DATA_NOTICES.md)
