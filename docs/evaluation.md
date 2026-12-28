# Reproducing the evaluations

Run from the project root. [Fetch the datasets](../data/README.md) and choose the [single or post-trained checkpoints](../weights/README.md). `python -m adatac.fetch weights posttrained` covers both predictors for both datasets.

## Main test sets

```bash
python -m adatac.evaluate pastis --data downloads/PASTIS.zip
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --post-trained
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --post-trained
```

PASTIS uses training folds 2–4, validation fold 5 and test fold 1. MTLCC uses split 0 and the original fixed evaluation set. The main PASTIS input is the full 128 × 128 image. The main MTLCC evaluation uses the 24 × 24 grid. To test a variant, specify its [checkpoint ID](../weights/README.md), e.g. `--model pastis-f1-v3-128`. A reranker must be tested on held-out data because its scoring heads use validation labels during fitting.

Use `--output runs/result.json` to save pooled counts, per-class IoUs, mIoU and OA. `--save-maps runs/maps` writes one NumPy label map per sample. Use `--limit 10` to check a small subset. The [reference counts](../results/current/evidence) and `python scripts/check_current.py` allow a separate check without the imagery.

## Missing observations

The PASTIS study uses all 487 test patches. The MTLCC study uses 1,290 extension patches with 36 observations. For this reason the MTLCC all-date score in [Table 5](../results/current/table5_gaps.csv) differs from the scores in Tables 3 and 4.

```bash
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --gap random50 --post-trained
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --gap continuous50 --post-trained
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --gap m04
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --gap m06
```

| Selection | Retained observations |
| --- | --- |
| `--gap full` | Complete series on the same evaluation subset |
| `--gap random50` | Average over ten archived random masks. Use 10 to 90 in steps of ten. |
| `--gap p50_r01` | First random mask at 50% missing |
| `--gap continuous50` | Remove a contiguous half of each series. Average over all possible starts with equal weight per start in each local calendar. |
| `--gap m01` through `--gap m09` | Omit four calendar months from January–April to September–December in the target year. `m04` removes April–July and `m06` removes June–September. |

The [PASTIS](../data/splits/pastis_gaps.json) and [MTLCC](../data/splits/mtlcc_gaps.json) masks fix the dates for every model. Each repetition pools pixel counts before computing mIoU. The final score averages the repetition scores. PASTIS calendars span parts of two years, so the calendar mask applies to the target year only.

## Extension sets

```bash
python -m adatac.fetch france
python -m adatac.evaluate france --data downloads/france --year 2019 --paired --post-trained
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --side 48 --post-trained
```

For the **PASTIS extension**, repeat the France command for 2019 through 2024. `--paired` uses the [common support](../data/splits/france_support.npz) across the 606 locations in all ten regions. Pool counts over the regions for each year, then average the six annual scores. The labels can change between years. [Annual scores](../results/current/evidence/pastis_extension_years.csv) and [site scores](../results/current/evidence/pastis_extension_sites.csv) are available separately. To check one site, add `--site Angers`. For an incomplete download, add `--partial`.

For the **MTLCC extension**, apply the same split-0 weights to all 1,540 held-out patches on the 48 × 48 grid. Its footprint overlaps the main set. This is a same-region evaluation. Omit `--post-trained` in either command for the single model.

## Scoring

For PASTIS, the network outputs a 128 × 128 map. Scores use the common upper-left 120 × 120 field. The 18 agricultural classes and background are scored, and reference label 19 is ignored. MTLCC scores 17 remapped classes on the full field with unknown targets excluded. Confusion rows are reference labels. The final column counts out-of-class predictions on valid pixels. Compute OA as correct pixels divided by all valid pixels. Average IoU over classes with reference support.

The default configurations preserve the evaluation batch and arithmetic used for each test. Hardware and kernel choices may affect borderline pixels. The [classifier documentation](posttraining.md) describes the two post-training backends. The older `--ensemble` modes remain available for [historical class-weighted runs](../results/README.md).
