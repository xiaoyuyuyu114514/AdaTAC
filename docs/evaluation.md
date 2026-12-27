# Evaluation

Start with [the original data](../data/README.md) and run `python -m adatac.fetch weights paper`. This downloads the 22 checkpoints needed for the paper. To select individual files, see the [weight index](../weights/README.md). All examples run from the repository root.

## Single models and ensembles

```bash
python -m adatac.evaluate pastis --data downloads/PASTIS.zip
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --model pastis-f1-adatac-32
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --model pastis-f1-v3-128
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --model mtlcc-f0-v5-24
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --ensemble validation
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --ensemble validation
```

The default single models use the whole map. `--ensemble validation` uses the best validation mIoU, with seven members on PASTIS and six on MTLCC. `--ensemble transfer` uses the eight- or nine-member group from the gap and transfer experiments. To select a specific row in Table 5, use e.g. `--ensemble 8-alt`.

Add `--output runs/metrics.json` to save confusion counts, class IoUs, mIoU and overall accuracy. `--save-maps runs/maps` writes one zero-based class raster per ID as a NumPy array. `--limit 10` is useful for a quick local check.

## Observation gaps

```bash
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --gap random50
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --gap continuous50
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --gap m04 --ensemble transfer
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --gap m04 --ensemble transfer
```

| Argument | Date selection |
| --- | --- |
| `full` | All dates in the same gap-study cohort |
| `random10` through `random90` | Ten archived repetitions per rate, in 10-point steps |
| `p50_r01` | One stored repetition only |
| `continuous50` | A consecutive half of the observations removed at each possible start |
| `m01` through `m09` | Four calendar months removed, January–April through September–December. `m04` is April–July. |

The four French calendars have different numbers of possible block starts. We align the starts by relative position, pool confusion counts across regions, and average the resulting 90 scores by interval width. Each start has equal total weight within its region. The four German calendars have 19 starts each. For MTLCC the gap cohort contains 1,290 maps of 48 × 48 pixels in 2016 with exactly 36 observations. Table 3 uses all 8,391 test maps of 24 × 24 pixels. All masks refer to positions in the retained chronological sequence.

## Transfer

```bash
python -m adatac.evaluate france --data downloads/france --year 2024 --paired --ensemble transfer
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --year 2017 --side 48 --paired --ensemble transfer
```

For France, `--paired` applies the [six-year mask](../data/splits/france_support.npz) to the requested year. Only that year needs to be downloaded. Repeat for 2019 through 2024 and take the arithmetic mean of the six pooled mIoUs. Germany `--paired` uses common labelled pixels at matching positions in 2016 and 2017 for the selected size. Run each year and size separately. Crop labels can change by year. Pairing does not require a stable label.

## Scoring

For PASTIS, predictions cover a 128 × 128 map. Scores use the shared upper-left 120 × 120 field. We count background and 18 agricultural classes and ignore reference label 19. MTLCC scores all 17 remapped classes on the full map. The final column in a saved confusion matrix records predictions outside the scored classes. Pixel counts are pooled before taking the mean across classes with reference support.

Main PASTIS scores use the original two-sample CUDA evaluation path when supported. The stored date-removal controls use individual maps. The MTLCC test loader groups sequences of equal length. CPU-only execution, different batches and different GPU kernels may change a few decisions near a tie. The [reference counts](../results/test_confusions.json) allow an independent check without running a GPU.
