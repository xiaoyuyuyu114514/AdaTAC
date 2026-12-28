# Tables and data for the current study

Accuracy columns are percentages. Differences are in percentage points. [Evaluation instructions](../../docs/evaluation.md) · [Results by method](table3_performance.csv)

| Table | Data | Question |
| --- | --- | --- |
| 1 | [Datasets and splits](table1_datasets.csv) | Which samples are used in each comparison? |
| 2 | [Ablations](table2_ablations.csv) | How do window placement, the two temporal summaries and individual modules affect recognition? |
| 3 | [Accuracy and efficiency](table3_performance.csv) | How much computation and time does each predictor use? |
| 4 | [Extension tests](table4_extensions.csv) | How well do the same weights work on additional data? |
| 5 | [Missing observations](table5_gaps.csv) | How do scattered gaps, contiguous gaps and missing seasons differ? |

From the project root run `python scripts/check_current.py`. This needs NumPy only. It reads the published confusion counts, fits no model and downloads no data.

## Interpretation

- Table 2 uses logged validation mIoU and held-out test mIoU. The descriptive mean uses unrounded scores. Checkpoints were selected by validation. Variant3 uses globally learned centers and widths. The [fold comparison](evidence/pastis_window_folds.csv) and [class scores by fold](evidence/pastis_window_classes.csv) report a separate PASTIS sensitivity analysis. The [window control](evidence/window_control.csv) holds the trained model fixed and substitutes mean windows from validation patches sharing the same acquisition dates. Rows p1–p5 are PASTIS test folds and m0 is the MTLCC split-0 test. The latter control omits six patches without a matching calendar.
- Table 3 uses 46 and 36 observations for the reference [costs](evidence/cost_functions.csv). [Per-length totals](evidence/compute_by_length.csv) correspond to the same output area within each dataset. A multiply and an addition count as two FLOPs. The incremental cost of a fixed input length is zero. The [training times](evidence/training_epochs.csv) are trimmed by duration, dropping the fastest and slowest quarters. The post-trained row sums five per-epoch means and adds one hundredth of a [one-off fit](evidence/post_training_runs.csv). The resulting training time is an amortized estimate. The timings of the other methods cover downstream training.
- Table 4 takes the mean of [six annual scores](evidence/pastis_extension_years.csv) over the 606 common PASTIS extension locations. Counts are pooled before scoring each year. [Site-level scores](evidence/pastis_extension_sites.csv) are separate. The MTLCC extension evaluates all 1,540 held-out patches on the additional grid. Its geographic footprint overlaps the main MTLCC test.
- Table 5 uses 487 PASTIS patches and the 1,290 MTLCC extension patches with 36 dates. PASTIS full scores are the main test values from Table 3. The raw baseline gap-run controls are retained in [baseline_gaps.csv](evidence/baseline_gaps.csv). Small numerical differences occur for the original inference batches. Results for [ten random repetitions](evidence/random_repeats.csv), [mean mIoU at each rate](evidence/random_gaps.csv) and [four-month calendar gaps](evidence/four_months.csv) use the same masks across methods.

## Underlying counts

- [PASTIS](evidence/pastis_counts.npz) and [MTLCC](evidence/mtlcc_counts.npz) store `methods`, `variants`, `labels` and pixel counts for `main` and `ablations`. The first axis follows the supplied method or variant order. PASTIS adds `p1` through `p5` for AdaTAC and variant3. Rows are reference classes and columns are predictions. A final void column preserves out-of-class predictions. The [display matrix](evidence/confusion_cells.csv) follows the class order used in the figure.
- [Class changes after post-training](evidence/class_changes.csv) count corrected and newly misclassified pixels within each true class. [Crop-specific ablations](evidence/ablation_by_crop.csv) use AdaTAC IoU minus variant IoU. [Crop recall for the two examples](evidence/example_recall.csv) applies to the illustrated patches only.
- [Extension counts](evidence/extension_counts.npz) contain `p1` indexed by year, model, site, reference and prediction, and `m0` indexed by model, reference and prediction.
- [PASTIS gaps](evidence/pastis_gap_counts.npz) and [MTLCC gaps](evidence/mtlcc_gap_counts.npz) store `codes`, `weights`, `models` and `cm`. The axes are condition, model, reference and prediction. See [date masks](../../data/splits) for the exact retained indices.
