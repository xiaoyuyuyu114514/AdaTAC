# Results

**[Current paper tables and supporting data](current/README.md)**

The main comparison includes AdaTAC, AdaTAC (post-trained) and five baselines. See the [seven-method comparison](current/table3_performance.csv), [extension tests](current/table4_extensions.csv) and [missing-observation results](current/table5_gaps.csv).

## Earlier experiments

The files in this directory beside `current/` are preserved for earlier experiments. Their table numbers, class-weighted combinations, tile-size comparisons and additional-year evaluations refer to the original protocol. For that protocol, `--ensemble validation` selects models by validation score and `--ensemble transfer` reproduces the historical exploratory selection. For the current paper, use `--post-trained`.

Each CSV uses percentages for accuracy and percentage points for differences. The primary PASTIS result uses test fold 1. The primary MTLCC result uses the fixed 2016 test set after validation on split 0. Additional checkpoints do not enter these tables.

| Earlier numbering | File | What to compare |
| --- | --- | --- |
| Table 2, Fig. S1 | [FLOP coefficients](flops.csv) · [Variants and ensembles](variant_flops.csv) · [Per-length values](flops_by_length.csv) · [Operator counts](operator_counts.csv) | How much work is added by one observation? |
| Table 3 | [Single models](single_models.csv) | Test accuracy, input size, seconds per training epoch and milliseconds per prediction |
| Table 4 | [Ablations](ablations.csv) · [Class IoU](class_iou.csv) | Which classes benefit from the window, feature and spatial choices? |
| Table 5 | [Ensembles](ensembles.csv) · [Confusion counts](test_confusions.json) | Validation and test scores for the weighted combinations, including both eight-member sets |
| Table 6, Figs. 7–9 | [Gap comparison](missing_dates.csv) · [Variants](variants_missing.csv) · [Four-month gaps](four_month_gaps.csv) · [Each crop by month](four_month_class_iou.csv) | Identical missing dates across methods |
| Table 7, Fig. 11 | [Transfer](transfer.csv) · [Annual accuracy](france_annual.csv) · [Site scores](france_sites.csv) | Common locations, using each year's own labels |
| Calendar replacement | [Dates](replacement_dates.csv) · [Scores](replacement_scores.csv) | 2017 MTLCC images, including the 15-date replacement experiment |

In `ensembles.csv`, `choice=1` denotes a single AdaTAC. `8-alt` contains AdaTAC and V2 through V8. The [weight documentation](../weights/README.md) distinguishes the validation-selected ensembles from those used in later experiments. Table 4's average is the arithmetic mean of validation and test mIoU.

The test confusion matrices for the main models, their eight ablations and all nine combinations in each dataset were checked using the exported weights. Rows index reference classes and columns index predictions. There is an extra column for predictions outside the scored classes. [Reproduction instructions](../docs/evaluation.md)
