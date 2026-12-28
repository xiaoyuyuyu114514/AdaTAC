# Training AdaTAC

Use the original PASTIS and MTLCC archives described in [the data guide](../data/README.md). The portable PyTorch loop trains from scratch on one dataset. It selects the maximum validation mIoU and writes `best.safetensors`, `best.json` and `history.jsonl` to a new run directory.

```bash
python -m adatac.train pastis --data downloads/PASTIS.zip --out runs/p1
python -m adatac.train mtlcc --data downloads/data_IJGI18.zip --out runs/m0
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --trained runs/p1/best.safetensors
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --trained runs/m0/best.safetensors
```

For a quick check on a small subset, add `--limit 2 --batch-size 2 --epochs 1 --val-from 1` and use an empty output directory. Small subsets are unsuitable for reporting accuracy.

| Setting | PASTIS | MTLCC |
| --- | --- | --- |
| Input | 10 bands, days from 1 September 2018 | 13 bands, day of year |
| Full input map | 128 × 128 | 24 × 24, 2016 |
| Main split | Train 2–4, validate 5, test 1 | Train and validate on split 0, fixed evaluation set |
| Batch size | 2 full sequences | 32 full sequences |
| Window centers at initialization | Days 16–421 | Days 3–343 |
| Flip location | Input frames, then inverse on logits | Projected feature map, then inverse on logits |
| Outputs | 20 including void | 17 crop classes |

The reference schedule runs Adam for 100 epochs. The learning rate stays at 0.001 for 60 epochs. Cosine decay starts at epoch 61 and ends at 0.0001 in epoch 100. During training each observed date has a 0.2 probability of being dropped with at least one date retained. Each minibatch uses one of four orientations. Valid pixels in a one-pixel dilation of the class boundary receive three times the cross-entropy weight. Ignore labels do not form boundaries.

The public loop implements the training objective and schedule in PyTorch. The original timing runs also used device-specific acceleration and data caching. To reproduce the evaluation tables directly, start with the [released parameters](../weights/README.md). A new run can differ because of initialization, kernel order, hardware and library versions.

## Variants

Use `--variant V1` through `--variant V8` to change a single study configuration. The ablations were trained independently. The [optional second stage](posttraining.md) reuses probability maps from AdaTAC and four variants.

| Name | Difference from AdaTAC |
| --- | --- |
| variant1 (`V1`) | Fixed windows, weighted mean only |
| variant2 (`V2`) | Fixed windows, weighted mean and local trend |
| variant3 (`V3`) | Learn one shared set of windows for all patches |
| variant4 (`V4`) | Keep local trend only |
| variant5 (`V5`) | Keep the mean only |
| variant6 (`V6`) | Remove pixel-level content scoring |
| variant7 (`V7`) | Replace the temporal convolution with a linear projection |
| variant8 (`V8`) | Remove the regional correction |

```bash
python -m adatac.train pastis --variant V3 --data downloads/PASTIS.zip --out runs/p1-v3
python -m adatac.train pastis --side 32 --data downloads/PASTIS.zip --out runs/p1-tile32
```

All paper comparisons use the full PASTIS checkpoint. The smaller PASTIS runs process a grid of tiles for each full input image and compute the loss on the reassembled map. A trailing tile overlaps its neighbor when the input side is not divisible by the tile side. Only the uncovered pixels from that tile enter the map.

Additional base checkpoints are available for PASTIS test folds 2, 3, 4 and 5, and MTLCC validation splits 2, 4, 6 and 8. See [the split protocol](../data/README.md).
