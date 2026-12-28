# Candidate reranking

AdaTAC (post-trained) is an optional second stage. The five inputs on each dataset are AdaTAC and variants 2, 3, 4 and 5. They cover two structural contrasts. Variants 2 and 3 change how windows are placed while retaining both summaries. Variants 4 and 5 keep adaptive windows and retain one summary each. The same design is used on both datasets.

## Inputs and outputs

1. Freeze the five networks. Each computes its temporal representation once. The spatial network runs on the projected map in four orientations and on overlapping local crops. Predictions are aligned to the original grid.
2. Construct probability features from the full image and local views. The inputs describe model disagreement, nearby pixels, the top scores and their margins. The reranker uses only outputs derived from the base probabilities at inference.
3. Select the top three candidate classes **at each pixel**. The scoring heads combine boundary correction, candidate scores and the class calibration terms. The output is the highest-scoring candidate, as an integer raster. A class outside the candidate set cannot be recovered.

The workflow illustrates four example class layers from one area. Each row shows one class across the five networks. The candidates can differ between pixels in that area.

## Use the released predictor

```bash
python -m adatac.fetch weights posttrained
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --post-trained
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --post-trained
```

The [head manifests](../weights/posttrained/README.md) fix the checkpoint order. The CLI verifies the released files and uses the published processing path. Use `--limit 1` for a smoke test. The evaluator writes per-class IoU, pixel counts and summary metrics with `--output`. To use your own normalized tensors:

```python
import torch
from adatac.posttraining import load_posttrained

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = load_posttrained('pastis', 'checkpoints', device=device)
# frames [B,T,10,128,128], days [B,T], valid [B,T] Boolean, all on device
labels = model(frames, days, valid)  # [B,H,W]
```

The MTLCC predictor accepts 13 bands on the main and extension grids. PASTIS dates are offsets from 1 September of the previous year. MTLCC uses day of year. [Input formats and normalization](../data/README.md).

## Fit from the released checkpoints

The training split provides boundary targets and class calibration statistics. The split used for validation during base training supplies the labeled examples for candidate scoring. Select the base checkpoints before fitting the reranker and evaluate the finished predictor on the held-out test split. Validation performance after fitting would be in-sample.

| Data | Boundary and calibration | Candidate scoring | Main test |
| --- | ---: | ---: | ---: |
| PASTIS | 1,450 patches, folds 2–4 | 496 patches, fold 5 | 487 patches, fold 1 |
| MTLCC | 27,053 training patches | 8,519 validation patches | 8,391 fixed evaluation patches |

Use a CUDA GPU with BF16 support to refit the heads. Each output directory must be new. The fitting script writes only the learned scoring parameters. The original base weights stay fixed. A complete fit uses three initializations (1, 17 and 93).

```bash
python -m adatac.fetch weights posttrained
python -m adatac.posttraining.fit pastis --data downloads/PASTIS.zip --out runs/fit-pastis
python -m adatac.posttraining.fit mtlcc --data downloads/data_IJGI18.zip --out runs/fit-mtlcc
python -m adatac.evaluate pastis --data downloads/PASTIS.zip --post-trained --heads runs/fit-pastis
python -m adatac.evaluate mtlcc --data downloads/data_IJGI18.zip --post-trained --heads runs/fit-mtlcc
```

### Runtime

- The default PASTIS backend uses a fused temporal kernel on compatible CUDA systems and the PyTorch implementation elsewhere. Use `--backend torch` to force PyTorch. To match the accelerated run on CUDA 12, install a compatible CuPy package, for example `python -m pip install "cupy-cuda12x>=13,<14"`, and pass `--backend cuda`. The fused kernel applies only to PASTIS. MTLCC uses PyTorch with grouped spatial inference.
- The reference fits used PyTorch 2.8 and an RTX 5080 with local extracted data. Repeated fits in that environment reproduced all 92 PASTIS tensors and 93 MTLCC tensors. Kernel and device differences can change decisions near a tie. The [published counts](../results/current/evidence) let you compare predictions independently of training.
- For a new dataset the heads need fitting on its own development split. The two released predictors have different label spaces. The extension and missing-observation evaluations reuse the corresponding fitted predictor as-is.
