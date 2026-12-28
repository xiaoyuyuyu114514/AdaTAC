# Post-training parameters

The four Safetensors files in this directory contain the fitted heads for the two post-trained models. All files are checked against the size and SHA-256 values in their dataset manifests. The manifests also define the base checkpoint IDs in the order expected by the trained scoring heads.

| Dataset | Model parameters | Manifest |
| --- | --- | --- |
| PASTIS | [Boundary correction, calibration and scoring](pastis/reranker.safetensors) | [Fold 1](pastis/manifest.json) |
| MTLCC | [Boundary correction](mtlcc/boundary.safetensors), [scoring](mtlcc/fusion.safetensors), [calibration](mtlcc/offsets.safetensors) | [Split 0](mtlcc/manifest.json) |

From the project root, run `python -m adatac.fetch weights posttrained` for the base files. Both sets use the fixed input order AdaTAC, variant2, variant5, variant3 and variant4. The [training and inference guide](../../docs/posttraining.md) describes the feature views, fitting splits and evaluation commands.
