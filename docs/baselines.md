# Baseline implementations

The comparison uses the following upstream projects. Their code, weights and datasets remain subject to the terms at their original sources. Only AdaTAC and its ablations are distributed in the [model release](../weights/README.md).

| Model | Implementation | Study setup |
| --- | --- | --- |
| U-TAE | [utae-paps](https://github.com/VSainteuf/utae-paps) · [PASTIS weights](https://zenodo.org/records/5172293) | PASTIS uses the authors' `Fold_2` file for the split whose test tiles belong to metadata fold 1. MTLCC uses 13 input channels and 17 outputs. |
| VistaFormer | [VistaFormer](https://github.com/macdonaldezra/VistaFormer) | 32 × 32 PASTIS tiles and 24 × 24 MTLCC images. Temporal length 60 and 46. |
| TSViT | [DeepSatModels](https://github.com/michaeltrs/DeepSatModels/blob/main/README_TSVIT.md) | 24 × 24 on both datasets. Time series sampled or padded to 60 and 16 positions. |
| Exchanger + U-Net | [Exchanger4SITS](https://github.com/TotalVariation/Exchanger4SITS) | 32 × 32 PASTIS training crops, full maps at test time. MTLCC uses 24 × 24 inputs. |
| Exchanger + Mask2Former | [Exchanger4SITS](https://github.com/TotalVariation/Exchanger4SITS) · [Mask2Former](https://github.com/facebookresearch/Mask2Former) | 64 × 64 PASTIS training crops, full maps at test time. MTLCC uses 24 × 24 inputs. |

The two Exchanger heads share the pretraining protocol for each target dataset. Their temporal encoders were initialized from 50 epochs on the optical parcel time series of [PASTIS-R PixelSet](https://zenodo.org/records/5745151). Pretraining used PASTIS folds 2, 3 and 4 for the PASTIS comparison and folds 1, 2 and 3 for the MTLCC comparison. The segmentation epoch times in Table 3 describe the downstream training stage.

The training recipes follow the individual projects. The comparison includes differences in pretraining, augmentation, temporal sampling, spatial crops and optimization. [Main comparison](../results/current/table3_performance.csv) · [Computation](computation.md)
