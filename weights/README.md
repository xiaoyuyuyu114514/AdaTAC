# Model weights

Use [the weights release](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/tag/weights-v1.0) or click a file below. Each download contains only model tensors. [manifest.json](manifest.json) gives the constructor settings, selected epoch, parameter count, size and SHA-256 of every file.

## Which checkpoint?

- **PASTIS** uses test fold 1, validation fold 5 and training folds 2, 3, 4. Use `pastis-f1-adatac-128` for the full-map, ablation, missing-date and French transfer experiments.
- **MTLCC** uses split 0 and 2016 images of 24 × 24 pixels. The same `mtlcc-f0-adatac-24` network is applied to 24 × 24 and 48 × 48 images, including 2017. No retraining on 2017.
- The four smaller PASTIS models are separate training runs. The 32 × 32 model is used for the PASTIS crop examples and class comparison.
- Additional folds are listed separately. PASTIS held-out folds change the test area. MTLCC folds change the validation cells within the development split and keep the evaluation tiles fixed.

```bash
python -m adatac.fetch weights main
python -m adatac.fetch weights pastis-f1-adatac-32
python -m adatac.fetch weights pastis:transfer mtlcc:transfer
```

Use `paper` for all 22 runs in the article and `all` for all 35 files. Every download is verified before use.

## Class-specific voting

Each member has its own trained encoder and decoder. A model's weight for class `c` is proportional to `exp(validation_IoU_c / 2)` with IoU expressed in percent. We softmax each model's logits over classes first, then apply these weights across models. The resulting scores are used for argmax. PASTIS has one additional void channel with uniform weights.

[ensembles.json](ensembles.json) stores the class order indirectly through [the dataset configurations](../configs), the full validation IoUs and all nine multi-model rows from Table 5. The two eight-member sets have different names. `8` is the validation winner at that size, and `8-alt` combines AdaTAC with V2–V8.

| Dataset | Validation-selected set | Set used in gap and transfer tests |
| --- | --- | --- |
| PASTIS | `7` · AdaTAC + V1, V3–V7 | `8-alt` · AdaTAC + V2–V8 |
| MTLCC | `6` · AdaTAC + V1, V2, V4, V7, V8 | `9` · AdaTAC + V1–V8 |

Use `validation` for model selection using validation scores only. `transfer` reproduces the paper's choice based on complete-sequence test performance. Treat the latter scores on that selection set as exploratory.

## Primary checkpoints

| Checkpoint | Input side | Epoch | Validation mIoU (%) | Parameters |
| --- | ---: | ---: | ---: | ---: |
| [pastis-f1-adatac-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-adatac-128.safetensors) | 128 | 79 | 66.522 | 999,294 |
| [mtlcc-f0-adatac-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f0-adatac-24.safetensors) | 24 | 96 | 89.682 | 999,219 |

## Ablations

| Checkpoint | Input side | Epoch | Validation mIoU (%) | Parameters |
| --- | ---: | ---: | ---: | ---: |
| [pastis-f1-v1-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-v1-128.safetensors) | 128 | 93 | 65.877 | 999,294 |
| [pastis-f1-v2-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-v2-128.safetensors) | 128 | 90 | 65.895 | 999,294 |
| [pastis-f1-v3-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-v3-128.safetensors) | 128 | 100 | 66.003 | 999,294 |
| [pastis-f1-v4-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-v4-128.safetensors) | 128 | 84 | 65.001 | 999,294 |
| [pastis-f1-v5-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-v5-128.safetensors) | 128 | 91 | 66.316 | 999,294 |
| [pastis-f1-v6-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-v6-128.safetensors) | 128 | 96 | 64.712 | 999,294 |
| [pastis-f1-v7-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-v7-128.safetensors) | 128 | 53 | 65.704 | 1,037,566 |
| [pastis-f1-v8-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-v8-128.safetensors) | 128 | 83 | 65.828 | 998,462 |
| [mtlcc-f0-v1-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f0-v1-24.safetensors) | 24 | 95 | 89.284 | 999,219 |
| [mtlcc-f0-v2-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f0-v2-24.safetensors) | 24 | 83 | 89.669 | 999,219 |
| [mtlcc-f0-v3-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f0-v3-24.safetensors) | 24 | 98 | 88.810 | 999,219 |
| [mtlcc-f0-v4-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f0-v4-24.safetensors) | 24 | 98 | 88.624 | 999,219 |
| [mtlcc-f0-v5-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f0-v5-24.safetensors) | 24 | 96 | 88.887 | 999,219 |
| [mtlcc-f0-v6-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f0-v6-24.safetensors) | 24 | 99 | 85.876 | 999,219 |
| [mtlcc-f0-v7-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f0-v7-24.safetensors) | 24 | 81 | 88.555 | 1,037,491 |
| [mtlcc-f0-v8-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f0-v8-24.safetensors) | 24 | 94 | 89.035 | 998,435 |

## PASTIS size experiment

| Checkpoint | Input side | Epoch | Validation mIoU (%) | Parameters |
| --- | ---: | ---: | ---: | ---: |
| [pastis-f1-adatac-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-adatac-24.safetensors) | 24 | 84 | 65.904 | 999,294 |
| [pastis-f1-adatac-32](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-adatac-32.safetensors) | 32 | 90 | 66.539 | 999,294 |
| [pastis-f1-adatac-48](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-adatac-48.safetensors) | 48 | 90 | 66.162 | 999,294 |
| [pastis-f1-adatac-64](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f1-adatac-64.safetensors) | 64 | 75 | 66.450 | 999,294 |

## Additional folds

| Checkpoint | Input side | Epoch | Validation mIoU (%) | Parameters |
| --- | ---: | ---: | ---: | ---: |
| [pastis-f2-adatac-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f2-adatac-128.safetensors) | 128 | 84 | 67.721 | 999,294 |
| [pastis-f3-adatac-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f3-adatac-128.safetensors) | 128 | 95 | 65.859 | 999,294 |
| [pastis-f4-adatac-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f4-adatac-128.safetensors) | 128 | 98 | 65.227 | 999,294 |
| [pastis-f5-adatac-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f5-adatac-128.safetensors) | 128 | 100 | 67.627 | 999,294 |
| [mtlcc-f2-adatac-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f2-adatac-24.safetensors) | 24 | 92 | 91.574 | 999,219 |
| [mtlcc-f4-adatac-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f4-adatac-24.safetensors) | 24 | 95 | 89.687 | 999,219 |
| [mtlcc-f6-adatac-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f6-adatac-24.safetensors) | 24 | 93 | 89.066 | 999,219 |
| [mtlcc-f8-adatac-24](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/mtlcc-f8-adatac-24.safetensors) | 24 | 99 | 90.612 | 999,219 |
| [pastis-f2-v3-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f2-v3-128.safetensors) | 128 | 91 | 67.864 | 999,294 |
| [pastis-f3-v3-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f3-v3-128.safetensors) | 128 | 69 | 66.535 | 999,294 |
| [pastis-f4-v3-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f4-v3-128.safetensors) | 128 | 98 | 65.766 | 999,294 |
| [pastis-f5-v3-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f5-v3-128.safetensors) | 128 | 89 | 66.938 | 999,294 |
| [pastis-f2-v8-128](https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download/weights-v1.0/pastis-f2-v8-128.safetensors) | 128 | 86 | 67.487 | 998,462 |

Validation scores are from the original training logs. A released file is the validation-selected snapshot of a finished 100-epoch training run. V8 has only one additional PASTIS fold available.
