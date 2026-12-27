"""Pixel-pooled scores. Rows are targets, columns are predictions."""

import numpy as np
import torch


def confusion(target, prediction, n):
    """Count predictions of void as errors on valid targets."""
    if target.shape != prediction.shape:
        raise ValueError("Target and prediction shapes differ")
    y, p = target.long(), prediction.long()
    keep = (y >= 0) & (y < n)
    pairs = y[keep] * (n + 1) + p[keep]
    return torch.bincount(pairs, minlength=n * (n + 1)).reshape(n, n + 1).cpu().numpy()


def scores(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    classes = matrix.shape[0]
    if matrix.shape != (classes, classes + 1) or matrix.sum() <= 0:
        raise ValueError("No labelled pixels or unexpected matrix shape")
    hit = matrix.diagonal()
    support = matrix.sum(axis=1)
    union = support + matrix[:, :classes].sum(axis=0) - hit
    present = support > 0
    iou = 100 * hit / np.maximum(union, 1)
    return dict(
        miou_pct=float(iou[present].mean()),
        oa_pct=float(100 * hit.sum() / matrix.sum()),
        valid_pixels=int(matrix.sum()),
        iou_pct=[float(v) if use else None for v, use in zip(iou, present)],
        confusion=matrix.tolist(),
    )
