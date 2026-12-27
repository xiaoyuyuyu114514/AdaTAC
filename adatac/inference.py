"""Loading, class-specific soft voting and tiled map prediction."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .artifacts import ensemble_config, ensemble_ids, local_checkpoint, model_info
from .model import AdaTAC


def load_model(name, folder="checkpoints", device="cpu"):
    spec = model_info(name)
    model = AdaTAC(**spec["network"])
    weights = load_file(str(local_checkpoint(name, folder)), device="cpu")
    model.load_state_dict(weights, strict=True)
    return model.eval().to(device)


def load_trained(path, device="cpu"):
    """Open the best safetensors file and its sibling JSON from adatac.train."""
    from .artifacts import read_json

    spec = read_json(Path(path).with_suffix(".json"))
    model = AdaTAC(**spec["network"])
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return model.eval().to(device)


def class_weights(validation_iou, temperature=2.0, void=False):
    """Input shape [models, classes]. Supply validation IoU in percentage points."""
    x = torch.as_tensor(validation_iou, dtype=torch.float64)
    if temperature <= 0 or x.ndim != 2 or not len(x) or not torch.isfinite(x).all():
        raise ValueError("Provide finite model-by-class scores and a positive temperature")
    out = torch.softmax(x / temperature, dim=0).float()
    if void:
        out = torch.cat([out, out.new_full((len(x), 1), 1.0 / len(x))], dim=1)
    return out


def combine(logits, weights, dataset):
    """Class-weighted scores, for argmax only. The channel sum need not be one."""
    logits = logits.float()
    if dataset == "mtlcc":
        probs = logits.softmax(dim=2).transpose(1, 2).contiguous()
        return (weights[:, :, None, None, None] * probs).sum(dim=0).transpose(0, 1)
    probs = logits.flatten(3).softmax(dim=2)
    return (weights[:, None, :, None] * probs).sum(0).unflatten(2, logits.shape[-2:])


class Ensemble(nn.Module):
    def __init__(self, nets, weights, dataset, positions=None):
        super().__init__()
        self.nets = nn.ModuleList(nets)
        self.dataset = dataset
        self.positions = positions
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float32))
        if self.weights.shape != (len(nets), nets[0].classes):
            raise ValueError("The number of models and classes must match the weight table")
        if not torch.allclose(self.weights.sum(0), torch.ones_like(self.weights[0]), atol=2e-6):
            raise ValueError("Weights must sum to one across models for every class")

    def forward(self, x, batch_positions, valid_mask=None):
        outputs = [net(x, batch_positions, valid_mask) for net in self.nets]
        weights = self.weights
        if self.positions is not None and len(outputs) < 9:
            # Preserve the original summation order without running unused models.
            slots = [torch.zeros_like(outputs[0])] * 9
            rows = [torch.zeros_like(weights[0])] * 9
            for idx, pos in enumerate(self.positions):
                slots[pos], rows[pos] = outputs[idx], weights[idx]
            outputs, weights = slots, torch.stack(rows)
        return combine(torch.stack(outputs), weights, self.dataset)


def load_ensemble(dataset, choice="validation", folder="checkpoints", device="cpu"):
    config, key = ensemble_config(dataset, choice)
    ids = ensemble_ids(dataset, key)
    weights = config["combinations"][key]["weights"]
    values = [weights[model_info(name)["variant"]] for name in ids]
    nets = [load_model(name, folder) for name in ids]
    positions = [config["reduction_order"].index(model_info(name)["variant"]) for name in ids]
    return Ensemble(nets, values, dataset, positions).eval().to(device)


def tiled_forward(model, x, days, valid, side, spatial_flip=()):
    """Crop a PASTIS map, then assign each output pixel to exactly one tile.

    Right and bottom tiles are anchored to the image edge. Only uncovered pixels
    are copied from overlapping tiles. This operation also supports backprop.
    """
    h, w = x.shape[-2:]
    if h == w == side:
        if spatial_flip:
            return model(x, days, valid, spatial_flip=spatial_flip)
        return model(x, days, valid)
    if side < 8 or side > min(h, w):
        raise ValueError("A tile must be at least 8 pixels wide and fit inside the image")
    offsets = [(i, j, min(i, h - side), min(j, w - side))
               for i in range(0, h, side) for j in range(0, w, side)]
    if not torch.is_grad_enabled() and not spatial_flip:
        # Evaluate in the same tile-major batches as the size experiment.
        step = max(1, 32768 // (side * side * len(x)))
        parts = []
        for start in range(0, len(offsets), step):
            sub = offsets[start:start + step]
            frames = torch.cat([x[..., u:u+side, v:v+side] for _, _, u, v in sub])
            batch = model(frames, days.repeat(len(sub), 1), valid.repeat(len(sub), 1))
            parts.extend(batch.split(len(x)))
        logits = torch.stack(parts, dim=1)
    else:
        tiles = torch.stack([x[..., u:u+side, v:v+side] for _, _, u, v in offsets], dim=1)
        flat = tiles.flatten(0, 1)
        d = days.repeat_interleave(len(offsets), dim=0)
        m = valid.repeat_interleave(len(offsets), dim=0)
        options = {"spatial_flip": spatial_flip} if spatial_flip else {}
        logits = model(flat, d, m, **options).unflatten(0, (len(x), len(offsets)))
    result = logits.new_empty(len(x), logits.shape[2], h, w)
    for k, (i, j, u, v) in enumerate(offsets):
        height, width = min(side, h - i), min(side, w - j)
        result[..., i:i+height, j:j+width] = logits[:, k, :, i-u:i-u+height, j-v:j-v+width]
    return result
