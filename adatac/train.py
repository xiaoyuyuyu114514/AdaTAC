"""Portable training loop for AdaTAC and V1 through V8."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .data import collate, dataset
from .inference import tiled_forward
from .metrics import confusion
from .model import AdaTAC, VARIANTS

FLIPS = ((), (-1,), (-2,), (-2, -1))


def boundary_weights(y):
    """Both sides of a four-connected class change, dilated by one pixel."""
    valid = y != 19
    boundary = torch.zeros_like(valid)
    for axis in (1, 2):
        lo, hi = y.narrow(axis, 0, y.size(axis) - 1), y.narrow(axis, 1, y.size(axis) - 1)
        change = (lo != hi) & (lo != 19) & (hi != 19)
        boundary.narrow(axis, 0, y.size(axis) - 1).logical_or_(change)
        boundary.narrow(axis, 1, y.size(axis) - 1).logical_or_(change)
    disk = y.new_tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.float32)
    band = F.conv2d(boundary[:, None].float(), disk[None, None], padding=1)[:, 0] > 0
    return valid.float() * (1 + 2 * band.float())


def objective(logits, y):
    weights = boundary_weights(y)
    ce = F.cross_entropy(logits.float(), y, ignore_index=19, reduction="none")
    return (ce * weights).sum() / weights.sum().clamp_min(1.0)


def scheduled_lr(epoch):
    if epoch <= 60:
        return 1e-3
    return 1e-4 + 4.5e-4 * (1 + math.cos(math.pi * (epoch - 60) / 40))


def drop_pastis(batch, epoch, step):
    """Drop observations before repadding the two PASTIS sequences."""
    images, days, mask, labels, ids = batch
    rng = torch.Generator().manual_seed(20261102 + epoch * 10000 + step)
    rows = []
    for x, d, valid, y, key in zip(images, days, mask, labels, ids):
        idx = valid.nonzero().flatten()
        keep = torch.rand(len(idx), generator=rng) >= 0.2
        if not keep.any():
            keep[torch.randint(len(idx), (1,), generator=rng)] = True
        rows.append((x[idx[keep]], d[idx[keep]], y, key))
    return collate(rows)


def checkpoint_miou(cm):
    # Match the original validation metric. Only evaluated classes enter the union.
    c = cm[:, :-1]
    hits = c.diagonal()
    union = c.sum(0) + c.sum(1) - hits
    if not (union > 0).any():
        raise ValueError("The validation subset contains no labelled pixels")
    return 100.0 * (hits[union > 0] / union[union > 0]).mean().item()


def epoch_pass(net, ds, ids, args, epoch, rng=None, opt=None):
    train = opt is not None
    net.train(train)
    pastis = args.dataset == "pastis"
    n = 19 if pastis else 17
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=ids, num_workers=args.workers,
                        collate_fn=collate)
    if train and pastis:
        rng = np.random.default_rng(1007102 + epoch)
    cm = np.zeros((n, n + 1), dtype=np.int64)
    amp = args.device.type == "cuda" and torch.cuda.is_bf16_supported()
    loss_total = 0.0
    with torch.set_grad_enabled(train):
        for step, batch in enumerate(loader, 1):
            if pastis and train:
                batch = drop_pastis(batch, epoch, step)
            x, days, mask, y = [value.to(args.device) for value in batch[:4]]
            flip = FLIPS[int(rng.integers(4))] if train else ()
            if train:
                opt.zero_grad(set_to_none=True)
                if pastis:
                    if flip:
                        x = x.flip(flip)
                else:
                    mask = mask & (torch.rand(mask.shape, device=args.device) >= 0.2)
                    mask[:, 0] |= ~mask.any(1)
            with torch.autocast(args.device.type, dtype=torch.bfloat16, enabled=amp):
                if pastis:
                    logits = tiled_forward(net, x, days, mask, args.side)
                    if flip:
                        logits = logits.flip(flip)
                else:
                    logits = net(x, days, mask, spatial_flip=flip)
            if train:
                loss = objective(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                opt.step()
                loss_total += loss.detach().item() * len(y)
            else:
                cm += confusion(y, logits.argmax(1), n)
    return loss_total / len(ids) if train else checkpoint_miou(cm)


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(1)
    np.random.seed(1)
    random.seed(1)
    if not (1 <= args.val_from <= args.epochs <= 100):
        raise ValueError("Use 1 <= val-from <= epochs <= 100")
    args.device = torch.device(args.device)
    pastis = args.dataset == "pastis"
    if args.fold is None:
        args.fold = 1 if pastis else 0
    args.side = args.side or (128 if pastis else 24)
    if not pastis and args.side != 24:
        raise ValueError("MTLCC is trained on 24 x 24 data from 2016")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("Choose a positive limit")
    args.batch_size = args.batch_size or (2 if pastis else 32)
    train, val = (dataset(args.dataset, args.data, phase, args.fold) for phase in ("train", "val"))
    if set(train.ids).intersection(val.ids):
        raise ValueError("Training and validation IDs overlap")
    if pastis:
        network = dict(in_channels=10, classes=20, day_range=[16, 421], variant=args.variant)
    else:
        bounds = [train.norm[k] for k in ("day_min", "day_max")]
        network = dict(in_channels=13, classes=17, day_range=bounds, variant=args.variant)
    if args.limit:
        train, val = (Subset(part, range(min(args.limit, len(part)))) for part in (train, val))
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / name).exists() for name in ["best.safetensors", "best.json", "history.jsonl"]):
        raise FileExistsError("Choose an unused run directory")
    net = AdaTAC(**network).to(args.device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    order = np.random.default_rng(1)
    best = -float("inf")
    for epoch in range(1, args.epochs + 1):
        lr = scheduled_lr(epoch)
        for part in opt.param_groups:
            part["lr"] = lr
        rng = np.random.default_rng(1739 + epoch)
        if not pastis:
            torch.manual_seed(2300 + epoch)
        ids = (order if pastis else rng).permutation(len(train)).tolist()
        start = time.perf_counter()
        loss = epoch_pass(net, train, ids, args, epoch, rng, opt)
        item = dict(epoch=epoch, lr=lr, loss=loss, train_s=time.perf_counter() - start)
        if epoch >= args.val_from:
            start = time.perf_counter()
            score = epoch_pass(net, val, list(range(len(val))), args, epoch)
            item.update(validation_miou=score, validation_s=time.perf_counter() - start)
            if score > best:
                best = score
                meta = dict(network=network, dataset=args.dataset, side=args.side,
                            fold=args.fold, epoch=epoch, validation_miou=score)
                save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()},
                          str(args.out / "best.safetensors"))
                (args.out / "best.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        with (args.out / "history.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(item, allow_nan=False) + "\n")
        print(json.dumps(item), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("pastis", "mtlcc"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fold", type=int)
    p.add_argument("--side", type=int, choices=[24, 32, 48, 64, 128])
    p.add_argument("--variant", choices=list(VARIANTS), default="AdaTAC")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--val-from", type=int, default=51)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, help="Use a small subset for a training smoke test")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
