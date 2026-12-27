"""Profile AdaTAC on synthetic sequences. No checkpoints or observations are needed."""

import argparse
from collections import Counter
from math import prod

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

from .artifacts import model_info
from .model import AdaTAC, VARIANTS


def profile_pass(net, frames, days):
    """Count conv MACs, matrix products and profiled pointwise adds and multiplies."""
    if len(frames) != 1:
        raise ValueError("Profile one sequence at a time")
    counts = Counter()

    def convolution(layer, inputs, output):
        kernel = prod(layer.kernel_size)
        if isinstance(layer, nn.ConvTranspose2d):
            counts["transposed"] += 2 * inputs[0].numel() * (layer.out_channels // layer.groups) * kernel
        else:
            counts["conv2d"] += 2 * output.numel() * (layer.in_channels // layer.groups) * kernel

    handles = [layer.register_forward_hook(convolution) for layer in net.modules()
               if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d))]
    try:
        with torch.no_grad(), profile(activities=[ProfilerActivity.CPU],
                                     record_shapes=True, with_flops=True) as trace:
            output = net(frames, days)
        if not torch.isfinite(output).all():
            raise ValueError("Non-finite output")
    finally:
        for handle in handles:
            handle.remove()
    for event in trace.events():
        if not event.flops or event.name not in {
            "aten::add", "aten::mul", "aten::bmm", "aten::mm", "aten::addmm", "aten::baddbmm"
        }:
            continue
        parent = event.cpu_parent
        while parent is not None:
            if parent.name == event.name and parent.flops == event.flops:
                break
            parent = parent.cpu_parent
        if parent is None:
            counts[event.name[6:]] += int(event.flops)
    return dict(counts)


def measure(dataset, lengths, device, variant="AdaTAC"):
    if any(n <= 0 for n in lengths):
        raise ValueError("A sequence needs at least one date")
    name = {"pastis": "pastis-f1-adatac-128", "mtlcc": "mtlcc-f0-adatac-24"}[dataset]
    record = model_info(name.replace("-adatac-", f"-{variant.lower()}-"))
    settings, side = record["network"], record["side"]
    torch.manual_seed(1)
    net = AdaTAC(**settings).eval().to(device)
    values = {}
    for n in sorted(set(lengths)):
        video = torch.randn(1, n, settings["in_channels"], side, side, device=device)
        days = torch.linspace(*settings["day_range"], steps=n, device=device).unsqueeze(0)
        counts = profile_pass(net, video, days)
        cost = sum(counts.values()) / 1e9
        print(f"{dataset}  {variant}  side={side}  N={n}  {cost:.9f} GFLOPs")
        values[n] = cost
    if len(values) >= 2:
        left, right = min(values), max(values)
        a = (values[right] - values[left]) / (right - left)
        b = values[left] - a * left
        print(f"F(N) = {a:.9f} N + {b:.9f} GFLOPs")
        for n in values:
            if 2 * n in values:
                growth = 100 * (values[2 * n] / values[n] - 1)
                print(f"{n} to {2 * n} observations: {growth:.3f}% increase")
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("mtlcc", "pastis"))
    parser.add_argument("--dates", type=int, nargs="+")
    parser.add_argument("--variant", choices=list(VARIANTS), default="AdaTAC")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    defaults = [23, 46] if args.dataset == "pastis" else [18, 36]
    measure(args.dataset, args.dates or defaults, args.device, args.variant)
