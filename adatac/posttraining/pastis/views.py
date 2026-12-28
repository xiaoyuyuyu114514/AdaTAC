"""Reuse a single temporal pass per frozen expert. No model state is shared between calls."""

import torch
from torch.nn import functional as F


def summary0(net, x, dates, v):
    shape = x.shape[:2]
    sp = net.spectral(x.flatten(0, 1))
    loc = net.score[1](net.score[0](sp))
    f = sp + net.context_gain.tanh().to(loc.dtype) * loc
    s = net.score[2](loc).unflatten(0, shape)
    if net.variant == "V6":
        s = torch.zeros_like(s)
    return net.summarize(f.unflatten(0, shape).float(), s.float(), dates, v)


def local_moments(p):
    b, k, c, h, w = p.shape
    v = torch.arange(h, device=p.device, dtype=p.dtype) + 0.5
    lin = (1.0 - (2.0 * v / h - 1.0).abs()).clamp_min(0.08)
    wt = lin[:, None] * lin[None, :]
    m = torch.cat((p, p.square(), p.sqrt(), torch.ones_like(p[:, :, :1])), dim=2) * wt
    r = F.fold(m.flatten(2).transpose(1, 2), (128, 128), 64, stride=32)
    return (r[:, :-1] / r[:, -1:]).unflatten(1, (3, c)).permute(0, 3, 4, 1, 2).half()


@torch.inference_mode()
def viewset(models, x, d, v, temporal=summary0, *, local=True):
    """Run each time encoder once and reuse its projected features for all spatial views."""
    if x.ndim != 5 or x.shape[2:] != (10, 128, 128) or d.shape != v.shape or not v.any(1).all():
        raise ValueError("Expected a PASTIS time series and at least one observed date per patch.")
    valid = v.bool()
    dates = d.float().masked_fill(~valid, 0.0)
    x = x.masked_fill(~valid[:, :, None, None, None], 0.0)
    full = []
    means = []
    regions = []
    for net in models.nets:
        z = net.compress[0](temporal(net, x, dates, valid))
        b = z.shape[0]
        f = net.compress[2](net.compress[1](z))
        axes = ((), (-1,), (-2,), (-2, -1))
        batch = torch.cat([f if not axes0 else f.flip(axes0) for axes0 in axes])
        parts = net.spatial(batch).float().softmax(1).chunk(4)
        full.append(parts[0])
        means.append(torch.stack([t.flip(a) if a else t for t, a in zip(parts, axes)]).mean(0))
        if local:
            cut = (
                z.unfold(2, 64, 32)
                .unfold(3, 64, 32)
                .permute(0, 2, 3, 1, 4, 5)
                .reshape(-1, z.shape[1], 64, 64)
            )
            local_f = net.compress[2](net.compress[1](cut))
            regions.append(net.spatial(local_f).float().softmax(1).unflatten(0, (b, -1)))
    stack = torch.stack(means, 0).permute(1, 3, 4, 0, 2).contiguous().half().float()
    base = torch.stack(full).half().float().mean(0).permute(0, 2, 3, 1).contiguous()
    result = dict(mirror_stack=stack, base=base)
    if local:
        vals = torch.stack([local_moments(r) for r in regions], 3)
        mu, msq, sq = vals.float().mean(3).unbind(-2)
        result.update(
            mean64=mu.half().float(),
            sd64=(msq - mu.square()).clamp_min(0).sqrt().half().float(),
            root64=sq.square().half().float(),
        )
    return result
