"""Grouped convolutions over five independent spatial decoders. No expert sees another network's channels."""

import torch
from torch import nn
from torch.nn import functional as F
from .predict import moments, project
from .scoring import ranked


def grouped(parts):
    # Stack separate parameters in group-major order. Layer shapes match by construction.
    a = parts[0]
    k = len(parts)
    if isinstance(a, nn.Conv2d):
        out = nn.Conv2d(
            a.in_channels * k,
            a.out_channels * k,
            a.kernel_size,
            stride=a.stride,
            padding=a.padding,
            dilation=a.dilation,
            groups=k * a.groups,
            bias=a.bias is not None,
            padding_mode=a.padding_mode,
            device=a.weight.device,
        )
    elif isinstance(a, nn.ConvTranspose2d):
        out = nn.ConvTranspose2d(
            a.in_channels * k,
            a.out_channels * k,
            a.kernel_size,
            stride=a.stride,
            padding=a.padding,
            output_padding=a.output_padding,
            dilation=a.dilation,
            groups=k * a.groups,
            bias=a.bias is not None,
            device=a.weight.device,
        )
    elif isinstance(a, nn.BatchNorm2d):
        out = nn.BatchNorm2d(a.num_features * k, eps=a.eps, device=a.weight.device)
        out.running_mean.copy_(torch.cat([m.running_mean for m in parts]))
        out.running_var.copy_(torch.cat([m.running_var for m in parts]))
    elif isinstance(a, nn.GroupNorm):
        out = nn.GroupNorm(a.num_groups * k, a.num_channels * k, eps=a.eps, device=a.weight.device)
    elif isinstance(a, nn.Sequential):
        return nn.Sequential(*(grouped([m[i] for m in parts]) for i in range(len(a))))
    elif isinstance(a, (nn.ReLU, nn.SiLU, nn.GELU)):
        return a
    else:
        raise ValueError(type(a))
    with torch.no_grad():
        out.weight.copy_(torch.cat([m.weight for m in parts]))
        if a.bias is not None:
            out.bias.copy_(torch.cat([m.bias for m in parts]))
    return out.eval()


class Blocks(nn.Module):
    def __init__(self, parts):
        super().__init__()
        self.a = grouped([s.first for s in parts])
        self.b = grouped([s.refine for s in parts])

    def forward(self, x):
        y = self.a(x)
        return F.relu(y + self.b(y))


class AllSpatial(nn.Module):
    def __init__(self, nets):
        super().__init__()
        self.k = len(nets)
        self.start = grouped([n.compress[1:] for n in nets])
        self.enc = nn.ModuleList([Blocks([n.spatial.encoders[i] for n in nets]) for i in range(4)])
        self.up = nn.ModuleList([grouped([n.spatial.ups[i] for n in nets]) for i in range(3)])
        self.dec = nn.ModuleList([Blocks([n.spatial.decoders[i] for n in nets]) for i in range(3)])
        self.tail = grouped([m.spatial.head[:-1] for m in nets])
        self.classifier = grouped([m.spatial.head[-1].classifier for m in nets])
        self.embed = grouped([m.spatial.head[-1].embed for m in nets])
        self.corr = grouped([m.spatial.head[-1].correction for m in nets])
        self.eval()

    def forward(self, x):
        b, c, h, w = x.shape
        k = self.k
        features = []
        for i, m in enumerate(self.enc):
            x = m(F.max_pool2d(x, 2) if i else x)
            features.append(x)
        for up, step, skip in zip(self.up, self.dec, reversed(features[:-1])):
            x = up(x)
            assert x.shape[-2:] == skip.shape[-2:]
            x = step(
                torch.cat((x.unflatten(1, (k, -1)), skip.unflatten(1, (k, -1))), 2).flatten(1, 2)
            )
        x = self.tail(x)
        logits = self.classifier(x)
        p = logits.reshape(b * k, 17, h * w).softmax(1)
        wt = p.square()
        wt = wt / (1.0 + wt.sum(-1, keepdim=True))
        proto = torch.bmm(wt, self.embed(x).reshape(b * k, 16, h * w).transpose(1, 2))
        ctx = torch.bmm(proto.transpose(1, 2), p)
        return (logits + self.corr(ctx.reshape(b, k * 16, h, w))).reshape(b, k, 17, h, w).softmax(2)


class Packed(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.model = source
        self.spatial = AllSpatial(source.experts.nets)
        self.eval()

    def make_maps(self, x, d, v):
        x = x.masked_fill(~v[:, :, None, None, None], 0.0)
        d = d.float().masked_fill(~v, 0.0)
        net = self.model.experts
        k = len(net.nets)
        z = torch.cat([project(m, x, d, v) for m in net.nets], 1)
        b, c, h, w = z.shape
        f = self.spatial.start(z)
        axes = ((), (-1,), (-2,), (-2, -1))
        turns = torch.cat([f.flip(t) if t else f for t in axes])
        imgs = self.spatial(turns).chunk(4)
        mean = torch.stack([q.flip(t) if t else q for q, t in zip(imgs, axes)]).mean(0)
        aligned = (
            z.unfold(2, 16, 8).unfold(3, 16, 8).permute(0, 2, 3, 1, 4, 5).reshape(-1, c, 16, 16)
        )
        local = self.spatial(self.spatial.start(aligned))
        q = local.unflatten(0, (b, -1)).transpose(1, 2).flatten(0, 1)
        stack = mean.permute(0, 3, 4, 1, 2).contiguous().half().float()
        base = imgs[0].half().float().mean(1).permute(0, 2, 3, 1).contiguous()
        mu, s2, u = moments(q, h, net.blend).unflatten(0, (b, k)).float().mean(1).unbind(-2)
        sd = (s2 - mu.square()).clamp_min(0).sqrt()
        return dict(
            mirror_stack=stack,
            base=base,
            local_mean=mu.half().float(),
            local_sd=sd.half().float(),
            local_root=u.square().half().float(),
        )

    @torch.inference_mode()
    def forward(self, x, d, v=None):
        if v is None:
            v = torch.ones_like(d, dtype=torch.bool)
        maps = self.make_maps(x, d, v)
        a, j = ranked(maps, self.model.edges)
        return self.model.scoring(a, j, self.model.correction)
