"""Boundary corrections, 73 features per candidate and residual scoring of the three shortlisted classes."""

import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 73


def encode(p):
    return (p.float().sqrt() * 255.0).round().clamp(0, 255).byte()


def decode(c):
    p = (c.float() / 255.0).square()
    return p / p.sum(-1, keepdim=True).clamp_min(0.001)


def avg2(x, width):
    return F.avg_pool2d(
        x.permute(0, 3, 1, 2), width, 1, width // 2, count_include_pad=False
    ).permute(0, 2, 3, 1)


def to_maps(a):
    b, h, w, c, d = a.shape
    return (
        a.permute(0, 3, 4, 1, 2)
        .reshape(b * c, d, h, w)
        .contiguous(memory_format=torch.channels_last)
    )


def sides(m, k):
    # Four directional half-windows cover one side of a boundary each.
    n = m.permute(0, 3, 1, 2)
    z = F.pad(n, (k - 1, k - 1, k - 1, k - 1), mode="replicate")
    a = F.avg_pool2d(z, (1, k), 1)[:, :, k - 1 : -(k - 1)]
    b = F.avg_pool2d(z, (k, 1), 1)[:, :, :, k - 1 : -(k - 1)]
    return torch.stack(
        [
            a[:, :, :, : m.shape[2]],
            a[:, :, :, k - 1 :],
            b[:, :, : m.shape[1], :],
            b[:, :, k - 1 :, :],
        ],
        -1,
    ).permute(0, 2, 3, 1, 4)


def convblock(d1, d2, k=3, di=1, gn=False):
    ls = [nn.Conv2d(d1, d2, k, padding=(k // 2) * di, dilation=di, bias=not gn)]
    if gn:
        ls.append(nn.GroupNorm(4, d2))
    ls.append(nn.SiLU())
    return nn.Sequential(*ls)


def multilayer(dim, h, out, rate=0.07):
    mod = nn.Sequential(
        nn.Linear(dim, h),
        nn.SiLU(),
        nn.Dropout(rate),
        nn.Linear(h, h // 2),
        nn.SiLU(),
        nn.Linear(h // 2, out),
    )
    nn.init.zeros_(mod[-1].weight)
    nn.init.zeros_(mod[-1].bias)
    return mod


def edge_all(v, nets):
    p = decode(encode(v["mirror_stack"]))
    m = p.mean(3)
    st = p.std(3, unbiased=False)
    best = m.topk(2, dim=-1).values
    peak = best[..., 0:1].expand_as(m)
    gap = (best[..., :1] - best[..., 1:2]).expand_as(m)
    bg = m[:, :, :, 0:1].expand_as(m)
    it = torch.zeros_like(m)
    it[..., 0] = 1.0
    box = torch.stack([m, st, peak, gap, avg2(m, 3), avg2(m, 9), bg, it], -1)
    f = m, m.clamp_min(1e-7).log(), None, to_maps(box), None
    z = torch.stack([h(f) for h in nets])
    return z - f[1]


@torch.no_grad()
def ranked(v, nets):
    """Combine whole-patch and local probabilities and return features and class IDs in the same order."""
    p = v["mirror_stack"]
    mir = p.mean(3)
    r = p.sqrt().mean(3).square()
    crop = v["root64"]
    m = 0.5 * (r + crop)
    sd = p.std(3, unbiased=False)
    edge = edge_all(v, nets)
    de = edge.mean(0)
    pm = m.clamp_min(1.0e-7).log()
    h = (pm + de).softmax(-1)
    # The log-odds correction comes only from models trained on expert-training folds (not on F5).
    sel = m.topk(3, dim=-1).indices
    flags = p.argmax(4)
    peak = m.amax(-1, keepdim=True)

    def take(x):
        return x.gather(-1, sel)

    def by_model(x):
        return x.gather(-1, sel.unsqueeze(-2).expand(*x.shape[:-1], 3)).transpose(-1, -2)

    first = take(m)
    raw = by_model(p)
    dm = take(de)
    pr = [
        take(v["base"]),
        take(mir),
        take(v["mean64"]),
        first,
        take(sd),
        raw.amin(-1),
        raw.amax(-1),
        (flags[..., None] == sel[..., None, :]).float().mean(-2),
        take(r),
        raw.sort(-1).values[..., (p.shape[3] - 1) // 2],
        take(v["sd64"]),
        take(crop),
        dm,
        take(h),
        take(mir - crop),
        take(mir - r),
        take(avg2(h, 5)),
    ]
    certainty = peak.square()
    for rad in (3, 9, 21, 41):
        box = avg2(m, rad)
        conf = avg2(m * certainty, rad) / avg2(certainty, rad).clamp_min(1.0e-6)
        sig = (avg2(m.square(), rad) - box.square()).clamp_min(0).sqrt()
        share = avg2((m == peak).float(), rad)
        pr.extend([take(box), take(conf), take(sig), take(share)])
    pr.extend(
        [
            take(m.mean((1, 2), keepdim=True).expand_as(m)),
            take((m > 0.85).float().mean((1, 2), keepdim=True).expand_as(m)),
        ]
    )
    for rad in (5, 15):
        ss = sides(m, rad)
        rr = ss.gather(-2, sel.unsqueeze(-1).expand(*sel.shape, 4))
        pr.extend([rr.amin(-1), rr.amax(-1), rr.std(-1, unbiased=False)])
    pr.extend(
        [
            first[..., :1].expand_as(first),
            (first[..., 0:1] - first[..., 1:2]).expand_as(first),
            (-(m * m.clamp_min(1.0e-8).log()).sum(-1, keepdim=True)).expand_as(first),
        ]
    )
    pr.extend([(sel == 0).float(), m[..., 0:1].expand_as(first)])
    pri = torch.stack(pr, -1)
    assert pri.shape[-1] == 46
    relation = raw - raw.mean(-1, keepdim=True)
    aux = torch.stack(
        [
            take(x)
            for x in (
                avg2(h, 3),
                avg2(h, 9),
                avg2(h, 21),
                avg2(h, 41),
                avg2((h == h.amax(-1, keepdim=True)).float(), 5),
                avg2(de, 5),
                avg2(de, 21),
                r - crop,
                sd - v["sd64"],
            )
        ],
        -1,
    )
    # Preserve the fitted feature offsets. Four reserved slots contain only zeros.
    if raw.shape[-1] != 5:
        raise ValueError("Expected five base models")
    raw = F.pad(raw, (0, 4))
    relation = F.pad(relation, (0, 4))
    z = torch.cat([pri, raw, relation, aux], -1)
    assert z.shape[-1] == WIDTH
    return z, sel


class EdgeCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            convblock(8, 12, 1),
            convblock(12, 12),
            convblock(12, 12, 3, 2),
            convblock(12, 12),
            nn.Conv2d(12, 1, 1),
        )

    def forward(self, f):
        m, logp, _, mom, _ = f
        b, h, w, c = m.shape
        u = self.net(mom).view(b, c, h, w).permute(0, 2, 3, 1).float()
        return logp + 2 * torch.tanh(0.5 * u)


class RankMix(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Sequential(
            nn.Linear(73, 48), nn.GELU(), nn.Dropout(0.06), nn.Linear(48, 24), nn.SiLU()
        )
        self.enc = multilayer(72, 48, 16)

    def forward(self, z):
        h = self.emb(z)
        x = self.enc(
            torch.cat(
                [h, h.amax(1, keepdim=True).expand_as(h), h.mean(1, keepdim=True).expand_as(h)], -1
            )
        )
        u = x[:, :, :15]
        p = z[:, :, [0, 1, 2, 3, 8, 9, 13, 17, 18, 21, 22, 25, 26, 29, 30]]
        v = torch.cat([u[:, :, :7], u[:, :, 7:] - 2.4], dim=-1)
        return (p * v.softmax(-1)).sum(-1).clamp_min(1e-7).log() + 0.8 * torch.tanh(x[:, :, 15])


class ConsensusScore(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Sequential(
            nn.Linear(55, 64), nn.SiLU(), nn.Dropout(0.075), nn.Linear(64, 32), nn.SiLU()
        )
        self.out = multilayer(96, 56, 22)

    def forward(self, z, common):
        # This branch uses statistics shared across experts.
        h = self.emb(common)
        u = self.out(torch.cat([h, h.amax(1, True).expand_as(h), h.mean(1, True).expand_as(h)], -1))
        prop = z[
            :, :, [0, 1, 2, 3, 8, 9, 11, 13, 16, 17, 18, 21, 22, 25, 26, 29, 30, 64, 65, 66, 67]
        ].clamp_min(1.0e-7)
        weights = torch.cat((u[:, :, :8], u[:, :, 8:21] - 2.2), -1).softmax(-1)
        avg = (weights * prop).sum(-1).clamp_min(1.0e-7).log()
        old = z[:, :, 3].clamp_min(1.0e-7).log() + z[:, :, 12]
        return 0.5 * (old + avg) + 0.85 * torch.tanh(u[:, :, 21])


class Vote(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.shared = ConsensusScore()
        if kind == "dual":
            self.ex = nn.Sequential(nn.Linear(55, 24), nn.SiLU(), nn.Linear(24, 2))
        elif kind not in ("default", "dice"):
            raise ValueError(kind)

    def forward(self, z):
        common = torch.cat((z[:, :, :46], z[:, :, 64:]), -1)
        score = self.shared(z, common)
        if hasattr(self, "ex"):
            f = self.ex(common)
            score = score + 0.45 * torch.tanh(f[:, :, 0] - f[:, :, 1].amax(1, True))
        return score


def shift(z, j, table):
    # Row and runner-up channel, then a bin of their log probability ratio.
    val = z[..., 3].clamp_min(1.0e-6)
    ix = torch.bucketize(
        (val[..., 0] / val[..., 1]).log(), val.new_tensor([0.24, 0.50, 0.85, 1.35, 2.4, 4.5])
    )
    a = table[(20 * j[..., 0] + j[..., 1]) * 7 + ix] * 0.5
    return 1.20 * torch.stack((a, -a, torch.zeros_like(a)), -1)


class FastFusion(nn.Module):
    def __init__(self, n=3):
        super().__init__()
        self.edges = nn.ModuleList([EdgeCorrection() for _ in range(n)])
        self.ranks = nn.ModuleList([RankMix() for _ in range(n)])
        self.votes = nn.ModuleList([Vote("default") for _ in range(n)])
        self.register_buffer("bias", torch.zeros(20))
        self.register_buffer("calibration", torch.zeros(2800))
        self.edges.to(memory_format=torch.channels_last)
        self.eval()

    def score(self, z, j):
        x = z.half().float().flatten(0, 2)
        idx = j.long().flatten(0, 2)
        a = torch.stack([net(x) for net in self.votes]).mean(0)
        if len(self.ranks):
            edge = x[:, :, 3].clamp_min(1.0e-7).log() + x[:, :, 12]
            q = torch.stack([net(x) for net in self.ranks]).mean(0)
            a = 0.5 * (0.5 * (q + edge) + a)
        logits = a + self.bias[idx] + shift(x, idx, self.calibration)
        return idx.gather(-1, logits.argmax(-1, keepdim=True)).reshape(j.shape[:3])

    def forward(self, views):
        features, ids = ranked(views, self.edges)
        return self.score(features, ids)
