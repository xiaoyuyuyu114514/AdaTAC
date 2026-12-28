"""Fit boundary correction and reranking heads on the MTLCC split-0 development data."""

import math
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from adatac.mtlcc import MTLCC, RESOLUTIONS
from .scoring import EdgeCorrection, RankMix, Vote, avg2, to_maps, ranked, encode, decode, Branch
from .predict import Five, ORDER

K = 17
N = 5
DEV = "cuda"
SEEDS = [1, 17, 93]


def log(*args):
    print(*args, flush=True)


def setup():
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")


def normalized(ds, bs=32, by_dates=False):
    base = (
        ds.path
        / f"cache_{ds.side*10}_fold0"
        / ({"train": "train", "val": "val", "test": "eval"}[ds.split] + str(ds.year % 100))
    )
    if not base.exists():
        yield from archive_batches(ds, bs, by_dates)
        return
    ids = np.load(base / "ids.npy")
    assert ids.tolist() == ds.ids
    day = np.load(base / "day.npy", mmap_mode="r")
    bands = [np.load(base / (k + ".npy"), mmap_mode="r") for k, _, _ in RESOLUTIONS]
    mu, sd = [torch.tensor(ds.norm[k], device=DEV).view(1, 1, 13, 1, 1) for k in ("mean", "std")]
    count = (day > 0).sum(1)
    if by_dates:
        ix = np.argsort(count, kind="stable")
        groups = np.split(ix, np.flatnonzero(np.diff(count[ix])) + 1)
    else:
        groups = [np.arange(len(ids))]
    parts = [g[i : i + bs] for g in groups for i in range(0, len(g), bs)]

    def load(k):
        gg = parts[k]
        a = day[gg]
        valid = a > 0
        size = int(valid.sum(1).max())
        ord0 = np.argsort(~valid, axis=1, kind="stable")[:, :size]
        mask = np.take_along_axis(valid, ord0, axis=1)
        d = np.take_along_axis(a, ord0, axis=1).astype(np.int64)
        d[~mask] = 0
        assert np.array_equal(mask.sum(1), count[gg])
        return (
            gg,
            [torch.from_numpy(z[gg[:, None], ord0].astype(np.float32)) for z in bands],
            torch.from_numpy(d),
            torch.from_numpy(mask),
        )

    with ThreadPoolExecutor(1) as q:
        fut = q.submit(load, 0)
        for i in range(len(parts)):
            batch, raw, d0, v0 = fut.result()
            if i + 1 < len(parts):
                fut = q.submit(load, i + 1)
            d = d0.cuda()
            v = v0.cuda()
            maps = []
            for t in raw:
                r = t.cuda().permute(0, 1, 4, 2, 3)
                if r.shape[-1] != ds.side:
                    r = F.interpolate(
                        r.flatten(0, 1),
                        size=(ds.side, ds.side),
                        mode="bilinear",
                        align_corners=False,
                    ).unflatten(0, tuple(d.shape))
                maps.append(r)
            x = torch.cat(maps, 2).sub_(mu).div_(sd).masked_fill_(~v[:, :, None, None, None], 0.0)
            yield batch, x, d, v


def cpu_state(m):
    return {k: v.detach().contiguous().cpu() for k, v in m.state_dict().items()}


def hist_counts(p, y):
    p = (np.ascontiguousarray(p).astype(np.float32) / 255.0) ** 2
    p /= p.sum(-1, keepdims=True).clip(1.0e-6)
    root = np.mean(np.sqrt(p), axis=-2) ** 2
    top = root.argsort(-1)[..., ::-1][..., :2]
    score = np.take_along_axis(root, top, -1)
    m = np.clip(np.rint(score * 255), 0, 255).astype("float32") / 255.0
    gap = np.log(m[..., 0].clip(1.0e-6) / m[..., 1].clip(1.0e-6))
    ix = np.searchsorted(np.array([0.24, 0.50, 0.85, 1.35, 2.4, 4.5], dtype="float32"), gap)
    code = (top[..., 0] * K + top[..., 1]) * 7 + ix
    return np.stack(
        [
            np.bincount(code[(y == top[..., k]) & (y < K)], minlength=K * K * 7).reshape(K, K, 7)
            for k in (0, 1)
        ],
        axis=-1,
    )


def offsets(hist, kappa=1600.0):
    # MTLCC has no explicit background output; channel 0 is sugar beet.
    mat = hist.astype("float64")
    ref = mat.sum((0, 1))
    ref /= ref.sum(-1, keepdims=True) + 0.01

    def response(a):
        pair = a + kappa * ref + 1.0e-3
        return (
            np.log(pair[..., 0] / pair[..., 1])
            - np.log((ref[..., 0] + 1.0e-6) / (ref[..., 1] + 1.0e-6))
        ).clip(-1.1, 1.1)

    out = 0.5 * (response(mat.sum(1, keepdims=True)) + response(mat.sum(0, keepdims=True)))
    return torch.as_tensor(out.ravel(), dtype=torch.float)


def edge_inputs(p):
    m = p.mean(3)
    st = p.std(3, unbiased=False)
    b = m.topk(2, dim=-1).values
    peak = b[..., 0:1].expand_as(m)
    gap = (b[..., :1] - b[..., 1:2]).expand_as(m)
    null = torch.zeros_like(m)
    d = torch.stack([m, st, peak, gap, avg2(m, 3), avg2(m, 9), null, null], -1)
    return m, m.clamp_min(1.0e-7).log(), None, to_maps(d), None


def edge_loss(logits, y):
    valid = y < K
    edge = torch.zeros_like(valid)
    for j in (1, 2):
        a = (
            (slice(None), slice(1, None), slice(None))
            if j == 1
            else (slice(None), slice(None), slice(1, None))
        )
        b = (
            (slice(None), slice(None, -1), slice(None))
            if j == 1
            else (slice(None), slice(None), slice(None, -1))
        )
        dif = (y[a] != y[b]) & valid[a] & valid[b]
        edge[a] |= dif
        edge[b] |= dif
    oh = F.one_hot(y.masked_fill(~valid, 0), K).float() * valid[..., None]
    w = (1 + 2 * edge.float()) * valid
    per = F.cross_entropy(logits.permute(0, 3, 1, 2), y, reduction="none", ignore_index=19)
    loss = (per * w).sum() / w.sum().clamp_min(1.0)
    p = (logits * 2).softmax(-1) * valid[..., None]
    denom = oh.sum((0, 1, 2))
    hit = (p * oh).sum((0, 1, 2))
    iou = (hit + 1) / (denom + p.sum((0, 1, 2)) - hit + 1)
    return loss + 0.25 * ((1.0 - iou) * (denom > 15)).sum() / (denom > 15).sum().float().clamp_min(
        1.0
    )


def learn_edge(p, y, seed):
    torch.manual_seed(seed + 410)
    net = EdgeCorrection().to(DEV, memory_format=torch.channels_last)
    nn.init.zeros_(net.net[-1].weight)
    nn.init.zeros_(net.net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0023, weight_decay=0.03, fused=True)
    gen = torch.Generator(device=DEV).manual_seed(100 + seed)
    for i in range(1200):
        if i % 4 == 0:
            opt.param_groups[0]["lr"] = (
                0.0023
                * (0.10 + 0.45 * (1 + math.cos(math.pi * i / 1200)))
                * min((i + 20) / 50.0, 1.0)
            )
        # 36 x 16^2 inner pixels matches 4 x 48^2 on PASTIS.
        sel = torch.randint(len(p), (36,), generator=gen, device=DEV)
        gt = y[sel].long()
        x = decode(p[sel])
        if i % 2:
            gt = gt.transpose(-2, -1)
            x = x.transpose(1, 2)
        u = edge_inputs(x)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(u)[:, 4:-4, 4:-4, :]
        loss = edge_loss(z, gt[:, 4:-4, 4:-4])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
    assert torch.isfinite(loss)
    return net.eval()


def jaccard(s, j, y):
    a = (s * 2.5).softmax(-1)
    label = (j == y[:, None]).float()
    tp = (a * label).sum(1)
    pred = a.new_zeros(K).scatter_add_(0, j.flatten(), a.flatten())
    gt = a.new_zeros(K).scatter_add_(0, y, torch.ones_like(y, dtype=torch.float))
    hit = a.new_zeros(K).scatter_add_(0, y, tp)
    good = gt >= 12.0
    return (
        (1.0 - (hit + 1.0) / (pred + gt - hit + 1.0)) * good
    ).sum() / good.float().sum().clamp_min(1.0)


def learn_layer(z, ids, y, pool, tag, seed):
    assert tag in ("rank", "vote")
    is_rank = tag == "rank"
    steps = 500 if is_rank else 1000
    g = torch.Generator(device=DEV).manual_seed((393 if is_rank else 31415) + seed)
    torch.manual_seed((197 * 11 if is_rank else 826) + seed)
    net = (RankMix() if is_rank else Vote("default")).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.04, fused=True)
    for i in range(steps):
        if i % 5 == 0:
            opt.param_groups[0]["lr"] = 0.0025 * (0.10 + 0.45 * (1 + math.cos(math.pi * i / steps)))
        sel = pool.index_select(0, torch.randint(len(pool), (6144,), device=DEV, generator=g))
        x = z.index_select(0, sel).float()
        js = ids.index_select(0, sel).long()
        gt = y.index_select(0, sel)
        label = (js == gt[:, None]).long().argmax(-1)
        opt.zero_grad(set_to_none=True)
        logits = net(x)
        loss = F.cross_entropy(logits, label, reduction="none").mean() + (
            0.55 if is_rank else 0.52
        ) * jaccard(logits, js, gt)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    return net.eval()


def crease(x):
    return x[..., 3].clamp_min(1.0e-7).log() + x[..., 12]


def makefit(z, j, y, mask, seeds=SEEDS):
    allow = torch.as_tensor(mask, device=DEV, dtype=torch.bool)[:, None, None] & (y < K)
    pool = (allow & (j == y[..., None]).any(-1)).flatten().nonzero(as_tuple=True)[0]
    flat = z.view(-1, 3, 73)
    ids = j.view(-1, 3)
    e = crease(flat.float()).argmax(-1)
    pred = ids.gather(1, e[:, None]).view_as(y)
    keys = (y * 17 + pred)[allow]
    cm = torch.bincount(keys, minlength=289).view(17, 17).double()
    tp = cm.diag()
    assert cm.sum(1).min() > 0
    iou = tp / (cm.sum(1) + cm.sum(0) - tp)
    b = (0.75 - iou).clamp(-0.2, 0.3).float()
    with torch.backends.cudnn.flags(benchmark=False):
        ranks = nn.ModuleList([learn_layer(flat, ids, y.flatten(), pool, "rank", s) for s in seeds])
        votes = nn.ModuleList([learn_layer(flat, ids, y.flatten(), pool, "vote", s) for s in seeds])
    return ranks, votes, b


def archive_groups(ds, bs, by_dates):
    """Buffer one incomplete batch per calendar length, preserving the original ID order."""
    groups = {}
    for i, key in enumerate(ds.ids):
        rec = ds.record(key)
        n = int((rec["day"] > 0).sum()) if by_dates else -1
        bucket = groups.setdefault(n, [])
        bucket.append((i, rec))
        if len(bucket) == bs:
            yield bucket
            groups[n] = []
    for n in sorted(groups):
        if groups[n]:
            yield groups[n]


def archive_batches(ds, bs, by_dates=False):
    """Match the processing of predecoded data when reading the publisher ZIP."""
    mu, sd = [torch.tensor(ds.norm[k], device=DEV).view(1, 1, 13, 1, 1) for k in ("mean", "std")]
    for group in archive_groups(ds, bs, by_dates):
        ix = np.array([i for i, _ in group])
        rows = [r for _, r in group]
        masks = [r["day"] > 0 for r in rows]
        size = max(int(m.sum()) for m in masks)
        valid = torch.zeros((len(ix), size), dtype=torch.bool, device=DEV)
        days = torch.zeros((len(ix), size), dtype=torch.long, device=DEV)
        for j, (r, m) in enumerate(zip(rows, masks)):
            valid[j, : int(m.sum())] = True
            days[j, : int(m.sum())] = torch.as_tensor(r["day"][m], device=DEV)
        pieces = []
        for name, ratio, ch in RESOLUTIONS:
            grid = np.zeros(
                (len(ix), size, ds.side // ratio, ds.side // ratio, ch), dtype="float32"
            )
            for j, (r, m) in enumerate(zip(rows, masks)):
                grid[j, : int(m.sum())] = r[name][m]
            a = torch.as_tensor(grid, device=DEV).permute(0, 1, 4, 2, 3)
            if ratio > 1:
                a = F.interpolate(
                    a.flatten(0, 1), size=(ds.side, ds.side), mode="bilinear", align_corners=False
                ).unflatten(0, tuple(days.shape))
            pieces.append(a)
        x = torch.cat(pieces, 2).sub_(mu).div_(sd).masked_fill_(~valid[:, :, None, None, None], 0.0)
        yield ix, x, days, valid


def labels(ds):
    if ds.path.is_dir():
        folder = ds.rows[ds.ids[0]][0]
        if np.array_equal(np.load(folder / "ids.npy"), ds.ids):
            return np.load(folder / "y.npy")
    return np.stack([ds.record(k)["y"] for k in ds.ids])


@torch.no_grad()
def pretrain_inputs(ds, model):
    raw = np.empty((len(ds), 24, 24, N, K), "uint8")
    hist = np.zeros((K, K, 7, 2), "int64")
    y = labels(ds)
    for ix, x, d, v in normalized(ds):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l = torch.stack([m(x, d, v) for m in model.nets])
        a = encode(l.float().softmax(2).permute(1, 3, 4, 0, 2)).cpu().numpy()
        raw[ix] = a
        hist += hist_counts(a, y[ix])
        if int(ix[-1]) + 1 == len(ds) or (int(ix[-1]) + 1) % 4096 == 0:
            log("Train", int(ix[-1]) + 1, len(ds))
    return torch.as_tensor(raw, device=DEV), torch.as_tensor(y, device=DEV), hist


@torch.no_grad()
def calibration(ds, heads, experts):
    y = torch.as_tensor(labels(ds), device="cuda", dtype=torch.long)
    z = torch.empty((len(ds), 24, 24, 3, 73), device="cuda", dtype=torch.float16)
    j = torch.empty((len(ds), 24, 24, 3), device="cuda", dtype=torch.uint8)
    done = np.zeros(len(ds), bool)
    i = 0
    for ix, x, d, v in normalized(ds, bs=32, by_dates=True):
        data = experts(x, d, v)
        vec, codes = ranked(data, heads)
        z[ix] = vec.half()
        j[ix] = codes.byte()
        assert not done[ix].any()
        done[ix] = True
        i += len(ix)
        if i % 1024 < len(ix) or done.all():
            log(time.strftime("%H:%M:%S"), "calibration", i, len(ds))
    assert done.all() and z.isfinite().all()
    return z, j, y


def fit(path, ck, out):
    setup()
    experts = Five(ck)
    trainset, val = [MTLCC(path, year=2016, side=24, split=s, fold=0) for s in ("train", "val")]
    assert len(trainset) == 27053 and len(val) == 8519 and not set(trainset.ids) & set(val.ids)
    raw, y, hist = pretrain_inputs(trainset, experts)
    save_file({"coeff": offsets(hist)}, str(out / "offsets.safetensors"))
    edges = nn.ModuleList([learn_edge(raw, y, s) for s in SEEDS])
    save_file(cpu_state(edges), str(out / "boundary.safetensors"))
    del raw, y
    torch.cuda.empty_cache()
    z, j, y = calibration(val, edges, experts)
    torch.use_deterministic_algorithms(True)
    ranks, votes, bias = makefit(z, j, y, np.ones(len(val), bool))
    head = Branch(len(SEEDS))
    head.ranks.load_state_dict(ranks.state_dict())
    head.votes.load_state_dict(votes.state_dict())
    head.bias.copy_(bias)
    save_file(cpu_state(head), str(out / "fusion.safetensors"))
    log("Saved", out, "experts", ORDER)
