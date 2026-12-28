"""Fit the PASTIS heads on folds 2, 3 and 4 and the candidate scorers on fold 5."""

from concurrent.futures import ThreadPoolExecutor
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from adatac.data import Pastis, collate
from .scoring import (
    FastFusion,
    EdgeCorrection,
    RankMix,
    Vote,
    ranked,
    encode,
    decode,
    avg2,
    to_maps,
)
from .views import summary0, viewset
from .predict import ExpertSet, setup, get_summary

DEV = "cuda"


def batches(ds):
    def get(i):
        return collate([ds[k] for k in range(i, min(i + 2, len(ds)))])

    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(get, 0)
        for i in range(0, len(ds), 2):
            x, d, v, y, ids = job.result()
            if i + 2 < len(ds):
                job = pool.submit(get, i + 2)
            assert ids == ds.ids[i : i + 2]
            yield i, x.cuda(), d.cuda(), v.cuda(), y.cuda()


def edge_inputs(p):
    m = p.mean(3)
    st = p.std(3, unbiased=False)
    best = m.topk(2, dim=-1).values
    peak = best[..., 0:1].expand_as(m)
    gap = (best[..., :1] - best[..., 1:2]).expand_as(m)
    bg = m[:, :, :, 0:1].expand_as(m)
    it = torch.zeros_like(m)
    it[..., 0] = 1.0
    d = torch.stack([m, st, peak, gap, avg2(m, 3), avg2(m, 9), bg, it], -1)
    return m, m.clamp_min(1.0e-7).log(), None, to_maps(d), None


def edge_loss(logits, y):
    valid = y < 19
    border = torch.zeros_like(valid)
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
        edge = (y[a] != y[b]) & valid[a] & valid[b]
        border[a] |= edge
        border[b] |= edge
    oh = F.one_hot(y, 20).float()[..., :19]
    w = (1 + 2 * border.float()) * valid
    per = F.cross_entropy(logits.permute(0, 3, 1, 2), y, reduction="none", ignore_index=19)
    loss = (per * w).sum() / w.sum().clamp_min(1.0)
    p = (logits * 2).softmax(-1)[..., :19] * valid[..., None]
    denom = oh.sum((0, 1, 2))
    hit = (p * oh).sum((0, 1, 2))
    iou = (hit + 1) / (denom + p.sum((0, 1, 2)) - hit + 1)
    return loss + 0.25 * ((1 - iou) * (denom > 15)).sum() / (denom > 15).sum().float().clamp_min(
        1.0
    )


def learn_edge(t, y, seed):
    torch.manual_seed(seed + 410)
    net = EdgeCorrection().to("cuda", memory_format=torch.channels_last)
    nn.init.zeros_(net.net[-1].weight)
    nn.init.zeros_(net.net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0023, weight_decay=0.03, fused=True)
    gen = torch.Generator(device="cuda").manual_seed(100 + seed)
    win = 56
    axis = torch.arange(win, device="cuda")

    def draw(n):
        return torch.randint(n, (4,), generator=gen, device="cuda")

    for i in range(1200):
        if i % 4 == 0:
            opt.param_groups[0]["lr"] = (
                0.0023
                * (0.10 + 0.45 * (1 + math.cos(math.pi * i / 1200)))
                * min((i + 20) / 50, 1.0)
            )
        vi = draw(len(t))[:, None, None]
        yi = (axis[None, :] + draw(128 - win + 1)[:, None])[:, :, None]
        xi = (axis[None, :] + draw(128 - win + 1)[:, None])[:, None, :]
        draw(2)  # Keep the same random-number sequence for training patch coordinates.
        gt = y[vi, yi, xi].long()
        x = decode(t[vi, yi, xi])
        if i % 2:
            gt = gt.transpose(-2, -1)
            x = x.transpose(1, 2)
        feat = edge_inputs(x)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(feat)[:, 4:-4, 4:-4, :]
        loss = edge_loss(z, gt[:, 4:-4, 4:-4])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
    assert torch.isfinite(loss)
    return net.eval()


def jaccard(s, j, y):
    a = (s * 2.5).softmax(-1)
    label = (j == y[:, None]).float()
    tp = (a * label).sum(1)
    pred = a.new_zeros(20).scatter_add_(0, j.flatten(), a.flatten())
    gt = a.new_zeros(20).scatter_add_(0, y, torch.ones_like(y, dtype=torch.float))
    hit = a.new_zeros(20).scatter_add_(0, y, tp)
    good = gt >= 12.0
    return (
        (1.0 - (hit + 1.0) / (pred + gt - hit + 1.0)) * good
    ).sum() / good.float().sum().clamp_min(1.0)


def learn_rank(z, codes, gt, ix, seed):
    gen = torch.Generator(device="cuda").manual_seed(393 + seed)
    torch.manual_seed(197 * 11 + seed)
    net = RankMix().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.04, fused=True)
    for t in range(500):
        if t % 5 == 0:
            opt.param_groups[0]["lr"] = 0.0025 * (0.10 + 0.45 * (1 + math.cos(math.pi * t / 500)))
        idx = ix.index_select(0, torch.randint(len(ix), (6144,), device="cuda", generator=gen))
        x = z.index_select(0, idx).float()
        j = codes.index_select(0, idx).long()
        y = gt.index_select(0, idx)
        opt.zero_grad(set_to_none=True)
        s = net(x)
        label = (j == y[:, None]).long().argmax(-1)
        loss = F.cross_entropy(s, label, reduction="none").mean() + 0.55 * jaccard(s, j, y)
        loss.backward()
        opt.step()
    assert torch.isfinite(loss)
    return net.eval()


def offsets(hist, kappa=1600.0):
    # Class-specific log odds relative to the average in each confidence bin.
    mat = hist.astype("float64")

    def response(a, typ):
        ref = typ / (typ.sum(-1, keepdims=True) + 0.01)
        pair = a + kappa * ref + 1.0e-3
        return (
            np.log(pair[..., 0] / pair[..., 1])
            - np.log((ref[..., 0] + 1.0e-6) / (ref[..., 1] + 1.0e-6))
        ).clip(-1.1, 1.1)

    general = mat[1:, 1:].sum((0, 1))
    bgfirst = mat[:1, 1:].sum((0, 1))
    bgsecond = mat[1:, :1].sum((0, 1))
    first = np.broadcast_to(general, (20, 1, 7, 2)).copy()
    second = np.broadcast_to(general, (1, 20, 7, 2)).copy()
    first[0] = bgfirst
    second[:, 0] = bgsecond
    a = response(mat[:, 1:].sum(1, keepdims=True), first)
    b = response(mat[1:, :].sum(0, keepdims=True), second)
    out = 0.5 * (a + b)
    out[:1] = b
    out[:, 0:1] = a
    return torch.as_tensor(out.ravel(), dtype=torch.float)


def dice(s, j, y):
    a = (2.5 * s).softmax(-1)
    truth = (j == y[:, None]).float()
    tp = (a * truth).sum(1)
    dist = a.new_zeros(20).scatter_add_(0, j.flatten(), a.flatten())
    gt = a.new_zeros(20).scatter_add_(0, y, torch.ones_like(tp))
    hits = a.new_zeros(20).scatter_add_(0, y, tp)
    ok = gt >= 10
    v = (hits + 0.5) / (0.5 * dist + 0.5 * gt + 0.5)
    return 1.0 - (v * ok).sum() / ok.sum().clamp_min(1.0)


def learn(bank, tag, steps, seed):
    z, ids, gt, idx = bank[:4]
    gen = torch.Generator(device="cuda").manual_seed(31415 + seed)
    torch.manual_seed(826 + seed)
    head = Vote(tag).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.0025, weight_decay=0.04, fused=True)
    for t in range(steps):
        if t % 5 == 0:
            opt.param_groups[0]["lr"] = 0.0025 * (0.10 + 0.45 * (1 + math.cos(math.pi * t / steps)))
        pick = idx.index_select(0, torch.randint(len(idx), (6144,), device="cuda", generator=gen))
        x, j, y = (
            z.index_select(0, pick).float(),
            ids.index_select(0, pick).long(),
            gt.index_select(0, pick),
        )
        label = (j == y[:, None]).long().argmax(-1)
        opt.zero_grad(set_to_none=True)
        s = head(x)
        ce = F.cross_entropy(s, label, reduction="none").mean()
        loss = ce + (0.8 * dice(s, j, y) if tag == "dice" else 0.52 * jaccard(s, j, y))
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("Invalid training loss")
    return head.eval()


def device(x):
    return torch.as_tensor(x, device=DEV)


def stats(y, p):
    vals = (y.long() * 20 + p.long()).flatten(1).clamp_max(19 * 20)
    n = y.shape[0]
    count = torch.zeros((n, 381), dtype=torch.int32, device=DEV)
    count.scatter_add_(1, vals, torch.ones_like(vals, dtype=torch.int32))
    return count[:, :380].reshape(n, 19, 20)


def decision(s, j):
    return j.gather(-1, s.argmax(-1, True)).squeeze(-1)


def training_data(bank, fit):
    z, j, y, c = bank
    fit = device(fit)
    rows = (
        (fit[:, None, None] & (y < 19) & (j == y[..., None]).any(-1))
        .flatten()
        .nonzero(as_tuple=True)[0]
    )
    cm = c[fit].sum(0).double()
    hit = cm.diag()
    assert cm.sum(1).min() > 0
    u = (0.75 - hit / (cm.sum(1) + cm.sum(0)[:19] - hit)).clamp(-0.2, 0.3)
    return z.view(-1, 3, 73), j.view(-1, 3), y.flatten(), rows, F.pad(u, (0, 1)).float()


def train(bank, fit, seeds, typ="default", steps=1000):
    torch.use_deterministic_algorithms(True)
    inputs = training_data(bank, fit)
    r = nn.ModuleList([learn_rank(*inputs[:4], s) for s in seeds])
    h = nn.ModuleList([learn(inputs, typ, steps, s) for s in seeds])
    return r.eval(), h.eval(), inputs[-1]


def training_hist(t, y):
    total = torch.zeros((2800, 2), device=DEV, dtype=torch.int64)
    edges = torch.tensor([0.24, 0.50, 0.85, 1.35, 2.4, 4.5], device=DEV, dtype=torch.float)
    for i in range(0, len(t), 12):
        sl = slice(i, i + 12)
        p = t[sl].float().div_(255.0)
        r = (p / p.square().sum(-1, keepdim=True).clamp_min(1e-6).sqrt()).mean(-2).square_()
        candidate = r.topk(2, -1)
        a = candidate.values.mul(255.0).round_().clamp_(0, 255).div_(255.0).clamp_min_(1e-6)
        prior_bin = torch.bucketize((a[..., 0] / a[..., 1]).log(), edges)
        ids = candidate.indices
        code = (ids[..., 0] * 20 + ids[..., 1]) * 7 + prior_bin
        good = y[sl] < 19
        for j in range(2):
            match = (y[sl] == ids[..., j]) & good
            total[:, j].scatter_add_(0, code.flatten(), match.flatten().long())
    return total.view(20, 20, 7, 2).cpu().numpy()


@torch.no_grad()
def reference_training(ds, experts):
    n = len(ds)
    arr = torch.empty((n, 128, 128, len(experts.nets), 20), device="cuda", dtype=torch.uint8)
    labels = torch.empty((n, 128, 128), device="cuda", dtype=torch.uint8)
    for i, x, dates, v, y in batches(ds):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = torch.stack([net(x, dates, v) for net in experts.nets])
        arr[i : i + len(x)] = encode(out.float().softmax(2).permute(1, 3, 4, 0, 2))
        labels[i : i + len(x)] = y.byte()
        if (i + 2) % 256 == 0:
            print("F2–4", i + 2, n, flush=True)
    hist = training_hist(arr, labels)
    return arr, labels, offsets(hist)


@torch.no_grad()
def calibration_data(ds, experts, edges, temporal):
    n = len(ds)
    z = torch.empty((n, 128, 128, 3, 73), device="cuda", dtype=torch.half)
    ids = torch.empty((n, 128, 128, 3), device="cuda", dtype=torch.uint8)
    y = torch.empty((n, 128, 128), device="cuda", dtype=torch.long)

    def load(i):
        return collate([ds[i]])

    with ThreadPoolExecutor(1) as pool:
        next_input = pool.submit(load, 0)
        collected = []
        for i in range(n):
            x, d, v, t, _ = next_input.result()
            if i + 1 < n:
                next_input = pool.submit(load, i + 1)
            x = x.cuda()
            d = d.cuda()
            v = v.cuda()
            y[i] = t[0].cuda()
            # The original fit used the reference path for the global views and
            # the optional fused kernel for the local views.
            a = viewset(experts, x, d, v, temporal)
            if temporal is not summary0:
                a.update(viewset(experts, x, d, v, summary0, local=False))
            collected.append(a)
            if (i + 1) % 4 == 0 or i + 1 == n:
                batch = {s: torch.cat([w[s] for w in collected], dim=0) for s in a}
                vec, j = ranked(batch, edges)
                sl = slice(i + 1 - len(collected), i + 1)
                z[sl] = vec.half()
                ids[sl] = j.byte()
                collected = []
            if (i + 1) % 64 == 0 or i + 1 == n:
                print("F5", i + 1, n, flush=True)
    pre = decision(z[..., 3].float().clamp_min(1e-7).log() + z[..., 12].float(), ids.long())
    return z, ids, y, stats(y, pre)


def fit(data, checkpoints, out, backend):
    setup()
    torch.set_num_threads(2)
    seeds = [1, 17, 93]
    experts = ExpertSet(checkpoints)
    temporal = get_summary(backend)
    cal = Pastis(data, fold=1, split="val")
    train_data = Pastis(data, fold=1, split="train")
    if len(cal) != 496 or len(train_data) != 1450 or set(train_data.ids).intersection(cal.ids):
        raise ValueError("Expected the PASTIS fold-1 train/validation partition.")
    model = FastFusion(len(seeds)).cuda().eval()
    raw, labels, offset = reference_training(train_data, experts)
    nets = nn.ModuleList([learn_edge(raw, labels, s) for s in seeds])
    model.edges.load_state_dict(nets.state_dict())
    model.calibration.copy_(offset)
    del raw, labels, nets
    torch.cuda.empty_cache()
    bank = calibration_data(cal, experts, model.edges, temporal)
    r, v, b = train(bank, np.ones(len(cal), bool), seeds)
    model.ranks.load_state_dict(r.state_dict())
    model.votes.load_state_dict(v.state_dict())
    model.bias.copy_(b)
    state = {k: w.detach().contiguous().cpu() for k, w in model.state_dict().items()}
    save_file(
        state,
        str(out / "reranker.safetensors"),
        metadata={"fit": "F5", "prior": "F234", "seeds": str(seeds)},
    )
