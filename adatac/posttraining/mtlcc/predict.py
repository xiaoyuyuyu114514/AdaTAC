"""MTLCC fold 0. Reuse the projected temporal signal for four orientations and overlapping local predictions."""

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from adatac.inference import load_model
from .scoring import Branch, ranked, EdgeCorrection

ORDER = ["AdaTAC", "V2", "V5", "V3", "V4"]


def get_id(name):
    return "mtlcc-f0-" + name.lower() + "-24"


def precision():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")


def project(net, x, d, v):
    shape = x.shape[:2]
    z = net.spectral(x.flatten(0, 1))
    local = net.score[1](net.score[0](z))
    f = z + net.context_gain.tanh().to(z.dtype) * local
    s = net.score[2](local).unflatten(0, shape)
    a = net.summarize(f.unflatten(0, shape).float(), s.float(), d, v)
    return net.compress[0](a)


def spatial_views(net, z):
    b, c, h, w = z.shape
    full = net.compress[2](net.compress[1](z))
    axes = [(), (-1,), (-2,), (-2, -1)]
    views = torch.cat([full if not a else full.flip(a) for a in axes])
    p = net.spatial(views).float().softmax(1).chunk(4)
    mean = torch.stack([q.flip(a) if a else q for q, a in zip(p, axes)]).mean(0)
    tiles = z.unfold(2, 16, 8).unfold(3, 16, 8).permute(0, 2, 3, 1, 4, 5).reshape(-1, c, 16, 16)
    local = net.compress[2](net.compress[1](tiles))
    regional = net.spatial(local).float().softmax(1).unflatten(0, (b, -1))
    return p[0], mean, regional


def moments(p, H, weight):
    b, k, c, h, w = p.shape
    vals = torch.cat((p, p.square(), p.sqrt(), torch.ones_like(p[:, :, :1])), 2) * weight
    z = F.fold(vals.flatten(2).transpose(1, 2), (H, H), 16, stride=8)
    return (z[:, :-1] / z[:, -1:]).unflatten(1, (3, c)).permute(0, 3, 4, 1, 2).half()


class Five(nn.Module):
    def __init__(self, ck, device="cuda"):
        super().__init__()
        precision()
        self.nets = nn.ModuleList([load_model(get_id(k), ck, device) for k in ORDER])
        assert [m.variant for m in self.nets] == ORDER
        t = torch.arange(16, dtype=torch.float32, device=device) + 0.5
        q = (1.0 - (t / 8.0 - 1.0).abs()).clamp_min(0.08)
        self.register_buffer("blend", q[:, None] * q[None, :])
        self.eval()

    def forward(self, x, d, v):
        x = x.masked_fill(~v[:, :, None, None, None], 0.0)
        d = d.float().masked_fill(~v, 0.0)
        plain = []
        avg = []
        loc = []
        for net in self.nets:
            a, p, q = spatial_views(net, project(net, x, d, v))
            plain.append(a)
            avg.append(p)
            loc.append(moments(q, x.shape[-1], self.blend))
        stack = torch.stack(avg, 0).permute(1, 3, 4, 0, 2).contiguous().half().float()
        base = torch.stack(plain).half().float().mean(0).permute(0, 2, 3, 1).contiguous()
        mu, ms, sq = torch.stack(loc, 3).float().mean(3).unbind(-2)
        sd = (ms - mu.square()).clamp_min(0).sqrt()
        return dict(
            mirror_stack=stack,
            base=base,
            local_mean=mu.half().float(),
            local_sd=sd.half().float(),
            local_root=sq.square().half().float(),
        )


class Predictor(nn.Module):
    def __init__(self, checkpoints, folder, device="cuda"):
        super().__init__()
        folder = Path(folder)
        self.experts = Five(checkpoints, device)
        self.edges = nn.ModuleList([EdgeCorrection() for _ in range(3)])
        self.edges.load_state_dict(load_file(str(folder / "boundary.safetensors")))
        self.edges.to(memory_format=torch.channels_last)
        self.scoring = Branch(3)
        self.scoring.load_state_dict(load_file(str(folder / "fusion.safetensors")))
        self.register_buffer("correction", load_file(str(folder / "offsets.safetensors"))["coeff"])
        self.eval().to(device)

    @torch.inference_mode()
    def forward(self, x, d, v=None):
        if v is None:
            v = torch.ones_like(d, dtype=torch.bool)
        if (
            x.shape[2] != 13
            or x.shape[3] != x.shape[4]
            or x.shape[3] not in (24, 48)
            or x.shape[:2] != d.shape
            or d.shape != v.shape
        ):
            raise ValueError("Expected B,T,13,H,W and aligned B,T dates and mask")
        views = self.experts(x, d, v)
        z, j = ranked(views, self.edges)
        return self.scoring(z, j, self.correction)
