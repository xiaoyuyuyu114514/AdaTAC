"""AdaTAC and the eight ablations in Table 4.

Inputs are standardized images (B, T, C, H, W), acquisition days (B, T) and
an optional Boolean mask of observed dates. The output is a map of logits.
The patch calendar and spatial dimensions need not agree across datasets.
"""

from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


VARIANTS = {
    "AdaTAC": "Adaptive windows, mean and local change",
    "V1": "Fixed windows, mean only",
    "V2": "Fixed windows, mean and local change",
    "V3": "Globally learned windows",
    "V4": "Local change only",
    "V5": "Mean only",
    "V6": "No content scores",
    "V7": "Linear projection in place of temporal convolution",
    "V8": "No regional correction",
}


class TemporalProjection(nn.Module):
    """Convolve over windows at each pixel, then project to a single feature map."""

    def __init__(self, features: int, windows: int, out: int):
        super().__init__()
        self.windows = windows
        self.shared = nn.Sequential(
            nn.Conv2d(2 * features, 32, (1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.reduce = nn.AvgPool2d((1, 2))
        self.extra = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(32, 32, (1, 3), padding=(0, 1), bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(),
            )
        ])
        self.merge = nn.Conv2d((windows // 2) * 32, out, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, _, h, w = x.shape
        # The kernel has height one. Flattening H and W here never mixes pixels.
        z = x.permute(0, 2, 3, 1).reshape(b, h * w, self.windows, -1)
        z = self.reduce(self.shared(z.permute(0, 3, 1, 2)))
        for layer in self.extra:
            z = z + layer(z)
        z = z.permute(0, 2, 3, 1).reshape(b, h, w, -1)
        return self.merge(z.permute(0, 3, 1, 2))


class SpatialBlock(nn.Module):
    def __init__(self, cin: int, cout: int, decoder: bool = False):
        super().__init__()

        def norm():
            return nn.BatchNorm2d(cout) if decoder else nn.GroupNorm(8, cout)

        self.first = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), norm(), nn.ReLU()
        )
        self.refine = nn.Sequential(nn.Conv2d(cout, cout, 3, padding=1, bias=False), norm())

    def forward(self, x: Tensor) -> Tensor:
        y = self.first(x)
        return F.relu(y + self.refine(y))


class RegionHead(nn.Module):
    """Pool high-confidence pixels into one soft prototype per class and patch."""

    def __init__(self, classes: int):
        super().__init__()
        self.classifier = nn.Conv2d(32, classes, 1)
        self.embed = nn.Conv2d(32, 16, 1, bias=False)
        self.correction = nn.Conv2d(16, classes, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        logits = self.classifier(x)
        p = logits.float().flatten(2).softmax(1)
        weights = p.square()
        weights = weights / (weights.sum(-1, keepdim=True) + 1.0)
        regions = torch.bmm(weights, self.embed(x).flatten(2).transpose(1, 2))
        context = torch.bmm(regions.transpose(1, 2), p)
        return logits + self.correction(context.unflatten(2, x.shape[-2:]))


class SpatialUNet(nn.Module):
    def __init__(self, cin: int, classes: int):
        super().__init__()
        widths = (32, 64, 96, 128)
        self.encoders = nn.ModuleList(
            SpatialBlock(a, b) for a, b in zip((cin,) + widths, widths)
        )
        self.ups = nn.ModuleList(
            nn.ConvTranspose2d(a, b, 2, stride=2)
            for a, b in zip(widths[:0:-1], widths[-2::-1])
        )
        self.decoders = nn.ModuleList(SpatialBlock(2 * c, c, True) for c in widths[-2::-1])
        self.head = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, padding_mode="reflect", bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            RegionHead(classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        skips = []
        for i, layer in enumerate(self.encoders):
            x = layer(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        for up, layer, skip in zip(self.ups, self.decoders, reversed(skips[:-1])):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat((x, skip), dim=1))
        return self.head(x)


def initialize(module: nn.Module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.xavier_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class AdaTAC(nn.Module):
    """The paper configuration uses 24 ordered windows and 24 spectral features.

    Construct one network per dataset. Use the calendar bounds saved with
    the checkpoint, including for date removal and transfer experiments.
    """

    def __init__(
        self,
        in_channels: int = 10,
        classes: int = 20,
        day_range: Tuple[float, float] = (16, 421),
        variant: str = "AdaTAC",
        *,
        windows: int = 24,
        channels: int = 24,
        sigma: float = 30.0,
        projection: int = 64,
        ridge: float = 0.0002,
        time_scale: float = 365.0,
    ):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}. Choose from {list(VARIANTS)}")
        lo, hi = map(float, day_range)
        if hi <= lo or windows < 2 or windows % 2 or min(sigma, ridge, time_scale) <= 0:
            raise ValueError("Use an ordered date range, positive scales and an even window count")
        self.variant = variant
        self.in_channels = in_channels
        self.classes = classes
        self.day_range = (lo, hi)
        self.register_buffer("centers_days", torch.linspace(lo, hi, windows))
        self.sigma, self.time_scale, self.ridge = sigma, time_scale, ridge
        self.offset_limit = 0.45 * (hi - lo) / (windows - 1)
        self.season_bias = nn.Parameter(torch.zeros(windows, 2))
        self.modulation = nn.Sequential(nn.Linear(2 * channels + 3, 24), nn.GELU(), nn.Linear(24, 2))
        self.spectral = nn.Sequential(nn.Conv2d(in_channels, channels, 1), nn.GELU())
        self.score = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, windows, 1),
        )
        self.context_gain = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.compress = nn.Sequential(
            TemporalProjection(channels, windows, projection),
            nn.GroupNorm(8, projection),
            nn.ReLU(),
        )
        self.spatial = SpatialUNet(projection, classes)
        self.apply(initialize)
        for layer in (self.modulation[-1], self.score[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.spatial.head[-1].correction.weight)
        # Preserve the parameter layouts of the independently trained variants.
        if variant in ("V1", "V2", "V3"):
            self.modulation.requires_grad_(False)
            self.season_bias.requires_grad_(variant == "V3")
        if variant == "V6":
            self.score[-1].requires_grad_(False)
        if variant == "V7":
            self.compress[0] = nn.Conv2d(2 * windows * channels, projection, 1, bias=False)
            initialize(self.compress[0])
        if variant == "V8":
            self.spatial.head[-1] = self.spatial.head[-1].classifier

    def window_parameters(self, features: Tensor, dates: Tensor, valid: Tensor):
        """Return centers and standard deviations in days, one row per sample."""
        anchors = self.centers_days.expand(dates.shape[0], -1)
        if self.variant in ("V1", "V2"):
            return anchors, torch.full_like(anchors, self.sigma)
        if self.variant == "V3":
            correction = self.season_bias.tanh().expand(dates.shape[0], -1, -1)
        else:
            scene = F.layer_norm(features.mean((-2, -1)), (features.shape[2],))
            delta = (dates[:, None] - anchors[:, :, None]) / self.sigma
            prior = (-0.5 * delta.square()).masked_fill(~valid[:, None], -torch.inf)
            w = prior.softmax(2)
            offset = (w * delta).sum(2, keepdim=True)
            diff = delta - offset
            spread = (w * diff.square()).sum(2, keepdim=True)
            support = -w.square().sum(2, keepdim=True).log()
            patch = torch.cat((torch.bmm(w, scene), torch.bmm(w * diff, scene),
                               offset, spread, support), dim=2)
            correction = (self.season_bias + self.modulation(patch)).tanh()
        center = (anchors + self.offset_limit * correction[..., 0]).clamp(*self.day_range)
        scale = self.sigma * (1.0 + 0.5 * correction[..., 1])
        return center, scale

    def summarize(self, features: Tensor, scores: Tensor, dates: Tensor, valid: Tensor):
        """Weighted mean and regularized, scaled covariance at each pixel."""
        center, scale = self.window_parameters(features, dates, valid)
        time = dates / self.time_scale
        z = (time[:, None] - (center / self.time_scale)[:, :, None])
        # Fixed-window MTLCC checkpoints used a scalar bandwidth.
        if self.variant in ("V1", "V2") and self.in_channels == 13:
            prior = -0.5 * (z / (self.sigma / self.time_scale)).square()
        else:
            prior = -0.5 * (z / (scale / self.time_scale)[:, :, None]).square()
        logits = scores.transpose(1, 2) + prior[..., None, None]
        w = logits.masked_fill(~valid[:, None, :, None, None], -torch.inf).softmax(2)
        state = torch.einsum("bkthw,btchw->bkchw", w, features)
        t = time[:, None, :, None, None]
        dt = t - (w * t).sum(2, keepdim=True)
        coef = w * dt
        cov = torch.einsum("bkthw,btchw->bkchw", coef, features)
        cov = cov - state * coef.sum(2)[:, :, None]
        change = cov / ((w * dt.square()).sum(2)[:, :, None] + self.ridge).sqrt()
        if self.variant in ("V1", "V5"):
            change = torch.zeros_like(change)
        elif self.variant == "V4":
            state = torch.zeros_like(state)
        return torch.cat((state, change), 2).flatten(1, 2)

    def forward(
        self, x: Tensor, batch_positions: Tensor, valid_mask: Optional[Tensor] = None,
        spatial_flip: Sequence[int] = (),
    ) -> Tensor:
        shape = x.shape[:2]
        if x.ndim != 5 or x.shape[2] != self.in_channels or min(x.shape[-2:]) < 8:
            raise ValueError(f"Expected B,T,{self.in_channels},H,W with H and W at least 8")
        if batch_positions.shape != shape:
            raise ValueError("Expected one day per observation (B, T)")
        if valid_mask is None:
            valid_mask = torch.ones_like(batch_positions, dtype=torch.bool)
        valid = valid_mask.bool()
        if valid.shape != shape or not valid.any(1).all():
            raise ValueError("Each sample must have at least one valid date")
        dates = batch_positions.float().masked_fill(~valid, 0.0)
        x = x.masked_fill(~valid[:, :, None, None, None], 0.0)
        spectral = self.spectral(x.flatten(0, 1))
        local = self.score[1](self.score[0](spectral))
        values = spectral + self.context_gain.tanh().to(local.dtype) * local
        scores = self.score[2](local).unflatten(0, shape)
        if self.variant == "V6":
            scores = torch.zeros_like(scores)
        with torch.autocast(device_type=x.device.type, enabled=False):
            moments = self.summarize(values.unflatten(0, shape).float(), scores.float(), dates, valid)
        encoded = self.compress(moments)
        if spatial_flip:
            return self.spatial(encoded.flip(spatial_flip)).flip(spatial_flip)
        return self.spatial(encoded)
