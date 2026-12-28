"""Five fixed PASTIS networks and a three-candidate scorer."""

import torch
from torch import nn
from safetensors.torch import load_file
from adatac.inference import load_model
from .views import summary0, viewset
from .scoring import FastFusion

ORDER = ("AdaTAC", "V2", "V5", "V3", "V4")


def setup():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")


def get_summary(backend):
    if backend == "torch":
        return summary0
    try:
        from .cuda_moments import fast_summary, kernel

        kernel(46)
        return fast_summary
    except Exception:
        if backend == "cuda":
            raise
        import warnings

        warnings.warn("Accelerated kernel unavailable. Using PyTorch for the temporal aggregation.")
        return summary0


class ExpertSet(nn.Module):
    def __init__(self, checkpoints, device="cuda"):
        super().__init__()
        self.nets = nn.ModuleList(
            [load_model("pastis-f1-" + n.lower() + "-128", checkpoints, device) for n in ORDER]
        )
        self.eval()
        self.requires_grad_(False)


class Predictor(nn.Module):
    def __init__(self, checkpoints, folder, device, backend):
        super().__init__()
        setup()
        self.experts = ExpertSet(checkpoints, device)
        self.post = FastFusion()
        self.post.load_state_dict(load_file(str(folder / "reranker.safetensors")))
        self.post.to(device)
        self.summary = get_summary(backend)
        self.backend = "torch" if self.summary is summary0 else "cuda"
        self.eval()

    def forward(self, x, dates, valid):
        return self.post(viewset(self.experts, x, dates, valid, self.summary))
