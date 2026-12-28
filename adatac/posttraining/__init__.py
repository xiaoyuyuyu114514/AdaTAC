"""Inference for the two independently fitted AdaTAC candidate rerankers."""

from pathlib import Path
import torch
from torch import nn
from ..artifacts import ROOT, checksum, read_json, select_weights


class PostTrained(nn.Module):
    """Return integer labels, not a dense logit volume."""

    returns_labels = True

    def __init__(self, dataset, model):
        super().__init__()
        self.dataset = dataset
        self.model = model
        self.eval()
        self.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, frames, days, valid=None):
        if frames.ndim != 5 or days.shape != frames.shape[:2]:
            raise ValueError("Expected B x T x C x H x W frames with B x T dates.")
        if not frames.is_floating_point() or days.device != frames.device:
            raise ValueError("Use floating point images and place all inputs on the same device.")
        shape = frames.shape[2:]
        sizes = [(10, 128, 128)] if self.dataset == "pastis" else [(13, 24, 24), (13, 48, 48)]
        if shape not in sizes:
            raise ValueError(f"Expected one of {sizes}, got {tuple(shape)}")
        if valid is None:
            valid = torch.ones_like(days, dtype=torch.bool)
        if (
            valid.device != frames.device
            or valid.shape != days.shape
            or valid.dtype != torch.bool
            or not valid.any(1).all()
        ):
            raise ValueError("Use aligned Boolean masks with at least one observation per patch.")
        with torch.autocast(device_type=frames.device.type, enabled=False):
            return self.model(frames.float(), days, valid)


def head_folder(dataset, heads=None):
    """Verify the shipped scoring files. Locally refitted heads are loaded strictly by shape."""
    if dataset not in ("pastis", "mtlcc"):
        raise ValueError("Choose pastis or mtlcc")
    released = ROOT / "weights" / "posttrained" / dataset
    spec = read_json(released / "manifest.json")
    if len(set(spec["base_checkpoints"])) != 5 or spec["dataset"] != dataset:
        raise ValueError("Invalid post-training manifest")
    folder = Path(heads) if heads is not None else released
    for filename, record in spec["files"].items():
        file = folder / filename
        if not file.is_file():
            raise FileNotFoundError(f"Missing candidate reranker file: {file}")
        if folder.resolve() == released.resolve() and (
            file.stat().st_size != record["bytes"] or checksum(file) != record["sha256"]
        ):
            raise ValueError(f"Cannot verify {file}")
    return folder


def load_posttrained(
    dataset, checkpoints="checkpoints", device="cpu", *, heads=None, backend="auto"
):
    """Load the PASTIS fold 1 or MTLCC split 0 post-trained predictor."""
    folder = head_folder(dataset, heads)
    device = torch.device(device)
    if backend not in ("auto", "torch", "cuda"):
        raise ValueError("Unknown temporal backend")
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Choose cpu or cuda")
    if backend == "cuda" and (dataset != "pastis" or device.type != "cuda"):
        raise ValueError("The fused CuPy kernel is specific to CUDA and PASTIS.")
    if dataset == "pastis":
        from .pastis.predict import Predictor, ORDER

        if device.type == "cuda":
            with torch.cuda.device(device):
                model = Predictor(checkpoints, folder, device, backend)
        else:
            model = Predictor(checkpoints, folder, device, "torch")
    else:
        from .mtlcc.predict import Predictor, ORDER
        from .mtlcc.packed import Packed

        model = Packed(Predictor(checkpoints, folder, device))
    declared = [row["variant"] for row in select_weights([dataset + ":posttrained"])]
    if declared != list(ORDER):
        raise ValueError("Unexpected order of base models")
    return PostTrained(dataset, model)
