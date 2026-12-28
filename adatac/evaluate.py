"""Evaluate single models, candidate rerankers and legacy weighted combinations."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from .artifacts import ROOT, model_info, read_json
from .data import collate, dataset
from .inference import load_ensemble, load_model, load_trained, tiled_forward
from .metrics import confusion, scores
from .mtlcc import MTLCC


class MatchedYears(Dataset):
    """Use the intersection of annotated pixels in the two MTLCC years."""

    def __init__(self, data):
        self.data = data
        self.other = MTLCC(data.path, 2017 if data.year == 2016 else 2016, data.side)
        self.rows = {key: i for i, key in enumerate(data.ids)}
        self.ids = sorted(set(data.ids).intersection(self.other.ids))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        key = self.ids[i]
        x, t, y, _ = self.data[self.rows[key]]
        mask = self.other.record(key)["y"] == 19
        y[torch.as_tensor(mask)] = 19
        return x, t, y, key


class GapDataset(Dataset):
    """An archived set of dates to retain for each acquisition calendar."""

    def __init__(self, base, protocol, case):
        self.base = base
        self.rules = {}
        index = {key: i for i, key in enumerate(base.ids)}
        for calendar, group in protocol["groups"].items():
            key = case if isinstance(case, str) else case[calendar]
            keep = group["keep"][key]
            for patch in group["ids"]:
                self.rules[patch] = (index[patch], group["day"], keep)
        self.ids = sorted(self.rules)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        key = self.ids[i]
        idx, days, keep = self.rules[key]
        x, d, y, _ = self.base[idx]
        if days != d.tolist():
            raise ValueError(f"Calendar mismatch in {key}")
        return x[keep], d[keep], y, key


def gap_cases(protocol, condition):
    if condition == "continuous50":
        return [(c["which"], c["weight"]) for c in protocol["continuous"]]
    if condition.startswith("random"):
        rate = int(condition[6:])
        if rate not in range(10, 100, 10):
            raise ValueError("Choose a missing rate of 10, 20, ..., 90")
        return [(f"p{rate:02d}_r{i:02d}", 0.1) for i in range(1, 11)]
    if not all(condition in item["keep"] for item in protocol["groups"].values()):
        raise ValueError("Use full, random50, continuous50, p50_r01 or m01 through m09")
    return [(condition, 1.0)]


def build_model(args, device):
    family = "mtlcc" if args.dataset == "mtlcc" else "pastis"
    if getattr(args, "post_trained", False):
        if args.fold != (1 if family == "pastis" else 0):
            raise ValueError("The rerankers use PASTIS fold 1 and MTLCC split 0.")
        from .posttraining import load_posttrained

        model = load_posttrained(family, args.weights, device, heads=args.heads,
                                 backend=args.backend)
        return model, 128 if family == "pastis" else 24, "AdaTAC (post-trained)"
    if args.trained:
        settings = read_json(args.trained.with_suffix(".json"))
        if (settings["dataset"], settings["fold"]) != (family, args.fold):
            raise ValueError("The checkpoint dataset or fold differs from the requested data")
        return load_trained(args.trained, device), settings["side"], args.trained.stem
    if args.ensemble:
        if args.fold != (1 if family == "pastis" else 0):
            raise ValueError("Ensembles use PASTIS fold 1 or MTLCC split 0")
        return (load_ensemble(family, args.ensemble, args.weights, device),
                128 if family == "pastis" else 24, "ensemble-" + args.ensemble)
    name = args.model or f"{family}-f{args.fold}-adatac-{128 if family == 'pastis' else 24}"
    row = model_info(name)
    if (row["dataset"], row["fold"]) != (family, args.fold):
        raise ValueError("The checkpoint dataset or fold differs from the requested data")
    return load_model(name, args.weights, device), row["side"], name


@torch.inference_mode()
def evaluate(model, samples, dataset_name, tile, device="cpu", batch_size=1,
             workers=0, save_maps=None, amp=False):
    mtlcc = dataset_name == "mtlcc"
    n = 17 if mtlcc else 19
    cm = np.zeros((n, n + 1), dtype=np.int64)
    if isinstance(samples, MTLCC) and samples.split == "test":
        lengths = read_json(ROOT / "data" / "splits" / "mtlcc.json")["observations"]
        counts = np.array(lengths[f"{samples.year}-{samples.side}"])
        indices = np.argsort(counts, kind="stable")
        groups = np.split(indices, np.flatnonzero(np.diff(counts[indices])) + 1)
        batches = [g[i:i + batch_size] for g in groups for i in range(0, len(g), batch_size)]
        loader = DataLoader(samples, batch_sampler=batches, num_workers=workers, collate_fn=collate)
    else:
        loader = DataLoader(samples, batch_size=batch_size, num_workers=workers, collate_fn=collate)
    if save_maps:
        save_maps.mkdir(parents=True, exist_ok=True)
    for x, days, valid, y, ids in loader:
        x, days, valid = [v.to(device) for v in (x, days, valid)]
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=amp):
            if mtlcc or getattr(model, "returns_labels", False):
                logits = model(x, days, valid)
            else:
                logits = tiled_forward(model, x, days, valid, tile)
        pred = (logits if getattr(model, "returns_labels", False) else logits.argmax(1)).cpu()
        if save_maps:
            for name, image in zip(ids, pred):
                np.save(save_maps / f"{name}.npy", image.numpy().astype(np.uint8), allow_pickle=False)
        # Same target field as the reference comparisons on each dataset.
        k = y.shape[-1] if mtlcc else 120
        cm += confusion(y[:, :k, :k], pred[:, :k, :k], n)
    return scores(cm)


def run(args):
    if args.batch_size is not None and args.batch_size<1:raise ValueError("--batch-size must be positive")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mtlcc = args.dataset == "mtlcc"
    if args.fold is None:
        args.fold = 0 if mtlcc else 1
    if args.year is None:
        args.year = {"france": 2019, "mtlcc": 2016, "pastis": 2019}[args.dataset]
    if args.side is None:
        args.side = 48 if mtlcc and args.gap else (24 if mtlcc else 128)
    if (args.site or args.partial) and args.dataset != "france":
        raise ValueError("Site and partial selections are for the French extension")
    if args.dataset == "pastis" and (args.paired or args.year != 2019):
        raise ValueError("For the six-year study choose france")
    if not mtlcc and args.side != 128:
        raise ValueError("Use --model to select a PASTIS tile checkpoint")
    if args.paired and (args.split != "test" or args.gap):
        raise ValueError("Use paired mode only for the transfer experiments")
    if args.dataset == "france" and args.fold != 1:
        raise ValueError("The French extension uses PASTIS fold 1")
    if args.gap and (args.split != "test" or args.dataset == "france" or
                     args.fold != (0 if mtlcc else 1) or
                     (mtlcc and (args.year != 2016 or args.side != 48))):
        raise ValueError("Gaps require PASTIS test fold 1 or MTLCC 2016 split 0, 48 x 48")
    if not getattr(args, "post_trained", False) and (
        getattr(args, "heads", None) is not None or getattr(args, "backend", "auto") != "auto"
    ):
        raise ValueError("--heads and --backend require --post-trained")
    if getattr(args, "post_trained", False):
        if args.split != "test":
            raise ValueError("The reranker was fitted on validation data. Choose the test split.")
        if mtlcc and (args.year != 2016 or args.paired):
            raise ValueError("The published MTLCC reranker protocol uses the 2016 test set.")
    base = dataset(args.dataset, args.data, args.split, args.fold, args.year, args.side,
                   args.site, args.paired, args.partial)
    if args.paired and mtlcc:
        base = MatchedYears(base)
    model, tile, label = build_model(args, args.device)
    if (args.gap or args.dataset == "france") and not mtlcc and tile != 128:
        raise ValueError("PASTIS gap and transfer experiments use whole-map checkpoints")
    cases = [(None, 1.0)]
    if args.gap:
        protocol = read_json(ROOT / "data" / "splits" / (args.dataset + "_gaps.json"))
        cases = gap_cases(protocol, args.gap)
    # PASTIS whole-sequence scores share the original two-sample evaluation path.
    reference_pastis = args.dataset == "pastis" and args.gap in (None, "full")
    amp = (reference_pastis and torch.device(args.device).type == "cuda"
           and torch.cuda.is_bf16_supported())
    if mtlcc:
        default_batch = 8 if args.gap else (6 if args.side == 24 else 1)
    else:
        default_batch = 2 if reference_pastis else 1
    if getattr(model, "returns_labels", False):
        default_batch, amp = 1, False
    runs = []
    for i, (selection, weight) in enumerate(cases, 1):
        samples = base if selection is None else GapDataset(base, protocol, selection)
        if args.limit:
            samples = Subset(samples, range(min(len(samples), args.limit)))
        folder = args.save_maps
        if folder and len(cases) > 1:
            folder = folder / f"run-{i:02d}"
        row = evaluate(model, samples, args.dataset, tile, args.device, args.batch_size or
                       default_batch, args.workers, folder, amp)
        row.update(weight=weight, case=selection)
        runs.append(row)
        if len(cases) > 1:
            print(f"{i}/{len(cases)}  mIoU {row['miou_pct']:.4f}%", flush=True)
    summary = dict(dataset=args.dataset, year=args.year, model=label, fold=args.fold,
                   split=args.split, side=args.side, paired=args.paired, site=args.site,
                   patches=len(samples), gap=args.gap, runs=len(runs))
    for field in ("miou_pct", "oa_pct"):
        summary[field] = sum(row[field] * row["weight"] for row in runs)
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"summary": summary, "runs": runs}, indent=2,
                                          allow_nan=False) + "\n", encoding="utf-8")
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("pastis", "mtlcc", "france"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("checkpoints"))
    names = p.add_mutually_exclusive_group()
    names.add_argument("--model", help="Released ID, e.g. pastis-f1-v2-128")
    names.add_argument("--post-trained", action="store_true",
                       help="AdaTAC plus variants 2, 3, 4 and 5 with a trained candidate reranker")
    p.add_argument("--heads", type=Path, help="Folder of locally refitted scoring heads")
    p.add_argument("--backend", choices=("auto", "torch", "cuda"), default="auto",
                   help="Temporal aggregation for the PASTIS reranker. CuPy is optional.")
    names.add_argument("--ensemble", help="validation, transfer, 2 through 9, or 8-alt")
    names.add_argument("--trained", type=Path, help="A file written by adatac.train")
    p.add_argument("--year", type=int)
    p.add_argument("--side", type=int, choices=(24, 48, 128), help="Input map size")
    p.add_argument("--site")
    p.add_argument("--split", choices=("test", "val"), default="test")
    p.add_argument("--paired", action="store_true", help="Score common annotated pixels over years")
    p.add_argument("--partial", action="store_true", help="Allow a partial French release")
    p.add_argument("--fold", type=int)
    p.add_argument("--gap", help="full, random50, continuous50, p50_r01 or m01 through m09")
    p.add_argument("--limit", type=int, help="For a quick local check only")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--save-maps", type=Path)
    p.add_argument("--output", type=Path, help="Write confusion counts, scores and per-class IoUs")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
