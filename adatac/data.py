"""Standardized time series, relative dates, semantic targets and sample IDs."""

import csv
import io
import json
import zipfile
from datetime import date, datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .artifacts import ROOT, read_json
from .mtlcc import MTLCC

P_META = read_json(ROOT / "configs" / "pastis.json")
DATA = ROOT / "data"


def stats(folds):
    """Match the saved PASTIS normalization for the requested split."""
    values = P_META["norm"]
    return tuple(torch.as_tensor(np.mean([values[f"Fold_{f}"][key] for f in folds], axis=0),
                                 dtype=torch.float32)[None, :, None, None]
                 for key in ("mean", "std"))


class Pastis(Dataset):
    """The original PASTIS optical data. The input may be a ZIP or extracted folder."""

    def __init__(self, path, split="test", fold=1):
        self.root = Path(path)
        self.archive = None
        self.prefix = ""
        if self.root.is_file():
            with zipfile.ZipFile(self.root) as src:
                files = [f for f in src.namelist() if f.split("/")[-1] == "metadata.geojson"
                         and "__MACOSX" not in f]
                if len(files) != 1:
                    raise ValueError("Expected a single PASTIS metadata.geojson")
                self.prefix = files[0][:-len("metadata.geojson")]
                meta = json.loads(src.read(files[0]))
        else:
            if (self.root / "PASTIS" / "metadata.geojson").is_file():
                self.root = self.root / "PASTIS"
            meta = read_json(self.root / "metadata.geojson")
        split_info = read_json(DATA / "splits" / "pastis.json")
        folds = split_info["folds"][str(fold)][split]
        self.ids = sorted(i for f in folds for i in split_info["ids"][f"Fold_{f}"])
        self.mean, self.std = stats(folds)
        self.dates = {}
        origin = date.fromisoformat(P_META["reference_date"])
        for feature in meta["features"]:
            props = feature["properties"]
            if int(props["Fold"]) not in folds:
                continue
            dates = props["dates-S2"]
            if isinstance(dates, str):
                dates = json.loads(dates)
            days = [(datetime.strptime(str(v), "%Y%m%d").date() - origin).days
                    for v in dates.values()]
            if days != sorted(days) or not days:
                raise ValueError("Unexpected PASTIS date order")
            self.dates[int(props["ID_PATCH"])] = torch.tensor(days, dtype=torch.long)
        if sorted(self.dates) != self.ids:
            raise ValueError("This archive does not match the PASTIS split manifest")

    def __len__(self):
        return len(self.ids)

    def __getstate__(self):
        return {**self.__dict__, "archive": None}

    def array(self, name):
        if self.root.is_dir():
            return np.load(self.root / name, allow_pickle=False)
        if self.archive is None:
            self.archive = zipfile.ZipFile(self.root)
        return np.load(io.BytesIO(self.archive.read(self.prefix + name)), allow_pickle=False)

    def __getitem__(self, i):
        key = self.ids[i]
        x = torch.from_numpy(self.array(f"DATA_S2/S2_{key}.npy")).float()
        y = self.array(f"ANNOTATIONS/TARGET_{key}.npy")[0]
        days = self.dates[key]
        if len(x) != len(days):
            raise ValueError(f"Mismatched date count for patch {key}")
        return (x - self.mean) / self.std, days, torch.as_tensor(y.astype(np.int64)), key


class France(Dataset):
    """Annual French sequences in the downloaded ZIP parts or extracted NPZ tree.

    By default a site/year must be complete. Pass partial=True to inspect a
    single archive. Paired evaluation uses the archived intersection of valid pixels across all six years.
    """

    def __init__(self, path, year=2019, site=None, paired=False, partial=False):
        self.root = Path(path)
        self.year = int(year)
        self.paired = paired
        if paired:
            with np.load(DATA / "splits" / "france_support.npz", allow_pickle=False) as lookup:
                self.support = dict(zip(lookup["ids"].tolist(), lookup["valid"]))
        self.calendar = read_json(DATA / "calendar.json")[str(year)]
        self.mean, self.std = stats([2, 3, 4])
        if paired and partial:
            raise ValueError("The matched evaluation needs complete sites for the requested year")
        with (DATA / "patches.csv").open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f)
                    if not site or r["site"].casefold() == site.casefold()]
        self.index = {(int(r["year"]), r["patch"]): r for r in rows}
        self.ids = []
        for row in rows:
            if int(row["year"]) != self.year or (paired and row["common"] != "1"):
                continue
            if not self.available(row):
                if partial:
                    continue
                raise FileNotFoundError(f"Missing {row['archive']}. Download it or use --partial.")
            self.ids.append(row["patch"])
        if not self.ids:
            raise ValueError("No patch found. Check the site, year and data path.")

    def __len__(self):
        return len(self.ids)

    def location(self, row):
        return "/".join((row["year"], row["site"], row["patch"] + ".npz"))

    def available(self, row):
        return (self.root / row["archive"]).is_file() or (self.root / self.location(row)).is_file()

    def patch(self, row):
        path = self.root / self.location(row)
        if path.is_file():
            return np.load(path, allow_pickle=False)
        with zipfile.ZipFile(self.root / row["archive"]) as z:
            return np.load(io.BytesIO(z.read(self.location(row))), allow_pickle=False)

    def __getitem__(self, i):
        key = self.ids[i]
        row = self.index[self.year, key]
        cal = self.calendar[row["site"]]
        with self.patch(row) as record:
            if record["bands"].tolist() != P_META["bands"]:
                raise ValueError("Unexpected band order")
            dates = record["dates"].tolist()
            if len(dates) != int(row["dates"]):
                raise ValueError("The date list differs from the release index")
            x = torch.from_numpy(record["s2"].astype(np.float32))
            y = record["labels"].astype(np.int64)
        # The stored reflectance scale and offset can change between scenes.
        factors = torch.tensor([cal["calibration"][d] for d in dates], dtype=torch.float32)
        x = x * factors[:, :, 0, None, None] + factors[:, :, 1, None, None]
        x = (x - self.mean) / self.std
        x[:, :, int(row["height"]):, :] = 0
        x[:, :, :, int(row["width"]):] = 0
        if self.paired:
            valid = self.support[key]
            if (y[:120, :120][valid] == 19).any():
                raise ValueError(f"Unexpected label mask at {key}")
            y[:120, :120][~valid] = 19
        ref = date.fromisoformat(cal["reference_date"])
        days = torch.tensor([(date.fromisoformat(d) - ref).days for d in dates])
        return x, days, torch.as_tensor(y), key


def collate(samples):
    """Right pad irregular time axes. A zero day by itself never denotes padding."""
    lengths = [len(row[1]) for row in samples]
    if not lengths or min(lengths) < 1:
        raise ValueError("An input sequence cannot be empty")
    size = (len(lengths), max(lengths))
    x = samples[0][0].new_zeros((*size, *samples[0][0].shape[1:]))
    days = torch.zeros(size, dtype=torch.long)
    mask = torch.zeros(size, dtype=torch.bool)
    for i, (image, positions, _, _) in enumerate(samples):
        x[i, :len(positions)] = image
        days[i, :len(positions)] = positions
        mask[i, :len(positions)] = True
    return x, days, mask, torch.stack([s[2] for s in samples]), [s[3] for s in samples]


def dataset(name, path, split="test", fold=None, year=None, side=None, site=None,
            paired=False, partial=False):
    if name == "pastis":
        return Pastis(path, split, 1 if fold is None else fold)
    if name == "mtlcc":
        return MTLCC(path, year or 2016, side or 24, split, fold or 0)
    if name == "france" and split == "test":
        return France(path, year or 2019, site, paired, partial)
    raise ValueError(f"Unrecognized dataset or split {name} / {split}")
