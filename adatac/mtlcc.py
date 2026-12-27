"""Read the public MTLCC archive directly. TensorFlow is not required."""

import gzip
import struct
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .artifacts import ROOT, read_json

STATS = read_json(ROOT / "configs" / "mtlcc.json")
RESOLUTIONS = (("x10", 1, 4), ("x20", 2, 6), ("x60", 6, 3))


def _int(buf, i):
    value = 0
    for shift in range(0, 70, 7):
        byte = buf[i]
        i += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, i
    raise ValueError("Invalid TFRecord integer")


def _fields(buf):
    """The data records used here consist of length-delimited fields."""
    i = 0
    while i < len(buf):
        tag, i = _int(buf, i)
        if tag % 8 != 2:
            raise ValueError("Expected an MTLCC byte field")
        length, i = _int(buf, i)
        stop = i + length
        if stop > len(buf):
            raise ValueError("Truncated input")
        yield tag >> 3, buf[i:stop]
        i = stop


def decode(blob, side):
    raw = memoryview(gzip.decompress(blob))
    if struct.unpack_from("<Q", raw)[0] + 16 != len(raw):
        raise ValueError("Invalid TFRecord size")
    features = {}
    for _, item in _fields(dict(_fields(raw[12:-4]))[1]):
        pair = dict(_fields(item))
        key = bytes(pair[1]).decode()
        if key.endswith("/data") or key == "dates/doy":
            byte_list = dict(_fields(pair[2]))[1]
            features[key] = np.frombuffer(dict(_fields(byte_list))[1], dtype="<i8")
    day = features["dates/doy"]
    valid = day > 0
    if not valid.any() or day.max() > 366:
        raise ValueError("Invalid day of year")
    labels = features["labels/data"].reshape(-1, side, side)
    current = labels[0] if len(labels) == 1 else labels[np.flatnonzero(valid)[0]]
    mapped = np.full_like(current, STATS["ignore"], dtype=np.uint8)
    for index, code in enumerate(STATS["raw_class_ids"]):
        mapped[current == code] = index
    record = {"day": day.astype(np.int16), "y": mapped}
    for key, ratio, channels in RESOLUTIONS:
        size = side // ratio
        x = features[key + "/data"].reshape(len(day), size, size, channels)
        if x.min() < -1 or x.max() > 65535:
            raise ValueError("Unexpected reflectance range")
        record[key] = np.maximum(x, 0).astype(np.uint16)
    return record


def ids_for(year, side, split, fold):
    index = read_json(ROOT / "data" / "splits" / "mtlcc.json")
    if split == "test":
        return index["evaluation"][f"{year}-{side}"]
    if year != 2016 or side != 24:
        raise ValueError("Training and validation use 2016, 24 x 24")
    parts = index["validation_ids"]
    if split == "val":
        return sorted(parts[str(fold)])
    if split != "train":
        raise ValueError("Use train, val or test")
    if fold == 0:
        return sorted(i for other in parts if other != "0" for i in parts[other])
    # The development pool is the original training list followed by validation.
    exclude = set(parts[str(fold)])
    return [i for i in ids_for(2016, 24, "train", 0) + parts["0"]
            if i not in exclude]


class MTLCC(Dataset):
    """Read .tfrecord.gz from the Zenodo ZIP or predecoded memory maps."""

    def __init__(self, path, year=2016, side=24, split="test", fold=0):
        if side not in (24, 48) or year not in (2016, 2017) or str(fold) not in STATS["norm"]:
            raise ValueError("Check MTLCC year, side and fold")
        self.path, self.year, self.side = Path(path), year, side
        self.ids = ids_for(year, side, split, fold)
        self.archive = None
        self.cache = {}
        self.norm = STATS["norm"][str(fold)]
        self.split, self.fold = split, fold
        self.prefix = f"data_IJGI18/datasets/full/{10 * side}/data{year % 100}/"
        if self.path.is_dir():
            split_name = {"train": "train", "val": "val", "test": "eval"}[split]
            # When using extra validation folds both source partitions are needed.
            dirs = [split_name + str(year)[2:]]
            if split != "test" and fold:
                dirs = ["train16", "val16"]
            self.rows = {}
            for name in dirs:
                folder = self.path / f"cache_{10 * side}_fold0" / name
                if not folder.is_dir():
                    folder = self.path / name
                for row, key in enumerate(np.load(folder / "ids.npy", allow_pickle=False)):
                    self.rows[int(key)] = (folder, row)
        elif not self.path.is_file():
            raise FileNotFoundError(f"Missing MTLCC archive: {path}")

    def __len__(self):
        return len(self.ids)

    def __getstate__(self):
        return {**self.__dict__, "archive": None, "cache": {}}

    def record(self, key):
        if self.path.is_dir():
            folder, row = self.rows[key]
            if folder not in self.cache:
                self.cache[folder] = {
                    k: np.load(folder / (k + ".npy"), mmap_mode="r", allow_pickle=False)
                    for k in ("day", "y", "x10", "x20", "x60")
                }
            return {k: a[row] for k, a in self.cache[folder].items()}
        if self.archive is None:
            self.archive = zipfile.ZipFile(self.path)
        return decode(self.archive.read(self.prefix + f"{key}.tfrecord.gz"), self.side)

    def __getitem__(self, i):
        key = self.ids[i]
        record = self.record(key)
        valid = record["day"] > 0
        days = torch.as_tensor(record["day"][valid].astype(np.int64))
        bands = []
        for name, ratio, _ in RESOLUTIONS:
            x = torch.from_numpy(record[name][valid].astype(np.float32)).permute(0, 3, 1, 2)
            if ratio > 1:
                x = F.interpolate(x, (self.side, self.side), mode="bilinear", align_corners=False)
            bands.append(x)
        image = torch.cat(bands, dim=1)
        mean, std = [torch.tensor(self.norm[k])[None, :, None, None] for k in ("mean", "std")]
        return (image - mean) / std, days, torch.tensor(record["y"], dtype=torch.long), key
