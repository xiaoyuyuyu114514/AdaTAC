"""Download only explicitly requested files and verify them before use."""

import argparse
import hashlib
import http.client
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/xiaoyuyuyu114514/AdaTAC/releases/download"


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def checksum(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def download(urls, target, size, digest, algorithm="sha256"):
    """Resume interrupted downloads when the upstream server allows byte ranges."""
    target = Path(target)
    if target.exists():
        if target.stat().st_size == size and checksum(target, algorithm) == digest:
            return target
        raise FileExistsError(f"{target} has a different size or digest. Choose a new destination.")
    target.parent.mkdir(exist_ok=True, parents=True)
    part = target.with_name(target.name + ".partial")
    for attempt in range(6):
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset > size:
                raise ValueError(f"Invalid partial file at {part}")
            if offset < size:
                headers = {"User-Agent": "AdaTAC/1.0", "Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                request = urllib.request.Request(urls[attempt % len(urls)], headers=headers)
                with urllib.request.urlopen(request, timeout=180) as response:
                    resume = response.status == 206
                    if resume and not response.headers.get("Content-Range", "").startswith(
                        f"bytes {offset}-"
                    ):
                        raise OSError("Unexpected byte range")
                    mode = "ab" if resume else "wb"
                    with part.open(mode) as handle:
                        shutil.copyfileobj(response, handle, length=1024 * 1024)
            if part.stat().st_size != size:
                raise OSError(f"Incomplete download of {target.name}")
            if checksum(part, algorithm) != digest:
                raise ValueError(f"Checksum failed for {part}. Discard this partial file and retry.")
            os.replace(part, target)
            return target
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 5:
                raise
            print(f"{target.name}: {exc}. Retrying.")
            time.sleep(2 ** attempt)


def model_manifest():
    return read_json(ROOT / "weights" / "manifest.json")


def model_info(name):
    models = {row["id"]: row for row in model_manifest()["models"]}
    if name not in models:
        raise ValueError(f"Unknown checkpoint {name!r}. See weights/README.md.")
    return models[name]


def local_checkpoint(name, folder="checkpoints"):
    row = model_info(name)
    path = Path(folder) / row["file"]
    if not path.exists():
        raise FileNotFoundError(f"Download {name} with python -m adatac.fetch weights {name}")
    if path.stat().st_size != row["bytes"] or checksum(path) != row["sha256"]:
        raise ValueError(f"Checkpoint verification failed for {path}")
    return path


def ensemble_config(dataset, choice):
    info = read_json(ROOT / "weights" / "ensembles.json")[dataset]
    choice = {"validation": info["validation_selected"], "transfer": info["gap_and_transfer"]}.get(
        str(choice), str(choice)
    )
    if choice not in info["combinations"]:
        raise ValueError("Choose validation, transfer, 2 through 9, or 8-alt")
    return info, choice


def ensemble_ids(dataset, choice):
    info, key = ensemble_config(dataset, choice)
    mapping = info["combinations"][key]["weights"]
    return [f"{dataset}-f{info['fold']}-{v.lower()}-{info['side']}"
            for v in info["reduction_order"] if v in mapping]


def select_weights(names):
    rows = model_manifest()["models"]
    groups = {
        "paper": [r["id"] for r in rows if r["group"] != "additional-fold"],
        "all": [r["id"] for r in rows],
        "main": [r["id"] for r in rows if r["group"] == "main"],
    }
    if "posttrained" in names:
        groups["posttrained"] = [
            member
            for family in ("pastis", "mtlcc")
            for member in read_json(ROOT / "weights" / "posttrained" / family / "manifest.json")["base_checkpoints"]
        ]
    selected = []
    for name in names:
        if name in groups:
            selected.extend(groups[name])
        elif ":" in name:
            dataset, choice = name.split(":", 1)
            if dataset not in ("pastis", "mtlcc"):
                raise ValueError("Invalid ensemble dataset")
            if choice == "posttrained":
                spec = read_json(ROOT / "weights" / "posttrained" / dataset / "manifest.json")
                selected.extend(spec["base_checkpoints"])
            else:
                selected.extend(ensemble_ids(dataset, choice))
        else:
            selected.append(name)
    return [model_info(name) for name in dict.fromkeys(selected)]


def requests_for(args):
    if args.source == "weights":
        tag = model_manifest()["release"]
        for item in select_weights(args.names):
            name = item["file"]
            yield [f"{BASE}/{tag}/{name}"], args.out / name, item["bytes"], item["sha256"], "sha256"
    elif args.source == "france":
        found = False
        for item in read_json(ROOT / "data" / "archives.json"):
            if args.year and item["year"] != args.year:
                continue
            if args.site and item["site"].casefold() != args.site.casefold():
                continue
            name = item["asset"]
            if args.part and not name.endswith(f"-{args.part:02d}.zip"):
                continue
            found = True
            yield [f"{BASE}/france-v1.0/{name}"], args.out / name, item["size"], item["sha256"], "sha256"
        if not found:
            raise ValueError("No matching site, year and part in data/archives.json")
    else:
        item = read_json(ROOT / "data" / "benchmarks.json")[args.source]
        yield [item["url"], item["mirror"]], args.out / item["filename"], item["bytes"], item["md5"], "md5"


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="source", required=True)
    for key in ("pastis", "mtlcc", "france", "weights"):
        sub = commands.add_parser(key)
        default = {"weights": "checkpoints", "france": "downloads/france"}.get(key, "downloads")
        sub.add_argument("--out", type=Path, default=Path(default))
        sub.add_argument("--list", action="store_true", help="Preview files without downloading")
        if key == "weights":
            sub.add_argument("names", nargs="+", help="IDs, main, posttrained, dataset:posttrained, paper, all, or dataset:ensemble")
        if key == "france":
            sub.add_argument("--site", help="Site name, e.g. Angers or Chalons")
            sub.add_argument("--year", type=int, choices=range(2019, 2025))
            sub.add_argument("--part", type=int, help="One ZIP number within a site and crop year")
    args = parser.parse_args(argv)
    if getattr(args, "part", None) is not None and not (args.year and args.site and args.part > 0):
        parser.error("--part requires --year, --site and a positive part number")
    try:
        files = list(requests_for(args))
    except ValueError as exc:
        parser.error(str(exc))
    print(f"{len(files)} file(s), {sum(f[2] for f in files) / 2**20:,.1f} MiB")
    for i, task in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {task[1]}", flush=True)
        if not args.list:
            download(*task)
