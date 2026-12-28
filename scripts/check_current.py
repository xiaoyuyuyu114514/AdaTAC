"""Recompute paper tables from the published counts and measurements. Only NumPy is needed."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "current"
EVIDENCE = TABLES / "evidence"
SPLITS = ROOT / "data" / "splits"
POST = "AdaTAC (post-trained)"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def rows(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def keyed(p, *fields):
    data = rows(p)
    lookup = {tuple(r[k] for k in fields): r for r in data}
    if len(data) != len(lookup):
        raise ValueError(f"Duplicate row in {p.name}")
    return lookup


def check(actual, expected, tolerance=5.01e-7, label=""):
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        atol=tolerance,
        rtol=0,
        err_msg=str(label),
    )


def scores(c):
    """Accumulate all pixels before taking the class mean. An extra prediction column is allowed."""
    n = c.shape[-2]
    hit = c[..., :n].diagonal(axis1=-2, axis2=-1)
    support = c.sum(-1)
    union = support + c.sum(-2)[..., :n] - hit
    iou = 100 * hit / union.clip(min=1)
    miou = (iou * (support > 0)).sum(-1) / (support > 0).sum(-1).clip(min=1)
    return miou, 100 * hit.sum(-1) / support.sum(-1), iou


def arrays(name):
    with np.load(EVIDENCE / name, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def verify_data():
    d = keyed(TABLES / "table1_datasets.csv", "dataset")
    pa = read(SPLITS / "pastis.json")["ids"]
    check(
        [d["PASTIS",][k] for k in ("train", "validation", "test")],
        [sum(len(pa["Fold_" + str(i)]) for i in (2, 3, 4)), len(pa["Fold_5"]), len(pa["Fold_1"])],
    )
    mt = read(SPLITS / "mtlcc.json")
    for label, side in [("MTLCC", 24), ("MTLCC extension", 48)]:
        dates = mt["observations"]["2016-" + str(side)]
        check(
            [len(dates), min(dates), max(dates)],
            [d[label,][k] for k in ("test", "min_dates", "max_dates")],
        )
    with np.load(SPLITS / "france_support.npz", allow_pickle=False) as z:
        check(len(z["ids"]), d["PASTIS extension",]["test"])
        check(z["valid"].sum(), arrays("extension_counts.npz")["p1"][0, 0].sum())
    for name in ["pastis", "mtlcc"]:
        folder = ROOT / "weights" / "posttrained" / name
        m = read(folder / "manifest.json")
        registered = {r["id"]: r for r in read(ROOT / "weights" / "manifest.json")["models"]}
        ck = [registered[k] for k in m["base_checkpoints"]]
        if [v["variant"] for v in ck] != ["AdaTAC", "V2", "V5", "V3", "V4"] or any(
            v["dataset"] != name or v["fold"] != m["fold"] for v in ck
        ):
            raise ValueError("Incompatible base checkpoints")
        for fn, rec in m["files"].items():
            buf = (folder / fn).read_bytes()
            if len(buf) != rec["bytes"] or hashlib.sha256(buf).hexdigest() != rec["sha256"]:
                raise ValueError(f"Unexpected checkpoint contents in {fn}")


def verify_main():
    reg = {x["id"]: x for x in read(ROOT / "weights" / "manifest.json")["models"]}
    abl = keyed(TABLES / "table2_ablations.csv", "dataset", "model")
    perf = keyed(TABLES / "table3_performance.csv", "dataset", "model")
    if len(abl) != 18 or len(perf) != 14:
        raise ValueError("Incomplete result grid")
    for family, fold, tile in [("pastis", 1, 128), ("mtlcc", 0, 24)]:
        ds = family.upper()
        d = arrays(family + "_counts.npz")
        ref = d["main"][0].sum(-1)
        for name, c in zip(d["methods"], d["main"]):
            check(c.sum(-1), ref)
            row = perf[ds, name]
            check(scores(c)[:2], [row["miou_pct"], row["oa_pct"]], label=(ds, name))
        for name, c in zip(d["variants"], d["ablations"]):
            check(c.sum(-1), ref)
            key = name.lower().replace("variant", "v")
            val = reg[f"{family}-f{fold}-{key}-{tile}"]["validation_miou"]
            test = scores(c)[0]
            row = abl[ds, name]
            check(
                [val, test, 0.5 * (val + test)],
                [row[x] for x in ("validation_miou_pct", "test_miou_pct", "mean_miou_pct")],
                0.000501,
                (ds, name),
            )
        for r in rows(EVIDENCE / "ablation_by_crop.csv"):
            if r["dataset"] != ds:
                continue
            k = list(d["labels"]).index(r["category"])
            j = list(d["variants"]).index(r["variant"])
            a, b = scores(d["ablations"][[0, j]])[2][:, k]
            check(
                [a, b, a - b], [r["adatac_iou_pct"], r["variant_iou_pct"], r["delta_pp"]], label=r
            )
        for r in rows(EVIDENCE / "class_changes.csv"):
            if r["dataset"] != ds:
                continue
            k = list(d["labels"]).index(r["crop"])
            a, b = d["main"][-2:]
            x, y = scores(d["main"][-2:])[2][:, k]
            check(
                [x, y, y - x],
                [r["adatac_iou_pct"], r["posttrained_iou_pct"], r["delta_pp"]],
                label=r,
            )
            check(b[k, k] - a[k, k], int(r["corrected"]) - int(r["new_errors"]), label=r)
    d = arrays("pastis_counts.npz")
    folds = rows(EVIDENCE / "pastis_window_folds.csv")
    for r in folds:
        x, y = scores(d["p" + r["fold"]])[0]
        check([x, y, x - y], [r["adatac_miou_pct"], r["variant3_miou_pct"], r["delta_pp"]])
    check(sum(int(r["patches"]) for r in folds), 2433)
    return perf


def verify_cost(perf):
    fx = keyed(EVIDENCE / "cost_functions.csv", "dataset", "model")
    for r in rows(EVIDENCE / "compute_by_length.csv"):
        k = (r["dataset"], r["model"])
        a = float(fx[k]["gflops_per_added_date"])
        b = float(fx[k]["fixed_gflops"])
        check(a * float(r["observations"]) + b, r["gflops"], 5.0e-7, r)
        check(
            [a, a * float(perf[k]["observations"]) + b],
            [perf[k]["gflops_per_added_date"], perf[k]["gflops"]],
            5.0e-7,
            k,
        )
    epochs = rows(EVIDENCE / "training_epochs.csv")
    fits = rows(EVIDENCE / "post_training_runs.csv")
    for ds in ("PASTIS", "MTLCC"):
        total = 0
        for name in ["AdaTAC", "variant2", "variant3", "variant4", "variant5"]:
            record = [r for r in epochs if r["dataset"] == ds and r["model"] == name]
            check(len(record), 100)
            avg = np.mean(sorted(float(r["training_s"]) for r in record)[25:75])
            if name == "AdaTAC":
                check(avg, perf[ds, name]["epoch_s"], 0.00501)
            total += avg
        times = sorted(float(r["total_s"]) for r in fits if r["dataset"] == ds)
        check(len(times), 4)
        check(total + np.mean(times[1:3]) / 100, perf[ds, POST]["epoch_s"], 0.00501)


def verify_extensions():
    e = arrays("extension_counts.npz")
    table = keyed(TABLES / "table4_extensions.csv", "model")
    annual = keyed(EVIDENCE / "pastis_extension_years.csv", "model", "year")
    for i, name in enumerate(e["models"]):
        ratios = scores(e["p1"][:, i].sum(1))[:2]
        for j, year in enumerate(e["years"]):
            check(
                [r[j] for r in ratios], [annual[name, str(year)][k] for k in ("miou_pct", "oa_pct")]
            )
        check(
            [np.mean(r) for r in ratios] + list(scores(e["m0"][i])[:2]),
            [
                table[name,][k]
                for k in (
                    "pastis_ext_miou_pct",
                    "pastis_ext_oa_pct",
                    "mtlcc_ext_miou_pct",
                    "mtlcc_ext_oa_pct",
                )
            ],
            label=name,
        )


def verify_gaps(perf):
    table = keyed(TABLES / "table5_gaps.csv", "dataset", "model")
    four = keyed(EVIDENCE / "four_months.csv", "dataset", "model", "start_month")
    gaps = keyed(EVIDENCE / "random_gaps.csv", "dataset", "model", "missing_pct")
    baseline = keyed(EVIDENCE / "baseline_gaps.csv", "dataset", "model", "case")
    for ds, tag, n in [("PASTIS", "PASTIS", 487), ("MTLCC", "MTLCC extension subset", 1290)]:
        z = arrays(ds.lower() + "_gap_counts.npz")
        rules = read(SPLITS / (ds.lower() + "_gaps.json"))
        check(sum(len(g["ids"]) for g in rules["groups"].values()), n)
        codes = list(z["codes"])
        ids = [i for i, x in enumerate(codes) if x.startswith("start_")]
        check(z["weights"][ids], [r["weight"] for r in rules["continuous"]])
        check(z["weights"][ids].sum(), 1.0)
        x = scores(z["cm"])[0]
        for name in arrays(ds.lower() + "_counts.npz")["methods"]:
            if name in z["models"]:
                vals = x[:, list(z["models"]).index(name)]
            else:
                vals = np.array([float(baseline[ds, name, k]["miou_pct"]) for k in codes])
            r = table[tag, name]
            # Zero deletion on PASTIS is the main test from Table 3.
            full = float(perf[ds, name]["miou_pct"]) if ds == "PASTIS" else vals[0]
            check(full, r["full"])
            check(
                sum(vals[ids] * z["weights"][ids]),
                r["continuous50"],
                label=(ds, name, "continuous"),
            )
            for rate in range(10, 100, 10):
                sample = [vals[codes.index(f"p{rate:02}_r{i:02}")] for i in range(1, 11)]
                check(
                    np.mean(sample), gaps[ds, name, str(rate)]["miou_pct"], label=(ds, name, rate)
                )
                if rate == 50:
                    check(np.mean(sample), r["random50"])
            for i in range(1, 10):
                v = vals[codes.index(f"m{i:02}")]
                check(v, four[ds, name, str(i)]["miou_pct"], label=(ds, name, i))
                if i == 4:
                    check(v, r["apr_jul"])
                if i == 6:
                    check(v, r["jun_sep"])


def main():
    verify_data()
    perf = verify_main()
    verify_cost(perf)
    verify_extensions()
    verify_gaps(perf)
    print(
        "Verified the released heads, Tables 1–5 and the associated crop, fold, cost and gap data."
    )


if __name__ == "__main__":
    main()
