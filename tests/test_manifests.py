import csv
import unittest
from collections import Counter, defaultdict

import numpy as np

from adatac.artifacts import ROOT, read_json, select_weights
from adatac.evaluate import gap_cases
from adatac.metrics import scores
from adatac.mtlcc import ids_for


class Manifests(unittest.TestCase):
    def test_public_weights(self):
        rows = select_weights(["all"])
        self.assertEqual(len(rows), 35)
        self.assertEqual(len({r["sha256"] for r in rows}), len(rows))
        self.assertEqual(len(select_weights(["paper"])), 22)
        self.assertEqual(len(select_weights(["main"])), 2)

    def test_splits(self):
        splits = ROOT / "data" / "splits"
        p = read_json(splits / "pastis.json")
        ids = {x for group in p["ids"].values() for x in group}
        self.assertEqual(len(ids), 2433)
        self.assertEqual(len(p["ids"]["Fold_1"]), 487)
        trainset = set(ids_for(2016, 24, "train", 0))
        valset = set(ids_for(2016, 24, "val", 0))
        testset = set(ids_for(2016, 24, "test", 0))
        self.assertEqual((len(trainset), len(valset), len(testset)), (27053, 8519, 8391))
        pool = trainset | valset
        self.assertTrue(pool.isdisjoint(testset))
        seen = set()
        for fold in (0, 2, 4, 6, 8):
            train = set(ids_for(2016, 24, "train", fold))
            val = set(ids_for(2016, 24, "val", fold))
            self.assertEqual(train | val, pool)
            self.assertTrue(train.isdisjoint(val) and seen.isdisjoint(val))
            seen.update(val)
        self.assertEqual(seen, pool)

    def test_dates(self):
        for dataset, patches in [("pastis", 487), ("mtlcc", 1290)]:
            path = ROOT / "data" / "splits" / (dataset + "_gaps.json")
            protocol = read_json(path)
            self.assertEqual(len({i for v in protocol["groups"].values() for i in v["ids"]}), patches)
            windows = gap_cases(protocol, "continuous50")
            self.assertAlmostEqual(sum(weight for _, weight in windows), 1)
            for key, group in protocol["groups"].items():
                for mask in group["keep"].values():
                    self.assertEqual(mask, sorted(set(mask)))
                    self.assertTrue(0 <= min(mask) <= max(mask) < len(group["day"]))
                selection = defaultdict(float)
                for indices, weight in windows:
                    selection[indices[key]] += weight
                for value in selection.values():
                    self.assertAlmostEqual(value, 1 / len(selection))
                self.assertEqual(len(gap_cases(protocol, "random50")), 10)

    def test_six_year_index(self):
        with (ROOT / "data" / "patches.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3686)
        self.assertEqual(len({(r["year"], r["patch"]) for r in rows}), len(rows))
        parts = read_json(ROOT / "data" / "archives.json")
        self.assertEqual(len(parts), 347)
        self.assertEqual(Counter(r["archive"] for r in rows), {r["asset"]: r["count"] for r in parts})
        per_year = {y: {r["patch"] for r in rows if int(r["year"]) == y} for y in range(2019, 2025)}
        common = set.intersection(*per_year.values())
        self.assertEqual(len(common), 606)
        for row in rows:
            self.assertEqual(int(row["common"]), int(row["patch"] in common))

    def test_external_metadata(self):
        root = ROOT / "data"
        with (root / "patches.csv").open(encoding="utf-8") as f:
            ids = {r["patch"] for r in csv.DictReader(f) if r["common"] == "1"}
        with np.load(root / "splits" / "france_support.npz", allow_pickle=False) as z:
            self.assertEqual(set(z["ids"].tolist()), ids)
            self.assertEqual(z["valid"].shape, (606, 120, 120))
            self.assertEqual(z["valid"].dtype, np.bool_)
            self.assertEqual(int(z["valid"].sum()), 6267131)
        with (root / "scenes.csv").open(encoding="utf-8") as f:
            scenes = list(csv.DictReader(f))
        self.assertEqual(len(scenes), 3000)
        self.assertEqual(len(set(row["item_id"] for row in scenes)), 2814)
        calendars = read_json(root / "calendar.json")
        for item in scenes:
            record = calendars[item["crop_year"]][item["site"]]
            self.assertEqual(record["scenes"][item["date"]], item["item_id"])
            self.assertEqual(len(record["calibration"][item["date"]]), 10)
            self.assertTrue(item["stac_item"].endswith("/" + item["item_id"]))

    def test_reference_scores(self):
        res = ROOT / "results"
        raw = read_json(res / "test_confusions.json")
        for paper_table in ("ablations", "ensembles"):
            with (res / (paper_table + ".csv")).open(encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    data = raw["pastis" if row["dataset"] == "PASTIS" else "mtlcc"]
                    key = row.get("model", row.get("choice"))
                    matrix = data["models"]["AdaTAC" if key == "1" else key]
                    estimate = scores(np.asarray(matrix))["miou_pct"]
                    self.assertAlmostEqual(estimate, float(row["test_miou_pct"]), delta=0.000501)


if __name__ == "__main__":
    unittest.main()
