"""Recover the 12 FLOP formulas in Table 2 from the supplied operator counts."""

import csv
import math
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    data = Path(__file__).resolve().parents[1] / "results"
    ops = read(data / "operator_counts.csv")
    totals = read(data / "flops_by_length.csv")
    table = read(data / "flops.csv")
    base = {(v["dataset"], v["model"]): v for v in table}
    refs = {(v["dataset"], v["model"], int(v["available_dates"])): v for v in totals}
    assert len(ops) == len(refs) == 84 and len(base) == 12
    curves = defaultdict(dict)
    for line in ops:
        key = line["dataset"], line["model"]
        n = int(line["available_dates"])
        ref = refs[(*key, n)]
        settings = base[key]
        length = settings["network_length"]
        assert int(line["input_steps"]) == (n if length == "N" else int(length))
        ops_per_tile = sum(int(x) for x in list(line.values())[5:])
        native = int(line["native_side"])
        cost = ops_per_tile / 1e9 * (int(settings["map_side"]) / native) ** 2
        assert math.isclose(cost, float(ref["map_gflops"]), abs_tol=1e-10)
        assert n not in curves[key]
        curves[key][n] = cost
    for key, row in base.items():
        series = curves[key]
        n = int(row["short_n"])
        a = (series[2*n] - series[n]) / n
        b = series[n] - a * n
        assert math.isclose(a, float(row["gflops_per_date"]), abs_tol=1e-10)
        assert math.isclose(b, float(row["fixed_gflops"]), abs_tol=1e-10)
        for count, value in series.items():
            assert math.isclose(a * count + b, value, abs_tol=1e-9)
        pct = 100 * a * n / (a * n + b)
        assert abs(pct - float(row["increase_pct"])) < 1e-7
        print(f"{key[0]:12s} {key[1]:25s} {a:.9f} N + {b:.9f}   {pct:6.2f}%")
    print(f"Verified {len(ops)} operator counts and {len(base)} cost functions.")


if __name__ == "__main__":
    main()
