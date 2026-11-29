"""Score complete leave-one-heat forecasts and pair exclusion policies on common heats."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np


GASES = ("CO", "CO2")
MODEL = "gas_optical_residual"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def forecasts(folder, double):
    meta = json.loads((folder / "折内选择.json").read_text(encoding="utf-8"))
    assert meta["full_model"] == MODEL and meta["outer"] == ("double" if double else "single")
    predictions = defaultdict(list)
    truth_by_point = {}
    seen = set()
    for r in read(folder / "逐点预测.csv"):
        delay, held, gas = float(r["delay_s"]), r["heat"], r["gas"]
        excluded = r.get("excluded", "")
        issue, true, predicted = map(float, (r["issue_s"], r["actual"], r["predicted"]))
        assert float(r["target_s"]) - issue == 10.0
        assert issue - float(r["observed_s"]) == delay
        assert bool(excluded) == double and excluded != held
        row_key = delay, held, gas, issue
        assert (*row_key, excluded) not in seen
        seen.add((*row_key, excluded))
        assert true == truth_by_point.setdefault(row_key, true)
        predictions[delay, held, gas, excluded].append((issue, abs(true-predicted)))
    scores = {}
    for (delay, held, gas, excluded), sample in predictions.items():
        time, error = np.asarray(sample).T
        assert time[0] == delay and np.all(np.diff(time) == .5)
        key = f"{delay:g}/{held}/{gas}" + (f"/{excluded}" if excluded else "")
        record = meta["folds"][key]
        names = set(meta["source_sha256"])
        assert held not in record["train"] and (not excluded or excluded not in record["train"])
        assert names == set(record["train"]) | {held} | ({excluded} if excluded else set())
        scores[delay, held, gas, excluded] = (int((error <= 2).sum()),len(error),float(error.mean()))
    assert len(scores) == (180 if double else 40)
    return scores, meta["source_sha256"], truth_by_point


def single_rows(scores, names):
    rows = []
    for delay in (0.0, 5.0):
        for held in names:
            result = {}
            for gas in GASES:
                hits, n, mae = scores[delay, held, gas, ""]
                result.update({f"{gas}_n":n, f"{gas}_hits":hits, f"{gas}_within2":hits/n, f"{gas}_mae":mae})
            mean = np.mean([result[f"{gas}_within2"] for gas in GASES])
            rows.append(dict(delay_s=delay, held_heat=held, **result, mean_gas_within2=float(mean)))
    return rows


def paired_rows(scores, names):
    matrix, pairs = [], []
    per_candidate = defaultdict(list)
    for held in names:
        for excluded in names:
            if held == excluded:
                continue
            row = {"target_heat": held, "excluded_training_heat": excluded}
            for gas in GASES:
                hit, n, mae = scores[0.0, held, gas, excluded]
                row.update({f"{gas}_n":n, f"{gas}_hits":hit, f"{gas}_within2":hit/n, f"{gas}_mae":mae})
            row["mean_gas_within2"] = float(np.mean([row[f"{gas}_within2"] for gas in GASES]))
            matrix.append(row)
    for a, b in combinations(names, 2):
        common = [h for h in names if h not in (a,b)]
        by_gas = {}
        for gas in GASES:
            different = []
            for h in common:
                left, n, _ = scores[0.0, h, gas, a]
                right, count, _ = scores[0.0, h, gas, b]
                assert count == n
                different.append((left - right)/n)
            by_gas[gas] = float(np.mean(different))
        lift = float(np.mean(list(by_gas.values())))
        per_candidate[a].append((lift, by_gas["CO"], by_gas["CO2"]))
        per_candidate[b].append((-lift, -by_gas["CO"], -by_gas["CO2"]))
        pairs.append(dict(exclude_a=a, exclude_b=b, shared_heats=" ".join(common), n_shared=len(common),
                          a_minus_b_within2=lift, a_minus_b_CO=by_gas["CO"], a_minus_b_CO2=by_gas["CO2"]))
    ranked = []
    for excluded, comparisons in per_candidate.items():
        lift, co, co2 = np.array(comparisons).T
        wins = int((lift > 1e-12).sum()); losses = int((lift < -1e-12).sum())
        ranked.append(dict(excluded_training_heat=excluded, mean_paired_lift=float(lift.mean()),
                           mean_CO_lift=float(co.mean()), mean_CO2_lift=float(co2.mean()),
                           wins=wins, ties=len(lift)-wins-losses, losses=losses,
                           least_lift=float(lift.min()), greatest_lift=float(lift.max())))
    ranked.sort(key=lambda row: (-row["mean_paired_lift"], row["excluded_training_heat"]))
    return matrix, pairs, [{"rank":k, **row} for k,row in enumerate(ranked,1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("single", "double", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    single, source, single_truth = forecasts(args.single, False)
    double, other_source, double_truth = forecasts(args.double, True)
    assert source == other_source and len(source) == 10
    assert {t:y for t,y in single_truth.items() if t[0] == 0.0} == double_truth
    names = sorted(source)
    matrix, pairs, ranked = paired_rows(double, names)
    assert len(matrix) == 90 and len(pairs) == 45
    write(args.out / "十折各炉成绩.csv",single_rows(single,names))
    write(args.out / "双留炉同炉成绩.csv",matrix)
    write(args.out / "两两配对成绩.csv",pairs)
    write(args.out / "同炉排除策略排序.csv",ranked)


if __name__ == "__main__":
    main()
