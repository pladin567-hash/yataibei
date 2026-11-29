"""Calibrate nine eight-heat models separately, then compare them on one common heat."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from forecast_local import audit_scores, fold_key
from rank_heat_models import GASES, write


FACTORS = (0.0, 0.25, 0.50, 0.75, 1.0)
FIELDS = ("issue_s", "observed_s", "target_s", "input_reading", "actual")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


def subset(path, common, validation_side, columns):
    retained = defaultdict(list)
    for row in read(path):
        side = row["excluded"] if validation_side else row["heat"]
        if float(row["delay_s"]) != 0.0 or side != common:
            continue
        val = row["heat"] if validation_side else row["excluded"]
        retained[val, row["gas"]].append([float(row[name]) for name in columns])
    return {key: np.asarray(rows) for key, rows in retained.items()}


def corrected(full, mature, factor):
    end = full[:, 0] >= 40.0
    np.testing.assert_array_equal(full[end, :5], mature[:, :5])
    np.testing.assert_array_equal(full[end, 5], mature[:, 6])
    prediction = full[:, 5].copy()
    baseline, frozen = mature[:, 5:].T
    prediction[end] = baseline + factor * (frozen-baseline)
    return prediction


def compare(args):
    mature = args.source / "双留炉40秒起光谱预测"
    full = args.source / "双留炉全程预测"
    meta = json.loads((mature / "折内选择.json").read_text(encoding="utf-8"))
    startup_meta = json.loads((full / "折内选择.json").read_text(encoding="utf-8"))
    assert meta["outer"] == startup_meta["outer"] == "double"
    assert startup_meta["full_model"] == "gas_optical_residual"
    assert startup_meta["source_sha256"] == meta["source_sha256"]
    test = args.test_heat
    all_heats = set(meta["source_sha256"])
    assert len(all_heats) == 10 and test in all_heats
    validation_pool = sorted(all_heats - {test})

    calibration_records = subset(full / "逐点预测.csv", test, True, (*FIELDS, "predicted"))
    calibration_tail = subset(mature / "逐点预测.csv", test, True,
                              (*FIELDS, "mixed_trend", "gas_optical_residual"))
    audit, chosen, fits = [], {}, {}
    for val in validation_pool:
        setup = {}
        for gas in GASES:
            validate_key = fold_key(0.0, val, gas, test)
            test_key = fold_key(0.0, test, gas, val)
            prior, other = meta["folds"][validate_key], meta["folds"][test_key]
            beginning, ending = startup_meta["folds"][validate_key], startup_meta["folds"][test_key]
            for field in ("train", "window_s", "own_damping", "other_heat_weight", "correction"):
                assert prior[field] == other[field]
            for field in ("train", "short_cap_s", "damping", "inner_folds"):
                assert beginning[field] == ending[field]
            assert set(prior["train"]) == set(beginning["train"]) == all_heats - {test, val}
            sample, tail = calibration_records[val, gas], calibration_tail[val, gas]
            outcomes = {w: audit_scores(sample[:, 4], corrected(sample, tail, w)) for w in FACTORS}
            value = min(FACTORS, key=lambda w:(outcomes[w]["mae"], w))
            chosen[val, gas] = value
            setup[gas] = dict(training_heats=prior["train"], validation_heat=val, test_heat=test,
                              selected_factor=value, ridge_settings=prior["correction"]["gas_optical_residual"])
            for w, metrics in outcomes.items():
                audit.append(dict(validation_heat=val, gas=gas, factor=w, selected=w == value, **metrics))
        fits[val] = setup

    # All calibration factors are fixed before the common target is scored.
    test_records = subset(full / "逐点预测.csv", test, False, (*FIELDS, "predicted"))
    test_tail = subset(mature / "逐点预测.csv", test, False, (*FIELDS, "mixed_trend", "gas_optical_residual"))
    by_model, details = defaultdict(dict), []
    for gas in GASES:
        inputs = test_records[validation_pool[0], gas][:, :5]
        outputs = {}
        for val in validation_pool:
            sample, tail = test_records[val, gas], test_tail[val, gas]
            np.testing.assert_array_equal(inputs, sample[:, :5])
            outputs[val] = corrected(sample, tail, chosen[val, gas])
        outputs["equal_ensemble"] = np.mean(np.stack(list(outputs.values())), axis=0)
        for model, prediction in outputs.items():
            by_model[model][gas] = audit_scores(inputs[:, 4], prediction)
            for (t, s, goal, reading, truth), forecast in zip(inputs, prediction):
                details.append(dict(test_heat=test, model=model, gas=gas, issue_s=t, observed_s=s,
                                    target_s=goal, input_reading=reading, actual=truth, predicted=forecast))

    report = []
    for model, gases in by_model.items():
        row = dict(model=model, validation_heat=model if model in validation_pool else "")
        for gas in GASES:
            if model in validation_pool:
                row[f"{gas}_factor"] = chosen[model, gas]
            else:
                row[f"{gas}_factor"] = ""
            for key, value in gases[gas].items():
                row[f"{gas}_{key}"] = value
        row["mean_within2"] = np.mean([x["within2"] for x in gases.values()])
        row["mean_mae"] = np.mean([x["mae"] for x in gases.values()])
        report.append(row)
    ordered = sorted(report, key=lambda r:(-r["mean_within2"], r["mean_mae"], r["model"]))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "十候选共同测试成绩.csv", [dict(rank=i, **row) for i, row in enumerate(ordered, 1)])
    write(args.out / "共同测试逐点预测.csv", details)
    write(args.out / "验证炉校准成绩.csv", audit)
    trace = dict(common_test_heat=test, source_sha256=meta["source_sha256"], trained_models=fits,
                 ensemble="equal weights over nine validation-calibrated forecasts")
    (args.out / "八训一验一测划分.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-heat", required=True)
    compare(parser.parse_args())


if __name__ == "__main__":
    main()
