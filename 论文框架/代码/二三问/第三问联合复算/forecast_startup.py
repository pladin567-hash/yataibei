"""Validate the first 40 issue seconds before the full within-heat model takes over."""

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

from forecast_local import LEAD, audit_scores, fold_key, local_slope_change, splits


STARTUP_END_S = 40.0
SHORT_WINDOWS_S = (4, 8, 12)
SHORT_STRENGTHS = (.25, .5, .75, 1.0)
FULL_MODEL = "gas_residual"
PERIODS = ("early", "full_model", "overall")


def startup_candidates(values, dt, delay):
    delay_rows = round(delay / dt)
    issue = np.arange(delay_rows, min(round(STARTUP_END_S / dt), len(values) - round(LEAD / dt)))
    observed = issue - delay_rows
    target = issue + round(LEAD / dt)
    anchor, actual = values[observed], values[target]
    assert np.all(observed <= issue) and np.all(issue < target)
    slope = {}
    for window in SHORT_WINDOWS_S:
        ready = observed >= round(window / dt)
        change = np.zeros_like(anchor)
        change[ready] = local_slope_change(values, observed[ready], dt, window, LEAD + delay)
        slope[window] = ready, change
    candidates = {}
    for cap in SHORT_WINDOWS_S:
        windows_used = np.zeros(len(issue), dtype=int)
        effective_change = np.zeros_like(anchor)
        for window in SHORT_WINDOWS_S:
            if window <= cap:
                ready, change = slope[window]
                windows_used[ready] = window
                effective_change[ready] = change[ready]
        for strength in SHORT_STRENGTHS:
            candidates[cap, strength] = np.maximum(0, anchor + strength * effective_change), windows_used
    return issue*dt, observed*dt, target*dt, anchor, actual, candidates


def tune_startup(train, gas, cases):
    options = list(product(SHORT_WINDOWS_S, SHORT_STRENGTHS))
    scores = dict.fromkeys(options, 0.0)
    inner_groups = []
    for inner_train, check in splits(train):
        inner_groups.append(dict(train=list(inner_train), validation=list(check)))
        for heat in check:
            _, _, _, _, actual, candidates = cases[heat]
            for opt in options:
                values, _ = candidates[opt]
                scores[opt] += np.mean(np.abs(actual[:, gas] - values[:, gas]))
    choice = min(options, key=lambda opt: (scores[opt], opt[1], opt[0]))
    return choice, inner_groups


def load_full_forecasts(source, model):
    data = {}
    with (source / "逐点预测.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = float(row["delay_s"]), row["heat"], row["gas"], row.get("excluded", "")
            data.setdefault(key, []).append(tuple(float(row[k]) for k in (
                "issue_s", "observed_s", "target_s", "input_reading", "actual", model)))
    meta = json.loads((source / "折内选择.json").read_text(encoding="utf-8"))
    return {key: np.asarray(values).T for key, values in data.items()}, meta


def compare(args, base, interval):
    heats = base.load_heats(args.data, args.v1 / "特征缓存", "nominal")
    tail, meta = load_full_forecasts(args.tail, args.full_model)
    assert {h: d["sha256"] for h,(d,_) in heats.items()} == meta["source_sha256"]
    assert float(meta["horizon_s"]) == LEAD and all(dt == .5 for _,dt in heats.values())
    raw = {h: (d["process"][:, 1:], dt) for h,(d,dt) in heats.items()}
    details, heat_rows, report, params = [], [], [], {}
    for delay in sorted({key[0] for key in tail}):
        cases = {h: startup_candidates(values, dt, delay) for h,(values,dt) in raw.items()}
        pooled = {}
        held_groups = sorted({(held, excluded) for (d, held, _, excluded) in tail if d == delay})
        for held, excluded in held_groups:
            values, dt = raw[held]
            train = tuple(h for h in raw if h not in (held, excluded))
            pairing = {"excluded": excluded} if excluded else {}
            t, s, target, anchor, actual, forecast = cases[held]
            for gas, label in enumerate(base.GASES):
                key = fold_key(delay, held, label, excluded)
                assert set(meta["folds"][key]["train"]) == set(train) and meta["folds"][key]["held"] == held
                opt, inner_groups = tune_startup(train, gas, cases)
                early, window_used = forecast[opt]
                params[key] = dict(train=list(train), held=held, short_cap_s=opt[0], damping=opt[1],
                                   inner_folds=inner_groups, **pairing)
                t2, s2, target2, anchor2, actual2, forecast2 = tail[delay, held, label, excluded]
                joined_issue = np.r_[t, t2]
                joined_observed = np.r_[s, s2]
                joined_target = np.r_[target, target2]
                np.testing.assert_array_equal(joined_issue, np.arange(round(delay/dt), len(values)-round(LEAD/dt))*dt)
                np.testing.assert_array_equal(joined_issue - joined_observed, delay)
                np.testing.assert_array_equal(joined_target - joined_issue, LEAD)
                np.testing.assert_array_equal(np.r_[anchor[:, gas], anchor2], values[np.rint(joined_observed/dt).astype(int),gas])
                np.testing.assert_array_equal(np.r_[actual[:, gas], actual2], values[np.rint(joined_target/dt).astype(int),gas])
                for k in range(len(t)):
                    stage = "short_window" if window_used[k] else "initial_hold"
                    details.append(dict(delay_s=delay, heat=held, gas=label, **pairing, issue_s=t[k], observed_s=s[k],
                                        target_s=target[k], input_reading=anchor[k,gas], stage=stage,
                                        short_window_s=int(window_used[k]), actual=actual[k,gas], predicted=early[k,gas]))
                for values2 in zip(t2, s2, target2, anchor2, actual2, forecast2):
                    issue, observed, event_time, reading, y, yhat = values2
                    details.append(dict(delay_s=delay, heat=held, gas=label, **pairing, issue_s=issue, observed_s=observed,
                                        target_s=event_time, input_reading=reading, stage="full_model",
                                        short_window_s="", actual=y, predicted=yhat))
                y, p = actual[:, gas], early[:, gas]
                result = {"early": (y,p), "full_model": (actual2,forecast2),
                          "overall": (np.r_[y,actual2],np.r_[p,forecast2]), "early_hold_control": (y,anchor[:,gas])}
                for period, (obs, pred) in result.items():
                    in_fold = audit_scores(obs,pred)
                    heat_rows.append(dict(delay_s=delay, heat=held, gas=label, period=period, **pairing, **in_fold))
                    if not excluded:
                        pooled.setdefault((label,period), []).append((obs,pred,in_fold["within2"]))
        for (label,period), outcomes in pooled.items():
            y, p = (np.concatenate([item[k] for item in outcomes]) for k in (0,1))
            total = audit_scores(y,p)
            report.append(dict(delay_s=delay, gas=label, period=period, **total,
                               heat_avg_within2=float(np.mean([item[2] for item in outcomes]))))

    args.out.mkdir(parents=True, exist_ok=True)
    if report:
        interval.write_csv(args.out / "汇总.csv", report)
    interval.write_csv(args.out / "逐炉.csv", heat_rows)
    interval.write_csv(args.out / "逐点预测.csv", details)
    (args.out / "折内选择.json").write_text(json.dumps(dict(horizon_s=LEAD, startup_end_s=STARTUP_END_S,
        full_model=args.full_model, outer=meta.get("outer", "single"),
        source_sha256=meta["source_sha256"], folds=params), ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("v1", "v2", "data", "tail", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--full-model", choices=(FULL_MODEL, "gas_optical_residual"), default=FULL_MODEL)
    args = parser.parse_args()
    sys.path[:0] = [str(args.v1 / "代码"), str(args.v2)]
    import q3_model as base
    import range_lag as interval
    compare(args, base, interval)


if __name__ == "__main__":
    main()
