"""Causal, grouped replay of within-heat forecasting and optional optical correction."""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


LEAD = 10.0
WINDOWS = (4, 8, 12, 20, 30)
TREND_STRENGTH = (0.0, .25, .5, .75, 1.0)
PRIOR_STRENGTH = (0.0, .25, .5, .75, 1.0)
ALPHAS = (100.0, 1000.0, 10000.0)
CORRECTION_STRENGTH = (0.0, .25, .5, 1.0)
MODES = ("gas_residual", "gas_optical_residual")


@dataclass
class Case:
    issue: np.ndarray
    target: np.ndarray
    observed: np.ndarray
    anchor: np.ndarray
    answer: np.ndarray
    slope_change: np.ndarray
    history: np.ndarray


def local_slope_change(values, observed, dt, window, horizon):
    steps = round(window / dt)
    history = np.arange(-steps, 1)
    ages = history * dt
    centered = ages - ages.mean()
    weights = centered / (centered @ centered)
    past = values[observed[:, None] + history[None, :]]
    return np.einsum("i,nig->ng", weights, past) * horizon


def build_case(values, indices, dt, delay):
    observed = indices - round(delay / dt)
    target = indices + round(LEAD / dt)
    shifts = np.asarray([round(t / dt) for t in (2, 4, 8, 12, 20, 30)])
    assert observed.min() >= shifts.max() and np.all(observed <= indices) and np.all(indices < target)
    anchor = values[observed]
    recent_changes = anchor[:, None, :] - values[observed[:, None] - shifts[None, :]]
    history = np.column_stack([anchor, recent_changes.reshape(len(anchor), -1)])
    slopes = [local_slope_change(values, observed, dt, window, LEAD + delay) for window in WINDOWS]
    return Case(indices * dt, target * dt, observed * dt, anchor, values[target], np.stack(slopes, axis=1), history)


def splits(names):
    groups = np.asarray(names)
    for a, b in GroupKFold(3).split(groups, groups=groups):
        yield tuple(groups[a]), tuple(groups[b])


def average_error(y, p):
    return float(np.mean(np.abs(y - p)))


def choose_baselines(names, gas, cases, typical_change):
    own_options = list(product(range(len(WINDOWS)), TREND_STRENGTH))
    own_scores = np.zeros(len(own_options))
    inner_predictions = []
    for train, check in splits(names):
        for h in check:
            case = cases[h]
            anchor, truth = case.anchor[:, gas], case.answer[:, gas]
            changes = np.column_stack([case.slope_change[:, k, gas] * strength for k, strength in own_options])
            own_scores += np.abs(np.maximum(0, anchor[:, None] + changes) - truth[:, None]).mean(axis=0)
            inner_predictions.append((anchor, truth, changes, typical_change(train, h, gas)))
    best = min(range(len(own_options)), key=lambda k: (own_scores[k], own_options[k][1], own_options[k][0]))
    def blend_score(w):
        return sum(average_error(truth, np.maximum(0, anchor + (1-w)*changes[:, best] + w*prior))
                   for anchor, truth, changes, prior in inner_predictions)
    weight = min(PRIOR_STRENGTH, key=lambda w: (blend_score(w), w))
    return *own_options[best], weight


def baselines(case, gas, plan, prior):
    window, damping, weight = plan
    anchor = case.anchor[:, gas]
    own = damping * case.slope_change[:, window, gas]
    blend = (1.0 - weight) * own + weight * prior
    return {"last_value": anchor, "own_trend": np.maximum(0, anchor + own),
            "mixed_trend": np.maximum(0, anchor + blend)}


def optical_features(sample, history, bounds, interval):
    design = interval.interval_design(sample, history, bounds)
    k = len(interval.CORE)
    # Retain spectral differences across recent windows and across the fitted lag range.
    return np.column_stack([design[:, 1 + 4*k:1 + 7*k], design[:, -k-1:-1]])


def audit_scores(y, p):
    error = np.abs(y - p)
    return dict(n=len(y), hits=int((error <= 2).sum()), within2=float((error <= 2).mean()),
                mae=float(error.mean()), rmse=float(np.sqrt(np.mean(error**2))))


def event_count(case, gas, prediction):
    keep = case.issue >= 50
    actual = case.answer[keep, gas] - case.anchor[keep, gas]
    predicted = prediction[keep] - case.anchor[keep, gas]
    truth = np.where(np.abs(actual) >= 2, np.sign(actual), 0)
    call = np.where(np.abs(predicted) >= 2, np.sign(predicted), 0)
    return np.array([(truth == 1).sum(), (truth == -1).sum(), (call == 1).sum(), (call == -1).sum(),
                     ((truth == 1) & (call == 1)).sum(), ((truth == -1) & (call == -1)).sum()])


def event_summary(count):
    up, down, alarm_up, alarm_down, up_tp, down_tp = map(int, count)
    p = (up_tp + down_tp) / (alarm_up + alarm_down) if alarm_up + alarm_down else ""
    r = (up_tp + down_tp) / (up + down) if up + down else ""
    return dict(true_up=up, true_down=down, called_up=alarm_up, called_down=alarm_down,
                up_hits=up_tp, down_hits=down_tp, precision=p, recall=r)


def previous_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return {(r["heat"], r["gas"], float(r["issue_s"])): (float(r["actual"]), float(r["guarded_mlp"]))
                for r in csv.DictReader(file)}


def fold_key(delay, held, gas, excluded=""):
    main = f"{delay:g}/{held}/{gas}"
    return f"{main}/{excluded}" if excluded else main


def experiment(args, base, interval):
    data = base.load_heats(args.data, args.v1 / "特征缓存", "nominal")
    assert all(dt == 0.5 for _, dt in data.values())
    spectra = {h: base.samples(d, dt, LEAD) for h, (d, dt) in data.items()}
    arrays = {h: d["process"][:, 1:] for h, (d, _) in data.items()}
    previous = previous_predictions(args.previous / "实测结果" / "逐点留炉预测.csv")
    if args.phase == "optical":
        event_file = base.read_events(args.v1 / "实测结果" / "第二问时延事件_v1.json", data, "nominal")
        matched = {h: base.event_lags(d, dt, event_file["heats"][h]["events"]) for h, (d, dt) in data.items()}
        optical_history = {h: interval.histories(s) for h, s in spectra.items()}

    @lru_cache(None)
    def curve(train, gas):
        assert len(train) >= 2
        n = max(len(arrays[h]) for h in train)
        values = np.full((len(train), n), np.nan)
        for k, h in enumerate(train):
            values[k, :len(arrays[h])] = arrays[h][:, gas]
        median = np.nanmedian(values, axis=0)
        smooth = np.convolve(np.pad(median, 20, mode="edge"), np.ones(41) / 41, mode="valid")
        return np.arange(n) * 0.5, smooth

    all_predictions, fold_results, report = [], [], []
    folds = {}
    for delay in args.delay or (0.0, 5.0):
        cases = {h: build_case(arrays[h], s["i"], s["dt"], delay) for h, s in spectra.items()}

        def prior_change(train, h, gas):
            assert h not in train
            grid, typical = curve(tuple(train), gas)
            case = cases[h]
            return np.interp(case.target, grid, typical) - np.interp(case.observed, grid, typical)

        @lru_cache(None)
        def plan(train, gas):
            return choose_baselines(train, gas, cases, prior_change)

        def estimates(train, check, gas):
            settings = plan(train, gas)
            initial = {h: baselines(cases[h], gas, settings, prior_change(tuple(n for n in train if n != h), h, gas))
                       for h in (*train, *check)}
            return settings, initial

        def correction_inputs(train, check, gas, initial):
            bounds, _ = interval.fit_ranges(train, matched, base.GASES)
            result = {mode: {} for mode in MODES}
            for h in (*train, *check):
                forecast = initial[h]["mixed_trend"]
                change = forecast - cases[h].anchor[:, gas]
                local = np.column_stack([cases[h].history, change])
                spec = optical_features(spectra[h], optical_history[h], bounds[:, gas], interval)
                result["gas_residual"][h] = local
                result["gas_optical_residual"][h] = np.column_stack([local, spec])
            return result

        def corrections(train, check, gas, options):
            _, initial = estimates(train, check, gas)
            x = correction_inputs(train, check, gas, initial)
            residual = np.concatenate([cases[h].answer[:, gas] - initial[h]["mixed_trend"] for h in train])
            weights = np.concatenate([np.full(len(cases[h].issue), 1 / len(cases[h].issue)) for h in train])
            weights /= weights.mean()
            predicted = {}
            for mode, alphas in options.items():
                full = np.concatenate([x[mode][h] for h in train])
                scaler = StandardScaler().fit(full, sample_weight=weights)
                scaled = np.clip(scaler.transform(full), -6, 6)
                after = {h: np.clip(scaler.transform(x[mode][h]), -6, 6) for h in check}
                for alpha in alphas:
                    ridge = Ridge(alpha=alpha).fit(scaled, residual, sample_weight=weights)
                    predicted[mode, alpha] = {h: ridge.predict(after[h]) for h in check}
            return initial, predicted

        def select_corrections(train, gas):
            losses = {(mode, a, w): 0.0 for mode, a, w in product(MODES, ALPHAS, CORRECTION_STRENGTH)}
            for fit, check in splits(train):
                basic, adjustments = corrections(fit, check, gas, dict.fromkeys(MODES, ALPHAS))
                for (m, a, w) in losses:
                    for h in check:
                        pred = np.maximum(0, basic[h]["mixed_trend"] + w * adjustments[m, a][h])
                        losses[m, a, w] += average_error(cases[h].answer[:, gas], pred)
            return {mode:min(product(ALPHAS, CORRECTION_STRENGTH), key=lambda z:(losses[mode, *z], z[1], -z[0]))
                    for mode in MODES}

        group_size = 2 if args.outer == "double" else 1
        for check in combinations(data, group_size):
            train = tuple(h for h in data if h not in check)
            for gas, gas_name in enumerate(base.GASES):
                settings, output = estimates(train, check, gas)
                selected = {}
                adjustments = {}
                if args.phase == "optical":
                    selected = select_corrections(train, gas)
                    _, adjustments = corrections(train, check, gas, {m:(a,) for m,(a,_) in selected.items()})
                for held in check:
                    case = cases[held]
                    excluded = next((h for h in check if h != held), "")
                    pairing = {"excluded": excluded} if excluded else {}
                    forecast = output[held]
                    forecast.update({m:np.maximum(0, forecast["mixed_trend"] + w*adjustments[m, a][held])
                                     for m,(a,w) in selected.items()})
                    verified, prior = np.array([previous[held, gas_name, t] for t in case.issue]).T
                    assert np.array_equal(verified, case.answer[:, gas])
                    if not excluded:
                        forecast["previous_optics"] = prior
                    folds[fold_key(delay, held, gas_name, excluded)] = dict(
                        train=list(train), held=held, window_s=WINDOWS[settings[0]], own_damping=settings[1],
                        other_heat_weight=settings[2], correction=selected, **pairing,
                    )
                    for name, values in forecast.items():
                        metrics = audit_scores(case.answer[:, gas], values)
                        if delay == 0 and name != "previous_optics":
                            counts = event_summary(event_count(case, gas, values))
                        else:
                            counts = dict.fromkeys(event_summary(np.zeros(6, dtype=int)), "")
                        fold_results.append(dict(delay_s=delay, heat=held, gas=gas_name, model=name,
                                                 **pairing, **metrics, **counts))
                    for k, t in enumerate(case.issue):
                        all_predictions.append(dict(delay_s=delay, heat=held, gas=gas_name, issue_s=t,
                                                    observed_s=case.observed[k], target_s=case.target[k],
                                                    input_reading=case.anchor[k, gas], actual=case.answer[k, gas],
                                                    **pairing, **{m:y[k] for m,y in forecast.items()}))
            checked = ", ".join(check)
            print(f"{args.phase} delay {delay:g}s · completed {checked}", flush=True)
        if group_size == 2:
            continue
        for gas_name in base.GASES:
            sub = [r for r in fold_results if r["gas"] == gas_name and r["delay_s"] == delay]
            for name in sorted({r["model"] for r in sub}):
                selected = [r for r in sub if r["model"] == name]
                count = sum(r["n"] for r in selected)
                hits = sum(r["hits"] for r in selected)
                if selected[0]["true_up"] != "":
                    c = [sum(r[k] for r in selected) for k in ("true_up","true_down","called_up","called_down","up_hits","down_hits")]
                    event = event_summary(c)
                else:
                    event = dict.fromkeys(event_summary(np.zeros(6, dtype=int)), "")
                report.append(dict(delay_s=delay, gas=gas_name, model=name, n=count, hits=hits, within2=hits/count,
                                   mae=sum(r["mae"]*r["n"] for r in selected)/count,
                                   heat_avg_mae=float(np.mean([r["mae"] for r in selected])),
                                   heat_avg_within2=float(np.mean([r["within2"] for r in selected])), **event))
    args.out.mkdir(parents=True, exist_ok=True)
    if report:
        interval.write_csv(args.out / "汇总.csv", report)
    interval.write_csv(args.out / "逐炉.csv", fold_results)
    interval.write_csv(args.out / "逐点预测.csv", all_predictions)
    meta = dict(horizon_s=LEAD, phase=args.phase, outer=args.outer, delays_s=args.delay or [0.0, 5.0],
                source_sha256={h:d["sha256"] for h,(d,_) in data.items()}, folds=folds)
    (args.out / "折内选择.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("v1", "v2", "previous", "data", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--phase", choices=("baseline", "optical"), required=True)
    parser.add_argument("--outer", choices=("single", "double"), default="single")
    parser.add_argument("--delay", type=float, choices=(0.0, 5.0), action="append")
    args = parser.parse_args()
    sys.path[:0] = [str(args.v1 / "代码"), str(args.v2)]
    import q3_model as base
    import range_lag as interval
    with threadpool_limits(limits=2):
        experiment(args, base, interval)


if __name__ == "__main__":
    main()
