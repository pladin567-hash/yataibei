"""Causal 10 s gas forecasts with interval alignment and nested heat splits."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


HORIZON = 10.0
MAX_HISTORY = 40.0
EVENT_THRESHOLD = 2.0
PROB_THRESHOLDS = np.arange(0.25, 0.61, 0.05)
METHODS = ("broad_boost", "range_boost", "range_residual", "range_extra")
CORE = [0, 1, 3, 6, 9, 12, 16, 20, 24, 25, 27, 28, 30, 31, 33]


def weighted_quantile(values, weights, quantiles):
    order = np.argsort(values)
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    centers = (np.cumsum(weights) - weights / 2) / weights.sum()
    return np.interp(quantiles, centers, values)


def event_range(items):
    counts = {n: sum(1 for item in items if item[0] == n) for n, _, _ in items}
    return weighted_quantile(
        [value for _, value, _ in items],
        [weight / counts[n] for n, _, weight in items],
        [0.2, 0.8],
    )


def fit_ranges(names, matched, gases):
    bounds = np.zeros((3, len(gases), 2))
    support = {}
    for j, gas in enumerate(gases):
        events = [(n, p, lag, confidence) for n in names for p, g, lag, confidence in matched[n] if g == gas]
        pooled = [(n, lag, w) for n, _, lag, w in events]
        enough = len({n for n, _, _ in pooled}) >= 2 and len(pooled) >= 4
        anchor = event_range(pooled) if enough else np.array([0.0, 50.0])
        support[gas] = []
        for k in range(3):
            items = [(n, lag, w) for n, p, lag, w in events if p == k]
            heat_count = len({n for n, _, _ in items})
            weight = min(1.0, len(items) / 8) if heat_count >= 2 and len(items) >= 3 else 0.0
            if weight:
                local = event_range(items)
                estimate = weight * local + (1 - weight) * anchor
            else:
                estimate = anchor
            lo, hi = np.clip(estimate + [-4.0, 4.0], 0, 55.0)
            bounds[k, j] = [lo, hi]
            support[gas].append({"stage": k + 1, "events": len(items), "heats": heat_count,
                                 "pooled_events": len(pooled), "local_weight": weight,
                                 "candidate_seconds": [float(lo), float(hi)]})
    return bounds, support


def span_mean(prefix, index, first, last, dt):
    start = index - np.floor(np.asarray(last) / dt + 1e-8).astype(int)
    stop = index - np.ceil(np.asarray(first) / dt - 1e-8).astype(int)
    stop = np.maximum(start, stop)
    assert np.all(start >= 0) and np.all(stop <= index)
    return (prefix[stop + 1] - prefix[start]) / (stop - start + 1)[:, None]


def histories(sample):
    x = sample["x"][:, CORE]
    prefix = np.vstack((np.zeros((1, len(CORE))), np.cumsum(x, axis=0, dtype=float)))
    index, dt = sample["i"], sample["dt"]
    fast, near, middle, far = (
        span_mean(prefix, index, a, b, dt) for a, b in [(0, 2), (2, 8), (8, 19), (19, 40)]
    )
    shared = np.column_stack((sample["t"] / 800, fast, near, middle, far,
                              (fast - near), (near - middle), (middle - far)))
    return prefix, shared.astype(np.float32)


def interval_design(sample, history, stage_bounds):
    prefix, shared = history
    time, index, dt = sample["t"], sample["i"], sample["dt"]
    knots = [0, 155, 205, 395, 445, 1000]
    blended = [np.interp(time, knots, stage_bounds[[0, 0, 1, 1, 2, 2], j]) for j in range(2)]
    # An analyser label at t+10 can use only spectra already acquired by t.
    lo = np.maximum(0.0, blended[0] - HORIZON)
    hi = np.minimum(MAX_HISTORY, blended[1] - HORIZON)
    eligible = hi >= lo
    # A wider observed-history forecast remains possible if there is no overlap.
    lo, hi = np.where(eligible, lo, 0.0), np.where(eligible, hi, MAX_HISTORY)
    edges = lo[None, :] + np.linspace(0, 1, 4)[:, None] * (hi - lo)[None, :]
    windows = [span_mean(prefix, index, a, b, dt) for a, b in zip(edges[:-1], edges[1:])]
    return np.column_stack((shared, *windows, windows[0] - windows[2], eligible)).astype(np.float32)


def time_curve(names, sample, gas):
    grid = np.arange(40, max(sample[n]["t"][-1] for n in names) + 0.25, 0.5)
    y = np.array([np.interp(grid, sample[n]["t"], sample[n]["y"][:, gas], left=np.nan, right=np.nan)
                  for n in names])
    median = np.nanmedian(y, axis=0)
    weights = np.ones(41) / 41
    smoothed = np.convolve(np.pad(median, 20, mode="edge"), weights, mode="valid")
    return grid, smoothed


def regress(method, x, y, names, targets, sample, gas):
    if method == "range_residual":
        grid, curve = time_curve(names, sample, gas)
        y = y - np.concatenate([np.interp(sample[n]["t"], grid, curve) for n in names])
    if method == "range_extra":
        model = ExtraTreesRegressor(n_estimators=72, max_features=0.50, min_samples_leaf=16,
                                    max_depth=14, n_jobs=2, random_state=18)
    else:
        model = HistGradientBoostingRegressor(learning_rate=0.07, max_iter=90, max_leaf_nodes=13,
                                              min_samples_leaf=42, l2_regularization=3.0,
                                              max_bins=48, random_state=18, early_stopping=False)
    model.fit(x, y)
    lengths = [len(sample[n]["t"]) for n in targets]
    pred = np.split(model.predict(np.concatenate([p for p in targets.values()])), np.cumsum(lengths)[:-1])
    if method == "range_residual":
        pred = [np.interp(sample[n]["t"], grid, curve) + p for n, p in zip(targets, pred)]
    return {n: np.maximum(0, p) for n, p in zip(targets, pred)}


def event_labels(values, dt):
    width = round(HORIZON / dt)
    diff = values[width:] - values[:-width]
    labels = (diff >= EVENT_THRESHOLD).astype(int) - (diff <= -EVENT_THRESHOLD).astype(int)
    return np.r_[np.full(width, 9), labels]


def event_model(train_x, train_labels, feature_map):
    keep = train_labels != 9
    model = ExtraTreesClassifier(n_estimators=96, max_features=0.55, min_samples_leaf=14, max_depth=14,
                                 n_jobs=2, random_state=18)
    model.fit(train_x[keep], train_labels[keep])
    probability = {}
    for name, x in feature_map.items():
        p = np.zeros((len(x), 3))
        p[:, model.classes_ + 1] = model.predict_proba(x)
        probability[name] = p[:, [0, 2]]
    return probability


def event_decisions(probability, threshold):
    signs = (probability[:, 1] > probability[:, 0]).astype(int) * 2 - 1
    return signs * (np.max(probability, axis=1) >= threshold)


def event_counts(truth, guess):
    valid = truth != 9
    actual = truth[valid]
    predicted = guess[valid]
    return np.array([((actual == sign) & (predicted == sign)).sum() for sign in (-1, 1)]
                    + [(actual == sign).sum() for sign in (-1, 1)]
                    + [(predicted == sign).sum() for sign in (-1, 1)])


def scores(counts):
    tp, truth, called = [int(part.sum()) for part in np.split(counts, 3)]
    recall = tp / truth if truth else 0.0
    precision = tp / called if called else 0.0
    return dict(event_true=truth, event_called=called, event_tp=tp, recall=recall, precision=precision,
                f1=2 * tp / max(1, truth + called),
                down_true=int(counts[2]), down_tp=int(counts[0]),
                up_true=int(counts[3]), up_tp=int(counts[1]))


def predict_fold(train, targets, sample, histories_by_name, matched, gases, gas):
    ranges, support = fit_ranges(train, matched, gases)
    names = list(dict.fromkeys([*train, *targets]))
    hist = {n: histories_by_name[n][1] for n in names}
    dynamic = {n: interval_design(sample[n], histories_by_name[n], ranges[:, gas]) for n in names}
    gas_train = np.concatenate([sample[n]["y"][:, gas] for n in train])
    reg = {}
    for method in METHODS:
        design = hist if method == "broad_boost" else dynamic
        x = np.concatenate([design[n] for n in train])
        reg[method] = regress(method, x, gas_train, train, {n: design[n] for n in targets}, sample, gas)
    train_event = np.concatenate([event_labels(sample[n]["y"][:, gas], sample[n]["dt"]) for n in train])
    prob = event_model(np.concatenate([dynamic[n] for n in train]), train_event,
                       {n: dynamic[n] for n in targets})
    return reg, prob, support[gases[gas]]


def inner_choice(train, split, sample, histories_by_name, matched, base, gas):
    accuracy = {method: [] for method in METHODS}
    event_out = {}
    names = np.asarray(train)
    for a, b in split:
        inner, check = names[a].tolist(), names[b].tolist()
        reg, event_prob, _ = predict_fold(inner, check, sample, histories_by_name, matched, base.GASES, gas)
        for n in check:
            truth, dt = sample[n]["y"][:, gas], sample[n]["dt"]
            event_out[n] = (event_labels(truth, dt), event_prob[n])
            for method in METHODS:
                error = abs(truth - reg[method][n])
                accuracy[method].append((float(np.mean(error <= 2)), float(error.mean())))
    best_reg = max(METHODS, key=lambda m: (np.mean(accuracy[m], axis=0)[0], -np.mean(accuracy[m], axis=0)[1]))
    threshold = max(PROB_THRESHOLDS, key=lambda p: scores(sum(
        event_counts(truth, event_decisions(prob, p)) for truth, prob in event_out.values()))["f1"])
    return best_reg, float(threshold)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.v1_root / "代码"))
    import q3_model as base

    args.out.mkdir(parents=True, exist_ok=True)
    source = args.v1_root / "实测结果"
    heats = base.load_heats(args.data, args.v1_root / "特征缓存", "nominal")
    events = base.read_events(args.events or source / "第二问时延事件_v1.json", heats, "nominal")
    matched = {n: base.event_lags(d, dt, events["heats"][n]["events"]) for n, (d, dt) in heats.items()}
    sample = {n: base.samples(d, dt, HORIZON) for n, (d, dt) in heats.items()}
    by_name = {n: histories(x) for n, x in sample.items()}
    old_lists = {(n, g): [] for n in heats for g in base.GASES}
    with (source / "逐点样本外预测_10秒.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["model"] == "event_tree":
                old_lists[row["test_heat"], row["gas"]].append(
                    (float(row["issue_s"]), float(row["actual"]), float(row["predicted"])))

    row_detail, fold_detail, regression, trend, train_summary, fold_config = [], [], {}, {}, {}, {}
    with threadpool_limits(limits=2):
        for test in heats:
            names = [n for n in heats if n != test]
            split = list(GroupKFold(3).split(names, groups=names))
            t = sample[test]["t"]
            fold_config[test] = {}
            for gas, gas_name in enumerate(base.GASES):
                truth, dt = sample[test]["y"][:, gas], sample[test]["dt"]
                t_v1, y_v1, p_v1 = np.array(old_lists[test, gas_name]).T
                assert np.array_equal(t_v1, t) and np.array_equal(y_v1, truth)
                choice, threshold = inner_choice(names, split, sample, by_name, matched, base, gas)
                reg, prob, support = predict_fold(names, [test, *names], sample, by_name, matched, base.GASES, gas)
                fold_config[test][gas_name] = {"regression": choice, "event_threshold": threshold, "intervals": support}
                label = event_labels(truth, dt)
                signal = event_decisions(prob[test], threshold)
                pred = {method: p[test] for method, p in reg.items()}
                pred.update(nested_range_selection=pred[choice], v1_point_tree=p_v1)
                for method, values in pred.items():
                    regression.setdefault((method, gas_name), []).append((truth, values))
                    count = event_counts(label, event_labels(values, dt))
                    trend.setdefault((method, gas_name), []).append(count)
                    fold_detail.append(dict(test_heat=test, gas=gas_name, model=method,
                                            **base.measures(truth, values), **scores(count)))
                for method, p in [*reg.items(), ("nested_range_selection", reg[choice])]:
                    train_summary.setdefault((method, gas_name), []).extend(
                        (sample[n]["y"][:, gas], p[n]) for n in names)
                count = event_counts(label, signal)
                trend.setdefault(("range_event_classifier", gas_name), []).append(count)
                fold_detail.append(dict(test_heat=test, gas=gas_name, model="range_event_classifier",
                                        **dict.fromkeys(base.measures(truth, p_v1), ""), **scores(count)))
                for i in range(len(t)):
                    row_detail.append(dict(test_heat=test, gas=gas_name, issue_s=t[i], target_s=t[i] + HORIZON,
                                           actual=truth[i], **{m: p[i] for m, p in pred.items()},
                                           true_change=label[i] if label[i] != 9 else "",
                                           event_classifier=signal[i] if label[i] != 9 else "",
                                           probability_down=prob[test][i, 0], probability_up=prob[test][i, 1]))
                print(f"{test} {gas_name} {choice}, F1-event={scores(count)['f1']:.3f}", flush=True)

    summary = []
    for method, gas in trend:
        tested = regression.get((method, gas))
        result = base.measures(*(np.concatenate(x) for x in zip(*tested))) if tested else {}
        baseline_keys = list(base.measures(np.array([0, 1]), np.array([0, 1])))
        row = dict(model=method, gas=gas, **{key: result.get(key, "") for key in baseline_keys},
                   pearson=float(np.corrcoef(*(np.concatenate(x) for x in zip(*tested)))[0, 1]) if tested else "",
                   **scores(sum(trend[method, gas])))
        training = train_summary.get((method, gas))
        train_values = base.measures(*(np.concatenate(x) for x in zip(*training))) if training else {}
        summary.append(dict(**row, train_within2=train_values.get("within2", ""), train_mae=train_values.get("mae", "")))
    write_csv(args.out / "模型与变化召回.csv", summary)
    write_csv(args.out / "逐炉验证.csv", fold_detail)
    write_csv(args.out / "逐点样本外复算.csv", row_detail)
    (args.out / "逐炉时差范围与折内选择.json").write_text(
        json.dumps(fold_config, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
