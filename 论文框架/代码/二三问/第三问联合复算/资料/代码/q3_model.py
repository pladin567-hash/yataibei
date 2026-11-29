"""Nested leave-one-heat-out forecasts on the original analyser clock."""

import argparse
import csv
import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
from python_calamine import CalamineWorkbook
from scipy.signal import detrend
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from q2_delay import GASES, collect_events, contrast, read_events, smooth, stage


FEATURE_VERSION = "bands-and-local-peaks-v1"
HISTORY = (0, 1, 3, 6, 12, 24, 40)
HORIZONS = (5, 10, 20)
MODELS = (
    ("time_ridge", "time", "ridge"),
    ("history_ridge", "direct", "ridge"),
    ("fixed_ridge", "fixed", "ridge"),
    ("event_ridge", "event", "ridge"),
    ("history_mlp", "direct", "mlp"),
    ("event_mlp", "event", "mlp"),
    ("event_tree", "event", "tree"),
)


def features(wave, raw):
    valid = np.isfinite(raw) & (raw >= 0) & (raw < 65535)
    intensity = np.log1p(np.where(valid, raw, np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmedian(intensity, axis=1)
        levels = [np.nanmedian(intensity[:, keep], axis=1) for keep in
                  [(wave >= a) & (wave < b) for a, b in zip(
                      np.linspace(345, 1010, 25)[:-1], np.linspace(345, 1010, 25)[1:])]]
        bands = []
        for center in (404.6, 438.4, 516.7, 589.3, 656.3, 766.5, 769.9, 777.4, 844.6):
            dist = abs(wave - center)
            core = np.nanmean(intensity[:, dist <= 0.52], axis=1)
            shoulders = np.nanmedian(intensity[:, (dist >= 1.8) & (dist <= 3.4)], axis=1)
            bands.append(core - shoulders)
    trend = np.column_stack((mean, *levels))
    trend = np.nan_to_num(trend, nan=0.0)
    shape = np.clip(trend[:, 1:] - trend[:, :1], -8, 8)
    flags = np.column_stack(((~valid).mean(axis=1), (raw >= 65535).mean(axis=1)))
    design = np.column_stack((trend[:, 0], shape, *bands, flags))
    return np.nan_to_num(design, nan=0.0).astype(np.float32)


def load_heats(data_dir, cache, clock):
    cache.mkdir(parents=True, exist_ok=True)
    heats = {}
    for path in sorted(data_dir.glob("*.xlsb")):
        name = re.search(r"6[BC]\d{5}", path.name).group()
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        target = cache / f"{name}-{FEATURE_VERSION}-{digest[:16]}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as saved:
                spec, process = saved["spec"], saved["process"]
        else:
            with CalamineWorkbook.from_path(path) as book:
                rows = book.get_sheet_by_index(0).to_python()
            wave = np.asarray(rows[0][1:-3], dtype=float)
            assert len(wave) == 2047 and np.all(np.diff(wave) > 0)
            assert [row[0] for row in rows[1:]] == list(range(1, len(rows)))
            raw = np.asarray([[v if isinstance(v, (int, float)) else np.nan
                               for v in row[1:-3]] for row in rows[1:]], dtype=np.float32)
            process = np.asarray([row[-3:] for row in rows[1:]], dtype=float)
            spec = features(wave, raw)
            np.savez_compressed(target, process=process, spec=spec)
        assert len(spec) == len(process) and np.isfinite(process).all()
        dt = 1.0 if clock == "attachment5_1s" and name == "6C02057" else 0.5
        heats[name] = ({"spec": spec, "process": process, "sha256": digest}, dt)
    assert len(heats) == 10 and sum(len(data["spec"]) for data, _ in heats.values()) == 13589
    return heats


def optical_traces(data):
    spec = data["spec"]
    return spec[:, [0, 3, 10, 17, 23, 29, 30, 31]]


def standardized_innovations(values, dt):
    z = np.column_stack([contrast(col, dt, 0, 5) for col in values.T])
    z = detrend(z, axis=0)
    return np.clip(z / (1e-6 + np.percentile(abs(z), 85, axis=0)), -3, 3)


def lag_profile(data, dt):
    x = standardized_innovations(optical_traces(data), dt)
    y = standardized_innovations(data["process"][:, 1:], dt)
    scores = []
    for seconds in range(56):
        shift = round(seconds / dt)
        a, b = (x[:-shift], y[shift:]) if shift else (x, y)
        cos = (a.T @ b) / np.maximum(
            1e-9, np.linalg.norm(a, axis=0)[:, None] * np.linalg.norm(b, axis=0),
        )
        scores.append(np.mean(np.sort(cos**2, axis=0)[-3:], axis=0))
    return np.asarray(scores)


def event_lags(data, dt, records):
    x = standardized_innovations(optical_traces(data), dt)
    score = np.sqrt(np.mean(np.sort(x**2, axis=1)[:, -3:], axis=1))
    rows = []
    for event in records:
        start = event["oxygen_time_s"]
        a = round(max(0, start - 3) / dt)
        b = min(len(x), round(min(start + 18, event["window_end_s"]) / dt) + 1)
        if b <= a:
            continue
        j = a + int(np.argmax(score[a:b]))
        if score[j] < 1.10 or j in (a, b - 1):
            continue
        for gas, match in event["gas"].items():
            if match and match["confidence"] >= 0.20:
                lag = match["gas_time_s"] - j * dt
                if 0 <= lag <= 55:
                    rows.append((int(stage(start)), gas, lag, match["confidence"]))
    return rows


def fit_lags(names, profiles, matched):
    fixed = np.stack([profiles[n] for n in names]).mean(axis=0).argmax(axis=0).astype(float)
    estimates = np.tile(fixed, (3, 1))
    count = np.zeros_like(estimates, dtype=int)
    for k in range(3):
        for j, gas in enumerate(GASES):
            items = [(n, lag, weight) for n in names for p, c, lag, weight in matched[n]
                     if p == k and c == gas]
            count[k, j] = len(items)
            if len({n for n, _, _ in items}) < 2 or len(items) < 3:
                continue
            values = np.array([lag for _, lag, _ in items])
            weights = np.array([w for _, _, w in items])
            order = np.argsort(values)
            local = values[order][np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)]
            strength = min(1.0, len(items) / 8)
            estimates[k, j] = (1 - strength) * fixed[j] + strength * local
    return fixed, estimates, count


def samples(data, dt, horizon):
    x = data["spec"]
    y = data["process"][:, 1:] if "process" in data else None
    lead = round(horizon / dt)
    index = np.arange(round(max(HISTORY) / dt), len(x) - lead if y is not None else len(x))
    t = index * dt
    ts = np.r_[0, 30, 60, 120, 180, 240, 300, 360, 420, 480, 540, 600, 720, 840]
    basis = np.column_stack((t / 800, np.exp(-0.5 * ((t[:, None] - ts) / 65) ** 2)))
    snapshots = [x[index - round(s / dt)] for s in HISTORY]
    differences = [(snapshots[0] - snapshots[k])[:, :25] for k in (2, 4, 6)]
    history = np.column_stack((basis, *snapshots, *differences)).astype(np.float32)
    return {"i": index, "t": t, "y": y[index + lead] if y is not None else None, "basis": basis, "history": history,
            "x": x, "dt": dt, "h": horizon, "size": len(x)}


def design(sample, mode, gas, fixed, variable):
    if mode == "time":
        return sample["basis"]
    if mode == "direct":
        return sample["history"]
    p = np.searchsorted([180.0, 420.0], sample["t"])
    lag = variable[p, gas] if mode == "event" else np.full(len(p), fixed[gas])
    shifted = np.rint((sample["t"] + sample["h"] - lag) / sample["dt"]).astype(int)
    available = (shifted >= 0) & (shifted <= sample["i"])
    safe = np.where(available, shifted, sample["i"])
    assert np.all(safe <= sample["i"])
    previous = np.maximum(safe - round(4 / sample["dt"]), 0)
    x = sample["x"]
    return np.column_stack((sample["history"], x[safe], (x[safe] - x[previous])[:, :25],
                            available, lag / 55)).astype(np.float32)


def fitted(kind, x, y):
    if kind == "tree":
        estimator = HistGradientBoostingRegressor(
            learning_rate=0.07, max_iter=120, max_leaf_nodes=15, min_samples_leaf=32,
            l2_regularization=2.0, max_bins=48, early_stopping=False, random_state=9,
        ).fit(x, y)
        return {"estimator": estimator, "scaler": None, "center": 0, "scale": 1}
    scaler = StandardScaler()
    train = np.clip(scaler.fit_transform(x), -8, 8)
    center, scale = y.mean(), max(0.01, y.std())
    if kind == "ridge":
        estimator = Ridge(alpha=45.0, solver="cholesky")
    else:
        estimator = MLPRegressor(
            hidden_layer_sizes=(48, 24), alpha=0.08, learning_rate_init=0.0013,
            max_iter=52, batch_size=256, early_stopping=False, random_state=9,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        estimator.fit(train, (y - center) / scale)
    return {"estimator": estimator, "scaler": scaler, "center": center, "scale": scale}


def predict(model, x):
    if model["scaler"] is not None:
        x = np.clip(model["scaler"].transform(x), -8, 8)
    y = model["estimator"].predict(x) * model["scale"] + model["center"]
    return np.maximum(0, y)


def measures(y, pred):
    error = np.abs(y - pred)
    return dict(n=len(y), mae=float(error.mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
                r2=float(1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)),
                p90=float(np.quantile(error, 0.9)),
                within1=float(np.mean(error <= 1)), within2=float(np.mean(error <= 2)),
                within5=float(np.mean(error <= 5)))


def fit_predict(names, test, sample, lags, mode, kind, gas, report_train=True):
    fixed, variable, _ = lags
    xx = [design(sample[n], mode, gas, fixed, variable) for n in names]
    yy = [sample[n]["y"][:, gas] for n in names]
    model = fitted(kind, np.concatenate(xx), np.concatenate(yy))
    train = ([measures(y, predict(model, x)) for x, y in zip(xx, yy)]
             if report_train else [])
    preds = [predict(model, design(sample[n], mode, gas, fixed, variable)) for n in test]
    return train, preds, model


def choose(names, sample, profiles, matched):
    candidates = {key: [[], []] for key, _, _ in MODELS if key != "time_ridge"}
    names = np.asarray(names)
    for train, test in GroupKFold(3).split(names, groups=names):
        a, b = names[train].tolist(), names[test].tolist()
        lags = fit_lags(a, profiles, matched)
        for key, mode, kind in MODELS:
            if key not in candidates:
                continue
            for gas in range(2):
                _, preds, _ = fit_predict(a, b, sample, lags, mode, kind, gas, False)
                candidates[key][gas].extend(
                    measures(sample[n]["y"][:, gas], pred) for n, pred in zip(b, preds)
                )
    return [
        max(candidates, key=lambda key: (
            np.mean([r["within2"] for r in candidates[key][gas]]),
            -np.mean([r["mae"] for r in candidates[key][gas]]),
        ))
        for gas in range(2)
    ]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(heats, event_file, out, horizons, nested):
    profiles = {n: lag_profile(d, dt) for n, (d, dt) in heats.items()}
    matched = {n: event_lags(d, dt, event_file["heats"][n]["events"]) for n, (d, dt) in heats.items()}
    all_rows, summaries, predictions, calibrations = [], [], [], []
    for h in horizons:
        split_config = MODELS if h == 10 else MODELS[:4]
        sample = {n: samples(d, dt, h) for n, (d, dt) in heats.items()}
        for test in heats:
            train_names = [n for n in heats if n != test]
            lags = fit_lags(train_names, profiles, matched)
            fixed, variable, count = lags
            selected = choose(train_names, sample, profiles, matched) if nested and h == 10 else []
            calibrations.append(dict(horizon=h, test_heat=test, fixed=fixed.tolist(),
                                     stage=variable.tolist(), support=count.tolist(), selected=selected))
            for key, mode, kind in split_config:
                for j, gas in enumerate(GASES):
                    train, (pred,), _ = fit_predict(train_names, [test], sample, lags, mode, kind, j)
                    base = dict(horizon=h, model=key, gas=gas, test_heat=test)
                    truth = sample[test]["y"][:, j]
                    test_m = measures(truth, pred)
                    all_rows.append(dict(**base, split="test", **test_m))
                    mean = {k: np.mean([item[k] for item in train]) for k in train[0]}
                    mean["n"] = sum(item["n"] for item in train)
                    all_rows.append(dict(**base, split="train", **mean))
                    if h == 10:
                        t = sample[test]["t"]
                        if selected and key == selected[j]:
                            all_rows.append(dict(**{**base, "model": "inner_selected"}, split="test", **test_m))
                            all_rows.append(dict(**{**base, "model": "inner_selected"}, split="train", **mean))
                        for t0, actual, estimate in zip(t, truth, pred):
                            predictions.append(dict(test_heat=test, model=key, gas=gas,
                                                    issue_s=t0, target_s=t0+h, actual=actual, predicted=estimate))
            print(f"h={h}s held={test} selected={selected} fixed={fixed} support={count.sum(axis=0)}", flush=True)
        for key in [name for name, _, _ in split_config] + (["inner_selected"] if nested and h == 10 else []):
            for gas in GASES:
                for split in ("train", "test"):
                    rows = [r for r in all_rows if (r["horizon"], r["model"], r["gas"], r["split"])
                            == (h, key, gas, split)]
                    assert len(rows) == 10
                    metrics = {k: float(np.mean([r[k] for r in rows])) for k in
                               ("mae", "rmse", "r2", "p90", "within1", "within2", "within5")}
                    metrics["n"] = int(sum(r["n"] for r in rows))
                    summaries.append(dict(horizon=h, model=key, gas=gas, split=split, **metrics))
    if predictions:
        write_csv(out / "逐点样本外预测_10秒.csv", predictions)
    write_csv(out / "逐炉训练与验证.csv", all_rows)
    write_csv(out / "各模型准确率汇总.csv", summaries)
    result = dict(summaries=summaries, calibrations=calibrations, clock=event_file["clock"],
                  references={n: len(v) for n, v in matched.items()},
                  source_sha256={n: d["sha256"] for n, (d, _) in heats.items()})
    (out / "统计与折内时延.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--clock", choices=("nominal", "attachment5_1s"), default="nominal")
    parser.add_argument("--events", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Only 10 s, exploratory scores without nested selection")
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        heats = load_heats(options.data, options.cache or options.out / "cache", options.clock)
        payload = (read_events(options.events, heats, options.clock) if options.events else
                   collect_events(heats, options.clock))
        path = options.out / "第二问时延事件_v1.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print("Prepared", {n: len(e["events"]) for n, e in payload["heats"].items()}, flush=True)
        if not options.prepare:
            run(heats, payload, (options.out), (10,) if options.quick else HORIZONS, not options.quick)


if __name__ == "__main__":
    main()
