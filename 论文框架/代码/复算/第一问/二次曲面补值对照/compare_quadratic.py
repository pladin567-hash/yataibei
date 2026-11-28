"""Compare quadratic estimates with the current B1 repair on identical observation masks."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


POWERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
WINDOWS = (1.5, 3.0, 5.0)
METHODS = ("current_same_mask", "global_raw", "global_relative",
           "local_raw", "local_relative_small", "local_relative",
           "local_relative_large", "same_frame_pchip")


def import_model(path):
    spec = importlib.util.spec_from_file_location("q1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quadratic_design(x, y):
    return np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))


def global_fit(t, w, usable, raw, relative, rows, cols):
    """Accumulate the six-term least-squares equations using the regular time/wave grid."""
    x = 2 * (t - t[0]) / (t[-1] - t[0]) - 1
    y = 2 * (w - w[0]) / (w[-1] - w[0]) - 1
    wave_powers = y[:, None] ** np.arange(5)
    time_powers = x[:, None] ** np.arange(5)
    moments = time_powers.T @ (usable @ wave_powers)
    gram = np.array([[moments[a + c, b + d] for c, d in POWERS] for a, b in POWERS])
    assert np.linalg.cond(gram) < 1e4
    outputs = []
    for value in (raw, relative):
        rhs_moments = time_powers[:, :3].T @ (np.where(usable, value, 0) @ wave_powers[:, :3])
        rhs = np.array([rhs_moments[a, b] for a, b in POWERS])
        coefficients = np.linalg.solve(gram, rhs)
        outputs.append(quadratic_design(x[rows], y[cols]) @ coefficients)
    return outputs


def local_fit(t, w, raw, relative, rows, cols, half_width, direct=False):
    """Return the intercept from a centered and distance-weighted local quadratic."""
    raw_fit = np.full(len(rows), np.nan)
    relative_fit = raw_fit.copy()
    support = np.zeros(len(rows), int)
    same_frame = support.copy()
    t_centers, w_centers = t[rows], w[cols]
    r0 = np.searchsorted(t, t_centers - half_width)
    r1 = np.searchsorted(t, t_centers + half_width, side="right")
    c0 = np.searchsorted(w, w_centers - half_width)
    c1 = np.searchsorted(w, w_centers + half_width, side="right")
    for k in range(len(rows)):
        window = np.s_[r0[k]:r1[k], c0[k]:c1[k]]
        rel_window = relative[window]
        i, j = np.where(np.isfinite(rel_window))
        support[k] = len(i)
        same_frame[k] = np.count_nonzero(i + r0[k] == rows[k])
        if len(i) < 12:
            continue
        x = (t[i + r0[k]] - t_centers[k]) / half_width
        y = (w[j + c0[k]] - w_centers[k]) / half_width
        weights_root = np.exp(-(x*x + y*y))
        design = quadratic_design(x, y) * weights_root[:, None]
        response = rel_window[i, j]
        if direct:
            response = np.column_stack((response, raw[window][i, j]))
            weights_root = weights_root[:, None]
        coef, _, rank, _ = np.linalg.lstsq(design, response * weights_root, rcond=1e-8)
        if rank != len(POWERS):
            continue
        if direct:
            relative_fit[k], raw_fit[k] = coef[0]
        else:
            relative_fit[k] = coef[0]
    return raw_fit, relative_fit, support, same_frame


def same_frame_fit(wave, observed, rows, cols):
    result = np.full(len(rows), np.nan)
    for row in np.unique(rows):
        targets = rows == row
        valid = np.isfinite(observed[row])
        if valid.sum() >= 2:
            pchip = PchipInterpolator(wave[valid], observed[row, valid], extrapolate=False)
            result[targets] = pchip(wave[cols[targets]])
    return np.expm1(result)


def predict(model, t, w, raw, excluded, selected):
    assert np.all(excluded[selected])
    rows, cols = np.where(selected)
    observed = np.where(excluded | (raw >= model.SATURATION), np.nan, raw)
    usable = np.isfinite(observed)
    assert not usable[selected].any()
    level, relative = model.remove_common_level(observed)
    assert not np.isfinite(relative[selected]).any()
    g_raw, g_rel = global_fit(t, w, usable, observed, relative, rows, cols)
    restored = model.repaired_grid(t, raw, excluded, neighbor_correction=True, wavelength=w)
    previous, following = np.maximum(rows - 1, 0), np.minimum(rows + 1, len(t) - 1)
    outputs = {
        "global_raw": g_raw,
        "global_relative": np.expm1(g_rel + level[rows]),
        "current_same_mask": restored[selected],
        "same_frame_pchip": same_frame_fit(w, np.log1p(observed), rows, cols),
        "frame_level_log": level[rows],
        "frame_jump_log": np.abs(level[rows] - (level[previous] + level[following]) / 2),
    }
    for width, suffix in zip(WINDOWS, ("_small", "", "_large")):
        is_main = width == 3
        local_raw, local_rel, count, count_frame = local_fit(
            t, w, observed, relative, rows, cols, width, direct=is_main
        )
        outputs[f"local_relative{suffix}"] = np.expm1(local_rel + level[rows])
        outputs[f"local_points{suffix}"] = count
        if is_main:
            outputs.update(local_raw=local_raw, local_same_frame_points=count_frame)
    outputs["global_points"] = int(usable.sum())
    return outputs


def holdouts(model, available, wave, rng):
    """Disjoint random holdouts and two block sizes, selected without seeing intensity values."""
    eligible = available.copy()
    eligible[[0, 1, -2, -1]] = False
    eligible[:, [0, 1, -2, -1]] = False
    selected_all = np.zeros_like(available)
    band = model.peak_band_channels(wave)
    for case, channels, count in (("random", ~band, 1200), ("peak_band", band, 240)):
        keys = np.flatnonzero(eligible & channels[None, :])
        chosen = rng.choice(keys, size=count, replace=False)
        for group in np.array_split(chosen, 3):
            selected = np.zeros_like(available)
            selected.flat[group] = True
            selected_all |= selected
            yield case, selected
    for height, width in ((2, 5), (4, 7)):
        selected = np.zeros_like(available)
        choices = rng.permutation(np.arange(12, len(available) - 12, 8))
        placed = 0
        for row in choices:
            candidates = np.arange(5, len(wave) - width - 5)
            if placed % 2 == 0:
                candidates = np.flatnonzero(band) - width // 2
            for col in rng.permutation(candidates):
                region = np.s_[row:row + height, col:col + width]
                if eligible[region].all() and not selected_all[region].any():
                    selected[region] = True
                    placed += 1
                    break
            if placed == 36:
                break
        assert selected.sum() == 36 * height * width
        selected_all |= selected
        yield f"block_{height}x{width}", selected


def to_frame(heat, t, w, raw, selected, prediction):
    i, j = np.where(selected)
    return pd.DataFrame(dict(heat=heat, frame=i + 1, time_s=t[i], wavelength_nm=w[j],
                             raw_reading=raw[selected], **prediction))


def metrics(frame):
    result = []
    for name in METHODS:
        v = frame[name].to_numpy()
        finite = np.isfinite(v)
        truth = frame.raw_reading.to_numpy()
        error = abs(v[finite] - truth[finite])
        percent = 100 * error / truth[finite]
        result.append(dict(method=name, count=int(finite.sum()), negative=int((v < 0).sum()),
                           over_range=int((v > 65535).sum()), mae=float(error.mean()),
                           median_pct=float(np.median(percent)),
                           p90_pct=float(np.quantile(percent, 0.9))))
    return result


def verify_kernels():
    t = np.linspace(0, 18, 19)
    w = np.linspace(0, 25, 26)
    x, y = np.meshgrid(t, w, indexing="ij")
    surface = (1 + 2*x + 3*y + 0.1*x*x - 0.05*y*y + 0.2*x*y)
    selected = (x == 7) & (y == 10)
    rows, cols = np.where(selected)
    observed = np.where(selected, np.nan, surface)
    global_value, _ = global_fit(t, w, ~selected, observed, observed, rows, cols)
    local_value, _, _, _ = local_fit(t, w, observed, observed, rows, cols, 3, direct=True)
    assert np.allclose(global_value, surface[selected], atol=1e-8, rtol=0)
    assert np.allclose(local_value, surface[selected], atol=1e-8, rtol=0)


def evaluate(model, data, out):
    verify_kernels()
    out.mkdir(parents=True, exist_ok=True)
    actual_parts = []
    validation_parts = []
    totals = []
    for path in sorted(data.glob("*.npz")):
        with np.load(path, allow_pickle=False) as report:
            raw = report["raw"].astype(float)
            t, w = report["t"], report["wl"]
            automatic = report["removed"]
            missing = report["missing"]
            saturated = report["saturated"]
            previous = report["cleaned"]
        assert np.array_equal(saturated, raw >= model.SATURATION)
        _, normalized = model.remove_common_level(raw)
        deviation, scale = model.detector_scores(normalized)
        candidates = deviation > np.maximum(model.THRESHOLD * scale, np.log(1.4))
        recalculated, n = model.isolated_points(w, (deviation, scale))
        assert np.array_equal(automatic, recalculated) and n == int(candidates.sum())
        assert not np.any(candidates & saturated)
        excluded = candidates | missing
        available = np.isfinite(raw) & ~excluded & ~saturated & (raw > 0)

        original = model.repaired_grid(t, raw, automatic | missing,
                                       neighbor_correction=True, wavelength=w)
        assert np.allclose(original[automatic], previous[automatic], atol=1e-8, rtol=0)
        estimates = predict(model, t, w, raw, excluded, candidates)
        actual = to_frame(path.stem, t, w, raw, candidates, estimates)
        actual["category"] = np.where(automatic[candidates], "auto", "review")
        actual["current_actual_repair"] = np.where(automatic[candidates], previous[candidates], np.nan)
        actual_parts.append(actual)

        rng = np.random.default_rng([20261127, int(path.stem[2:])])
        for fold, (case, held) in enumerate(holdouts(model, available, w, rng), 1):
            assert not (held & (candidates | saturated | missing)).any()
            result = predict(model, t, w, raw, excluded | held, held)
            frame = to_frame(path.stem, t, w, raw, held, result)
            frame["case"] = case
            frame["fold"] = fold
            validation_parts.append(frame)
        totals.append(dict(heat=path.stem, observed_cells=raw.size, auto=int(automatic.sum()),
                           review=n - int(automatic.sum()), saturated=int(saturated.sum())))
        print(path.stem, n, "candidates and 2808 held raw readings checked", flush=True)

    actual = pd.concat(actual_parts, ignore_index=True)
    validation = pd.concat(validation_parts, ignore_index=True)
    assert len(totals) == 10
    assert len(actual) == 111885
    assert actual.current_actual_repair.notna().sum() == 20212
    assert len(validation) == 28080
    key = ["heat", "frame", "wavelength_nm"]
    assert not actual.duplicated(key).any() and not validation.duplicated(key).any()
    assert validation.merge(actual[key], on=key).empty
    actual.to_csv(out / "候选点逐点补值对照.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    validation.to_csv(out / "留出实测逐点误差.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    by_case = {name: metrics(frame) for name, frame in validation.groupby("case")}
    high_jump = validation[(validation.case == "random") & (validation.frame_jump_log >= 0.355)]
    by_case["random_high_jump"] = metrics(high_jump)
    coverage = {name: dict(count=int(np.isfinite(actual[name]).sum()),
                           negative=int((actual[name] < 0).sum()),
                           over_range=int((actual[name] > 65535).sum()))
                for name in METHODS}
    summary = dict(per_heat=totals, validation=by_case, candidate_predictions=coverage,
                   main_local_support=np.quantile(actual.local_points, [0, 0.1, 0.5, 0.9, 1]).tolist(),
                   main_same_frame_support=np.quantile(actual.local_same_frame_points,
                                                       [0, 0.1, 0.5, 0.9, 1]).tolist())
    (out / "统计汇总.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(import_model(args.model), args.data, args.out)
