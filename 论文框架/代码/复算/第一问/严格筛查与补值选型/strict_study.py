"""Union of anomaly indications, blinded model selection, and full candidate replay."""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "异常检测与补值新方法"))
from compare_detection import peak_proxy, residuals
from compare_repairs import import_model, latent_rank, regression_and_matches, same_frame_fit
from compare_detectors import robust_score, scores_for
from compare_quadratic import global_fit, local_fit


FLAGS = ("time_mad", "wave_mad", "time_difference", "guided", "fitted_residual")
METHODS = ("current_strict", "time_linear", "time_pchip", "global_quadratic",
           "global_relative_quadratic", "local_quadratic", "local_relative_quadratic",
           "wave_pchip", "tail_linear", "rank8", "ridge", "similar")
GROUPS = ("single", "peak_single", "2x5", "4x7", "4x17", "wave_tail", "time_tail")


def thresholds(heat):
    older = json.loads((ROOT / "检测器等预算对照.json").read_text(encoding="utf-8"))
    newer = json.loads((ROOT / "异常检测与补值新方法/异常检测验算.json").read_text(encoding="utf-8"))
    return {k: v["threshold"] for k, v in older[heat].items()}, newer["per_heat"][heat]["guided"]["cut"]


def fitted_score(w, normalized, first_pass):
    """Predict each channel with a local quadratic that excludes it and its immediate neighbors."""
    offsets = np.array([-4, -3, -2, 2, 3, 4])
    index = np.arange(4, len(w) - 4)
    x = w[index[:, None] + offsets] - w[index, None]
    design = np.stack((np.ones_like(x), x, x*x), axis=-1)
    coeff = np.linalg.pinv(design)[:, 0, :]
    context = np.where(first_pass, np.nan, normalized)
    predicted = sum(context[:, index + off] * coeff[:, k]
                    for k, off in enumerate(offsets))
    delta = np.full_like(normalized, np.nan)
    delta[:, index] = normalized[:, index] - predicted
    return robust_score(delta)


def screen(model, heat, w, raw):
    older, guide = thresholds(heat)
    flags = np.zeros(raw.shape, np.uint8)
    for name, score in scores_for(model, raw):
        if name == "temporal_mad":
            flags[score > 10] |= 1
        elif name == "spectral_mad":
            flags[score > older[name]] |= 2
        elif name == "second_difference":
            flags[score > older[name]] |= 4
    for name, score in residuals(model, raw):
        if name == "guided":
            flags[score > guide] |= 8
            break
    _, norm = model.remove_common_level(raw)
    flags[fitted_score(w, norm, flags != 0) > 10] |= 16
    assert not np.any((flags != 0) & ((raw >= model.SATURATION) | ~np.isfinite(raw)))
    return flags


def choose_block(available, used, target, rng, shape, count):
    height, width = shape
    result = np.zeros_like(available)
    possibilities = np.arange(12, len(available) - 12, 8)
    placed = 0
    for row in rng.permutation(possibilities):
        choices = (target - width // 2 if placed % 2 == 0
                   else np.arange(6, available.shape[1] - width - 6))
        for col in rng.permutation(choices):
            a = np.s_[row:row+height, col:col+width]
            if available[a].all() and not used[a].any():
                result[a] = True
                placed += 1
                break
        if placed == count:
            break
    assert placed == count
    return result


def holdouts(model, wave, available, rng):
    used = np.zeros_like(available)
    peaks = model.peak_band_channels(wave)
    inner = available.copy()
    inner[:4] = inner[-4:] = inner[:, :5] = inner[:, -5:] = False
    for group, cols, count in (("single", ~peaks, 360), ("peak_single", peaks, 120)):
        chosen = rng.choice(np.flatnonzero(inner & cols[None, :]), size=count, replace=False)
        test = np.zeros_like(available)
        test.flat[chosen] = True
        used |= test
        yield group, test
    for name, shape, count in (("2x5", (2, 5), 18), ("4x7", (4, 7), 18),
                               ("4x17", (4, 17), 15)):
        test = choose_block(available, used, np.flatnonzero(peaks), rng, shape, count)
        used |= test
        yield name, test
    test = np.zeros_like(available)
    for cols in (slice(0, 3), slice(-3, None)):
        valid = np.flatnonzero((available[:, cols] & ~used[:, cols]).all(axis=1))
        selected = rng.choice(valid[(valid > 4) & (valid < len(available) - 5)], 24, replace=False)
        test[selected, cols] = True
    yield "wave_tail", test
    used |= test
    test = np.zeros_like(available)
    for rows in (slice(0, 2), slice(-2, None)):
        valid = np.flatnonzero((available[rows] & ~used[rows]).all(axis=0))
        selected = rng.choice(valid[(valid > 5) & (valid < available.shape[1] - 6)], 50, replace=False)
        test[rows, selected] = True
    yield "time_tail", test


def tail_fit(w, log_grid, rows, cols):
    prediction = np.full(len(rows), np.nan)
    for k, (i, j) in enumerate(zip(rows, cols)):
        available = np.flatnonzero(np.isfinite(log_grid[i]))
        if len(available) < 6 or available[0] < j < available[-1]:
            continue
        use = available[:8] if j < available[0] else available[-8:]
        if np.min(abs(w[use] - w[j])) > 3:
            continue
        x = w[use] - w[j]
        fit = np.linalg.lstsq(np.column_stack((np.ones(len(x)), x)), log_grid[i, use], rcond=None)[0]
        prediction[k] = np.expm1(fit[0])
    return prediction


def estimates(model, t, w, raw, hidden, target, selected, seed, current_values=None):
    points = np.where(target)
    rows, cols = points
    assert hidden[target].all()
    observed = np.where(hidden | (raw >= model.SATURATION), np.nan, raw)
    level, relative = model.remove_common_level(observed)
    logs = np.log1p(observed)
    assert not np.isfinite(logs[target]).any()

    def intensities(log_value):
        return np.expm1(np.clip(log_value, 0, np.log1p(model.SATURATION)))

    results = {}
    if current_values is None:
        current_values = model.repaired_grid(t, raw, hidden, neighbor_correction=True, wavelength=w)
    results["current_strict"] = current_values[target]
    for label, cubic in (("time_linear", False), ("time_pchip", True)):
        if label in selected:
            results[label] = model.repaired_grid(t, raw, hidden, cubic=cubic)[target]
    if "global_quadratic" in selected or "global_relative_quadratic" in selected:
        direct, shifted = global_fit(t, w, np.isfinite(observed), observed, relative, rows, cols)
        results.update(global_quadratic=direct, global_relative_quadratic=intensities(shifted + level[rows]))
    if "local_quadratic" in selected or "local_relative_quadratic" in selected:
        direct, shifted, _, _ = local_fit(t, w, observed, relative, rows, cols, 3, direct=True)
        results.update(local_quadratic=direct, local_relative_quadratic=intensities(shifted + level[rows]))
    if "wave_pchip" in selected:
        results["wave_pchip"] = same_frame_fit(w, logs, rows, cols)
    if "tail_linear" in selected:
        results["tail_linear"] = tail_fit(w, logs, rows, cols)
    if "rank8" in selected:
        rank, _ = latent_rank(logs, rows, cols, seed)
        results["rank8"] = intensities(rank["rank8"])
    if "ridge" in selected or "similar" in selected:
        ridge, similar, _, _ = regression_and_matches(relative, w, rows, cols)
        results.update(ridge=intensities(ridge + level[rows]), similar=intensities(similar + level[rows]))
    return results


def load(path):
    with np.load(path, allow_pickle=False) as d:
        return (d["t"], d["wl"], d["raw"].astype(float), d["removed"],
                d["missing"], d["saturated"], d["cleaned"])


def result_score(actual, estimate):
    error = 100 * abs(estimate / actual - 1)
    return [float(v) for v in np.percentile(error, [50, 90])]


def supported(values, cap):
    return np.isfinite(values) & (values >= 0) & (values <= cap)


def validation(model, data, out):
    frames = []
    audit = {}
    for heat_index, path in enumerate(sorted(data.glob("*.npz"))):
        heat = path.stem
        t, w, raw, old, missing, saturated, _ = load(path)
        flags = screen(model, heat, w, raw)
        assert not np.any(old & (flags == 0))
        np.savez_compressed(out / f"{heat}_筛查标志.npz", flags=flags)
        strict = (flags != 0) | missing
        peaks = peak_proxy(model, w, raw)
        audit[heat] = dict(original=int(raw.size), auto=int(old.sum()), union=int((flags != 0).sum()),
                           saturated=int(saturated.sum()), peak_proxy=int(peaks.sum()),
                           old_peak=int((peaks & old).sum()), union_peak=int((peaks & strict).sum()),
                           flags={k: int(((flags & (1 << i)) != 0).sum()) for i, k in enumerate(FLAGS)})
        rng = np.random.default_rng([56311127, int(heat[2:])])
        available = ~strict & ~saturated & (raw > 0)
        for group_index, (group, held) in enumerate(holdouts(model, w, available, rng)):
            assert (available[held]).all()
            old_output = model.repaired_grid(t, raw, old | missing | held,
                                             neighbor_correction=True, wavelength=w)[held]
            raw_results = estimates(model, t, w, raw, strict | held, held, METHODS, 3123 + group_index)
            row, col = np.where(held)
            f = pd.DataFrame(dict(heat=heat, partition="selection" if heat_index % 2 == 0 else "test",
                                  group=group, frame=row+1, time_s=t[row], wavelength_nm=w[col],
                                  truth=raw[held], existing=old_output))
            for method, values in raw_results.items():
                is_valid = supported(values, model.SATURATION)
                f[method] = np.where(is_valid, values, raw_results["current_strict"])
                f[f"{method}_native"] = is_valid
            frames.append(f)
        print(heat, "screened", audit[heat]["union"], "points", flush=True)
    result = pd.concat(frames, ignore_index=True)
    assert not result.duplicated(["heat", "frame", "wavelength_nm"]).any()
    scores = {}
    winners = {}
    for g in GROUPS:
        family = result[result.group == g]
        scores[g] = {}
        for kind in ("selection", "test"):
            part = family[family.partition == kind]
            scores[g][kind] = {"points": len(part), **{
                m: dict(error=result_score(part.truth, part[m]),
                        native=int(part[f"{m}_native"].sum()) if m in METHODS else len(part))
                for m in ("existing", *METHODS)}}
        winners[g] = min(METHODS, key=lambda m: scores[g]["selection"][m]["error"])
    result["selected"] = 0.0
    for group, method in winners.items():
        idx = result.group == group
        result.loc[idx, "selected"] = result.loc[idx, method]
    result.to_csv(out / "盲测逐点结果.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    summary = dict(audit=audit, scores=scores, winners=winners)
    (out / "盲测与筛查汇总.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Frozen winners:", winners, flush=True)
    return winners


def classify(model, w, usable, removed):
    rows, cols = np.where(removed)
    grid = np.arange(len(w), dtype=np.int32)[None, :]
    left = np.maximum.accumulate(np.where(usable, grid, -1), axis=1)[removed]
    right = np.minimum.accumulate(np.where(usable, grid, len(w))[:, ::-1], axis=1)[:, ::-1][removed]
    width = right - left - 1
    group = np.full(len(rows), "single", dtype="U12")
    group[model.peak_band_channels(w)[cols]] = "peak_single"
    group[(width >= 2) & (width <= 5)] = "2x5"
    group[(width >= 6) & (width <= 11)] = "4x7"
    group[width >= 12] = "4x17"
    group[(left < 0) | (right == len(w))] = "wave_tail"
    time_first = usable.argmax(axis=0)
    time_last = len(usable) - 1 - usable[::-1].argmax(axis=0)
    group[(rows < time_first[cols]) | (rows > time_last[cols])] = "time_tail"
    return group, width


def apply_to_candidates(model, data, out, winners):
    stats = {}
    file = out / "全量候选逐点对照.csv"
    with file.open("w", encoding="utf-8-sig", newline="") as target_file:
        for heat_index, path in enumerate(sorted(data.glob("*.npz"))):
            t, w, raw, old, missing, saturated, prior = load(path)
            with np.load(out / f"{path.stem}_筛查标志.npz", allow_pickle=False) as stored:
                flags = stored["flags"]
            removed = flags != 0
            strict = removed | missing
            usable = ~strict & ~saturated
            groups, width = classify(model, w, usable, removed)
            rows, cols = np.where(removed)
            strict_current = model.repaired_grid(t, raw, strict, neighbor_correction=True, wavelength=w)
            picked = {g: winners[g] for g in GROUPS}
            planned = np.array([picked[g] for g in groups], dtype="U25")
            actual = strict_current[removed].copy()
            used = np.full(len(rows), "current_strict", dtype="U25")
            for fold in range(4):
                part = rows % 4 == fold
                active = part & (planned != "current_strict")
                if not np.any(active):
                    continue
                chosen = np.zeros(raw.shape, bool)
                chosen[rows[active], cols[active]] = True
                predicted = estimates(model, t, w, raw, strict, chosen, set(planned[active]),
                                      7707 + fold, current_values=strict_current)
                active_ids = np.flatnonzero(active)
                for name in np.unique(planned[active]):
                    good = (planned[active] == name) & supported(predicted[name], model.SATURATION)
                    used[active_ids[good]] = name
                    actual[active_ids[good]] = predicted[name][good]
            frame = pd.DataFrame(dict(heat=path.stem, frame=rows+1, time_s=t[rows],
                                      wavelength_nm=w[cols], raw_reading=raw[removed],
                                      prior_output=prior[removed], prior_auto=old[removed],
                                      flag_bits=flags[removed], gap_channels=width, group=groups,
                                      planned=planned, method=used,
                                      current_under_strict=strict_current[removed], selected_fill=actual))
            frame.to_csv(target_file, index=False, header=heat_index == 0, float_format="%.6f")
            stats[path.stem] = dict(points=len(frame), applied_new=int((used != "current_strict").sum()),
                                    reverted=int((used != planned).sum()), wider_than_test=int((width > 17).sum()))
            print(path.stem, stats[path.stem], flush=True)
    (out / "全量回放汇总.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only-apply", action="store_true")
    cfg = parser.parse_args()
    model = import_model(cfg.model)
    cfg.out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        if cfg.only_apply:
            winners = json.loads((cfg.out / "盲测与筛查汇总.json").read_text(encoding="utf-8"))["winners"]
        else:
            winners = validation(model, cfg.data, cfg.out)
        apply_to_candidates(model, cfg.data, cfg.out, winners)
