"""Rebuild the B1 spectra from the ten official workbooks."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from python_calamine import CalamineWorkbook
from scipy import ndimage
from scipy.interpolate import PchipInterpolator, RectBivariateSpline

SATURATION = 65535
THRESHOLD = 10
TIME_WINDOW = 5
PEAK_BANDS = ((587, 592), (764, 771))
REPAIR_METHODS = {0: "observed", 1: "temporal", 2: "wide_neighbors",
                  3: "near_neighbors", 4: "endpoint"}


def peak_band_channels(wavelength):
    return np.logical_or.reduce([
        (lower <= wavelength) & (wavelength <= upper) for lower, upper in PEAK_BANDS
    ])


def read_heat(path):
    workbook = CalamineWorkbook.from_path(str(path))
    sheet = workbook.get_sheet_by_index(0).to_python()
    wavelength = np.asarray(sheet[0][1:-3], float)
    index = np.asarray([row[0] for row in sheet[1:]], float)
    if not (len(wavelength) == 2047 and np.all(np.diff(wavelength) > 0)
            and np.array_equal(index, np.arange(1, len(index) + 1))):
        raise ValueError(f"Unexpected wavelength or time grid: {path.name}")
    intensity = np.asarray([
        [value if isinstance(value, (int, float)) and value >= 0 else np.nan
         for value in row[1:-3]] for row in sheet[1:]
    ], float)
    return (index - 1) * 0.5, wavelength, intensity


def remove_common_level(intensity):
    usable = np.isfinite(intensity) & (intensity < SATURATION)
    log_reading = np.log1p(np.where(usable, intensity, np.nan))
    level = np.nanmedian(log_reading, axis=1)
    if not np.all(np.isfinite(level)):
        raise ValueError("A whole frame has no uncensored readings.")
    return level, log_reading - level[:, None]


def detector_scores(normalized, window=TIME_WINDOW):
    window_samples = np.lib.stride_tricks.sliding_window_view(
        np.pad(normalized, ((window // 2, window // 2), (0, 0)), mode="edge"),
        window, axis=0,
    )
    residual = normalized - np.nanmedian(window_samples, axis=2)
    center = np.nanmedian(residual, axis=0)
    deviation = np.abs(residual - center)
    scale = 1.4826 * np.nanmedian(deviation, axis=0)
    return deviation, scale


def isolated_points(wavelength, scores, threshold=THRESHOLD, review=None):
    deviation, scale = scores
    candidates = deviation > np.maximum(threshold * scale, np.log(1.4))
    labels, count = ndimage.label(candidates, structure=np.ones((3, 3), bool))
    is_local = np.zeros(count + 1, bool)
    for label, (rows, columns) in enumerate(ndimage.find_objects(labels), 1):
        width = wavelength[columns.stop - 1] - wavelength[columns.start]
        is_local[label] = rows.stop - rows.start <= 2 and width <= 2.0
        if review is not None and not is_local[label]:
            area = (rows, columns)
            component = labels[area] == label
            review.append((rows.start + 1, rows.stop, wavelength[columns.start],
                           wavelength[columns.stop - 1], int(component.sum()),
                           float(np.max(deviation[area][component]))))
    return is_local[labels], int(candidates.sum())


def fill_columns(time, values, targets, cubic, neighbor_correction, narrow_channels=None,
                 methods=None):
    filled = values.copy()
    for j in np.flatnonzero(targets.any(axis=0)):
        y, selected = values[:, j], targets[:, j]
        good = np.isfinite(y) & ~selected
        if good.sum() < 2:
            raise ValueError(f"Too few usable time anchors in channel {j + 1}")
        t, z = time[good], y[good]
        rows = np.flatnonzero(selected)
        query = np.clip(time[rows], t[0], t[-1])
        interior = (time[rows] > t[0]) & (time[rows] < t[-1])
        if methods is not None:
            methods[rows, j] = np.where(interior, 1, 4)
        filled[selected, j] = (
            PchipInterpolator(t, z)(query) if cubic else np.interp(query, t, z)
        )
        if neighbor_correction:
            inside = rows[interior]
            anchors = np.flatnonzero(good)
            pos = np.searchsorted(anchors, inside)
            left, right = anchors[pos - 1], anchors[pos]
            fraction = ((time[inside] - time[left]) / (time[right] - time[left]))[:, None]
            band = np.arange(max(0, j - 4), min(values.shape[1], j + 5))
            band = band[band != j]
            reference = (1 - fraction) * values[np.ix_(left, band)]
            reference += fraction * values[np.ix_(right, band)]
            residual = values[np.ix_(inside, band)] - reference
            supported = np.isfinite(residual).sum(axis=1) >= 3
            if supported.any():
                adjustment = np.nanmedian(residual[supported], axis=1)
                if methods is not None:
                    methods[inside[supported], j] = 2
                if narrow_channels is not None and narrow_channels[j]:
                    nearby = residual[supported][:, np.abs(band - j) <= 2]
                    enough = np.isfinite(nearby).sum(axis=1) >= 3
                    adjustment[enough] = np.nanmedian(nearby[enough], axis=1)
                    if methods is not None:
                        methods[inside[supported][enough], j] = 3
                filled[inside[supported], j] += adjustment
    return filled


def repaired_grid(time, intensity, targets, cubic=False, common_level=True,
                  neighbor_correction=False, wavelength=None, *, return_methods=False):
    observed = np.where(targets, np.nan, intensity)
    if common_level:
        level, normalized = remove_common_level(observed)
    else:
        level = np.zeros(len(time))
        normalized = np.log1p(np.where(observed < SATURATION, observed, np.nan))
    narrow = peak_band_channels(wavelength) if wavelength is not None else None
    methods = np.zeros(intensity.shape, dtype=np.uint8) if return_methods else None
    repaired = fill_columns(time, normalized, targets, cubic, neighbor_correction,
                            narrow, methods)
    output = intensity.copy()
    rows, columns = np.where(targets)
    output[rows, columns] = np.clip(
        np.expm1(repaired[rows, columns] + level[rows]), 0, SATURATION
    )
    return (output, methods) if return_methods else output


def log_spectrum_surface(time, wavelength, repaired):
    return RectBivariateSpline(
        time, wavelength, np.log1p(repaired), kx=1, ky=1, s=0
    )


def continuous_intensity(log_spline, time, wavelength):
    log_values = log_spline(time, wavelength)
    return np.expm1(np.clip(log_values, 0, np.log1p(SATURATION)))


def surface_audit(time, wavelength, cleaned, saturated):
    surface = log_spectrum_surface(time, wavelength, cleaned)
    log_grid = np.log1p(cleaned)
    midpoints = surface((time[1:] + time[:-1]) / 2,
                        (wavelength[1:] + wavelength[:-1]) / 2)
    corners = (log_grid[:-1, :-1], log_grid[:-1, 1:], log_grid[1:, :-1], log_grid[1:, 1:])
    tolerance = 1e-10
    outside = (midpoints < np.minimum.reduce(corners) - tolerance) | (
        midpoints > np.maximum.reduce(corners) + tolerance)
    censored = (saturated[:-1, :-1] | saturated[:-1, 1:] |
                saturated[1:, :-1] | saturated[1:, 1:])
    return {
        "knot_error": float(np.max(np.abs(surface(time, wavelength) - log_grid))),
        "midpoint_above_limit": int((midpoints > np.log1p(SATURATION) + tolerance).sum()),
        "midpoint_count": int(midpoints.size),
        "midpoint_envelope_violations": int(outside.sum()),
        "censored_surface_cells": int(censored.sum()),
    }, censored


def validation_masks(raw, removed, rng):
    usable = np.isfinite(raw) & (raw < SATURATION) & ~removed
    usable[:4] = usable[-4:] = False
    centers = np.zeros_like(usable)
    centers[4:-4] = np.logical_and.reduce(
        [usable[4 + offset:len(raw) - 4 + offset] for offset in range(-3, 5)]
    )
    # One target segment per sampled channel so neighbouring gaps do not merge.
    channels = rng.permutation(np.flatnonzero(centers.any(axis=0)))[:1200]
    rows = np.array([rng.choice(np.flatnonzero(centers[:, j])) for j in channels])
    isolated = np.zeros_like(usable)
    isolated[rows, channels] = True
    blocks = np.zeros_like(usable)
    for offset in (-1, 0, 1, 2):
        blocks[rows + offset, channels] = True
    return {"one": isolated, "four": blocks}


def validate(time, wavelength, raw, removed, rng):
    result = {}
    existing_gaps = removed | ~np.isfinite(raw)
    for label, held in validation_masks(raw, removed, rng).items():
        targets = existing_gaps | held
        methods = {}
        for name, cubic, common_level, neighbor_correction in (
            ("log_linear", False, False, False),
            ("log_pchip", True, False, False),
            ("common_linear", False, True, False),
            ("common_pchip", True, True, False),
            ("common_linear_neighbor", False, True, True),
            ("band_adaptive", False, True, True),
        ):
            bands = wavelength if name == "band_adaptive" else None
            rebuilt = repaired_grid(time, raw, targets, cubic, common_level,
                                    neighbor_correction, bands)
            error = 100 * np.abs(rebuilt[held] - raw[held]) / raw[held]
            methods[name] = np.round(np.percentile(error, [50, 90]), 4).tolist()
        result[label] = {"points": int(held.sum()), "methods": methods}

    # Put known impulses on the raw grid, then recompute the detector completely.
    good = np.isfinite(raw) & ~removed & (raw > 0) & (raw * 5 < SATURATION)
    good[:3] = good[-3:] = False
    eligible = np.argwhere(good)
    selected = eligible[rng.choice(len(eligible), size=600, replace=False)]
    row, col = selected.T
    result["injected"] = {}
    for multiple in (3, 5):
        sample = raw.copy()
        sample[row, col] *= multiple
        _, normalized = remove_common_level(sample)
        scores = detector_scores(normalized)
        result["injected"][str(multiple)] = {
            str(k): int(isolated_points(wavelength, scores, k)[0][row, col].sum())
            for k in (8, 10, 12)
        }
    return result


def gap_examples(time, wavelength, raw, cleaned, removed):
    changed = np.where(removed, np.abs(np.log1p(raw) - np.log1p(cleaned)), -1)
    top = np.argsort(changed.ravel())[-3:][::-1] if removed.sum() >= 3 else []
    return [
        [int(i) + 1, round(float(time[i]), 2), round(float(wavelength[j]), 3),
         float(raw[i, j]), round(float(cleaned[i, j]), 2)]
        for i, j in (np.unravel_index(k, raw.shape) for k in top)
    ]


def build_all(data, out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)
    reports = []
    files = sorted(data.glob("*.xlsb"))
    if len(files) != 10:
        raise ValueError(f"Expected ten workbooks in {data}, found {len(files)}")
    for path in files:
        heat = re.search(r"6[BC]\d{5}", path.name)[0]
        print(f"{heat}: reading {path.name}", flush=True)
        time, wavelength, raw = read_heat(path)
        level, normalized = remove_common_level(raw)
        scores = detector_scores(normalized)
        sensitivity = {}
        review = []
        for k in (8, 10, 12):
            points, candidates = isolated_points(wavelength, scores, k,
                                                  review if k == THRESHOLD else None)
            sensitivity[str(k)] = [candidates, int(points.sum())]
            if k == THRESHOLD:
                removed = points
        missing = ~np.isfinite(raw)
        saturated = raw >= SATURATION
        cleaned, methods = repaired_grid(time, raw, removed | missing, neighbor_correction=True,
                                         wavelength=wavelength, return_methods=True)
        retained = ~(removed | missing)
        assert np.array_equal(cleaned[retained], raw[retained])
        surface_summary, censored_cells = surface_audit(time, wavelength, cleaned, saturated)
        examples = gap_examples(time, wavelength, raw, cleaned, removed)
        report = {
            "heat": heat, "frames": len(time), "cells": raw.size,
            "min": float(np.nanmin(raw)), "max": float(np.nanmax(raw)),
            "wavelength": [float(wavelength[0]), float(wavelength[-1])],
            "missing": int(missing.sum()), "saturated": int(saturated.sum()),
            "max_frame_ratio": float(np.exp(np.max(np.abs(np.diff(level))))),
            "sensitivity": sensitivity, **surface_summary,
            "review_components": len(review),
            "review_pixels": sum(region[4] for region in review),
            "repaired_at_limit": int(((removed | missing) & (cleaned == SATURATION)).sum()),
            "repair_methods": {label: int((methods == code).sum())
                               for code, label in REPAIR_METHODS.items() if code},
            "examples": examples,
            "validation": validate(time, wavelength, raw, removed, rng),
        }
        np.savez_compressed(
            out / f"{heat}.npz", t=time, wl=wavelength, raw=raw.astype(np.float32),
            cleaned=cleaned, removed=removed, missing=missing, saturated=saturated,
            repair_method=methods, surface_censored=censored_cells,
        )
        with (out / f"{heat}_repaired.csv").open("w", encoding="utf-8-sig",
                                                 newline="") as target:
            writer = csv.writer(target)
            writer.writerow(["reason", "frame", "time_s", "wavelength_nm",
                             "raw", "repaired", "method"])
            for i, j in zip(*np.where(removed | missing)):
                writer.writerow(["missing" if missing[i, j] else "impulse", i + 1,
                                 time[i], wavelength[j], raw[i, j], cleaned[i, j],
                                 REPAIR_METHODS[methods[i, j]]])
        with (out / f"{heat}_review.csv").open("w", encoding="utf-8-sig",
                                                newline="") as target:
            writer = csv.writer(target)
            writer.writerow(["first_frame", "last_frame", "start_nm", "end_nm",
                             "candidate_pixels", "max_log_residual"])
            writer.writerows(review)
        reports.append(report)
        (out / "q1_results.json").write_text(json.dumps(reports, indent=2),
                                              encoding="utf-8")
        print(f"{heat}: {sensitivity['10'][1]} repaired, {saturated.sum()} censored",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="directory of 10 official XLSB files")
    parser.add_argument("out", type=Path, help="output directory for results")
    args = parser.parse_args()
    build_all(args.data, args.out)
