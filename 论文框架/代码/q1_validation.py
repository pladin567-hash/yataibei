"""Independent spectral-band and block holdout diagnostics for B1."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import convolve1d

from q1_reconstruct import SATURATION, peak_band_channels, repaired_grid


def band_holdout(raw, available, wavelength, rng):
    eligible = available & peak_band_channels(wavelength)
    eligible[:4] = eligible[-4:] = False
    rows = np.flatnonzero(eligible.any(axis=1))
    rows = rng.choice(rows, size=min(350, len(rows)), replace=False)
    columns = [rng.choice(np.flatnonzero(eligible[i])) for i in rows]
    mask = np.zeros(raw.shape, dtype=bool)
    mask[rows, columns] = True
    return mask


def block_holdout(available, rng, width=7, n_blocks=30):
    mask = np.zeros_like(available)
    frames = rng.choice(np.arange(8, len(available) - 8, 9), size=n_blocks, replace=False)
    for frame in frames:
        for start in rng.integers(4, available.shape[1] - width - 4, size=60):
            if available[frame - 2:frame + 6, start:start + width].all():
                mask[frame:frame + 4, start:start + width] = True
                break
    return mask


def relative_error(estimate, truth):
    return 100 * np.abs(estimate - truth) / truth


def repair_holdout(time, wavelength, raw, removed, held):
    if not held.any():
        return {"points": 0, "methods": {}}
    targets = removed | held
    settings = (("temporal", False, None), ("wide", True, None), ("adaptive", True, wavelength))
    scores = {}
    for name, neighbor, coordinates in settings:
        recovered = repaired_grid(time, raw, targets, neighbor_correction=neighbor,
                                  wavelength=coordinates)
        scores[name] = np.percentile(
            relative_error(recovered[held], raw[held]), [50, 90]
        ).round(5).tolist()
    return {"points": int(held.sum()), "methods": scores}


def peak_holdout(raw, available, wavelength, rng):
    channels = np.flatnonzero(peak_band_channels(wavelength))
    channels = channels[(channels >= 3) & (channels < len(wavelength) - 3)]
    values = raw[:, channels]
    offsets = channels[:, None] + np.array([-2, -1, 1, 2])
    shoulders = np.median(raw[:, offsets], axis=2)
    prominent = (values >= raw[:, channels - 1]) & (values >= raw[:, channels + 1])
    prominent &= (values > 1.1 * shoulders) & available[:, channels]
    persists = convolve1d(prominent.astype(np.int8), np.ones(7, dtype=np.int8),
                         axis=0, mode="constant") >= 5
    intact = np.logical_and.reduce([available[:, channels + k] for k in range(-3, 4)])
    candidates = np.argwhere(prominent & persists & intact)
    held = np.zeros(raw.shape, dtype=bool)
    peaks = []
    for row, j in rng.permutation(candidates):
        col = channels[j]
        if row < 4 or row >= len(raw) - 4 or held[row - 3:row + 4, col - 6:col + 7].any():
            continue
        held[row, col] = True
        peaks.append((row, col))
    return held, np.asarray(peaks, dtype=int).reshape(-1, 2)


def peak_measurements(wavelength, intensities):
    peak = intensities.argmax(axis=1)
    centers = np.take_along_axis(wavelength, peak[:, None], axis=1)[:, 0]
    baseline = intensities[:, :1] + (intensities[:, -1:] - intensities[:, :1]) * (
        (wavelength - wavelength[:, :1]) / (wavelength[:, -1:] - wavelength[:, :1]))
    area = np.trapezoid(np.maximum(intensities - baseline, 0), wavelength, axis=1)
    return intensities.max(axis=1), centers, area


def peak_checks(time, wavelength, raw, removed, available, rng):
    held, peaks = peak_holdout(raw, available, wavelength, rng)
    if not len(peaks):
        return {"points": 0, "methods": {}}
    row, col = peaks.T
    columns = col[:, None] + np.arange(-3, 4)
    local_wavelength = wavelength[columns]
    height, center, area = peak_measurements(local_wavelength, raw[row[:, None], columns])
    methods = {}
    for name, coordinates in (("wide", None), ("adaptive", wavelength)):
        recovered = repaired_grid(time, raw, removed | held, neighbor_correction=True,
                                  wavelength=coordinates)
        pred_height, pred_center, pred_area = peak_measurements(
            local_wavelength, recovered[row[:, None], columns])
        nonzero_area = area > 0
        methods[name] = {
            "height_pct": np.percentile(relative_error(pred_height, height), [50, 90]).tolist(),
            "position_nm": np.percentile(abs(pred_center - center), [50, 90]).tolist(),
            "area_pct": np.percentile(relative_error(pred_area[nonzero_area], area[nonzero_area]),
                                      [50, 90]).tolist() if nonzero_area.any() else [],
        }
    return {"points": len(peaks), "area_points": int(nonzero_area.sum()), "methods": methods}


def evaluate(data, out):
    report = {}
    for path in sorted(data.glob("*.npz")):
        with np.load(path, allow_pickle=False) as source:
            time, wavelength = source["t"], source["wl"]
            raw = source["raw"].astype(float)
            removed = source["removed"] | source["missing"]
        available = ~removed & np.isfinite(raw) & (raw > 0) & (raw < SATURATION)
        seed = int(path.stem[2:])
        groups = {
            "bands": band_holdout(raw, available, wavelength, np.random.default_rng([7549, seed])),
            "block_4x7": block_holdout(available, np.random.default_rng([7787, seed])),
        }
        report[path.stem] = {
            name: repair_holdout(time, wavelength, raw, removed, held)
            for name, held in groups.items()
        }
        report[path.stem]["peaks"] = peak_checks(
            time, wavelength, raw, removed, available, np.random.default_rng([9617, seed]))
        print(path.stem, flush=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="directory containing the ten reconstruction NPZ files")
    parser.add_argument("out", type=Path, help="diagnostic JSON output")
    args = parser.parse_args()
    evaluate(args.data, args.out)
