"""Compare anomaly detectors at similar raw-data rejection budgets."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_detectors import load_model, match_rejection_count, robust_score, shape_mask


def residuals(model, raw):
    _, z = model.remove_common_level(raw)
    deviation, scale = model.detector_scores(z)
    temporal = deviation / np.maximum(scale, np.log(1.4) / 10)
    yield "current", temporal

    padded = np.pad(z.astype(np.float32), ((2, 2), (0, 0)), mode="edge")
    n = len(z)
    adjacent = np.stack([padded[2 + i:2 + i + n] for i in (-2, -1, 1, 2)], axis=-1)
    change = z - np.nanmedian(adjacent, axis=-1)
    spectral = np.pad(change.astype(np.float32), ((0, 0), (5, 5)), constant_values=np.nan)
    width = z.shape[1]
    close = np.stack([spectral[:, 5 + j:5 + j + width]
                      for j in (-5, -4, -3, 3, 4, 5)], axis=-1)
    guided = robust_score(change - np.nanmedian(close, axis=-1))
    yield "guided", guided
    yield "guided_consensus", np.minimum(temporal, guided)


def peak_proxy(model, w, raw):
    usable = np.isfinite(raw) & (raw < model.SATURATION)
    x = np.where(usable, raw, np.nan)
    peaks = np.zeros(raw.shape, bool)
    center = x[:, 2:-2]
    immediate = np.maximum(x[:, 1:-3], x[:, 3:-1])
    flank = (x[:, :-4] + x[:, 4:]) / 2
    peaks[:, 2:-2] = (center >= immediate) & (center > 1.10 * flank)
    persistent = ndimage.convolve1d(peaks.astype(np.int16), np.ones(7, dtype=np.int16),
                                   axis=0, mode="constant") >= 5
    return peaks & persistent & model.peak_band_channels(w)[None, :]


def injection(raw, eligible, rng):
    output = raw.copy()
    occupied = np.zeros(raw.shape, bool)
    groups = {}
    rows = rng.choice(np.arange(12, len(raw) - 12, 10), 20, replace=False)
    broad = np.zeros(raw.shape, bool)
    broad[rows] = eligible[rows]
    occupied[rows] = True
    step = 0.52 + 0.10 * np.linspace(0, 1, raw.shape[1])
    # Simulate a coherent, one-frame brightness change with a small spectral tilt.
    output[rows] = np.where(raw[rows] < 65535, raw[rows] * step, raw[rows])
    groups["broad_dimming"] = broad
    cases = [("mild_high", 1, 1, 1.5, 120), ("mild_low", 1, 1, 1 / 1.5, 120),
             ("strong_high", 1, 1, 3, 120), ("strong_low", 1, 1, 1 / 3, 120),
             ("high_cluster", 2, 3, 2, 40), ("low_cluster", 2, 3, 0.5, 40),
             ("brief_smooth_peak", 2, 9,
              np.exp(0.8 * np.exp(-0.5 * (np.arange(-4, 5) / 1.45)**2)), 40)]
    for name, height, width, amp, count in cases:
        selected = np.zeros(raw.shape, bool)
        placed = 0
        for _ in range(100 * count):
            i = rng.integers(5, len(raw) - height - 5)
            j = rng.integers(5, raw.shape[1] - width - 5)
            region = np.s_[i:i + height, j:j + width]
            halo = np.s_[i - 4:i + height + 4, j - 7:j + width + 7]
            if occupied[halo].any() or not eligible[region].all():
                continue
            shifted = raw[region] * amp
            if (shifted >= 65535).any():
                continue
            output[region] = shifted
            selected[region] = True
            occupied[region] = True
            placed += 1
            if placed == count:
                break
        assert placed == count
        groups[name] = selected
    return output, groups


def evaluate(model, data, output):
    per_heat = {}
    for file in sorted(data.glob("*.npz")):
        with np.load(file, allow_pickle=False) as d:
            raw, w, t = d["raw"].astype(float), d["wl"], d["t"]
            old, missing, saturated = d["removed"], d["missing"], d["saturated"]
        peak = peak_proxy(model, w, raw)
        results = {}
        original_masks = {}
        for method, scores in residuals(model, raw):
            if method == "current":
                cut = 10
            else:
                cut, _ = match_rejection_count(scores, w, int(old.sum()))
            mask = shape_mask(scores, w, cut)
            if method == "current":
                np.testing.assert_array_equal(mask, old)
            original_masks[method] = mask
            results[method] = dict(cut=float(cut), raw_marks=int(mask.sum()),
                                   peak=[int(mask[peak].sum()), int(peak.sum())])
        rng = np.random.default_rng([77261127, int(file.stem[2:])])
        corrupted, groups = injection(raw, ~(old | missing | saturated | peak) & (raw > 0), rng)
        assert not np.any(np.logical_and.reduce((groups["mild_high"], groups["mild_low"])))
        measurements = {}
        for method, scores in residuals(model, corrupted):
            cut = results[method]["cut"]
            detected = shape_mask(scores, w, cut)
            rebuilt = model.repaired_grid(t, corrupted, detected | missing,
                                          neighbor_correction=True, wavelength=w)
            count = {}
            recovery = {}
            for label, selection in groups.items():
                correct = np.abs(rebuilt[selection] / raw[selection] - 1) <= 0.10
                count[label] = [int(detected[selection].sum()), int(selection.sum())]
                if label not in ("brief_smooth_peak", "broad_dimming"):
                    recovery[label] = [int(correct.sum()), int(selection.sum())]
                if label == "broad_dimming":
                    first_mark = detected & ~original_masks[method]
                    count["broad_new_flags"] = [int(first_mark[selection].sum()), int(selection.sum())]
            results[method].update(count=count, recovery=recovery)
            measurements[method] = int(detected.sum())
        per_heat[file.stem] = results
        print(file.stem, measurements, flush=True)
    names = next(iter(per_heat.values())).keys()
    totals = {}
    for name in names:
        heats = [d[name] for d in per_heat.values()]
        totals[name] = dict(raw_marks=sum(d["raw_marks"] for d in heats),
                            peak=np.sum([d["peak"] for d in heats], axis=0).tolist())
        for group in ("count", "recovery"):
            totals[name][group] = {k: np.sum([d[group][k] for d in heats], axis=0).tolist()
                                  for k in heats[0][group]}
    assert totals["current"]["raw_marks"] == 20212
    output.write_text(json.dumps(dict(total=totals, per_heat=per_heat), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(load_model(args.model), args.data, args.output)
