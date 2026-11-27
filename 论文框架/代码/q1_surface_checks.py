"""Separate time and wavelength resolution in the B1 surface holdout."""
import argparse
import json
from pathlib import Path

import numpy as np

from q1_reconstruct import peak_band_channels


def pair_prediction(left, right, weight):
    linear = (1 - weight) * left + weight * right
    logarithmic = np.expm1((1 - weight) * np.log1p(left) + weight * np.log1p(right))
    return linear, logarithmic


def score(truth, valid, band, raw_prediction, log_prediction):
    return {
        name: {"points": int(mask.sum()),
               "intensity_linear": np.percentile(100 * abs(raw_prediction[mask] / truth[mask] - 1),
                                                [50, 90]).tolist(),
               "log_linear": np.percentile(100 * abs(log_prediction[mask] / truth[mask] - 1),
                                          [50, 90]).tolist()}
        for name, mask in (("all", valid), ("bands", valid & band)) if mask.any()
    }


def directional_checks(raw, eligible, wavelength, phase):
    it = np.arange(phase, raw.shape[0], 2)
    iw = np.arange(phase, raw.shape[1], 2)
    rows, cols = it[:-1] + 1, iw[:-1] + 1
    wavelength_fraction = ((wavelength[cols] - wavelength[iw[:-1]]) /
                           (wavelength[iw[1:]] - wavelength[iw[:-1]]))
    band = peak_band_channels(wavelength)
    time_results = score(
        raw[rows], eligible[rows] & eligible[it[:-1]] & eligible[it[1:]], band,
        *pair_prediction(raw[it[:-1]], raw[it[1:]], 0.5),
    )
    wavelength_results = score(
        raw[:, cols], eligible[:, cols] & eligible[:, iw[:-1]] & eligible[:, iw[1:]],
        band[cols], *pair_prediction(raw[:, iw[:-1]], raw[:, iw[1:]], wavelength_fraction),
    )
    left, right = raw[np.ix_(it, iw[:-1])], raw[np.ix_(it, iw[1:])]
    p_raw, p_log = pair_prediction(left, right, wavelength_fraction)
    both_raw = (p_raw[1:] + p_raw[:-1]) / 2
    both_log = np.expm1((np.log1p(p_log[1:]) + np.log1p(p_log[:-1])) / 2)
    anchors = eligible[np.ix_(it, iw)]
    usable_both = (eligible[np.ix_(rows, cols)] & anchors[:-1, :-1] & anchors[1:, :-1]
                   & anchors[:-1, 1:] & anchors[1:, 1:])
    both_results = score(raw[np.ix_(rows, cols)], usable_both, band[cols], both_raw, both_log)
    return {"time": time_results, "wavelength": wavelength_results, "both": both_results}


def evaluate(data, out):
    report = {}
    for path in sorted(data.glob("*.npz")):
        with np.load(path, allow_pickle=False) as source:
            raw, wavelength = source["raw"].astype(float), source["wl"]
            eligible = ~(source["removed"] | source["missing"] | source["saturated"])
        eligible &= np.isfinite(raw) & (raw > 0)
        report[path.stem] = [directional_checks(raw, eligible, wavelength, phase)
                             for phase in (0, 1)]
        print(path.stem, flush=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(args.data, args.out)
