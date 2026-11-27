"""Test the combined detection and repair pipeline with labelled perturbations."""
import argparse
import json
from pathlib import Path

import numpy as np

from q1_reconstruct import (
    SATURATION, detector_scores, isolated_points, remove_common_level, repaired_grid,
)


def inject(raw, excluded, rng):
    corrupt = raw.copy()
    occupied = np.zeros(raw.shape, dtype=bool)
    truth = {}
    cases = (
        ("up_single", 1, 1, 3.0, 100),
        ("down_single", 1, 1, 1 / 3, 100),
        ("up_2x3", 2, 3, 3.0, 25),
        ("down_2x3", 2, 3, 1 / 3, 25),
    )
    for name, n_rows, n_cols, ratio, count in cases:
        mask = np.zeros_like(occupied)
        placed = 0
        for _ in range(100 * count):
            row = rng.integers(4, raw.shape[0] - n_rows - 4)
            col = rng.integers(4, raw.shape[1] - n_cols - 4)
            box = np.s_[row:row + n_rows, col:col + n_cols]
            halo = np.s_[row - 3:row + n_rows + 3, col - 3:col + n_cols + 3]
            if (occupied[halo].any() or excluded[box].any()
                    or (ratio * raw[box] >= SATURATION).any()):
                continue
            corrupt[box] *= ratio
            mask[box] = True
            occupied[box] = True
            placed += 1
            if placed == count:
                break
        if placed != count:
            raise ValueError(f"Only {placed} usable events for {name}")
        truth[name] = mask
    return corrupt, truth


def evaluate(data, out):
    report = {}
    for path in sorted(data.glob("*.npz")):
        with np.load(path, allow_pickle=False) as sample:
            raw, time, wavelength = sample["raw"].astype(float), sample["t"], sample["wl"]
            original_removed = sample["removed"]
            missing = sample["missing"]
            excluded = original_removed | missing | sample["saturated"] | (raw <= 0)
        rng = np.random.default_rng([27823, int(path.stem[2:])])
        corrupt, truth = inject(raw, excluded, rng)
        _, normalized = remove_common_level(corrupt)
        predicted, _ = isolated_points(wavelength, detector_scores(normalized))
        final = repaired_grid(time, corrupt, predicted | missing, neighbor_correction=True,
                              wavelength=wavelength)
        all_injected = np.logical_or.reduce(list(truth.values()))
        groups = {}
        for label, mask in truth.items():
            error = 100 * abs(final[mask] - raw[mask]) / raw[mask]
            groups[label] = {
                "injected": int(mask.sum()), "detected": int((predicted & mask).sum()),
                "within_10pct": int((error <= 10).sum()),
                "reconstruction_error_pct": np.percentile(error, [50, 90]).tolist(),
            }
        report[path.stem] = {
            "groups": groups,
            "new_flags_outside_injections": int((predicted & ~all_injected & ~original_removed).sum()),
        }
        print(path.stem, flush=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(args.data, args.out)
