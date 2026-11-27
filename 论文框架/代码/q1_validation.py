"""Independent spectral-band and block holdout diagnostics for B1."""
import argparse
import json
from pathlib import Path

import numpy as np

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
        print(path.stem, flush=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="directory containing the ten reconstruction NPZ files")
    parser.add_argument("out", type=Path, help="diagnostic JSON output")
    args = parser.parse_args()
    evaluate(args.data, args.out)
