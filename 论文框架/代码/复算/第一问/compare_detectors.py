"""Compare anomaly scores at a comparable local rejection rate."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import ndimage


def load_model(path):
    spec = importlib.util.spec_from_file_location("q1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def robust_score(residual):
    deviation = abs(residual - np.nanmedian(residual, axis=0))
    scale = 1.4826 * np.nanmedian(deviation, axis=0)
    return deviation / np.maximum(scale, np.log(1.4) / 10)


def scores_for(model, raw):
    _, z = model.remove_common_level(raw)
    deviation, scale = model.detector_scores(z)
    temporal = deviation / np.maximum(scale, np.log(1.4) / 10)
    yield "temporal_mad", temporal
    yield "global_mad", robust_score(z)
    neighbors = np.pad(z, ((1, 1), (0, 0)), mode="edge")
    yield "second_difference", robust_score(z - (neighbors[2:] + neighbors[:-2]) / 2)
    padded = np.pad(z, ((0, 0), (2, 2)), mode="edge")
    offsets = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=1)
    nearby = np.nanmedian(offsets[:, :, [0, 1, 3, 4]], axis=-1)
    spectral = robust_score(z - nearby)
    yield "spectral_mad", spectral
    yield "two_axis_consensus", np.minimum(temporal, spectral)


def shape_mask(score, wavelength, threshold):
    labels, size = ndimage.label(score > threshold, structure=np.ones((3, 3), bool))
    keep = np.zeros(size + 1, bool)
    for i, (row, col) in enumerate(ndimage.find_objects(labels), 1):
        keep[i] = row.stop - row.start <= 2 and wavelength[col.stop - 1] - wavelength[col.start] <= 2
    return keep[labels]


def match_rejection_count(score, wavelength, desired):
    finite = score[np.isfinite(score)]
    attempts = []
    for scale in (1, 1.5, 2.2, 3.3, 5, 8, 13, 21):
        rank = min(round(desired * scale), len(finite) - 1)
        kth = len(finite) - rank - 1
        threshold = max(3, float(np.partition(finite, kth)[kth]))
        n = int(shape_mask(score, wavelength, threshold).sum())
        attempts.append((abs(n - desired), threshold, n))
    _, cut, n = min(attempts)
    return cut, n


def fixtures(raw, excluded, rng):
    placed = np.zeros(raw.shape, bool)
    known = {}
    injected = raw.copy()
    recipes = [
        ("up_2", 1, 1, 2.0, 160),
        ("up_4", 1, 1, 4.0, 160),
        ("down_2", 1, 1, .5, 160),
        ("down_4", 1, 1, .25, 160),
        ("small_cluster", 2, 3, 3.0, 60),
        ("persistent_line", 9, 1, 3.0, 50),
    ]
    for name, nr, nc, amplitude, count in recipes:
        mask = np.zeros(raw.shape, bool)
        matched = 0
        for _ in range(100 * count):
            i, j = rng.integers(4, raw.shape[0] - nr - 4), rng.integers(4, raw.shape[1] - nc - 4)
            region = np.s_[i:i + nr, j:j + nc]
            halo = np.s_[i - 3:i + nr + 3, j - 3:j + nc + 3]
            if placed[halo].any() or excluded[region].any() or (raw[region] * amplitude >= 65535).any():
                continue
            injected[region] *= amplitude
            mask[region] = True
            placed[halo] = True
            matched += 1
            if matched == count:
                break
        if matched != count:
            raise ValueError(f"Could not place {name} controls")
        known[name] = mask
    return injected, known


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = load_model(args.model)
    rng = np.random.default_rng(20261129)
    report = {}
    for path in sorted(args.data.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            wavelength, raw, old = d["wl"], d["raw"].astype(float), d["removed"]
            excluded = old | d["missing"] | d["saturated"]
        baseline = {}
        desired = int(old.sum())
        for name, score in scores_for(model, raw):
            if name == "temporal_mad":
                threshold = 10
                n = int(shape_mask(score, wavelength, threshold).sum())
                assert n == desired
            else:
                threshold, n = match_rejection_count(score, wavelength, desired)
            baseline[name] = {"threshold": threshold, "original_marked": n}
        injected, known = fixtures(raw, excluded, rng)
        for name, score in scores_for(model, injected):
            mask = shape_mask(score, wavelength, baseline[name]["threshold"])
            baseline[name]["counts"] = {
                key: [int(mask[loc].sum()), int(loc.sum())] for key, loc in known.items()
            }
        report[path.stem] = baseline
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(path.stem, flush=True)
    for name in baseline:
        studies = [heat[name] for heat in report.values()]
        values = np.sum([list(a["counts"].values()) for a in studies], axis=0)
        print(name, sum(a["original_marked"] for a in studies),
              (100 * values[:, 0] / values[:, 1]).round(2), flush=True)


if __name__ == "__main__":
    main()
