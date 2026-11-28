"""Replay real anomaly shapes on good measured cells in the five validation heats."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, label

HEATS = ("6B03206", "6B03271", "6C02058", "6C02060", "6C02108")
BINS = ((18, 32), (33, 64), (65, None))


def place_masks(bad, available, rng):
    height, width = bad.shape
    groups, _ = label(bad)
    held = np.zeros(bad.shape, dtype=np.uint8)
    placed = [0] * len(BINS)
    shapes = find_objects(groups)
    for k in rng.permutation(len(shapes)):
        ts, ws = shapes[k]
        h, w = ts.stop - ts.start, ws.stop - ws.start
        for b, (low, high) in enumerate(BINS):
            if low <= w and (high is None or w <= high):
                break
        else:
            continue
        if not (h <= 8 and w <= 160 and 3 <= ws.start and ws.stop <= width - 3):
            continue
        if placed[b] == 12:
            continue
        ii, jj = np.where(groups[ts, ws] == k + 1)
        for start in rng.permutation(height - h + 1):
            rows, cols = start + ii, ws.start + jj
            if abs(start - ts.start) < 12:
                continue
            anchors = np.r_[ws.start - 3:ws.start, ws.stop:ws.stop + 3]
            if (available[rows, cols].all() and not held[rows, cols].any()
                    and available[start:start+h, anchors].all()
                    and not held[start:start+h, ws.start-3:ws.stop+3].any()):
                held[rows, cols] = b + 1
                placed[b] += 1
                break
    return held, placed


def run(data, target, model_path):
    flag_dir = Path(__file__).resolve().parent / "严格筛查与补值选型"
    sys.path.insert(0, str(flag_dir))
    from strict_study import estimates, import_model

    model = import_model(model_path)
    details = []
    errors = {b: {} for b in range(len(BINS))}
    for k, heat in enumerate(HEATS):
        (workbook,) = data.glob(f"*{heat}*.xlsb")
        t, w, raw = model.read_heat(workbook)
        raw = raw.astype(np.float32).astype(float)
        missing = ~np.isfinite(raw)
        saturated = raw >= model.SATURATION
        with np.load(flag_dir / f"{heat}_筛查标志.npz", allow_pickle=False) as info:
            bad = info["flags"] > 0
        unavailable = bad | missing | saturated | ~np.isfinite(raw)
        held, placed = place_masks(bad, ~unavailable & (raw > 0), np.random.default_rng(2601128+k))
        wanted = held > 0
        if wanted.any():
            estimates_here = estimates(model, t, w, raw, unavailable | wanted, wanted,
                                       {"ridge", "similar", "rank8", "wave_pchip"}, 2601128+k)
            truth = raw[wanted]
            tags = held[wanted]
            for j in range(len(BINS)):
                at = tags == j + 1
                for name, values in estimates_here.items():
                    errors[j].setdefault(name, []).append(100 * abs(values[at] / truth[at] - 1))
        details.append({"heat": heat, "blocks": placed,
                        "points": [int((held == j+1).sum()) for j in range(len(BINS))]})
        print(heat, placed, flush=True)

    result = []
    for b, bounds in enumerate(BINS):
        n = sum(item["points"][b] for item in details)
        methods = {}
        for name, chunks in errors[b].items():
            all_errors = np.concatenate(chunks)
            finite = np.isfinite(all_errors)
            baseline = np.concatenate(errors[b]["current_strict"])[finite]
            methods[name] = {"n": int(finite.sum()),
                             "median_p90": np.percentile(all_errors[finite], [50, 90]).tolist() if finite.any() else [],
                             "baseline_same_points": np.percentile(baseline, [50, 90]).tolist() if finite.any() else []}
        result.append({"bounds": bounds, "n": n, "methods": methods})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"heats": details, "groups": result}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path, help="directory of official XLSB workbooks")
    parser.add_argument("target", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    run(args.data.resolve(), args.target, args.model.resolve())
