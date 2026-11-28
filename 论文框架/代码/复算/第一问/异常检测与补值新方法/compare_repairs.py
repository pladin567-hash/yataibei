"""Predict masked spectra using cross-frame regression and similar spectral contexts."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "二次曲面补值对照"))
sys.path.insert(0, str(root / "三种函数交叉验证"))
from compare_quadratic import import_model, same_frame_fit
from compare_physics_rank import latent_rank


COLUMNS = ("current", "pchip", "rank8", "ridge", "analogue", "ridge_fallback",
           "analogue_fallback", "gap_pchip", "gap_ridge")


def regression_and_matches(relative, w, rows, cols):
    """Learn on unheld frames only. Use valid same-frame flanks as query features."""
    train_frames = np.ones(len(relative), bool)
    train_frames[np.unique(rows)] = False
    training = relative[train_frames]
    finite = np.isfinite(training)
    ridge = np.full(len(rows), np.nan)
    analogue = ridge.copy()
    gaps = np.full(len(rows), -1, dtype=int)
    donor_count = np.zeros(len(rows), dtype=int)
    for k, (row, col) in enumerate(zip(rows, cols)):
        visible = np.flatnonzero(np.isfinite(relative[row]))
        at = np.searchsorted(visible, col)
        if at == 0 or at == len(visible):
            continue
        gaps[k] = visible[at] - visible[at - 1] - 1
        left = visible[max(0, at - 6):at]
        right = visible[at:at + 6]
        left = left[w[col] - w[left] <= 12]
        right = right[w[right] - w[col] <= 12]
        if min(len(left), len(right)) < 3:
            continue
        features = np.concatenate((left, right))
        valid = finite[:, col] & finite[:, features].all(axis=1)
        donor_count[k] = valid.sum()
        if donor_count[k] < 70:
            continue
        anchor = training[np.ix_(valid, features)]
        y = training[valid, col]
        query = relative[row, features]
        feature_center = anchor.mean(axis=0)
        a = anchor - feature_center
        gram = a.T @ a
        penalty = max(1e-5, 0.04 * np.trace(gram) / len(features))
        gram.flat[::len(features) + 1] += penalty
        coef = np.linalg.solve(gram, a.T @ (y - y.mean()))
        ridge[k] = y.mean() + (query - feature_center) @ coef

        differences = query - anchor
        offsets = differences.mean(axis=1)
        distance = np.mean((differences - offsets[:, None])**2, axis=1) + 0.04 * offsets**2
        nearest = np.argpartition(distance, 8)[:9]
        analogue[k] = np.median(y[nearest] + offsets[nearest])
    return ridge, analogue, gaps, donor_count


def predict(model, t, w, raw, excluded, held, seed):
    assert not (excluded & held).any()
    hidden = excluded | held
    rows, cols = np.where(held)
    measured = np.where(hidden | (raw >= model.SATURATION), np.nan, raw)
    level, relative = model.remove_common_level(measured)
    assert np.isnan(relative[held]).all()
    logs = np.log1p(measured)
    current = model.repaired_grid(t, raw, hidden, neighbor_correction=True, wavelength=w)[held]
    pchip = same_frame_fit(w, logs, rows, cols)
    rank, _ = latent_rank(logs, rows, cols, seed)
    raw_ridge, raw_analogue, gap, donors = regression_and_matches(relative, w, rows, cols)

    def to_reading(log_value):
        return np.expm1(np.clip(log_value, 0, np.log1p(model.SATURATION)))

    ridge = to_reading(raw_ridge + level[rows])
    analogue = to_reading(raw_analogue + level[rows])
    pchip = np.minimum(pchip, model.SATURATION)
    ridge_fallback = np.where(np.isfinite(ridge), ridge, current)
    wide = gap >= 6
    return dict(current=current, pchip=pchip, rank8=to_reading(rank["rank8"]),
                ridge=ridge, analogue=analogue,
                ridge_fallback=ridge_fallback,
                analogue_fallback=np.where(np.isfinite(analogue), analogue, current),
                gap_pchip=np.where(wide & np.isfinite(pchip), pchip, current),
                gap_ridge=np.where(wide, ridge_fallback, current),
                gap_channels=gap, donors=donors)


def wide_blocks(available, unavailable, w, model, rng):
    held = np.zeros(available.shape, bool)
    w_centers = np.flatnonzero(model.peak_band_channels(w))
    placed = 0
    for row in rng.permutation(np.arange(12, len(held) - 12, 8)):
        columns = w_centers - 8 if placed % 2 == 0 else np.arange(5, len(w) - 22)
        for col in rng.permutation(columns):
            region = np.s_[row:row + 4, col:col + 17]
            if available[region].all() and not unavailable[region].any():
                held[region] = True
                placed += 1
                break
        if placed == 20:
            break
    assert held.sum() == 1360
    return held


def score(data):
    out = {}
    for method in COLUMNS:
        valid = np.isfinite(data[method])
        err = 100 * abs(data.loc[valid, method] / data.loc[valid, "truth"] - 1)
        comparable = 100 * abs(data.loc[valid, "current"] / data.loc[valid, "truth"] - 1)
        metrics = lambda x: np.percentile(x, [50, 90]).tolist()
        out[method] = dict(points=int(valid.sum()), error=metrics(err),
                           current_same_points=metrics(comparable),
                           under10_pct=float(100 * (err <= 10).mean()))
    return out


def evaluate(model, source, reference, output):
    ref = pd.read_csv(reference)
    pieces = []
    for file in sorted(source.glob("*.npz")):
        with np.load(file, allow_pickle=False) as d:
            raw, t, w = d["raw"].astype(float), d["t"], d["wl"]
            missing, saturated = d["missing"], d["saturated"]
        _, z = model.remove_common_level(raw)
        dev, mad = model.detector_scores(z)
        excluded = missing | (dev > np.maximum(model.THRESHOLD * mad, np.log(1.4)))
        reg = ref[ref.heat == file.stem]
        groups = []
        all_held = np.zeros(raw.shape, bool)
        for (case, fold), g in reg.groupby(["case", "fold"]):
            held = np.zeros(raw.shape, bool)
            i = g.frame.to_numpy(dtype=int) - 1
            j = np.searchsorted(w, g.wavelength_nm.to_numpy() - 1e-8)
            np.testing.assert_allclose(w[j], g.wavelength_nm, rtol=0, atol=1e-7)
            assert not all_held[i, j].any()
            np.testing.assert_array_equal(raw[i, j], g.raw_reading)
            held[i, j] = True
            all_held |= held
            groups.append((case, fold, held))
        rng = np.random.default_rng([89111127, int(file.stem[2:])])
        available = ~excluded & ~saturated & np.isfinite(raw) & (raw > 0)
        groups.append(("block_4x17", 9, wide_blocks(available, all_held, w, model, rng)))
        count = 0
        for case, fold, held in groups:
            assert not (held & ~available).any()
            predictions = predict(model, t, w, raw, excluded, held, 3103 + int(fold))
            i, j = np.where(held)
            result = pd.DataFrame(dict(heat=file.stem, case=case, frame=i + 1,
                                       time_s=t[i], wavelength_nm=w[j], truth=raw[held],
                                       **predictions))
            pieces.append(result)
            count += len(result)
        print(file.stem, count, flush=True)
    result = pd.concat(pieces, ignore_index=True)
    matched = result.merge(ref, on=["heat", "case", "frame", "wavelength_nm"])
    assert len(matched) == 28080 and len(result) == 41680
    assert not result.duplicated(["heat", "frame", "wavelength_nm"]).any()
    np.testing.assert_allclose(matched.current, matched.current_same_mask, rtol=0, atol=1e-7)
    np.testing.assert_allclose(matched.pchip, matched.same_frame_pchip, rtol=0, atol=1e-7)
    result.to_csv(output / "补值逐点验算.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    summary = {case: score(frame) for case, frame in result.groupby("case")}
    per_heat = {heat: {case: score(g) for case, g in f.groupby("case")}
                for heat, f in result.groupby("heat")}
    (output / "补值验算.json").write_text(json.dumps(dict(overall=summary, by_heat=per_heat), indent=2),
                                         encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(import_model(args.model), args.data, args.reference, args.output)
