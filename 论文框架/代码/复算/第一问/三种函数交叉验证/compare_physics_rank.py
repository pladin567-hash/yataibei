"""Test greybody and latent-spectrum baselines against the existing held-out predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


def planck_shapes(w, temperatures):
    nm_kelvin = 1.438776877e7
    u = nm_kelvin / (temperatures[:, None] * w)
    v = nm_kelvin / (750 * temperatures[:, None])
    return -5 * np.log(w[None, :] / 750) - np.log(np.expm1(u)) + np.log(np.expm1(v))


def fit_planck(log_observed, w):
    temperatures = np.arange(1000., 6501., 100.)
    continuum = (w >= 550) & (w <= 900) & ~((w >= 587) & (w <= 592)) & ~(
        (w >= 764) & (w <= 771))
    shape = planck_shapes(w, temperatures)
    sample = log_observed[:, continuum]
    good = np.isfinite(sample)
    n = good.sum(axis=1)
    if (n < 2).any():
        raise ValueError("Insufficient unmasked continuum anchors")
    y = np.where(good, sample, 0)
    sh = shape[:, continuum].T
    residual_sum = y.sum(axis=1)[:, None] - good.astype(float) @ sh
    loss = (y * y).sum(axis=1)[:, None] + good.astype(float) @ (sh ** 2) - 2 * y @ sh
    loss -= residual_sum ** 2 / n[:, None]
    winner = loss.argmin(axis=1)
    log_norm = residual_sum[np.arange(len(y)), winner] / n
    return shape[winner] + log_norm[:, None], temperatures[winner]


def pchip_residual(w, log_observed, continuum, row, col):
    estimates = np.full(len(row), np.nan)
    for r in np.unique(row):
        use = row == r
        good = np.isfinite(log_observed[r])
        residue = log_observed[r, good] - continuum[r, good]
        estimates[use] = continuum[r, col[use]] + PchipInterpolator(
            w[good], residue, extrapolate=False)(w[col[use]])
    return estimates


def latent_rank(log_observed, row, col, seed):
    """Fit a per-heat basis outside all validation frames, then infer row scores."""
    train = np.ones(len(log_observed), dtype=bool)
    train[np.unique(row)] = False
    logs = log_observed[train]
    center = np.nanmedian(logs, axis=1)
    train_relative = logs - center[:, None]
    wavelength_center = np.nanmedian(train_relative, axis=0)
    z = np.where(np.isfinite(train_relative), train_relative - wavelength_center, 0)
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(z @ rng.normal(size=(z.shape[1], 12)), mode="reduced")
    for _ in range(2):
        basis, _ = np.linalg.qr(z @ (z.T @ basis), mode="reduced")
    _, singular, right = np.linalg.svd(basis.T @ z, full_matrices=False)
    models = {}
    for size in (4, 8):
        estimate = np.empty(len(row))
        vectors = right[:size].T
        for r in np.unique(row):
            use = row == r
            visible = np.isfinite(log_observed[r])
            level = np.nanmedian(log_observed[r])
            observed = log_observed[r, visible] - level - wavelength_center[visible]
            coef, *_ = np.linalg.lstsq(vectors[visible], observed, rcond=None)
            estimate[use] = level + wavelength_center[col[use]] + vectors[col[use]] @ coef
        models[f"rank{size}"] = estimate
    return models, float(sum(singular[:4] ** 2) / np.sum(z ** 2))


def experiment(data, reference, out):
    predicted = []
    rank_energy = {}
    for path in sorted(data.glob("*.npz")):
        with np.load(path, allow_pickle=False) as d:
            raw = d["raw"].astype(float)
            w = d["wl"]
            eligible = ~(d["removed"] | d["missing"] | d["saturated"]) & (raw > 0)
        scores = reference[reference.heat == path.stem]
        regime = scores.group.map({"random5fold": "cv", "bands5fold": "cv"}).fillna(scores.group)
        for (case, fold), frame in scores.groupby([regime, "fold"], sort=False):
            ri = frame.frame.to_numpy(dtype=int) - 1
            ci = np.abs(w[:, None] - frame.wavelength_nm.to_numpy()).argmin(axis=0)
            assert np.allclose(w[ci], frame.wavelength_nm, rtol=0, atol=1e-7)
            mask = eligible.copy()
            mask[ri, ci] = False
            log_observed = np.log(np.where(mask, raw, np.nan))
            unique, row = np.unique(ri, return_inverse=True)
            log_band = log_observed[unique]
            continuum, t_fit = fit_planck(log_band, w)
            result = frame[["heat", "group", "fold", "frame", "time_s",
                            "wavelength_nm", "truth", "wave_pchip", "joint",
                            "time_linear", "time_level"]].copy()
            result["greybody"] = np.exp(continuum[row, ci])
            result["greybody_residual"] = np.exp(pchip_residual(w, log_band, continuum, row, ci))
            result["shape_temperature"] = t_fit[row]
            result["rank4"] = result["rank8"] = np.nan
            if case in ("cv", "block4x7"):
                low, energy = latent_rank(log_observed, ri, ci, 94731 + int(fold))
                for label, z in low.items():
                    result[label] = np.exp(z)
                rank_energy.setdefault(path.stem, {})[str(fold)] = energy
            # Compare the current frame brightness to an estimate from its two neighboring frames.
            log_level = np.nanmedian(log_observed, axis=1)
            left, right = np.maximum(0, ri - 1), np.minimum(len(raw) - 1, ri + 1)
            result["frame_jump"] = abs(log_level[ri] - (log_level[left] + log_level[right]) / 2)
            predicted.append(result)
        print(path.stem, "Planck folds, block holdouts and latent-rank validation", flush=True)
    frame = pd.concat(predicted, ignore_index=True)
    frame.to_csv(out / "同批物理与低秩预测.csv", index=False, encoding="utf-8-sig")
    return frame, rank_energy


def score(data, methods):
    score = {}
    sample = data.dropna(subset=methods)
    for name in methods:
        err = 100 * abs(sample[name] / sample.truth - 1)
        score[name] = [float(err.median()), float(err.quantile(.9))]
    return {"n": len(sample), "median_p90": score}


def report(frame, energy):
    visible = frame[frame.wavelength_nm.between(550, 900)]
    methods = ["wave_pchip", "joint", "greybody", "greybody_residual"]
    physical = {name: score(rows, methods) for name, rows in visible.groupby("group")}
    regular = frame[frame.group == "random5fold"]
    rank_methods = ["rank4", "rank8", "wave_pchip", "joint"]
    risk = {str(q): score(rows, ["time_linear", "time_level", "wave_pchip", "joint"])
            for q, rows in regular.groupby(pd.qcut(regular.frame_jump, 4), observed=True)}
    return {
        "physical_550_900_nm": physical,
        "rank_five_folds_all_nm": score(regular, rank_methods),
        "rank_five_folds_candidate_bands": score(frame[frame.group == "bands5fold"], rank_methods),
        "rank_block4x7": score(frame[frame.group == "block4x7"], rank_methods),
        "rank4_training_energy": energy,
        "time_jump_quartiles": risk,
        "temperature_grid_boundary_pct": float(100 * visible.shape_temperature.isin([1000, 6500]).mean()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reference = pd.read_csv(args.reference)
    frame, energy = experiment(args.data, reference, args.out)
    summary = report(frame, energy)
    (args.out / "物理与降维复算指标.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
