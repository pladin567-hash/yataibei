"""Rebuild the ten oxygen/gas series and the two clock and unit scenarios."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from python_calamine import CalamineWorkbook
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.stats import spearmanr

BLUE, GREEN, GRAY = "#4276a0", "#268377", "#7c6790"


def read_workbook(path):
    with CalamineWorkbook.from_path(path) as book:
        rows = book.get_sheet_by_index(0).to_python()
    data = np.asarray([row[-3:] for row in rows[1:] if row[-3] != ""], dtype=float)
    assert data.shape[1] == 3 and np.isfinite(data).all()
    assert np.all(data >= 0) and np.all(np.diff(data[:, 0]) >= 0)
    return data


def events(values):
    return np.r_[0, np.flatnonzero(np.diff(values) != 0) + 1]


def gas_events(values):
    starts = events(values)
    y = values[starts]
    close = np.abs(y[:-2] - y[2:])
    innovation = y[1:-1] - (y[:-2] + y[2:]) / 2
    jumps = np.abs(np.diff(y))
    sigma = 1.4826 * np.median(np.abs(jumps - np.median(jumps)))
    bound = max(1.5, 8 * sigma)
    length = np.diff(np.r_[starts, len(values)])
    rejected = ((length[1:-1] <= 2) & (abs(innovation) > bound)
                & (close < np.minimum(bound / 2, abs(innovation) / 4)))
    kept = np.ones(len(starts), dtype=bool)
    kept[1:-1] = ~rejected
    return starts[kept], int(rejected.sum())


def smooth_signal(t, values, indices, *, cubic):
    knots = np.unique(np.r_[indices, len(t) - 1])
    model = (PchipInterpolator(t[knots], values[knots], extrapolate=False)
             if cubic else lambda time: np.interp(time, t[knots], values[knots]))
    withheld = np.arange(5, len(knots)-3, 7)
    keep = np.ones(len(knots), dtype=bool)
    keep[withheld] = False
    tx, yx = t[knots[keep]], values[knots[keep]]
    test = t[knots[withheld]]
    truth = values[knots[withheld]]
    linear = abs(np.interp(test, tx, yx) - truth)
    pchip = abs(PchipInterpolator(tx, yx)(test) - truth)
    return model, (linear, pchip)


def cumulative(q, grid):
    return cumulative_trapezoid(q, grid, initial=0)


def response(signal, grid, portion):
    sample = grid <= portion * grid[-1]
    s, g = signal[sample], grid[sample]
    baseline = np.median(s[g <= 10])
    amplitude = np.percentile(s, 95) - baseline
    if amplitude <= 0.5:
        return None
    onset = np.maximum.accumulate(np.clip((s - baseline) / amplitude, 0, 1))
    return float(np.trapezoid(1 - onset, g))


def analyze(data, dt, window=10):
    t = np.arange(len(data)) * dt
    grid = np.linspace(0, t[-1], 2 * (len(t)-1) + 1)
    volume, co2, co = data.T
    a = np.maximum(grid - window / 2, 0)
    b = np.minimum(grid + window / 2, t[-1])
    model, vol_cv = smooth_signal(t, volume, events(volume), cubic=True)
    flow = (model(b) - model(a)) / (b - a)
    v = model(grid) - volume[0]
    v_gap = np.diff(v)
    assert np.all(v_gap >= -1e-9) and np.all(flow >= -1e-9)
    flow = np.maximum(flow, 0)
    gases, cv, spikes = [], [vol_cv], []
    for gas in (co2, co):
        kept, removed = gas_events(gas)
        gm, tests = smooth_signal(t, gas, kept, cubic=False)
        gases.append(gm(grid))
        spikes.append(removed)
        cv.append(tests)
    g2, g1 = gases
    e2, e1 = (cumulative(gas, grid) for gas in gases)
    x2, x1 = g2 / 100, g1 / 100
    use = (x2 + x1 >= .10) & (grid >= 0.05 * t[-1]) & (grid <= 0.9 * t[-1])
    gas_flow = np.divide(2 * flow, 2 * x2 + x1, out=np.zeros_like(flow), where=use)
    q2b, q1b = gas_flow * x2, gas_flow * x1
    covered = use[1:] & use[:-1]
    def scenario_volume(q):
        return np.r_[0, np.cumsum(np.diff(grid) * ((q[:-1] + q[1:]) / 2) * covered)]
    b2, b1 = scenario_volume(q2b), scenario_volume(q1b)
    oxygen_comparison = scenario_volume(flow)[-1]
    if oxygen_comparison:
        assert np.isclose(2*b2[-1]+b1[-1], 2*oxygen_comparison)
    main = (grid >= 0.2*t[-1]) & (grid <= 0.8*t[-1])
    F = float(np.trapezoid(flow[main], grid[main]) / (grid[main][-1] - grid[main][0]))
    stages = (0.50, 0.60, 0.70)
    delays, moments = [], []
    traces = [median_filter(s, size=int(round(2 / (dt/2)))//2*2 + 1, mode="nearest")
              for s in (flow, g2, g1)]
    for fraction in stages:
        u, r2, r1 = [response(s, grid, fraction) for s in traces]
        delays.append([r - u if r is not None and u is not None else None for r in (r2, r1)])
        moments.append([u, r2, r1])
    assert np.isclose(v[-1], volume[-1] - volume[0])
    assert np.all(np.diff(e2) >= 0) and np.all(np.diff(e1) >= 0)
    boundaries = np.r_[0, grid[np.searchsorted(v, v[-1]*np.array([.25, .5, .75]))], grid[-1]]
    phase_rates = [(np.diff(np.interp(boundaries, grid, e))/np.diff(boundaries)).tolist()
                   for e in (e2,e1)]
    summary = dict(dt=dt, duration=float(t[-1]), F=F, V=float(v[-1]),
                   gas_volume=[float(e2[-1]), float(e1[-1])],
                   restricted_volume=[float(b2[-1]), float(b1[-1])],
                   oxygen_mismatch=float((2*e2[-1]+e1[-1])/(2*v[-1])),
                   coverage=float(np.diff(grid)[covered].sum()/t[-1]),
                   spikes=spikes, delay=delays, moment=moments, phase_rates=phase_rates,
                   spearman=[float(spearmanr(v, other).statistic) for other in (g2,g1,e2,e1)])
    return summary, (grid, flow, v, g2, g1, e2, e1, b2, b1, use), cv


def plot_heat(heat, curves, target):
    grid, flow, v, g2, g1, e2, e1, _, _, _ = curves
    fig, axes = plt.subplots(2, 3, figsize=(9.8, 3.48), constrained_layout=True)
    series = (flow, v, g2, g1, e2, e1)
    labels = (r"$F$ (m$^3$/s)", r"$V$ (m$^3$)", r"$g_{\mathrm{CO_2}}$ (raw scale)",
              r"$g_{\mathrm{CO}}$ (raw scale)", r"$E_{\mathrm{CO_2}}^A$ (m$^3$)",
              r"$E_{\mathrm{CO}}^A$ (m$^3$)")
    for i, (ax, y, title) in enumerate(zip(axes.flat, series, labels)):
        ax.plot(grid, y, color=(BLUE, GREEN, GRAY)[i%3], linewidth=1.2)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlim(grid[0], grid[-1])
        if i >= 3:
            ax.set_xlabel("Time (s)", loc="right", fontsize=8)
        ax.grid(axis="y", linewidth=.45, alpha=.34)
        ax.tick_params(labelsize=7, length=2, color="#7a8390")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#8c98a5")
    fig.savefig(target / f"q2-{heat}.pdf")
    plt.close(fig)


def plot_delay(records, target):
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.75), constrained_layout=True, sharex=True)
    for j, (ax, gas, color) in enumerate(zip(axes, (r"$\mathrm{CO_2}$", r"$\mathrm{CO}$"), (BLUE, GREEN))):
        for rec in records:
            a = rec["nominal"]
            ax.scatter(a["F"], a["delay"][1][j], s=17, c=color)
            if "alternative" in rec:
                b = rec["alternative"]
                ax.plot([a["F"], b["F"]], [a["delay"][1][j], b["delay"][1][j]],
                        "--", lw=.75, color="#9098a3")
                ax.scatter(b["F"], b["delay"][1][j], s=28, facecolors="white", edgecolors=color, zorder=3)
        ax.set_title(gas, loc="left", fontsize=11)
        ax.set_xlabel(r"Main-stage oxygen flow (m$^3$/s)", fontsize=8)
        ax.axhline(0, color="#8c98a5", lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=.4, alpha=.30)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Equivalent onset difference (s)", fontsize=8)
    fig.savefig(target / "q2-delay.pdf")
    plt.close(fig)


def run(data_path, target):
    figures = target / "figures"
    folder = target / "复算"
    figures.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    records, cvs = [], []
    for path in sorted(data_path.glob("*.xlsb")):
        heat = re.search(r"6[BC]\d{5}", path.name).group()
        raw = read_workbook(path)
        nominal, curves, tests = analyze(raw, .5)
        steps = np.diff(raw[:, 0])
        q = float(np.median(steps[steps > 0]))
        record = dict(heat=heat, n=len(raw), positive_step=q, mean_per_row=float(steps.mean()),
                      above_1p5_step=int((steps > 1.5*q).sum()), nominal=nominal,
                      window_sensitivity={str(w): analyze(raw, .5, w)[0]["delay"][1] for w in (6,16)})
        if heat == "6C02057":
            record["alternative"], alternate_curves, _ = analyze(raw, 1)
            plot_heat(f"{heat}-alt", alternate_curves, figures)
        records.append(record)
        cvs.append(tests)
        plot_heat(heat, curves, figures)
        print(heat, [round(x, 2) for x in nominal["delay"][1]], flush=True)
    assert len(records) == 10 and sum(r["n"] for r in records) == 13589
    clock = .5 * np.median([r["positive_step"]/r["mean_per_row"] for r in records if "alternative" not in r])
    for r in records:
        r["inferred_dt"] = float(clock*r["mean_per_row"]/r["positive_step"])
    cv = []
    for j in range(3):
        pair = [np.concatenate([heat[j][k] for heat in cvs]) for k in range(2)]
        cv.append({"n": len(pair[0]), "median": [float(np.median(x)) for x in pair],
                   "p90": [float(np.percentile(x, 90)) for x in pair]})
    plot_delay(records, figures)
    (folder / "q2_results.json").write_text(json.dumps({"records":records, "cv":cv}, indent=2, allow_nan=False),
                                          encoding="utf-8")
    with (folder / "q2_summary.csv").open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(["heat","step_s","oxygen_m3","main_flow_m3_per_s","CO2_A_m3","CO_A_m3",
                         "CO2_B_window_m3","CO_B_window_m3","B_time_coverage","CO2_difference_s","CO_difference_s"])
        for rec in records:
            for tag in ("nominal","alternative"):
                if tag in rec:
                    a = rec[tag]
                    writer.writerow([rec["heat"], a["dt"], a["V"], a["F"], *a["gas_volume"],
                                     *a["restricted_volume"], a["coverage"], *a["delay"][1]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("draft", type=Path)
    options = parser.parse_args()
    run(options.data, options.draft)
