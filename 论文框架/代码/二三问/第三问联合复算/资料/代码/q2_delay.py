"""Find and export oxygen-to-analyser response events from past heats."""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks


SCHEMA = "oxygen_to_gas_events_v1"
GASES = ("CO2", "CO")


def stage(t):
    return np.searchsorted([180.0, 420.0], t)


def smooth(values, seconds, dt):
    return uniform_filter1d(values, size=max(1, round(seconds / dt)), mode="nearest")


def contrast(values, dt, gap, width):
    """Post-event mean minus pre-event mean, excluding the central gap."""
    r = np.arange(len(values))
    a, b = round(gap / dt), round((gap + width) / dt)
    cs = np.r_[0.0, np.cumsum(values)]
    ans = np.zeros(len(values))
    ok = (r >= b) & (r + b <= len(values))
    i = r[ok]
    ans[ok] = (cs[i + b] - cs[i + a] - cs[i - a] + cs[i - b]) / (b - a)
    return ans


def gas_match(gas, i, end, dt):
    curves = (contrast(gas, dt, 0.0, 5.0), contrast(gas, dt, 0.0, 9.0))
    a = i
    b = min(end, len(gas) - round(10.0 / dt))
    if b - a < round(10.0 / dt):
        return None
    short, long = curves
    pick = a + int(np.argmax(np.abs(short[a:b])))
    second_scale = a + int(np.argmax(np.abs(long[a:b])))
    separation = round(5.0 / dt)
    rival_mask = np.abs(np.arange(a, b) - pick) > separation
    rival = float(np.max(np.abs(short[a:b][rival_mask]), initial=0.0))
    strength = float(abs(short[pick]))
    level = np.diff(gas)
    minimum = max(0.65, 3 * 1.4826 * float(np.median(np.abs(level - np.median(level)))))
    if (strength < minimum or rival >= 0.85 * strength
            or abs(second_scale - pick) * dt > 5 or pick >= b - round(2 / dt)):
        return None
    half = max(0.5, abs(second_scale - pick) * dt)
    return {
        "gas_time_s": round(pick * dt, 4),
        "lag_s": round((pick - i) * dt, 4),
        "lag_low_s": round(max(0.0, (pick - i) * dt - half), 4),
        "lag_high_s": round((pick - i) * dt + half, 4),
        "confidence": round(1.0 - rival / strength, 4),
        "response": round(float(short[pick]), 5),
    }


def find_events(heat, dt):
    oxygen, co2, co = heat["process"].T
    x = np.arange(len(oxygen)) * dt
    cuts = np.r_[0, np.flatnonzero(np.diff(oxygen) > 0) + 1]
    knots = np.unique(np.r_[cuts, len(x) - 1])
    oxygen = PchipInterpolator(x[knots], oxygen[knots])(x)
    w = round(3 / dt)
    i = np.arange(len(x))
    right, left = np.minimum(i + w, len(x) - 1), np.maximum(i - w, 0)
    flow = (oxygen[right] - oxygen[left]) / ((right - left) * dt)
    difference = contrast(flow, dt, gap=3.0, width=13.0)
    wide = contrast(flow, dt, gap=5.0, width=16.0)
    valid = (x >= 22) & (x <= x[-1] - 15)
    threshold = max(0.45, 0.10 * float(np.median(flow[x <= 0.85 * x[-1]])))
    strength = np.where(valid, np.abs(difference), 0.0)
    candidates, _ = find_peaks(
        strength, height=threshold, distance=round(28 / dt), prominence=0.30,
    )
    candidates = [
        j for j in candidates
        if np.sign(difference[j]) == np.sign(wide[j]) and abs(wide[j]) >= 0.75 * threshold
    ]
    records = []
    for k, j in enumerate(candidates):
        next_event = candidates[k + 1] if k + 1 < len(candidates) else len(x)
        end = min(j + round(55 / dt) + 1, next_event - round(3 / dt))
        records.append({
            "oxygen_time_s": round(float(x[j]), 4),
            "delta_flow": round(float(difference[j]), 5),
            "window_end_s": round(min(end - 1, len(x) - 1) * dt, 4),
            "gas": {c: gas_match(y, j, end, dt) for c, y in zip(GASES, (co2, co))}
        })
    return records


def collect_events(heats, clock):
    return {
        "schema": SCHEMA, "version": "sustained_flow_contrast_v1", "clock": clock,
        "heats": {
            name: {"seconds_per_row": dt, "events": find_events(data, dt)}
            for name, (data, dt) in heats.items()
        },
    }


def read_events(path, heats, clock):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA or payload.get("clock") != clock:
        raise ValueError("The event schema and clock must match this experiment.")
    if set(payload["heats"]) != set(heats):
        raise ValueError("The event file must contain all ten heats.")
    for name, (data, dt) in heats.items():
        entry = payload["heats"][name]
        if not np.isclose(entry["seconds_per_row"], dt):
            raise ValueError(f"Sampling step differs for {name}")
        for event in entry["events"]:
            origin, end = event["oxygen_time_s"], event["window_end_s"]
            if not 0 <= origin < end <= (len(data["process"]) - 1) * dt:
                raise ValueError(f"Invalid event window for {name}")
            for gas in GASES:
                e = event["gas"].get(gas)
                if e is None:
                    continue
                lag = e["gas_time_s"] - origin
                if (not 0 <= e["lag_low_s"] <= lag <= e["lag_high_s"]
                        or not 0 < e["confidence"] <= 1
                        or not np.isclose(e["lag_s"], lag)
                        or not origin <= e["gas_time_s"] <= end):
                    raise ValueError(f"Invalid gas match for {name}/{gas}")
    return payload
