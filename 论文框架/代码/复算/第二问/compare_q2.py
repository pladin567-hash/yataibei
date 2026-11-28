"""Compare gas filters and interpolation on shared controls and true withheld events."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator

import q2_curves as curves


def hampel(values):
    width = 7
    rolled = np.lib.stride_tricks.sliding_window_view(np.pad(values, (3,3), mode="edge"),width)
    center = np.median(rolled,axis=1)
    spread = 1.4826*np.median(np.abs(rolled - center[:,None]),axis=1)
    return abs(values-center) > np.maximum(1.5, 4.5*spread)


def event_rule(values):
    starts = curves.events(values)
    kept,_ = curves.gas_events(values)
    return np.repeat(~np.isin(starts,kept), np.diff(np.r_[starts,len(values)]))


def controls(signal, rng):
    # Pick observed quiet windows, separated so scoring windows do not touch.
    eligible = np.flatnonzero(np.ptp(np.lib.stride_tricks.sliding_window_view(signal, 13),axis=1) <= .6)+4
    base = {key: routine(signal) for key,routine in FILTERS.items()}
    result = {key: {"raw_rows_flagged":int(mask.sum())} for key,mask in base.items()}
    for size in (1,2,6):
        sample = []
        for index in rng.permutation(eligible):
            if all(abs(index-last)>20 for last in sample):
                sample.append(index)
            if len(sample)==22:
                break
        modified = signal.copy()
        for k,index in enumerate(sample):
            modified[index:index+size] = signal[index] + (2,6,12)[k%3]
        for key,routine in FILTERS.items():
            flags = routine(modified)
            found = sum(bool(flags[index:index+size].any()) for index in sample)
            rows = sum(int(flags[index:index+size].sum()) for index in sample)
            result[key][size] = [found, len(sample), rows, size*len(sample)]
    return result


def test_curves(signal, width, rng):
    knots = np.unique(np.r_[curves.events(signal), len(signal)-1])
    slots = np.arange(4, len(knots)-width-4, width+11)
    slots += rng.integers(0,5)
    indices = np.ravel(slots[:,None]+np.arange(width))
    keep = np.ones(len(knots),bool)
    keep[indices] = False
    xp = knots[keep]
    sample = signal[xp]
    at = knots[indices]
    target = signal[at]
    preds = (
        np.interp(at,xp,sample),
        PchipInterpolator(xp,sample)(at),
        Akima1DInterpolator(xp,sample,method="makima")(at),
    )
    return np.abs(np.column_stack(preds)-target[:,None])


FILTERS = {"hampel":hampel,"event":event_rule}
models = ("linear", "pchip", "makima")
names = ("oxygen","CO2","CO")


def run(data, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261128)
    filter_run = []
    cv = {f"{name}_{w}":[] for name in names for w in (2,4,8)}
    book = []
    for source in sorted(data.glob("*.xlsb")):
        raw = curves.read_workbook(source)
        for j,name in enumerate(names):
            signal = raw[:,j]
            if j>0:
                filter_run.append(controls(signal,rng))
            for width in (2,4,8):
                cv[f"{name}_{width}"].append(test_curves(signal,width,rng))
        stat, (grid,flow,*_),_ = curves.analyze(raw,.5)
        book.append([source.name, float(100*(np.trapezoid(flow,grid)/stat["V"]-1))])

    flags = {name: {"raw_flagged_rows":sum(item[name]["raw_rows_flagged"] for item in filter_run),
                    **{f"width_{k}_detected_pulses_total_detected_rows_total":np.sum(
                        [item[name][k] for item in filter_run],axis=0).tolist() for k in (1,2,6)}}
             for name in FILTERS}
    blocking = {}
    for name, parts in cv.items():
        pool = np.concatenate(parts)
        blocking[name] = {"n":len(pool),"model_order":models,
                          "median":np.median(pool,axis=0).tolist(),
                          "p90":np.percentile(pool,90,axis=0).tolist()}
    result = dict(filters=flags, block_interpolation=blocking, F_integral_pct_difference=book)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="directory of official XLSB workbooks")
    parser.add_argument("target", type=Path, help="output JSON file")
    options = parser.parse_args()
    run(options.data, options.target)
