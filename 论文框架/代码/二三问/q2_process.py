"""Rebuild the six process curves and response summaries from the frozen repair table."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "复算结果"
FIGURES = HERE.parents[1] / "figures"
CHANNELS = ("累计氧量", "CO2", "CO")
PALETTE = ("#09838b", "#274f71", "#b65e32", "#b65e32", "#754d80", "#754d80")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def configure_fonts():
    available = {f.name for f in font_manager.fontManager.ttflist}
    names = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if name in available]
    if names:
        plt.rcParams.update({"font.family": names[0], "axes.unicode_minus": False})
    plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def runs(valid):
    return np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)


def preserve(t, y, grid):
    output = np.full(len(grid), np.nan)
    for a, b in runs(np.isfinite(y)):
        active = (t[a] <= grid) & (grid <= t[b-1])
        output[active] = y[a] if b-a == 1 else PchipInterpolator(t[a:b], y[a:b])(grid[active])
    return output


def covered_integral(x, dot):
    valid = np.isfinite(dot[:-1]) & np.isfinite(dot[1:])
    pieces = np.where(valid, (dot[:-1]+dot[1:])*np.diff(x)/2, 0)
    trace = np.r_[0., np.cumsum(pieces)]
    coverage = np.diff(x)[valid].sum()/(x[-1]-x[0])
    return np.where(np.isfinite(dot), trace, np.nan), float(trace[-1]), float(coverage)


def window_flow(x, vol):
    flow = np.full(len(x), np.nan)
    for a, b in runs(np.isfinite(vol)):
        left = np.maximum(a, np.arange(a, b)-20)
        right = np.minimum(b-1, np.arange(a, b)+20)
        good = right > left
        dest = np.arange(a, b)[good]
        flow[dest] = (vol[right[good]]-vol[left[good]])/(x[right[good]]-x[left[good]])
    return np.maximum(flow, 0)


def load_case():
    historical = {(r["炉次"], int(r["采样行"])): r for r in read(HERE/"数据/十炉全疑点遮蔽数据.csv")}
    groups = defaultdict(list)
    for r in read(HERE/"数据/经盲测达标后回填数据.csv"):
        groups[r["炉次"]].append(r)
    counts = defaultdict(int)
    for h, rows in groups.items():
        for i, r in enumerate(rows, 1):
            old = historical[h, i]
            assert int(r["采样行"]) == i
            for ch in CHANNELS:
                key = r[ch+"_处理值"]
                if old[ch+"_遮蔽"] == "0":
                    assert float(key) == float(old[ch+"_原值"])
                    counts["实测"] += 1
                elif key:
                    assert "估计" in r[ch+"_来源"]
                    counts["回填"] += 1
                else:
                    counts["留空"] += 1
    assert dict(counts) == {"实测": 36352, "回填": 4063, "留空": 352}
    return groups, historical


def process_signals(rows, dt):
    t = np.arange(len(rows))*dt
    x = np.arange(2*len(rows)-1)*dt/2
    clean = np.array([[float(r[c+"_处理值"] or "nan") for c in CHANNELS] for r in rows])
    vol, co2, co = (preserve(t, clean[:, c], x) for c in range(3))
    vol -= vol[0]
    flow = window_flow(x, vol)
    p2, total2, cov2 = covered_integral(x, co2)
    pc, totalc, covc = covered_integral(x, co)
    mid = (x >= .2*x[-1]) & (x <= .8*x[-1]) & np.isfinite(flow)
    assert np.any(mid)
    metadata = (float(vol[-1]), float(np.mean(flow[mid])), total2, totalc, cov2, covc)
    return x, (flow, vol, co2, p2, co, pc), clean, metadata


def contrast(signal, radius):
    result = np.full(len(signal), np.nan)
    if len(signal) >= 2*radius:
        blocks = np.lib.stride_tricks.sliding_window_view(signal, 2*radius)
        result[radius:radius+len(blocks)] = blocks[:, radius:].mean(axis=1)-blocks[:, :radius].mean(axis=1)
    return result


def estimate_delay(heat, x, series, flow_ref):
    """Match a flow transition to a distinct gas transition without filling gaps."""
    dt = x[1]-x[0]
    flow = series[0]
    d = contrast(flow, round(12/dt))
    hits, _ = find_peaks(np.nan_to_num(abs(d), nan=0.), height=max(.45, .1*flow_ref),
                        prominence=.24, distance=round(24/dt))
    accepted = []
    for j in hits:
        if not 20 <= x[j] <= x[-1]-15:
            continue
        for label, gas in zip(("CO2","CO"), (series[2],series[4])):
            signal = contrast(gas, round(5/dt))
            check = contrast(gas, round(9/dt))
            stop = min(len(x), j+round(55/dt)+1)
            later = hits[hits>j]
            if len(later):
                stop = min(stop,int(later[0]))
            if stop-j<round(10/dt) or not np.isfinite(signal[j:stop]).any():
                continue
            span = np.arange(j,stop)
            pick = span[np.nanargmax(abs(signal[span]))]
            if abs(signal[pick])<.65 or not np.isfinite(check[span]).any():
                continue
            pick2 = span[np.nanargmax(abs(check[span]))]
            distant = span[(abs(span-pick)>round(5/dt)) & np.isfinite(signal[span])]
            rival = np.max(abs(signal[distant]),initial=0.)
            if rival>.85*abs(signal[pick]) or abs(x[pick2]-x[pick])>5 or x[stop-1]-x[pick]<2:
                continue
            if not np.isfinite(flow[j]):
                continue
            accepted.append(dict(炉次=heat,气体=label,供氧时刻=float(x[j]),烟气时刻=float(x[pick]),
                                 时间差=float(x[pick]-x[j]),事发流量=float(flow[j])))
    return accepted


def make_overview(heats):
    labels = ("氧枪流量", "累计吹氧", r"CO$_2$ 瞬时", r"CO$_2$ 累计", "CO 瞬时", "CO 累计")
    cases = list(heats.items())
    for panel, batch in enumerate((cases[:5],cases[5:]), 1):
        fig, axes = plt.subplots(5, 6, figsize=(8.6, 4.8), layout="constrained")
        for i, (heat, (x,y,_,_)) in enumerate(batch):
            for j, ax in enumerate(axes[i]):
                ax.plot(x,y[j],color=PALETTE[j],lw=.95)
                ax.tick_params(labelsize=6,length=2,pad=1)
                ax.grid(axis="y",alpha=.22,linewidth=.4)
                if i==0:
                    ax.set_title(labels[j],fontsize=8)
                if j==0:
                    ax.set_ylabel(heat,fontsize=7)
                if i==4:
                    ax.set_xlabel("时间/s",fontsize=7)
        fig.savefig(FIGURES/f"q2-process-{panel}.pdf")
        plt.close(fig)


def plot_screen(rows, historical):
    h = "6C02108"
    fig, axes = plt.subplots(3,2,figsize=(8.5,4.5),sharex="col",layout="constrained")
    all_t = np.arange(len(rows))*0.5
    for c,ch in enumerate(CHANNELS):
        original = np.array([float(historical[h,i+1][ch+"_原值"]) for i in range(len(rows))])
        hidden = np.array([historical[h,i+1][ch+"_遮蔽"]=="1" for i in range(len(rows))])
        processed = np.array([float(row[ch+"_处理值"] or "nan") for row in rows])
        left,right = axes[c]
        left.scatter(all_t[~hidden],original[~hidden],s=2.5,color="#34576a",rasterized=True)
        left.scatter(all_t[hidden],original[hidden],s=4,color="#c75c32",rasterized=True,label="筛查标记")
        zone = (all_t>=304)&(all_t<=363)
        right.scatter(all_t[zone],original[zone],s=8,color="#8391a3",alpha=.58,label="原始读数")
        right.plot(all_t[zone],processed[zone],color="#087d83",lw=1.25,label="处理后")
        right.scatter(all_t[zone&hidden],processed[zone&hidden],s=9,color="#d17949",label="回填估计")
        right.axvspan(321.5,346.5,alpha=.12,color="#e79c67")
        left.set_ylabel(ch)
        for ax in (left,right):
            ax.grid(axis="y",alpha=.22)
            ax.tick_params(labelsize=8)
    axes[0,0].set_title("全炉原始观测与标记")
    axes[0,1].set_title("局部回填与保留缺口")
    axes[1,0].legend(frameon=False,fontsize=7)
    axes[1,1].legend(frameon=False,fontsize=7,ncol=3,loc="upper right")
    for ax in axes[-1]:
        ax.set_xlabel("标称时间/s")
    fig.savefig(FIGURES/"q2-screen-and-repair.pdf")
    plt.close(fig)


def plot_delay(events):
    fig,axes=plt.subplots(1,2,figsize=(7.5,2.75),sharey=True,layout="constrained")
    for gas,ax,color in zip(("CO2","CO"),axes,("#ad5c39","#79508b")):
        rows=[r for r in events if r["气体"]==gas]
        ax.scatter([r["事发流量"] for r in rows],[r["时间差"] for r in rows],s=22,color=color,alpha=.73)
        ax.set_title(gas)
        ax.set_xlabel("事件处氧枪流量/(m³/s)")
        ax.grid(axis="y",alpha=.23)
    axes[0].set_ylabel("候选时间差/s")
    fig.savefig(FIGURES/"q2-screened-delay.pdf")
    plt.close(fig)


def main():
    RESULT_DIR=RESULTS
    RESULT_DIR.mkdir(exist_ok=True)
    groups, historical=load_case()
    configure_fonts()
    heats={}
    table=[]
    events=[]
    relationships=[]
    for h,rows in sorted(groups.items()):
        model=process_signals(rows,.5)
        heats[h]=model
        x,series,clean,metrics=model
        metrics=dict(zip(("耗氧量","主吹流量","CO2排放","CO排放","CO2覆盖","CO覆盖"),metrics))
        table.append(dict(炉次=h,时间步长=.5,**metrics))
        events.extend(estimate_delay(h,x,series,metrics["主吹流量"]))
        record=dict(炉次=h)
        for j,gas in enumerate(("CO2","CO"),1):
            valid=np.isfinite(clean[:,0])&np.isfinite(clean[:,j])
            record[gas]=float(spearmanr(clean[valid,0],clean[valid,j]).statistic)
        relationships.append(record)
        if h=="6C02057":
            alt=process_signals(rows,1.)[-1]
            table.append(dict(炉次=h,时间步长=1.,**dict(zip(metrics,alt))))
    grouped=[]
    for gas in ("CO2","CO"):
        rows=[r for r in events if r["气体"]==gas]
        f=np.array([r["事发流量"] for r in rows])
        delay=np.array([r["时间差"] for r in rows])
        cuts=np.quantile(f,[1/3,2/3])
        for k,name in enumerate(("低","中","高")):
            sel=np.digitize(f,cuts)==k
            grouped.append(dict(气体=gas,分组=name,n=int(sel.sum()),流量中位数=float(np.median(f[sel])),
                                时差中位数=float(np.median(delay[sel])),rho=float(spearmanr(f,delay).statistic)))
    write(RESULT_DIR/"问题二十炉曲线摘要.csv",table)
    write(RESULT_DIR/"问题二时差事件.csv",events)
    write(RESULT_DIR/"问题二分流量时差.csv",grouped)
    write(RESULT_DIR/"问题二逐炉秩相关.csv",relationships)
    plot_screen(groups["6C02108"],historical)
    make_overview(heats)
    plot_delay(events)
    print(json.dumps(grouped,ensure_ascii=False))


if __name__=="__main__":
    main()
