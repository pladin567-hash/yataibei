"""Render the paired per-heat comparison used in the B1 paper."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def render(report, output):
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    families = [name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                if name in installed]
    plt.rcParams.update({
        "font.family": families + ["DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 10,
    })
    fig, (band, peak) = plt.subplots(1, 2, figsize=(9.8, 3.15),
                                     gridspec_kw={"width_ratios": [1.55, 1]})
    fig.subplots_adjust(left=.08, right=.97, bottom=.23, top=.77, wspace=.38)
    fig.legend(
        [plt.Line2D([], [], color="#647482", marker="o"),
         plt.Line2D([], [], color="#007f83", marker="D")],
        ["固定邻域", "分波段邻域"], loc="upper center", ncol=2, frameon=False,
    )
    x = np.arange(1, len(report) + 1)
    for key, color, marker in (("wide", "#647482", "o"), ("adaptive", "#007f83", "D")):
        values = [heat["bands"]["methods"][key][1] for heat in report.values()]
        band.plot(x, values, color=color, marker=marker, linewidth=1.5, markersize=4.5)
    band.set(xticks=x, xlabel="附件编号", ylabel="误差 P90 / %", title="候选谱带留点")
    peaks = [heat["peaks"]["methods"] for heat in report.values() if heat["peaks"]["points"]]
    y = np.arange(2)
    for j, (key, color) in enumerate((("wide", "#647482"), ("adaptive", "#007f83"))):
        values = [
            np.median([row[key][metric][1] for row in peaks if row[key][metric]])
            for metric in ("height_pct", "area_pct")
        ]
        bars = peak.barh(y + (j - .5) * .29, values, height=.26, color=color)
        peak.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    peak.set(yticks=y, yticklabels=["峰高", "净峰面积"], xlabel="误差 P90 / %",
             xlim=(0, 16), title="持续谱峰形态")
    peak.invert_yaxis()
    for ax, axis in ((band, "y"), (peak, "x")):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#dce5ea", linewidth=.65)
    fig.savefig(output, dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(json.loads(args.report.read_text(encoding="utf-8")), args.out)
