"""Plot convergence and final EN offsets for the four Wuhan POD replay groups."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator
import numpy as np


# TLE ages are nominal. Use the same colors as the original Wuhan figures.
GROUPS = {
    "tle1": ("1 天", "#0072B2", "o"),
    "tle3": ("3 天", "#D55E00", "s"),
    "tle7": ("7 天", "#009E73", "^"),
    "tle14": ("14 天", "#A64E82", "D"),
}
METHODS = {
    "joint": ("伪距＋多普勒", 100, "cm"),
    "doppler_same_frames": ("同帧纯多普勒", 1, "m"),
}


def configure_style():
    families = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans CN",
                 "PingFang SC", "DengXian", "SimHei", "WenQuanYi Zen Hei"):
        if name in families:
            break
    else:
        raise RuntimeError("Rendering Chinese labels requires a CJK sans-serif font")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [name, "DejaVu Sans"],
        "font.size": 9, "text.color": "#202932", "axes.labelcolor": "#202932",
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#75828B", "axes.linewidth": .7, "axes.axisbelow": True,
        "xtick.color": "#495762", "ytick.color": "#495762", "legend.frameon": False,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })


def load_tracks(path):
    tracks = {(method, group): [] for method in METHODS for group in GROUPS}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            tracks[row["method"], row["group"]].append(row)
    schedule = None
    for key, rows in tracks.items():
        rows.sort(key=lambda row: int(row["epoch_index"]))
        indices = [int(row["epoch_index"]) for row in rows]
        if not indices or indices != list(range(1, len(indices) + 1)):
            raise ValueError(f"Incomplete or duplicate epoch schedule for {key}")
        if schedule is not None and indices != schedule:
            raise ValueError(f"Epoch schedule differs for {key}")
        schedule = indices
    return tracks


def plot_errors(ax, tracks, method):
    for order, (group, (_, color, marker)) in enumerate(GROUPS.items()):
        rows = tracks[method, group]
        epochs = [int(row["epoch_index"]) for row in rows]
        errors = [float(row["horizontal_error_m"]) if row["horizontal_error_m"] else np.nan
                  for row in rows]
        ax.plot(epochs, errors, color=color, linewidth=1.28, marker=marker,
                markevery=(16 + order * 9, 72), markersize=3.8,
                markerfacecolor="white", markeredgewidth=.85)
    ax.set(yscale="log", ylabel="水平误差（m，对数刻度）", xlim=(1, epochs[-1]))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#DCE2E6", linewidth=.65)


def plot_offsets(ax, tracks, method, scale, unit):
    east, north = [0.0], [0.0]
    ax.axvline(0, color="#B7C1C8", linewidth=.7, zorder=1)
    ax.axhline(0, color="#B7C1C8", linewidth=.7, zorder=1)
    for group, (_, color, marker) in GROUPS.items():
        last = tracks[method, group][-1]
        if not last["horizontal_error_m"]:
            raise ValueError(f"No position at the final scheduled epoch for {method}/{group}")
        x = scale * float(last["east_error_m"])
        y = scale * float(last["north_error_m"])
        expected = scale * float(last["horizontal_error_m"])
        if not np.isclose(np.hypot(x, y), expected, rtol=1e-7, atol=1e-6):
            raise ValueError(f"Inconsistent EN offsets for {method}/{group}")
        east.append(x)
        north.append(y)
        # Unfilled symbols keep nearly coincident estimates visible at their true coordinates.
        ax.plot(x, y, linestyle="none", marker=marker, color=color, markersize=7.8,
                markeredgewidth=1.55, markerfacecolor="none", zorder=4)
    ax.plot(0, 0, marker="+", color="#25313A", markersize=10, markeredgewidth=1.8, zorder=5)
    span = max(np.ptp(east), np.ptp(north)) or 1
    for values, set_limits in ((east, ax.set_xlim), (north, ax.set_ylim)):
        center = .5 * (max(values) + min(values))
        set_limits(center - .63 * span, center + .63 * span)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    ax.set(xlabel=f"东向偏移（{unit}）", ylabel=f"北向偏移（{unit}）")
    ax.grid(color="#E5E9EC", linewidth=.55)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="POD result directory")
    args = parser.parse_args()
    tracks = load_tracks(args.input / "positions.csv")
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.35), gridspec_kw={"width_ratios": [1.72, 1]})
    fig.subplots_adjust(left=.095, right=.967, bottom=.092, top=.815, wspace=.23, hspace=.53)
    fig.text(.052, .965, "四组 TLE 预补偿下的 POD 定位结果", size=17, weight="bold", va="top")
    handles = [
        Line2D([], [], color=color, marker=marker, linewidth=1.4, markersize=5.5,
               markerfacecolor="white", label=label)
        for label, color, marker in GROUPS.values()
    ]
    handles.append(Line2D([], [], color="#25313A", marker="+", linestyle="none",
                          markersize=9, markeredgewidth=1.6, label="武汉站真值"))
    fig.text(.055, .892, "预补偿 TLE 约龄", size=9.5, va="center")
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.205, .892),
               ncol=5, columnspacing=1.6, handlelength=1.9, borderaxespad=0)
    for i, (method, (label, scale, unit)) in enumerate(METHODS.items()):
        left, right = axes[i]
        plot_errors(left, tracks, method)
        plot_offsets(right, tracks, method, scale, unit)
        for ax, letter, title in ((left, "ac"[i], f"{label} · 水平误差"),
                                  (right, "bd"[i], f"{label} · 末端位置")):
            ax.set_title(f"{letter}   {title}", loc="left", fontsize=10.5, fontweight="bold", pad=8)
        left.set_xlabel("累计定位历元（间隔 1 s）")
    for extension in ("png", "pdf"):
        fig.savefig(args.input / f"wuhan_pod_comparison.{extension}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
