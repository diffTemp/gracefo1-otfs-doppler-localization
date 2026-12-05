"""Render cumulative Wuhan POD and TLE solutions on matched observation prefixes."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


MODELS = ("same_epoch", "light_time")
MATCH = ("observations_sha256", "receiver_manifest_sha256", "orbit_archive_sha256",
         "group", "selected_frames", "paired_frames", "terminal_elapsed_s",
         "reference_time_s", "intervals_s", "height_m", "solver")


def load_run(path):
    manifest = json.loads((path / "comparison.json").read_text(encoding="utf-8"))
    with (path / "positions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    schedule = [(int(r["elapsed_s"]), int(r["observation_count"]), r["model"]) for r in rows]
    if (len(schedule) != len(set(schedule)) or not schedule or
            any(r["status"] != "ok" for r in rows)):
        raise ValueError(f"Invalid cumulative positions in {path}")
    for model in MODELS:
        track = [entry for entry in schedule if entry[2] == model]
        if not track or track[-1][:2] != (manifest["terminal_elapsed_s"], manifest["paired_frames"]):
            raise ValueError(f"Incomplete {model} track in {path}")
    return rows, schedule, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pod", type=Path, required=True)
    parser.add_argument("--tle", type=Path, required=True)
    args = parser.parse_args()
    pod, schedule, pmeta = load_run(args.pod)
    tle, tle_schedule, tmeta = load_run(args.tle)
    if schedule != tle_schedule or any(pmeta[k] != tmeta[k] for k in MATCH):
        raise ValueError("POD and TLE runs have mismatched inputs or observation schedules")
    if pmeta.get("solver_ephemeris", "pod") != "pod" or tmeta["solver_ephemeris"] != "tle1":
        raise ValueError("Expected POD and 1-day TLE solutions")

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    cjk = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei",
                            "WenQuanYi Zen Hei") if f in fonts), None)
    if cjk:
        plt.rcParams["font.sans-serif"] = [cjk, "DejaVu Sans"]
    title = "武汉单次过境 · POD 与 1 天 TLE 联合定位" if cjk else "Wuhan pass · POD and 1-day TLE joint positioning"
    labels = ("接收时刻几何", "修正光行时") if cjk else ("Same epoch", "Light time")
    fig, ax = plt.subplots(figsize=(8.4, 6.3))
    fig.subplots_adjust(left=.12, right=.95, top=.84, bottom=.36)
    fig.suptitle(title, y=.965, fontsize=17)
    colors = ("#176287", "#bd5b1b")
    terminal = []
    table_rows = []
    for (ephemeris, rows), color in zip((("POD", pod), ("TLE", tle)), colors):
        for model, name in zip(MODELS, labels):
            track = [r for r in rows if r["model"] == model]
            marker, style = ("s", "--") if model == "same_epoch" else ("o", "-")
            label = f"{ephemeris} · {name}"
            ax.plot([int(r["elapsed_s"]) for r in track], [float(r["horizontal_error_m"]) for r in track],
                    color=color, linestyle=style, marker=marker, markerfacecolor="none",
                    linewidth=1.6, markersize=5, label=label)
            last = track[-1]
            terminal.append({**last, "solver_ephemeris": ephemeris.lower() if ephemeris == "POD" else "tle1"})
            table_rows.append([label, f'{float(last["horizontal_error_m"]):,.4f}',
                               f'{float(last["east_error_m"]):+,.3f}', f'{float(last["north_error_m"]):+,.3f}'])
    ax.set_yscale("log")
    ax.set_xlabel("自过境起点累计时间（s）" if cjk else "Time since pass start (s)")
    ax.set_ylabel("水平误差（m）" if cjk else "Horizontal error (m)")
    ax.grid(True, which="major", alpha=.23)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.21), frameon=False, fontsize=9)
    headers = (("末端解算", "水平误差（m）", "东向误差（m）", "北向误差（m）") if cjk
               else ("Terminal fit", "Horizontal error (m)", "East error (m)", "North error (m)"))
    tab = ax.table(table_rows, colLabels=headers, cellLoc="center", colWidths=[.29, .24, .23, .24],
                   bbox=[0, -.66, 1, .43])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    for (i, _), cell in tab.get_celld().items():
        cell.set_linewidth(.35)
        cell.set_edgecolor("#cad3db")
        if i == 0:
            cell.set_facecolor("#eaf0f4")
    fig.savefig(args.tle / "ephemeris_comparison.png", dpi=180, facecolor="white")
    plt.close(fig)
    with (args.tle / "ephemeris_terminal.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["solver_ephemeris", *[k for k in terminal[0] if k != "solver_ephemeris"]])
        writer.writeheader()
        writer.writerows(terminal)


if __name__ == "__main__":
    main()
