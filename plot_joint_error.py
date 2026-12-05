"""Plot the full-pass joint positioning results and export epoch-weighted horizontal RMSE."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path(__file__).resolve().parent / "results_ntn/full"
    manifest = json.loads((folder / "positioning_manifest.json").read_text(encoding="utf-8"))
    scene = json.loads((folder / "pass.json").read_text(encoding="utf-8"))
    source = folder / "positions.csv"
    if (manifest["status"] != "complete" or
            hashlib.sha256(source.read_bytes()).hexdigest() != manifest["outputs"][source.name]):
        raise ValueError("Positions file is not the completed, verified solver output")
    with source.open(newline="", encoding="utf-8") as stream:
        joint = [row for row in csv.DictReader(stream) if row["method"] == "joint"]
    styles = {"cpf": ("#007968", "-"), "tle1": ("#5481ab", "-"),
              "tle3": ("#274a74", "--"), "tle7": ("#a66232", "-."), "tle14": ("#6f4a70", "-")}
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    figure, axis = plt.subplots(figsize=(9, 4.9))
    figure.subplots_adjust(left=.10, right=.82, bottom=.16, top=.80)
    summaries = []
    for group, (color, style) in styles.items():
        rows = sorted((row for row in joint if row["group"] == group), key=lambda row: float(row["elapsed_s"]))
        times = np.array([float(row["elapsed_s"]) for row in rows])
        if not np.array_equal(times, manifest["elapsed_seconds_schedule"]):
            raise ValueError(f"Missing or duplicated epoch in {group}")
        errors = np.full(times.shape, np.nan)
        for index, row in enumerate(rows):
            if row["status"] == "ok":
                error = np.hypot(float(row["east_error_m"]), float(row["north_error_m"]))
                if not np.isfinite(error) or not np.isclose(error, 1000*float(row["horizontal_error_km"])):
                    raise ValueError(f"Invalid horizontal error in {group}")
                errors[index] = error
        valid = np.isfinite(errors)
        rmse = np.sqrt(np.mean(errors[valid]**2))
        age = scene["selected_tles"][group]["age_days"] if group != "cpf" else None
        summaries.append((group, age, int(valid.sum()), times[valid][0], times[valid][-1], rmse))
        label = f"TLE  {age:.2f} 天" if age is not None else f"CPF  {scene['cpf_age_days_from_issue_hour']:.2f} 天"
        axis.plot(times, errors, color=color, linestyle=style, linewidth=1.8)
        endpoint = (times[valid][-1], errors[valid][-1])
        axis.plot(*endpoint, "o", color=color, markersize=3)
        offset = {"tle3": 3, "tle1": -3}.get(group, 0)
        axis.annotate(label, endpoint, xytext=(9, offset), textcoords="offset points",
                      va="center", color=color, annotation_clip=False)
    axis.set_yscale("log")
    axis.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    axis.set_ylim(.85, 55000)
    axis.set_xlim(times.min()-3, times.max()+1)
    axis.set_xticks([times.min(), 200, 250, 300, 350, 400, 450, times.max()])
    axis.set_xlabel("距过境开始的时间（s）", labelpad=8)
    axis.set_ylabel("水平误差（m，对数刻度）", labelpad=6)
    axis.grid(axis="y", which="major", color="#dfe3e6", linewidth=.8)
    axis.set_axisbelow(True)
    axis.spines[["left", "bottom"]].set_color("#929ba2")
    figure.text(.10, .922, "CPF 与不同龄期 TLE 的联合定位水平误差", size=17, weight="bold")
    figure.text(.10, .858, "GRACE-FO-1  /  武汉站  /  2024-01-01     ·     伪距 + 多普勒累计解算，每秒一个历元", size=10, color="#454e58")
    for suffix in ("png", "pdf"):
        figure.savefig(folder / f"joint_horizontal_error.{suffix}", dpi=200, facecolor="white")
    plt.close(figure)
    with (folder / "joint_horizontal_rmse.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group", "tle_age_days", "valid_epochs", "first_elapsed_s", "last_elapsed_s", "horizontal_rmse_m"))
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
