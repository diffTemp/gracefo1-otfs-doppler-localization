"""Plot paired OTFS-pilot localization with POD satellite positions and velocities.

The single panel displays every scheduled solution in metres on a logarithmic
axis, with gaps for failed solutions. The observations come from the common IQ.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from common import ROOT, digest, dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results_pod")
    out = parser.parse_args().out.resolve()
    meta = json.loads((ROOT / "data/pass.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "positioning_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((out / "position_summary.json").read_text(encoding="utf-8"))
    if manifest["orbit_source"] != "pod":
        raise ValueError("This figure requires POD satellite states for localization")
    with (out / "positions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with (out / "observations.csv").open(newline="", encoding="utf-8") as stream:
        observations = list(csv.DictReader(stream))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": .8,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(7.6, 4.5), layout="constrained")
    table = []
    group_details = {}
    middle_second = round(meta["duration_s"] / 2)
    final_second = int(np.floor(meta["duration_s"]))
    for key, color, style in (("tle7", "#2166AC", "-"), ("tle14", "#B35806", "--")):
        selected = sorted((row for row in rows if row["group"] == key),
                          key=lambda row: int(row["elapsed_s"]))
        seconds = np.array([int(row["elapsed_s"]) for row in selected])
        np.testing.assert_array_equal(seconds, np.arange(30, final_second + 1))
        errors = np.array([float(row["horizontal_error_km"]) * 1000
                           if row["status"] == "ok" else np.nan for row in selected])
        good = np.array([row["status"] == "ok" for row in selected])
        if not np.isfinite(errors[good]).all():
            raise ValueError(f"Nonfinite successful position in {key}")
        if np.any(errors[good] <= 0):
            raise ValueError(f"Logarithmic axis requires positive errors in {key}; "
                             "zero or negative values must be displayed explicitly using another axis")
        age = meta["selected_tles"][key]["age_days"]
        terminal = f"{errors[-1]:.1f} m" if good[-1] else "failed"
        ax.plot(seconds, errors, color=color, linestyle=style, linewidth=1.6,
                label=f"{age:.3f}-day TLE precomp. | final {terminal}")
        if good[-1]:
            ax.plot(seconds[-1], errors[-1], marker="o", markersize=4, color=color)
        middle_index = int(np.flatnonzero(seconds == middle_second)[0])
        middle_text = f"{errors[middle_index]:.3f}" if good[middle_index] else "失败"
        final_text = f"{errors[-1]:.3f}" if good[-1] else "失败"
        counts = summary[key]
        group_observations = [r for r in observations if r["group"] == key]
        valid_frames = sum(r["status"] == "ok" for r in group_observations)
        table.append(f"| {age:.6f} 天 | {middle_text} | {final_text} | "
                     f"{counts['solution_count']} | {counts['failed_count']} | "
                     f"{counts['boundary_count']} | {counts['ill_conditioned_count']} |")
        group_details[key] = {
            "tle_age_days": age,
            "middle_error_m": float(errors[middle_index]) if good[middle_index] else None,
            "final_error_m": float(errors[-1]) if good[-1] else None,
            "valid_observation_frames": valid_frames,
            "failed_observation_frames": len(group_observations) - valid_frames,
        }

    ax.set(xlabel="Elapsed observation time (s)", ylabel="Horizontal position error (m; log scale)",
           xlim=(0, meta["duration_s"]), yscale="log")
    ax.grid(alpha=.18)
    ax.legend(loc="best", fontsize=9)
    ax.set_title("POD orbit for localization", loc="left", fontsize=12)
    fig.suptitle("SWARM-C / Fengtai | 30 dB AWGN | same received IQ", fontsize=10)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"position_error_comparison.{extension}", dpi=300)
    plt.close(fig)
    dump(out / "figure_metadata.json", {
        "source_csv_sha256": digest(out / "positions.csv"),
        "observations_sha256": digest(out / "observations.csv"),
        "positioning_manifest_sha256": digest(out / "positioning_manifest.json"),
        "script_sha256": digest(Path(__file__)),
        "orbit_source": "pod",
        "frequency_observation": "TLE prediction + DD-pilot residual in receive-time units",
        "metric": "sqrt(East_error^2 + North_error^2) at the Fengtai reference point",
        "unit": "m",
        "y_scale": "logarithmic",
        "nonpositive_error_policy": "Raise an explicit error before plotting",
        "middle_second": middle_second,
        "final_second": final_second,
        "groups": group_details,
        "replicates": 1,
        "smoothing": False,
        "failure_policy": "NaN gaps",
        "backend": "Python matplotlib",
        "formats": ["PNG", "PDF"],
    })
    table_text = "\n".join(table)
    reception_text = "\n".join(
        f"- {group_details[k]['tle_age_days']:.3f} 天组有 "
        f"{group_details[k]['valid_observation_frames']} 个有效测频帧，"
        f"{group_details[k]['failed_observation_frames']} 个失败帧。"
        for k in ("tle7", "tle14")
    )
    report = f"""# SWARM-C POD 卫星轨道下的 OTFS 多普勒定位

本次定位使用 POD 提供测量时刻的卫星位置和速度。频率观测由旧 TLE 预补偿预测频移与 OTFS 延迟–多普勒域导频残差相加，导频残差先换算到原接收时间尺度。两组分别使用 {meta['selected_tles']['tle7']['age_days']:.6f} 天和 {meta['selected_tles']['tle14']['age_days']:.6f} 天旧 TLE 进行接收预补偿。

沿用上一轮两组共用的带噪接收 IQ 及逐帧导频观测，本次重算定位环节。30 dB AWGN、单次配对实验的噪声实现和接收失败记录随原观测保存。POD 在本次仿真中作为可用的卫星精密轨道，终端经纬度和常值频偏由 WLS 估计。

完整过境为 {meta['start_utc']} 至 {meta['end_utc']}，持续 {meta['duration_s']:.3f} 秒。第 30 秒开始每秒累积此前全部有效观测，每次至少 30 帧，站高固定为 50 m。

| TLE 预补偿年龄 | 第 {middle_second} 秒水平误差/m | 第 {final_second} 秒水平误差/m | 有效定位历元 | 失败定位历元 | 边界命中 | 病态标记 |
|---|---:|---:|---:|---:|---:|---:|
{table_text}

![POD 轨道定位误差](position_error_comparison.png)

纵轴为丰台参考点 ENU 平面上的水平误差，单位为米，采用对数刻度以同时展示早期和后期误差的完整范围。曲线展示逐秒结果，失败时段留空，全部数值直接来自 positions.csv。绘图要求有效误差为正值，出现零值或负值时会显式报错。过境中点为第 {meta['duration_s']/2:.3f} 秒，表中使用最接近中点的整数秒。

## 测量与真值的使用

接收观测来自实际 IQ 的同步和 DD 导频测频。定位频移满足 f_obs = f_TLE,ref + (1 − dτ_ref/dt) × f_pilot。POD 状态与每帧实际测量时刻对齐后进入定位方程。终端丰台参考坐标为 116.294567°E、39.849772°N、椭球高 50 m，其真值坐标用于信号生成和解算后的误差评估。

{reception_text}

定位联合估计经度、纬度和加性常值频偏，搜索范围为 113–119°E、37–43°N，频偏范围为 ±6 kHz。初始 0.25°网格的五个最优候选分别局部求解，随后热启动并每 30 秒重复网格检查。选择依据为加权观测残差。观测方差取自接收导频测频；单次误差曲线反映本轮实现的结果。

## 文件与复现

observations.csv 保存两组原始频移、预补偿量、导频残差、测量时刻、方差和失败状态。positions.csv 保存逐秒经纬度、频偏、误差和诊断。positioning_manifest.json 记录解算输入与源码哈希，figure_metadata.json 记录图表来源和单位。卫星星历来源及过境元数据见项目 data/download_manifest.json 和 data/pass.json。

在项目目录执行下列命令可从已保存观测重算并出图。

```bash
.venv/bin/python solve_pod_positions.py
.venv/bin/python verify_pod_positions.py
.venv/bin/python render_pod_results.py
```
"""
    (out / "RESULTS.md").write_text(report, encoding="utf-8")
    print(json.dumps(group_details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
