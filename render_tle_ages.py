"""Render the four-age TLE localization comparison from saved experiment data."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from common import FC, FS, ROOT, SEED, SNR_DB, digest, dump


GROUPS = ("tle1", "tle3", "tle7", "tle14")
STYLES = (("#0072B2", "-"), ("#009E73", "--"),
          ("#D55E00", "-."), ("#CC79A7", ":"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def optional_number(value):
    if value is None or value == "":
        return None
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"Nonfinite diagnostic: {value!r}")
    return number


def display(value, digits=3):
    return "失败" if value is None else f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results_tle_ages")
    parser.add_argument("--data", type=Path, default=ROOT / "data/tle_age_comparison")
    args = parser.parse_args()
    out, data = args.out.resolve(), args.data.resolve()
    meta = read_json(data / "pass.json")
    manifest = read_json(out / "positioning_manifest.json")
    summary = read_json(out / "position_summary.json")
    if manifest["orbit_source"] != "per_group_tle":
        raise ValueError("Four-age figure requires each group's own TLE for localization")
    if set(meta["selected_tles"]) != set(GROUPS):
        raise ValueError("Expected exactly tle1, tle3, tle7, and tle14")
    positions = read_csv(out / "positions.csv")
    observations = read_csv(out / "observations.csv")
    if {row["group"] for row in positions} != set(GROUPS):
        raise ValueError("Position table does not contain exactly the four TLE groups")
    if {row["group"] for row in observations} != set(GROUPS):
        raise ValueError("Observation table does not contain exactly the four TLE groups")
    frequency_path = out / "frequency_validation.json"
    frequency = read_json(frequency_path).get("groups", {}) if frequency_path.exists() else {}
    first_second = 30
    middle_second = round(meta["duration_s"] / 2)
    final_second = int(np.floor(meta["duration_s"]))
    expected_seconds = np.arange(first_second, final_second + 1)
    if middle_second not in expected_seconds:
        raise ValueError("Pass midpoint falls outside the localization interval")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .8, "legend.frameon": False,
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(8.1, 4.7), layout="constrained")
    table_rows, group_details, valid_errors = [], {}, []
    for key, (color, style) in zip(GROUPS, STYLES):
        selected = sorted((row for row in positions if row["group"] == key),
                          key=lambda row: int(row["elapsed_s"]))
        seconds = np.array([int(row["elapsed_s"]) for row in selected])
        np.testing.assert_array_equal(seconds, expected_seconds)
        good = np.array([row["status"] == "ok" for row in selected])
        errors = np.array([float(row["horizontal_error_km"]) if okay else np.nan
                           for row, okay in zip(selected, good)])
        if not np.isfinite(errors[good]).all() or np.any(errors[good] < 0):
            raise ValueError(f"Invalid successful horizontal errors in {key}")
        valid_errors.extend(errors[good].tolist())
        counts = summary[key]
        if int(counts["solution_count"]) != int(good.sum()):
            raise ValueError(f"Solution count mismatch in {key}")
        if int(counts["failed_count"]) != int((~good).sum()):
            raise ValueError(f"Failure count mismatch in {key}")
        selected_tle = meta["selected_tles"][key]
        age = float(selected_tle["age_days"])
        final_error = float(errors[-1]) if good[-1] else None
        final_text = f"{final_error:.3f} km" if final_error is not None else "failed"
        ax.plot(seconds, errors, color=color, linestyle=style, linewidth=1.6,
                label=f"{age:.3f}-day TLE | final {final_text}")
        if good[-1]:
            ax.plot(seconds[-1], errors[-1], marker="o", markersize=4, color=color)
        middle_index = int(np.flatnonzero(seconds == middle_second)[0])
        group_observations = [row for row in observations if row["group"] == key]
        valid_frames = sum(row["status"] == "ok" for row in group_observations)
        frequency_group = frequency.get(key, {})
        row = {
            "group": key,
            "nominal_age_days": int(key[3:]),
            "actual_age_days": age,
            "tle_epoch_utc": selected_tle["epoch_utc"],
            "selection_cutoff_utc": selected_tle["cutoff_utc"],
            "first_second": first_second,
            "first_error_km": float(errors[0]) if good[0] else None,
            "middle_second": middle_second,
            "middle_error_km": float(errors[middle_index]) if good[middle_index] else None,
            "final_second": final_second,
            "final_error_km": final_error,
            "final_frequency_bias_hz": optional_number(selected[-1].get("frequency_bias_hz"))
            if good[-1] else None,
            "valid_observation_frames": valid_frames,
            "failed_observation_frames": len(group_observations) - valid_frames,
            "successful_position_epochs": int(good.sum()),
            "failed_position_epochs": int((~good).sum()),
            "boundary_count": int(counts["boundary_count"]),
            "ill_conditioned_count": int(counts["ill_conditioned_count"]),
            "observed_minus_pod_rmse_hz": optional_number(frequency_group.get("rmse_hz")),
            "observed_minus_pod_bias_hz": optional_number(frequency_group.get("bias_hz")),
            "predicted_minus_pod_rmse_hz": optional_number(
                frequency_group.get("predicted_minus_pod_rmse_hz")),
        }
        table_rows.append(row)
        group_details[key] = row

    # An exact zero is represented explicitly on a symmetric-log axis.
    # All-failed experiments still produce a figure with the failed labels.
    y_scale = "log" if valid_errors and min(valid_errors) > 0 else (
        "symlog" if valid_errors else "linear")
    if y_scale == "symlog":
        ax.set_yscale("symlog", linthresh=.001)
        y_label = "Horizontal position error (km; symmetric-log scale)"
    elif y_scale == "log":
        ax.set_yscale("log")
        y_label = "Horizontal position error (km; log scale)"
    else:
        y_label = "Horizontal position error (km)"
        ax.text(.5, .45, "No successful position solutions", transform=ax.transAxes,
                ha="center", va="center")
    ax.set(xlabel="Elapsed observation time (s)", ylabel=y_label,
           xlim=(0, meta["duration_s"]))
    ax.grid(alpha=.18)
    ax.legend(loc="best", fontsize=9)
    ax.set_title("Each TLE used for precompensation and localization", loc="left", fontsize=11)
    fig.suptitle(f"SWARM-C / Fengtai | {SNR_DB:g} dB AWGN | same received IQ", fontsize=10)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"position_error_comparison.{extension}", dpi=300)
    plt.close(fig)
    with (out / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table_rows[0]))
        writer.writeheader()
        writer.writerows(table_rows)
    dump(out / "figure_metadata.json", {
        "source_csv_sha256": digest(out / "positions.csv"),
        "observations_sha256": digest(out / "observations.csv"),
        "positioning_manifest_sha256": digest(out / "positioning_manifest.json"),
        "pass_metadata_sha256": digest(data / "pass.json"),
        "frequency_validation_sha256": digest(frequency_path) if frequency_path.exists() else None,
        "script_sha256": digest(Path(__file__)),
        "orbit_source": "per_group_tle",
        "frequency_observation": "TLE prediction + time_scale * DD-pilot residual",
        "metric": "sqrt(East_error^2 + North_error^2) at the Fengtai reference point",
        "unit": "km", "y_scale": y_scale,
        "symlog_linear_threshold_km": .001 if y_scale == "symlog" else None,
        "first_second": first_second, "middle_second": middle_second,
        "final_second": final_second, "groups": group_details,
        "replicates": 1, "smoothing": False, "failure_policy": "NaN gaps",
        "backend": "Python matplotlib", "formats": ["PNG", "PDF"],
    })

    position_table = "\n".join(
        f"| {r['nominal_age_days']} 天 | {r['actual_age_days']:.6f} | "
        f"{display(r['first_error_km'])} | {display(r['middle_error_km'])} | "
        f"{display(r['final_error_km'])} | {r['successful_position_epochs']} / "
        f"{r['failed_position_epochs']} | {r['boundary_count']} | {r['ill_conditioned_count']} |"
        for r in table_rows)
    epoch_table = "\n".join(
        f"| {r['nominal_age_days']} 天 | {r['tle_epoch_utc']} | {r['selection_cutoff_utc']} |"
        for r in table_rows)
    frequency_table = "\n".join(
        f"| {r['nominal_age_days']} 天 | {r['valid_observation_frames']} | "
        f"{r['failed_observation_frames']} | "
        f"{display(r['predicted_minus_pod_rmse_hz']) if r['predicted_minus_pod_rmse_hz'] is not None else '未提供'} | "
        f"{display(r['observed_minus_pod_rmse_hz']) if r['observed_minus_pod_rmse_hz'] is not None else '未提供'} |"
        for r in table_rows)
    scale_note = {
        "log": "纵轴为对数刻度，保留早期和后期误差的完整范围。",
        "symlog": "纵轴采用对称对数刻度，0–0.001 km 为线性段，以显式显示零误差。",
        "linear": "本轮全部定位历元失败，图中保留四组失败标注。",
    }[y_scale]
    terminal_errors = [r["final_error_km"] for r in table_rows]
    if any(value is None for value in terminal_errors):
        trend_note = "至少一组末端解算失败，不能据此完整排列四组末端定位误差。"
    elif all(a <= b for a, b in zip(terminal_errors, terminal_errors[1:])):
        trend_note = "本轮四组末端误差随 TLE 年龄增加而增大；该结论对应此次过境和单次配对噪声实现。"
    else:
        trend_note = "本轮四组末端误差没有随 TLE 年龄单调增加；图表保留实际计算结果。"
    report = f"""# SWARM-C：1、3、7、14 天旧 TLE 的 OTFS 多普勒定位比较

四组分别使用自己的旧 TLE 进行接收预补偿，并以同一条 TLE 经 SGP4 WGS72 传播的卫星位置和速度进行定位。**定位观测为 TLE 预补偿预测频移与 OTFS DD 导频残差之和，残差先恢复到原接收时间尺度。** POD 轨道和丰台终端真值用于共同接收 IQ 的生成与结果评估。

完整过境为 **{meta['start_utc']} 至 {meta['end_utc']}**，持续 {meta['duration_s']:.6f} s。四组处理逐帧相同的接收 IQ，{SNR_DB:g} dB AWGN，单次配对实验。载频 {FC/1e9:g} GHz、采样率 {FS/1e6:g} MHz、1024×128 OTFS、16-QAM、LDPC，每 0.2 s 一帧，噪声种子为 {SEED} 加帧序号。接收窗口由四组先验共同确定，本轮 IQ 不据此宣称与历史两组实验逐样本相同。

## 定位结果

| 名义 TLE 年龄 | 实际年龄/天 | 第 {first_second} 秒误差/km | 第 {middle_second} 秒误差/km | 第 {final_second} 秒误差/km | 成功/失败定位历元 | 边界命中 | 病态标记 |
|---|---:|---:|---:|---:|---:|---:|---:|
{position_table}

![四组 TLE 定位误差](position_error_comparison.png)

误差定义为相对丰台仿真参考点的 ENU 水平误差 √(E²+N²)，单位为 km。{scale_note} 全部逐秒结果直接来自 positions.csv，不平滑；失败历元显示为空隙。过境中点为第 {meta['duration_s']/2:.6f} 秒，表中采用最近的整数秒 {middle_second}。{trend_note}

## TLE 选择与轨道

各截止时刻为过境起点分别减去 1、3、7、14 天，从固定版本公开镜像中选择截止时刻之前最近的一条 TLE，未按定位误差选择。卫星编号为 39453（SWARM-C）；原始文件、校验位、传播状态、下载来源、下载时间及 SHA256 见 data/tle_age_comparison 下的星历和清单。来源为 SOrbitBench 公开镜像，不宣称直接登录 Space-Track 下载。

| 名义年龄 | 选用 TLE 历元 UTC | 选择截止时刻 UTC |
|---|---|---|
{epoch_table}

TLE 使用 SGP4 WGS72 传播，结合历史 IERS 地球定向数据完成 TEME→ITRS 转换。定位所需的候选终端到卫星视线、距离及距离变化率全部由对应组的 TLE 状态计算。POD 不替换定位方程中的 TLE 状态。

## 观测频率与解算

频率观测满足 `f_obs = f_TLE,ref + time_scale × f_DDpilot`，其中 `time_scale = 1 − dτ_ref/dt`。`f_DDpilot` 来自实际接收 IQ 的 DD 导频；POD 理论频率只作为诊断对照。以下 RMSE 在各组有效帧的实际测量时刻计算，各组有效帧集合可能不同。“TLE 预测−POD”比较的是粗略参考点上的 TLE 预补偿频率与丰台真值上的 POD 施加频率，因此同时包含参考点位置偏差和 TLE 轨道误差，不能解释为纯星历误差；“恢复观测−POD”才是接收测频恢复后的频率误差诊断。

| TLE 组 | 有效测频帧 | 失败测频帧 | TLE 预测−POD 频率 RMSE/Hz | 恢复观测−POD 频率 RMSE/Hz |
|---|---:|---:|---:|---:|
{frequency_table}

频率接近 POD 理论值，表示接收测频恢复了真实信道的多普勒信息。位置解算还依赖模型中的卫星位置和速度，因此频率误差较小并不自动意味着使用旧 TLE 时的位置误差较小。本次四组比较同时包含预补偿差异、有效观测集合差异与 TLE 定位轨道误差；上表频率 RMSE 是对测量链路的诊断。

累计至少 30 s 且至少 30 个有效帧后，每秒用此前全部有效观测进行 WLS，联合估计终端经度、纬度与常值频偏。固定椭球高 50 m，搜索范围 113–119°E、37–43°N，频偏范围 ±6 kHz。初始采用 0.25°网格及前五个候选的局部求解；后续热启动，每 30 s 重新网格检查，仅按加权观测残差选解。同步失败、解算失败、边界命中和病态诊断均保留。正式信号未额外注入硬件频偏。

丰台仿真真值为 116.294567°E、39.849772°N、椭球高 50 m；各组预补偿共同参考点为 116°E、40°N、50 m。终端真值只用于信号生成及解算后误差评估。

## 输出与复现

- `position_error_comparison.png` 与矢量 `position_error_comparison.pdf`：同一张四组比较图。
- `comparison_summary.csv`：四组 TLE 历元、实际年龄、早期/中点/末端误差及诊断计数。
- `positions.csv`：全部逐秒经纬度、频偏、误差和求解状态。
- `observations.csv`：全部逐帧预补偿量、导频残差、恢复观测、方差、时刻和同步状态。
- `positioning_manifest.json`、`run_manifest.json`、`figure_metadata.json`：输入与代码版本哈希；`frequency_validation.json`：接收频率相对 POD 的诊断。
- 首、中、末帧和失败帧 IQ 留在服务器；其余可按保存的输入、代码及固定种子重生成。

在服务器项目目录执行：

```bash
.venv/bin/python prepare_tle_ages.py
.venv/bin/python run_tle_ages.py --workers 12
.venv/bin/python solve_tle_ages.py
.venv/bin/python verify_tle_ages.py
.venv/bin/python render_tle_ages.py
```

仅从已保存的观测重算定位与图表时，执行后三条命令。原有两组 TLE 与 POD 定位结果保存在各自原目录，本次输出位于 results_tle_ages。
"""
    (out / "RESULTS.md").write_text(report, encoding="utf-8")
    print(json.dumps(group_details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
