"""Plot the POD-minus-TLE state error in the POD-defined RTN basis."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results_pod")
    out = parser.parse_args().out.resolve()
    meta = json.loads((ROOT / "data/pass.json").read_text())
    statistics = json.loads((out / "rtn_errors_summary.json").read_text())
    direct_path = out / "direct_comparison.json"
    direct = json.loads(direct_path.read_text()) if direct_path.exists() else None
    with (out / "rtn_errors.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(3, 2, figsize=(9.0, 7.1), sharex=True)
    fig.subplots_adjust(left=.10, right=.98, bottom=.085, top=.83, hspace=.20, wspace=.28)
    for group, color, style in (("tle7", "#2166AC", "-"), ("tle14", "#B35806", "--")):
        selected = [row for row in rows if row["group"] == group]
        t = np.array([float(row["elapsed_s"]) for row in selected])
        label = f'{meta["selected_tles"][group]["age_days"]:.3f}-day TLE'
        for i, axis in enumerate("RTN"):
            for j, (field, unit, scale) in enumerate(((f"dr_{axis}_m", "km", 1000),
                                                      (f"dv_{axis}_m_s", "m/s", 1))):
                y = np.array([float(row[field]) for row in selected]) / scale
                assert np.isfinite(y).all()
                axes[i,j].plot(t, y, color=color, ls=style, lw=1.5, label=label)
                axes[i,j].set_ylabel(f"{axis} error ({unit})")
    for ax in axes.flat:
        ax.grid(alpha=.18)
        ax.set_xlim(0, meta["duration_s"])
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[0,0].set_title("Position difference", loc="left", fontsize=11)
    axes[0,1].set_title("Inertial velocity difference", loc="left", fontsize=11)
    for ax in axes[2]:
        ax.set_xlabel("Time since rise (s)")
    figure_title = "SWARM-C orbit error  /  POD minus SGP4(TLE)" if direct else "SWARM-C orbit error  /  POD minus TLE"
    fig.suptitle(figure_title, y=.98, fontsize=14)
    fig.text(.5, .931, "RTN axes defined by the POD orbit in GCRS", ha="center", fontsize=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5,.914), ncol=2, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"rtn_errors.{ext}", dpi=300)
    plt.close(fig)
    dump(out / "rtn_figure_metadata.json", dict(
        source_csv_sha256=digest(out / "rtn_errors.csv"),
        summary_sha256=digest(out / "rtn_errors_summary.json"),
        script_sha256=digest(Path(__file__)), sign="POD minus TLE", basis="POD GCRS RTN",
        position_unit="km", velocity_unit="m/s", smoothing=False, formats=["PNG", "PDF"]))

    table = []
    details = []
    for key in ("tle7", "tle14"):
        group = statistics["groups"][key]
        age = meta["selected_tles"][key]["age_days"]
        for axis in "RTN":
            p = group[f"position_{axis}_m"]
            v = group[f"velocity_{axis}_m_s"]
            table.append(f"| {age:.3f} 天 | {axis} | {p['mean']/1000:.5f} | "
                         f"{p['rms']/1000:.5f} | {p['min']/1000:.5f} ～ {p['max']/1000:.5f} | "
                         f"{v['mean']:.4f} | {v['rms']:.4f} |")
        timing = group["equivalent_along_track_time_s"]
        details.append(
            f"- {age:.3f} 天组的三维位置误差 RMS 为 {group['position_norm_m']['rms']/1000:.5f} km，"
            f"惯性速度矢量误差 RMS 为 {group['velocity_norm_m_s']['rms']:.4f} m/s。"
            f"T 分量占位置误差平方和的 {100*group['along_track_position_energy_fraction']:.5f}%。"
            f"沿轨位移除以 POD 横向速度得到的等效时间偏差为 "
            f"{timing['min']:.4f} ～ {timing['max']:.4f} s。")
    propagation_note = ""
    if direct:
        checks = []
        for key, group in direct["groups"].items():
            nodes = group["direct_minus_cached_nodes"]["position_norm_m"]["max"]
            between = group["direct_minus_cached_interpolation"]["position_norm_m"]["max"]
            checks.append(f"- {group['age_days_at_pass_start']:.3f} 天组重新传播在原缓存节点的位置最大差为 {nodes:.3g} m，"
                          f"0.2 秒网格上与缓存插值的位置最大差为 {between:.6g} m。")
        propagation_note = (
            f"本次从原始两行根数重新执行 SGP4 {direct['sgp4_version']}，采用 WGS72 常数。"
            "在每个比较时刻直接传播，TEME 结果经历史 IERS-B 转到 ITRS 后与重新读取的原始 POD SP3 比较。"
            "随后将两组状态统一转换到 GCRS 计算 RTN 分量。模型、时标、输入哈希和逐项校验记录在 direct_comparison.json。\n\n"
            + "\n".join(checks) + "\n")
    report = f"""# POD − TLE 的 RTN 轨道误差

{propagation_note}

分析同一次完整过境，UTC {meta['start_utc']} 至 {meta['end_utc']}，共 {meta['duration_s']:.3f} 秒。两组星历年龄分别为 {meta['selected_tles']['tle7']['age_days']:.6f} 天和 {meta['selected_tles']['tle14']['age_days']:.6f} 天。两组均在相同的 0.2 秒采样网格上比较，并补充精确过境终点。

两组位置误差均主要集中在 T 沿轨方向，其平方和占比超过 99.8%。本次 TLE 与 POD 的差异以沿轨相位偏差为主。

## 坐标定义与误差符号

全部有符号误差取 POD 减 TLE。正 R 指向地心外，正 N 沿 POD 轨道角动量方向，正 T 沿轨道内的顺行横向方向。以 POD 的惯性位置和速度构建 R = r/|r|，N = (r×v)/|r×v|，T = N×R。

原始星历状态为 ITRS 地固系。计算使用下载时保存的历史 IERS-B 地球定向数据，将 POD 与 TLE 的同一时刻位置及速度转换为 GCRS，再将状态差投影到 POD 定义的 RTN 基底。速度曲线表示惯性速度矢量差在瞬时 RTN 上的分量。RTN 基底随时间旋转，其位置分量时间导数还需要包含基底变化项。

输入沿用项目中 POD IGS20 与 ITRS 的框架处理，未额外施加框架实现间的 Helmert 变换。ITRS 与 GCRS 的位置差模长、状态往返转换、RTN 正交性和历史 IERS 覆盖均已核验。惯性速度差包含地固到惯性转换的速度项，其数值会与此前地固系速度差有所差别。

![RTN 轨道误差](rtn_errors.png)

## 数值结果

下表均为整次过境采样的统计量。均值和范围保留符号，RMS 反映误差幅度。

| TLE 年龄 | 方向 | 位置均值/km | 位置 RMS/km | 位置范围/km | 速度均值/(m/s) | 速度 RMS/(m/s) |
|---|---|---:|---:|---|---:|---:|
{chr(10).join(table)}

{chr(10).join(details)}

当 T 分量为负，表示 TLE 卫星相对 POD 沿轨超前。T 分量为正表示 TLE 沿轨滞后。等效时间偏差使用 Δr_T/v_POD,T 计算，是局部沿轨相位差的近似时间表达。该计算本身不能确定轨道偏差的物理来源，时间系统处理记录见 data/pass.json。

沿轨相位偏差同时改变位置矢量和速度方向。对于近圆轨道，同一段轨迹上的相位偏移会产生较大的径向速度差，因此位置的 T 分量和速度的 R 分量应结合查看。

## 与当前定位配置的关系

当前定位使用 POD 卫星位置和速度，观测来自旧 TLE 预补偿与 OTFS 导频残余频移相加。RTN 轨道误差表征前端预补偿先验的偏差。当前解算器的卫星几何由 POD 提供，接收测频误差通过观测进入定位。第 648 秒的水平误差分别为约 124.86 m 和 168.23 m，具体记录见项目 results_pod/position_summary.json。

原始 RTN 分量在 rtn_errors.csv，统计与坐标校验在 rtn_errors_summary.json，图源校验信息在 rtn_figure_metadata.json。运行 analyze_rtn_errors.py 后运行 render_rtn_errors.py 可复现。

RTN 坐标定义参考 CCSDS《Navigation Data—Definitions and Conventions》第 4.3.7.4 节。速度转换按照 Astropy 对坐标架转动的处理。[CCSDS 定义](https://ccsds.org/Pubs/500x0g4.pdf) · [Astropy 速度变换](https://docs.astropy.org/en/stable/coordinates/velocities.html#finite-difference-transformations)
"""
    (out / "RTN_ANALYSIS.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
