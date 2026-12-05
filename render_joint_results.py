"""Render waveform delay/Doppler localization and its matched-frame control."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from common import C, FC, FS, ROOT, SEED, SNR_DB, digest, dump


GROUPS = ('tle1', 'tle3', 'tle7', 'tle14')
METHODS = ('joint', 'doppler_same_frames')
COLORS = ('#0072B2', '#009E73', '#D55E00', '#CC79A7')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def number(value):
    if value is None or value == '':
        return None
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f'Nonfinite output: {value!r}')
    return result


def text(value, digits=3):
    return '失败/未提供' if value is None else f'{value:.{digits}f}'


def legend_number(value):
    return 'failed' if value is None else f'{value:.3f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'results_joint')
    parser.add_argument('--data', type=Path, default=ROOT/'data/tle_age_comparison')
    args = parser.parse_args()
    out, data = args.out.resolve(), args.data.resolve()
    meta = read_json(data/'pass.json')
    manifest = read_json(out/'positioning_manifest.json')
    summary = read_json(out/'position_summary.json')
    run = read_json(out/'run_manifest.json')
    verification = read_json(out/'verification.json')
    if manifest['status'] != 'complete' or manifest['orbit_source'] != 'per_group_tle':
        raise ValueError('Completed per-group TLE localization is required')
    if verification['status'] not in ('passed', 'passed_with_diagnostics'):
        raise ValueError('Result verification has not passed')
    if set(meta['selected_tles']) != set(GROUPS):
        raise ValueError('Expected four historical TLE ages')
    positions, observations = read_csv(out/'positions.csv'), read_csv(out/'observations.csv')
    if {(r['group'], r['method']) for r in positions} != {(g, m) for g in GROUPS for m in METHODS}:
        raise ValueError('Missing group/method in position table')
    measurement_path = out/'measurement_validation.json'
    diagnostics = read_json(measurement_path).get('groups', {}) if measurement_path.exists() else {}
    first, middle, final = 30, round(meta['duration_s']/2), int(np.floor(meta['duration_s']))
    schedule = np.arange(first, final+1)
    middle_index = int(np.flatnonzero(schedule == middle)[0])

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': .8, 'legend.frameon': False, 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    fig.subplots_adjust(left=.10, right=.975, top=.87, bottom=.29)
    rows, age_handles, age_labels, valid_errors = [], [], [], []
    for group, color in zip(GROUPS, COLORS):
        tle = meta['selected_tles'][group]
        row = dict(group=group, nominal_age_days=int(group[3:]), actual_age_days=float(tle['age_days']),
                   tle_epoch_utc=tle['epoch_utc'], first_second=first, middle_second=middle, final_second=final)
        frame_rows = [r for r in observations if r['group'] == group]
        paired = [r for r in frame_rows if r['status'] == 'ok' and r.get('timing_status') == 'ok']
        if len(paired) != run['joint_valid_counts'][group]:
            raise ValueError(f'Paired observation count mismatch: {group}')
        row.update(total_frames=len(frame_rows), paired_valid_frames=len(paired),
                   receiver_failed_frames=sum(r['status'] != 'ok' for r in frame_rows),
                   timing_failed_frames=sum(r['status'] == 'ok' and r.get('timing_status') != 'ok' for r in frame_rows),
                   synchronization_failure_frames=sum(r['status'] != 'ok' and
                       any(message in r.get('message', '') for message in ('Frame acquisition failed', 'Energy acquisition failed'))
                       for r in frame_rows))
        selected_by_method = {}
        for method, style in (('joint', '-'), ('doppler_same_frames', '--')):
            prefix = 'joint' if method == 'joint' else 'doppler'
            selected = sorted((r for r in positions if r['group'] == group and r['method'] == method),
                              key=lambda r: int(r['elapsed_s']))
            selected_by_method[method] = selected
            np.testing.assert_array_equal([int(r['elapsed_s']) for r in selected], schedule)
            good = np.array([r['status'] == 'ok' for r in selected])
            errors = np.array([float(r['horizontal_error_km']) if ok else np.nan for r, ok in zip(selected, good)])
            if not np.isfinite(errors[good]).all() or np.any(errors[good] < 0):
                raise ValueError(f'Invalid successful error: {group}/{method}')
            counts = summary[group][method]
            if int(good.sum()) != counts['solution_count'] or int((~good).sum()) != counts['failed_count']:
                raise ValueError(f'Solution summary mismatch: {group}/{method}')
            valid_errors.extend(errors[good].tolist())
            ax.plot(schedule, errors, color=color, linestyle=style, linewidth=1.5,
                    alpha=1.0 if method == 'joint' else .8)
            if good[-1]:
                ax.plot(final, errors[-1], marker='o' if method == 'joint' else 's',
                        markersize=3.5, color=color, markerfacecolor=color if method == 'joint' else 'white')
            for checkpoint, index in (('first', 0), ('middle', middle_index), ('final', -1)):
                row[f'{prefix}_{checkpoint}_error_km'] = float(errors[index]) if good[index] else None
            for field in ('solution_count', 'failed_count', 'boundary_count', 'ill_conditioned_count'):
                row[f'{prefix}_{field}'] = int(counts[field])
            if method == 'joint':
                for field in ('clock_bias_m', 'clock_drift_mps', 'frequency_bias_hz',
                              'range_rms_m', 'frequency_rms_hz', 'range_cost', 'frequency_cost'):
                    row['joint_final_'+field] = number(selected[-1].get(field)) if good[-1] else None
        np.testing.assert_array_equal(
            [int(r['observation_count']) for r in selected_by_method['joint']],
            [int(r['observation_count']) for r in selected_by_method['doppler_same_frames']])
        jr, dr = row['joint_final_error_km'], row['doppler_final_error_km']
        row['final_joint_over_doppler_ratio'] = jr/dr if jr is not None and dr is not None and dr > 0 else None
        group_diagnostic = diagnostics.get(group, {})
        row['range_observation_rmse_m'] = number(group_diagnostic.get('range_error_m', {}).get('rmse'))
        row['frequency_observation_rmse_hz'] = number(group_diagnostic.get('frequency_error_hz', {}).get('rmse'))
        rows.append(row)
        age_handles.append(Line2D([], [], color=color, linewidth=2.2))
        age_labels.append(f"{row['actual_age_days']:.3f} d | final J {legend_number(jr)} / D {legend_number(dr)} km")

    scale = 'log' if valid_errors and min(valid_errors) > 0 else ('symlog' if valid_errors else 'linear')
    ax.set_yscale(scale, **({'linthresh': .001} if scale == 'symlog' else {}))
    label = 'Horizontal position error (km' + ('; log scale)' if scale == 'log' else
            '; symmetric-log scale)' if scale == 'symlog' else ')')
    ax.set(xlabel='Elapsed observation time (s)', ylabel=label,
           xlim=(0, meta['duration_s']+max(8., .02*meta['duration_s'])))
    if not valid_errors:
        ax.text(.5, .5, 'No successful position solutions', transform=ax.transAxes, ha='center')
    ax.grid(alpha=.18)
    ax.set_title('Own TLE orbit for localization | same paired valid frames', loc='left', fontsize=11)
    fig.suptitle(f'SWARM-C / Fengtai | {SNR_DB:g} dB AWGN | identical received IQ', y=.97, fontsize=12)
    method_handles = [Line2D([], [], color='#333333', linewidth=1.7, linestyle=s) for s in ('-', '--')]
    fig.legend(method_handles, ['Joint delay + Doppler (J)', 'Doppler only, matched frames (D)'],
               loc='center', bbox_to_anchor=(.54, .175), ncol=2, fontsize=9, handlelength=3)
    fig.legend(age_handles, age_labels, loc='center', bbox_to_anchor=(.54, .085),
               ncol=2, fontsize=8.6, handlelength=2.2, columnspacing=1.5)
    for extension in ('png', 'pdf'):
        fig.savefig(out/f'position_error_joint_vs_doppler.{extension}', dpi=300)
    plt.close(fig)
    with (out/'comparison_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(out/'figure_metadata.json', dict(
        source_csv_sha256=digest(out/'positions.csv'), observations_sha256=digest(out/'observations.csv'),
        positioning_manifest_sha256=digest(out/'positioning_manifest.json'),
        pass_metadata_sha256=digest(data/'pass.json'), verification_sha256=digest(out/'verification.json'),
        measurement_validation_sha256=digest(measurement_path) if measurement_path.exists() else None,
        script_sha256=digest(Path(__file__)), orbit_source='per_group_tle', methods=list(METHODS),
        metric='sqrt(East_error^2 + North_error^2) at the Fengtai reference point', unit='km', y_scale=scale,
        symlog_linear_threshold_km=.001 if scale == 'symlog' else None,
        replicates=1, smoothing=False, failure_policy='NaN gaps', backend='Python matplotlib',
        formats=['PNG', 'PDF'], same_paired_valid_frames=True, groups={r['group']: r for r in rows}))

    result_table = '\n'.join(f"| {r['actual_age_days']:.6f} | {text(r['joint_middle_error_km'])} | "
        f"{text(r['doppler_middle_error_km'])} | {text(r['joint_final_error_km'])} | "
        f"{text(r['doppler_final_error_km'])} | {text(r['final_joint_over_doppler_ratio'])} |" for r in rows)
    observation_table = '\n'.join(f"| {r['nominal_age_days']} 天 | {r['paired_valid_frames']} | "
        f"{r['receiver_failed_frames']} | {r['timing_failed_frames']} | {text(r['range_observation_rmse_m'], 4)} | "
        f"{text(r['frequency_observation_rmse_hz'], 4)} |" for r in rows)
    clock_table = '\n'.join(f"| {r['nominal_age_days']} 天 | {text(r['joint_final_clock_bias_m'])} | "
        f"{text(r['joint_final_clock_drift_mps'], 6)} | {text(r['joint_final_frequency_bias_hz'])} | "
        f"{text(r['joint_final_range_rms_m'])} | {text(r['joint_final_frequency_rms_hz'])} |" for r in rows)
    status_table = '\n'.join(f"| {r['nominal_age_days']} 天 | {r['joint_solution_count']} / {r['joint_failed_count']} | "
        f"{r['doppler_solution_count']} / {r['doppler_failed_count']} | {r['joint_boundary_count']} / "
        f"{r['doppler_boundary_count']} | {r['joint_ill_conditioned_count']} / {r['doppler_ill_conditioned_count']} |" for r in rows)
    comparisons = [r['final_joint_over_doppler_ratio'] for r in rows]
    if any(value is None for value in comparisons):
        conclusion = '至少一组末端结果无法形成完整比值，按原状态保留。'
    else:
        improved = sum(value < 1 for value in comparisons)
        conclusion = f'本次单次配对实验中，{improved}/4 组的联合定位末端误差小于同帧纯多普勒对照。'
    scale_note = {'log': '纵轴为对数刻度，完整保留早期和后期误差范围。',
                  'symlog': '纵轴为对称对数刻度，0–0.001 km 为线性段，以保留零误差。',
                  'linear': '所有定位均失败，图中保留失败标注。'}[scale]
    report = f'''# SWARM-C：时延–多普勒联合定位与纯多普勒对照

四组采用实际年龄为 1、3、7、14 天附近的历史 TLE。每组均以自己的 TLE 经 SGP4 WGS72 传播、TEME→ITRS 转换后的卫星状态进行预补偿和定位。**时延来自接收波形的已知同步序列；多普勒来自原 OTFS DD 导频。** POD 仅生成信道并评估观测及位置误差，不提供联合定位测量。

完整过境为 {meta['start_utc']} 至 {meta['end_utc']}，持续 {meta['duration_s']:.6f} s。四组及历史纯多普勒实验逐帧 IQ 哈希一致，30 dB AWGN，随机种子 {SEED} 加帧序号。载频 {FC/1e9:g} GHz、采样率 {FS/1e6:g} MHz、1024×128 OTFS、16-QAM、LDPC，0.2 s 一帧。

## 结果与公平对照

实线为联合定位，虚线为在同一组相同有效帧上重新求解的纯多普勒定位。两种方法都从累计 30 s 且至少 30 个配对有效帧开始，每秒累积此前全部配对有效帧，站高固定为 50 m。联合定位某次求解失败时，该历元留空，不用纯多普勒或真值填补。

| TLE 实际年龄/天 | 联合 {middle} s/km | 纯多普勒 {middle} s/km | 联合 {final} s/km | 纯多普勒 {final} s/km | 末端联合/纯多普勒 |
|---|---:|---:|---:|---:|---:|
{result_table}

![时延多普勒联合定位与同帧纯多普勒对照](position_error_joint_vs_doppler.png)

误差为相对丰台仿真真值的 ENU 水平误差 √(E²+N²)，单位 km。{scale_note} 图中直接显示 positions.csv 的逐秒结果，不平滑。{conclusion} 这是一轮噪声实现及一次过境的比较，不能预设联合定位或较新 TLE 在所有条件下都更准确。

| TLE 组 | 配对有效帧 | 接收/测频失败帧 | 测频成功但测时延失败帧 | 时延换算距离相对 POD 的 RMSE/m | 多普勒观测相对 POD 的 RMSE/Hz |
|---|---:|---:|---:|---:|---:|
{observation_table}

上述 POD 对照仅用于事后评估，位置解算没有读取 POD 状态。接收失败包括同步失败和 DD 导频不可用；细分同步失败数量见 comparison_summary.csv，逐帧原始原因见 observations.csv。原始纯多普勒结果 results_tle_ages 保留不变，主图虚线为当前配对帧集合下重算的对照。

## 两种观测与联合模型

已知 UTC 发射计划和公开同步序列的发送偏移；对接收同步序列拟合分数样点延迟、复增益和作为干扰参数的残余频率。同步序列两端排除 256 样点，避免两次 sinc 插值的邻接字段泄漏。拟合得到的到达位置经 TLE 预补偿时间变换的逆映射恢复到原接收时间：

`rho_obs = C * (t_receive_sync - t_transmit_sync)`

`f_obs = f_TLE,ref + time_scale * f_DDpilot`，其中 `time_scale = 1 - range_rate_TLE,ref / C`。

时延测量时刻在同步序列中部，多普勒时刻在载荷 DD 导频有效中心；各自分别查询同组 TLE 的卫星状态，不把两个时刻混用。同步序列拟合的频率只用于测时延，正式多普勒观测保持原 DD 导频结果。

联合未知量为 `[经度, 纬度, b0_m, q_mps]`，参考时刻取过境起点。设 TLE 模型的距离和距离变化率为 r、rdot，则：

`rho_model = r + b0_m + q_mps * (t_range - t_reference)`

`f_model = -FC / C * (rdot + q_mps)`

采用共享时钟漂移假设：`clock_bias_s=b0_m/C`，`clock_drift_s_per_s=q_mps/C`，`frequency_bias_hz=-FC/C*q_mps`，不另加独立振荡器频偏。正式 IQ 没有注入额外钟偏或钟漂；旧 TLE 条件下非零时钟估计可能吸收轨道或模型误差，不能解释成已测到真实硬件时钟故障。

| TLE 组 | 末端 b0/m | 末端 q/(m/s) | 对应频偏/Hz | 联合模型距离拟合 RMS/m | 联合模型频率拟合 RMS/Hz |
|---|---:|---:|---:|---:|---:|
{clock_table}

联合目标函数是时延换算距离残差和频率残差各自除以测量标准差后的平方和。采用对角协方差近似；同步与 DD 导频样本分离并不保证公共捕获、预补偿后完全独立，当前没有估计残余互协方差。测时延方差由剖除复增益和频率干扰参数后的局部信息量计算，并使用预先固定的 0.05 样点标准差下限（约 {C/FS*.05:.3f} m，另按逆时间变换尺度恢复）。该下限用于数值与插值误差保护，不依据 POD 真值或定位结果调整。

搜索范围为 113–119°E、37–43°N，b0 范围 ±300 km，q 范围对应频偏 ±6 kHz。初始 0.25°网格先解析消除两个线性时钟参数，取五个最优候选作有界局部优化；之后热启动，每 30 s 重新网格检查。选解依据是加权观测残差，无真值选支。高精度时延不能消除旧 TLE 的轨道误差。本轮保持预设权重，并分别保存距离与频率拟合残差，以便检查模型失配。

| TLE 组 | 联合成功/失败历元 | 纯多普勒成功/失败历元 | 边界命中（联合/纯） | 病态标记（联合/纯） |
|---|---:|---:|---:|---:|
{status_table}

联合局部优化对所有组和历元统一使用每候选 {manifest['parameters']['joint_max_function_evaluations']} 次函数评估上限。初次 500 次预算导致部分短弧段未收敛；初次结果及源码保存在 optimization_budget_500/，不能将这类失败解释为观测无法定位。提高预算没有改变观测、权重、参数边界或按残差选解的规则。

测距链路相对 POD 的毫米级误差，仅适用于此处已知 UTC、无额外信道误差的软件模型，不代表实际设备测距精度。旧 TLE 定位模型的距离拟合 RMS 仍显著大于接收测距误差，显示轨道模型失配。当前权重只描述接收测量噪声，未加入星历误差协方差，因此距离项会强烈约束解；它并不能修正错误的卫星位置和速度。这也解释了加入时延后末端位置误差没有普遍大幅降低。

## 模型边界与复现

沿用接收时刻几何信道 `x(t-r(t)/C) * exp(-j*2*pi*FC*r(t)/C)`，保持原多普勒实验一致；未另加卫星发射时刻光行时迭代、相对论、多径、大气或硬件误差。使用同一已知 UTC 发射计划。丰台真值仅在生成与评估中使用。原联合伪距/多普勒项目的参考代码和版本在 provenance/joint_reference，具体迁移说明见 JOINT_LOCALIZATION.md。

服务器项目目录执行 `bash run_joint_localization.sh`；已有 observations.csv 时可依次运行 `.venv/bin/python solve_joint_positions.py`、`.venv/bin/python verify_joint_results.py`、`.venv/bin/python render_joint_results.py`。来源输入或科学源码改变后，接收器拒绝混用旧帧。

输出包括 positions.csv、observations.csv、comparison_summary.csv、一张 PNG/矢量 PDF、输入与源码哈希清单、verification.json、measurement_validation.json。首中末及失败帧 IQ 保留在服务器；其他 IQ 由固定输入重新生成。验证状态为 {verification['status']}。测频保留性、IQ 哈希及各组定位模型核验详见验证记录。
'''
    (out/'RESULTS.md').write_text(report, encoding='utf-8')
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
