"""Render verified NTN positioning as static-receiver convergence trajectories."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from common import ROOT, digest, dump

GROUPS = ('tle1', 'tle3', 'tle7', 'tle14')
METHODS = ('joint', 'doppler_same_frames')
COLORS = ('#0072B2', '#009E73', '#D55E00', '#CC79A7')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def flag(value):
    return str(value).lower() in ('true', '1')


def finite(value):
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f'Nonfinite result: {value}')
    return number


def display(value, digits=3):
    return '无有效结果' if value is None else f'{value:.{digits}f}'


def check_hashes(out, manifest, names):
    for name in names:
        if digest(out/name) != manifest['outputs'][name]:
            raise ValueError(f'Changed output: {name}')


def validated_series(positions, summary):
    expected = {(g, m) for g in GROUPS for m in METHODS}
    if {(r['group'], r['method']) for r in positions} != expected:
        raise ValueError('Expected all four TLE groups and both methods')
    series, reference_schedule = {}, None
    for group in GROUPS:
        for method in METHODS:
            rows = sorted((r for r in positions if r['group'] == group and r['method'] == method),
                          key=lambda r: finite(r['elapsed_s']))
            schedule = np.array([finite(r['elapsed_s']) for r in rows])
            if not len(rows) or (len(rows) > 1 and not np.all(np.diff(schedule) == 1)):
                raise ValueError(f'Invalid one-second schedule: {group}/{method}')
            if reference_schedule is None:
                reference_schedule = schedule
            else:
                np.testing.assert_array_equal(schedule, reference_schedule)
            good = np.array([r['status'] == 'ok' for r in rows])
            errors = np.array([1000*finite(r['horizontal_error_km']) if ok else np.nan
                               for r, ok in zip(rows, good)])
            east = np.array([finite(r['east_error_m']) if ok else np.nan for r, ok in zip(rows, good)])
            north = np.array([finite(r['north_error_m']) if ok else np.nan for r, ok in zip(rows, good)])
            np.testing.assert_allclose(errors[good], np.hypot(east[good], north[good]), rtol=1e-10, atol=1e-7)
            counts = summary[group][method]
            if int(good.sum()) != counts['solution_count'] or int((~good).sum()) != counts['failed_count']:
                raise ValueError(f'Position summary mismatch: {group}/{method}')
            series[group, method] = dict(rows=rows, time=schedule, good=good, error=errors, east=east, north=north)
        np.testing.assert_array_equal(
            [int(r['observation_count']) for r in series[group, METHODS[0]]['rows']],
            [int(r['observation_count']) for r in series[group, METHODS[1]]['rows']])
    return series


def save_figure(fig, out, name):
    for extension in ('png', 'pdf'):
        fig.savefig(out/f'{name}.{extension}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT/'data/tle_age_comparison')
    args = parser.parse_args(argv)
    out, data = args.out.resolve(), args.data.resolve()
    run = read_json(out/'run_manifest.json')
    manifest = read_json(out/'positioning_manifest.json')
    verification = read_json(out/'verification.json')
    summary = read_json(out/'position_summary.json')
    meta = read_json(data/'pass.json')
    measurement = read_json(out/'measurement_summary.json')['groups']
    if run['status'] != 'complete' or manifest['status'] != 'complete':
        raise ValueError('Completed reception and positioning are required')
    if manifest['orbit_source'] != 'per_group_tle':
        raise ValueError('Expected independent historical TLE localization')
    if verification['status'] not in ('passed', 'passed_with_diagnostics'):
        raise ValueError('Position verification has not passed')
    for name, key in (('positions.csv', 'positions_sha256'), ('observations.csv', 'observations_sha256')):
        if verification.get(key) != digest(out/name):
            raise ValueError(f'Verification is stale for {name}; rerun verify_ntn_positions.py')
    check_hashes(out, manifest, ('positions.csv', 'position_summary.json'))
    check_hashes(out, run, ('observations.csv', 'channel_metrics.csv', 'measurement_summary.json'))
    for name, path in (('run_manifest', out/'run_manifest.json'), ('pass_metadata', data/'pass.json')):
        if digest(path) != manifest['sources'][name]['sha256']:
            raise ValueError(f'Position input changed: {name}')
    positions = read_csv(out/'positions.csv')
    series = validated_series(positions, summary)
    metrics = read_csv(out/'channel_metrics.csv')
    launches = np.array([finite(r['launch_s'])-meta['start_s'] for r in metrics])
    measured_snr = [finite(r['measured_snr_db']) for r in metrics if r.get('measured_snr_db')]
    snr_range = (min(measured_snr), max(measured_snr)) if measured_snr else None
    config = run['channel_config']
    scenario = run['scenario']
    range_source = run.get('range_source', 'sync')
    if manifest.get('range_source', 'sync') != range_source:
        raise ValueError('Reception and positioning pseudorange sources differ')
    range_label = 'DD pilot pseudorange' if range_source == 'dd_pilot' else 'Sync pseudorange'
    range_text = 'DD 域导频分数时延伪距' if range_source == 'dd_pilot' else '同步序列分数时延伪距'
    mask = finite(run['min_elevation_deg'])
    if config['noise_model'] == 'reference_snr':
        noise_label = f"Reference SNR {config['reference_snr_db']:g} dB at {config['reference_range_m']/1e3:g} km"
    else:
        noise_label = f"Link budget: EIRP {config['eirp_dbw']:g} dBW, NF {config['noise_figure_db']:g} dB"
    subtitle = f"{scenario} | {range_label} | elevation >= {mask:g} deg\n{noise_label}"
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42})

    fig, ax = plt.subplots(figsize=(9.2, 7.0))
    fig.subplots_adjust(bottom=.21, top=.87)
    handles, labels = [], []
    for group, color in zip(GROUPS, COLORS):
        s = series[group, 'joint']
        ax.plot(s['east']/1000, s['north']/1000, color=color, lw=1.4)
        valid = np.flatnonzero(s['good'])
        if len(valid):
            first, last = valid[0], valid[-1]
            ax.plot(s['east'][first]/1000, s['north'][first]/1000, 'o', color=color, mfc='white', ms=6)
            ax.plot(s['east'][last]/1000, s['north'][last]/1000, 's', color=color, ms=5)
        handles.append(Line2D([], [], color=color, lw=2))
        labels.append(f"TLE {meta['selected_tles'][group]['age_days']:.3f} d")
    ax.plot(0, 0, '*', color='#222222', ms=13, zorder=5)
    ax.axhline(0, color='#888888', lw=.6, alpha=.5)
    ax.axvline(0, color='#888888', lw=.6, alpha=.5)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set(xlabel='East error from fixed receiver (km)', ylabel='North error from fixed receiver (km)')
    ax.grid(alpha=.2)
    fig.suptitle('SWARM-C | joint delay + Doppler position convergence', y=.97, fontsize=13)
    ax.set_title(subtitle, fontsize=9, pad=12)
    handles += [Line2D([], [], color='#222222', marker='*', ls='', ms=11),
                Line2D([], [], color='#555555', marker='o', mfc='white', ls='', ms=6),
                Line2D([], [], color='#555555', marker='s', ls='', ms=5)]
    labels += ['True fixed receiver', 'First valid estimate', 'Last valid estimate']
    fig.legend(handles, labels, loc='lower center', ncol=4, bbox_to_anchor=(.5, .055), fontsize=8.5)
    fig.text(.5, .022, 'Static receiver: these curves show successive estimates, not physical movement. No smoothing.',
             ha='center', fontsize=8)
    save_figure(fig, out, 'position_trajectory')

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 10.0))
    fig.subplots_adjust(left=.10, right=.98, bottom=.14, top=.87, wspace=.29, hspace=.37)
    detail_views = {}
    for ax, group, color in zip(axes.flat, GROUPS, COLORS):
        s = series[group, 'joint']
        valid = np.flatnonzero(s['good'])
        ax.set_title(f"TLE {meta['selected_tles'][group]['age_days']:.3f} d | local zoom", fontsize=10)
        ax.set(xlabel='East error from fixed receiver (m)', ylabel='North error from fixed receiver (m)')
        ax.grid(alpha=.2)
        ax.ticklabel_format(style='plain', useOffset=False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=8)
        if not len(valid):
            ax.text(.5, .5, 'No successful position solutions', transform=ax.transAxes, ha='center')
            detail_views[group] = None
            continue
        x, y = s['east'][valid], s['north'][valid]
        center_x, center_y = float((x.min()+x.max())/2), float((y.min()+y.max())/2)
        half_span = .62*max(float(np.ptp(x)), float(np.ptp(y)), 1.)
        xlim, ylim = [center_x-half_span, center_x+half_span], [center_y-half_span, center_y+half_span]
        ax.plot(s['east'], s['north'], color=color, lw=1.3)
        first, last = valid[0], valid[-1]
        ax.plot(s['east'][first], s['north'][first], 'o', color=color, mfc='white', ms=6, zorder=4)
        ax.plot(s['east'][last], s['north'][last], 's', color=color, ms=5, zorder=4)
        truth_visible = bool(xlim[0] <= 0 <= xlim[1] and ylim[0] <= 0 <= ylim[1])
        if truth_visible:
            ax.plot(0, 0, '*', color='#222222', ms=12, zorder=5)
        else:
            ax.text(.02, .025, 'True receiver (0,0) outside this view', transform=ax.transAxes,
                    fontsize=7.5, color='#444444', bbox=dict(facecolor='white', alpha=.8, edgecolor='none'))
        ax.set(xlim=xlim, ylim=ylim)
        ax.set_aspect('equal', adjustable='box')
        detail_views[group] = dict(xlim_m=xlim, ylim_m=ylim, truth_visible=truth_visible)
    fig.suptitle('SWARM-C | local zoom of joint position convergence', y=.97, fontsize=13)
    fig.text(.5, .925, subtitle, ha='center', fontsize=9)
    detail_handles = [Line2D([], [], color='#555555', marker='o', mfc='white', ls='', ms=6),
                      Line2D([], [], color='#555555', marker='s', ls='', ms=5)]
    fig.legend(detail_handles, ['First valid estimate', 'Last valid estimate'],
               loc='lower center', bbox_to_anchor=(.5, .065), ncol=2, fontsize=9)
    fig.text(.5, .037, 'Absolute ENU errors in meters; each panel has its own limits and equal axis scales.',
             ha='center', fontsize=8)
    fig.text(.5, .015, 'Successive estimates of one fixed receiver, not motion. No smoothing or recentering.',
             ha='center', fontsize=8)
    save_figure(fig, out, 'position_trajectory_detail')

    fig, ax = plt.subplots(figsize=(10.4, 6.4))
    fig.subplots_adjust(bottom=.25, top=.85, left=.10, right=.97)
    all_errors = []
    for group, color in zip(GROUPS, COLORS):
        for method, style in zip(METHODS, ('-', '--')):
            s = series[group, method]
            ax.plot(s['time'], s['error'], color=color, ls=style, lw=1.4,
                    alpha=1 if method == 'joint' else .8)
            all_errors.extend(s['error'][s['good']])
    scale = 'log' if all_errors and min(all_errors) > 0 else 'linear'
    ax.set_yscale(scale)
    ax.set(xlabel='Elapsed time from original pass start (s)', ylabel=f'Horizontal position error (m; {scale} scale)')
    times = series[GROUPS[0], METHODS[0]]['time']
    ax.set_xlim(times[0]-.5, times[-1]+.5)
    ax.grid(alpha=.2, which='both')
    fig.suptitle('SWARM-C | joint localization and matched-frame Doppler control', y=.97, fontsize=13)
    ax.set_title(subtitle, fontsize=9, pad=12)
    group_handles = [Line2D([], [], color=c, lw=2) for c in COLORS]
    group_labels = [f"TLE {meta['selected_tles'][g]['age_days']:.3f} d" for g in GROUPS]
    method_handles = [Line2D([], [], color='#333333', lw=1.6, ls=style) for style in ('-', '--')]
    fig.legend(method_handles, ['Joint delay + Doppler', 'Doppler only, same valid frames'],
               loc='lower center', bbox_to_anchor=(.5, .115), ncol=2, fontsize=9)
    fig.legend(group_handles, group_labels, loc='lower center', bbox_to_anchor=(.5, .065), ncol=4, fontsize=9)
    fig.text(.5, .025, 'Cumulative one-second solutions; failed epochs remain gaps. No smoothing.', ha='center', fontsize=8)
    if not all_errors:
        ax.text(.5, .5, 'No successful position solutions', transform=ax.transAxes, ha='center')
    save_figure(fig, out, 'position_error_joint_vs_doppler')

    rows = []
    for group in GROUPS:
        for method in METHODS:
            s = series[group, method]
            valid = np.flatnonzero(s['good'])
            last = s['rows'][valid[-1]] if len(valid) else None
            rows.append(dict(group=group, method=method, actual_tle_age_days=meta['selected_tles'][group]['age_days'],
                first_epoch_s=float(s['time'][0]), final_epoch_s=float(s['time'][-1]),
                solution_count=int(s['good'].sum()), failed_count=int((~s['good']).sum()),
                boundary_count=sum(flag(r.get('boundary_hit', False)) for r in s['rows']),
                ill_conditioned_count=sum(flag(r.get('ill_conditioned', False)) for r in s['rows']),
                final_valid=bool(s['good'][-1]), final_error_m=float(s['error'][-1]) if s['good'][-1] else None,
                valid_epoch_rmse_m=float(np.sqrt(np.mean(s['error'][s['good']]**2))) if len(valid) else None,
                median_valid_error_m=float(np.median(s['error'][s['good']])) if len(valid) else None,
                last_valid_elapsed_s=float(last['elapsed_s']) if last else None,
                last_valid_error_m=float(s['error'][valid[-1]]) if last else None,
                final_observation_count=int(s['rows'][-1]['observation_count']),
                paired_valid_frames=measurement[group]['paired_valid'],
                range_measurement_rmse_m=measurement[group]['range_error_m']['rmse'],
                frequency_measurement_rmse_hz=measurement[group]['frequency_error_hz']['rmse']))
    with (out/'comparison_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = '\n'.join(f"| {r['actual_tle_age_days']:.3f} | {'联合' if r['method'] == 'joint' else '纯多普勒'} | "
        f"{r['solution_count']}/{r['failed_count']} | {display(r['final_error_m'])} | "
        f"{display(r['valid_epoch_rmse_m'])} | {r['boundary_count']}/{r['ill_conditioned_count']} |" for r in rows)
    snr_text = '未提供逐帧实际 SNR' if snr_range is None else f'{snr_range[0]:.3f}～{snr_range[1]:.3f} dB'
    observation_table = '\n'.join(f"| {g} | {measurement[g]['paired_valid']}/{measurement[g]['requested_frames']} | "
        f"{display(measurement[g]['range_error_m']['rmse'], 5)} | "
        f"{display(measurement[g]['frequency_error_hz']['rmse'], 5)} |" for g in GROUPS)
    report = f'''# NTN 信道下的固定终端定位轨迹

本轮在 v2 的 `{scenario}` 场景中，对地面固定接收机逐秒累积定位。**轨迹表示估计位置随观测积累的变化，并非终端真实移动轨迹。** 卫星状态分别来自实际年龄约 1、3、7、14 天的四组 TLE；POD 用于信号生成和事后评价，不提供定位器的卫星状态或位置测量。

联合定位的伪距来源为 **{range_text}**（`range_source={range_source}`），与 DD 导频多普勒联合求解。两种观测使用各自接收时刻；伪距失败时不补用其他测距源。当前使用对角协方差近似，未证明共享导频观测的误差互不相关。

原始过境为 {meta['start_utc']} 至 {meta['end_utc']}，持续 {meta['duration_s']:.3f} s。仰角门限为 {mask:g}°，本轮处理 {run['expected_frames']} 帧，发射时刻范围为原始过境起点后 {launches.min():.3f}～{launches.max():.3f} s；定位输出覆盖 {times[0]:g}～{times[-1]:g} s，每秒一解。这里仅覆盖门限内的有效过境区间。

信道参数见 `run_manifest.json`；{noise_label}，逐帧实际载荷 SNR 为 {snr_text}。参考 SNR 与实际接收 SNR 不相同。四组接收同帧的同一份 IQ，各自使用本组 TLE；没有要求本轮 IQ 与历史无多径基线相同。

![固定终端估计位置轨迹](position_trajectory.png)

轨迹为真值处的 ENU 平面误差，横纵坐标同尺度；星号是真实固定位置，空心圆/实心方块为首个/最后有效估计。失败历元留空，无平滑或真值补点。旧 TLE 造成的误差与信道观测误差共同影响定位结果。

![各组定位轨迹局部放大](position_trajectory_detail.png)

局部放大图将四组分别显示，横纵坐标均为相对真实固定位置的绝对 ENU 误差（单位 m），没有减去本组均值、起点或末点。各面板按本组轨迹范围设置视窗，面板内横纵轴同尺度，面板间范围不同；若真值原点不在视窗内，会明确标注。该图用于观察估计位置的细小变化，仍是固定终端的估计轨迹，不代表终端移动。

![联合与同帧纯多普勒误差](position_error_joint_vs_doppler.png)

每组联合解算与纯多普勒对照使用相同的配对有效帧，并使用各自观测时刻的本组 TLE 状态。固定站高 50 m；联合未知量为经纬度、等效钟偏和钟漂。水平误差为 √(E²+N²)。表中末端误差严格对应最后计划历元，失败时不以前一个有效结果替代；CSV 另存最后有效结果。

| TLE 实际年龄/天 | 方法 | 成功/失败历元 | 末端水平误差/m | 有效历元水平 RMSE/m | 边界/病态历元 |
|---|---|---:|---:|---:|---:|
{table}

有效历元 RMSE 对完整收敛过程求均方根，包含初始估计；不是多次独立重复试验的统计精度，也不能直接视为稳态精度。边界和病态标记保留在 `positions.csv`，详见 `verification.json`。

| TLE 组 | 配对有效/全部帧 | 伪距观测 RMSE/m | 多普勒观测 RMSE/Hz |
|---|---:|---:|---:|
{observation_table}

观测 RMSE 为接收结果相对 POD 几何量的事后检查，与位置误差不同。这是一次过境、一次随机信道实现，不能推断普遍性能或将误差差异全部归因于多径。源数据、配置和来源哈希保存在清单中；未将真实位置提供给数值定位求解函数。

输出：`positions.csv`（逐秒位置和诊断）、`comparison_summary.csv`（本表）、三幅 PNG/矢量 PDF 图、`figure_metadata.json`（绘图来源哈希）和 `verification.json`（核验记录）。
'''
    (out/'RESULTS.md').write_text(report, encoding='utf-8')
    sources = {name: digest(out/name) for name in ('positions.csv', 'position_summary.json',
        'positioning_manifest.json', 'run_manifest.json', 'observations.csv', 'measurement_summary.json',
        'channel_metrics.csv', 'verification.json')}
    sources.update(pass_metadata=digest(data/'pass.json'), renderer=digest(Path(__file__)))
    dump(out/'figure_metadata.json', dict(sources=sources, scenario=scenario, range_source=range_source, groups=list(GROUPS),
         methods=list(METHODS), coordinate_system='ENU at fixed receiver truth', trajectory_unit='km',
         error_unit='m', error_y_scale=scale, smoothing=False, failure_policy='NaN gaps',
         trajectory_interpretation='Successive position estimates of a static receiver, not physical motion',
         measured_snr_range_db=snr_range, epoch_range_s=[float(times[0]), float(times[-1])],
         detail_trajectory_unit='m', detail_views=detail_views,
         outputs={name:digest(out/name) for name in ('position_trajectory.png', 'position_trajectory.pdf',
             'position_trajectory_detail.png', 'position_trajectory_detail.pdf',
             'position_error_joint_vs_doppler.png', 'position_error_joint_vs_doppler.pdf',
             'comparison_summary.csv', 'RESULTS.md')}))
    print('RENDERED', out, flush=True)


if __name__ == '__main__':
    main()
