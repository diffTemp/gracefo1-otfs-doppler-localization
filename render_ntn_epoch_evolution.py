"""Plot verified cumulative positioning epochs, including the early-data phase."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt, font_manager
import numpy as np

from common import ROOT, REF_LLH, point, digest, dump

GROUPS = ('tle1', 'tle3', 'tle7', 'tle14')
METHODS = ('joint', 'doppler_same_frames')
BLUE, ORANGE = '#0072B2', '#D55E00'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def is_true(value):
    return str(value).lower() in ('true', '1')


def series(rows, group, method):
    rr = sorted((r for r in rows if r['group'] == group and r['method'] == method),
                key=lambda r: int(r['epoch_index']))
    k = np.array([int(r['epoch_index']) for r in rr])
    good = np.array([r['status'] == 'ok' for r in rr])
    values = {name: np.array([float(r[name])*scale if ok else np.nan for r, ok in zip(rr, good)])
              for name, scale in (('horizontal_error_km', 1000), ('east_error_m', 1), ('north_error_m', 1))}
    return dict(rows=rr, k=k, good=good, **values)


def font():
    for name in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'Source Han Sans SC'):
        try:
            path = font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams['font.family'] = name
            return name, path
        except ValueError:
            pass
    raise RuntimeError('A Chinese font is required (Microsoft YaHei / Noto Sans CJK SC / SimHei)')


def save(fig, out, stem):
    for ext in ('png', 'pdf'):
        fig.savefig(out/f'{stem}.{ext}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    out, source = args.out.resolve(), args.input.resolve()
    manifest = read_json(out/'epoch_manifest.json')
    is_orbit = manifest.get('initializer') == 'orbit'
    accumulation_statuses = ('insufficient_observations', 'waiting_initialization') if is_orbit else ('insufficient_observations',)
    gray_label = '联合初段观测积累' if is_orbit else '不足 30 个有效配对帧'
    verification = read_json(out/'epoch_verification.json')
    if manifest['status'] != 'complete' or verification['status'] not in ('passed', 'passed_with_diagnostics'):
        raise ValueError('Complete verified epoch results are required')
    if digest(out/'positions.csv') != manifest['outputs']['positions.csv']:
        raise ValueError('Epoch positions checksum changed')
    if verification['positions_sha256'] != digest(out/'positions.csv'):
        raise ValueError('Epoch verification is stale')
    if verification['epoch_manifest_sha256'] != digest(out/'epoch_manifest.json'):
        raise ValueError('Epoch manifest verification is stale')
    run = read_json(source/'run_manifest.json')
    original_manifest = read_json(source/'positioning_manifest.json')
    if digest(source/'positions.csv') != original_manifest['outputs']['positions.csv']:
        raise ValueError('Original positions checksum changed')
    meta = read_json(ROOT/'data/tle_age_comparison/pass.json')
    rows, original = read_csv(out/'positions.csv'), read_csv(source/'positions.csv')
    data = {(g, m): series(rows, g, m) for g in GROUPS for m in METHODS}
    epochs = data[GROUPS[0], METHODS[0]]['k']
    if not np.array_equal(epochs, np.arange(1, len(epochs)+1)):
        raise ValueError('Scheduled epoch indices must be contiguous and one-based')
    first_second = int(data[GROUPS[0], METHODS[0]]['rows'][0]['elapsed_s'])
    first_launch = run['selected_indices'][0]*run['signature']['frame_period_s']
    original_first = min(int(r['elapsed_s']) for r in original)
    original_k = original_first-first_second+1
    for s in data.values():
        np.testing.assert_array_equal(s['k'], epochs)
        np.testing.assert_allclose(s['horizontal_error_km'][s['good']],
                                  np.hypot(s['east_error_m'][s['good']], s['north_error_m'][s['good']]),
                                  rtol=1e-9, atol=1e-6)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.unicode_minus': False, 'legend.frameon': False, 'pdf.fonttype': 42})
    font_name, font_path = font()

    def error_figure(limit, stem, title):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
        fig.subplots_adjust(left=.085, right=.98, bottom=.16, top=.86, wspace=.22, hspace=.36)
        for ax, g in zip(axes.flat, GROUPS):
            joint = data[g, 'joint']
            joint_good = np.flatnonzero(joint['good'])
            insufficient = [int(r['epoch_index']) for r in joint['rows'] if r['status'] in accumulation_statuses]
            if insufficient:
                ax.axvspan(.5, insufficient[-1]+.5, color='#E6E6E6', zorder=0)
            for method, color, style, label in (
                    ('joint', BLUE, '-', 'DD 伪距＋多普勒'),
                    ('doppler_same_frames', ORANGE, '--', '同帧纯多普勒')):
                s = data[g, method]
                ax.plot(s['k'], s['horizontal_error_km'], color=color, ls=style, lw=1.5, label=label)
                valid = np.flatnonzero(s['good'])
                if len(valid):
                    a, b = valid[0], valid[-1]
                    ax.plot(s['k'][a], s['horizontal_error_km'][a],
                            'D' if method == 'joint' else 'o', color=color, mfc='white',
                            ms=6 if method == 'joint' else 4.5, zorder=5 if method == 'joint' else 4)
                    if s['k'][b] <= limit:
                        ax.plot(s['k'][b], s['horizontal_error_km'][b], 's', color=color, ms=4)
                flagged = np.array([is_true(r.get('boundary_hit')) or is_true(r.get('ill_conditioned'))
                                    for r in s['rows']]) & s['good']
                ax.plot(s['k'][flagged], s['horizontal_error_km'][flagged], 'x', color='#C23B40', ms=5, zorder=6)
            if original_k <= limit:
                ax.axvline(original_k, color='#777777', ls=':', lw=1.1)
            ax.set_yscale('log')
            ax.set_xlim(.5, limit+.5)
            ax.set(xlabel='定位历元 k（每历元 1 s）', ylabel='水平误差 / m（对数轴）',
                   title=f"TLE {meta['selected_tles'][g]['age_days']:.3f} 天")
            ax.grid(which='both', alpha=.18)
            if len(joint_good):
                first = joint_good[0]
                last = joint_good[joint['k'][joint_good] <= limit][-1]
                label = (f"联合首解：k={joint['k'][first]}，{joint['rows'][first]['observation_count']} 帧\n"
                         f"{joint['horizontal_error_km'][first]/1000:.3f} km → k={joint['k'][last]}：{joint['horizontal_error_km'][last]/1000:.3f} km")
                ax.text(.98, .97, label, transform=ax.transAxes, ha='right', va='top', fontsize=9,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.85))
            if limit < len(epochs):
                visible_values = np.concatenate([data[g, m]['horizontal_error_km'][epochs <= limit] for m in METHODS])
                visible_values = visible_values[np.isfinite(visible_values) & (visible_values > 0)]
                if len(visible_values):
                    ax.set_ylim(visible_values.min()/1.35, visible_values.max()*1.6)
        fig.suptitle(title, fontsize=16, y=.98)
        subtitle = ('轨道投影多初值 · 两候选一致＋连续三历元确认 · DD 伪距联合定位'
                    if is_orbit else '均衡前 DD 导频伪距 · 每历元累积全部已接收观测 · 单星多历元定位')
        fig.text(.5, .925, subtitle, ha='center', fontsize=10)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, bbox_to_anchor=(.5, .075))
        fig.text(.5, .045, f'灰区：{gray_label}；空心标记：首次返回解；虚竖线：原图首历元 k={original_k}',
                 ha='center', fontsize=9)
        fig.text(.5, .016, '每个点是一轮完整定位解；初始化未确认及失败留空，未平滑。红叉表示边界或病态诊断。',
                 ha='center', fontsize=8.5)
        save(fig, out, stem)

    error_figure(len(epochs), 'epoch_horizontal_error', '定位误差随观测历元累积的变化')
    error_figure(min(60, len(epochs)), 'epoch_early_error', '早期定位过程：前 60 个观测历元')
    error_figure(min(100, len(epochs)), 'epoch_first100_error', '早期定位过程：前 100 个观测历元')

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    fig.subplots_adjust(left=.09, right=.98, bottom=.15, top=.86, wspace=.26, hspace=.36)
    for ax, g in zip(axes.flat, GROUPS):
        s = data[g, 'joint']
        insufficient = [int(r['epoch_index']) for r in s['rows'] if r['status'] in accumulation_statuses]
        if insufficient:
            ax.axvspan(.5, insufficient[-1]+.5, color='#E6E6E6')
        ax.plot(s['k'], s['east_error_m']/1000, color=BLUE, lw=1.4, marker='.', ms=2, label='东向位置误差 E')
        ax.plot(s['k'], s['north_error_m']/1000, color=ORANGE, lw=1.4, marker='.', ms=2, label='北向位置误差 N')
        valid = np.flatnonzero(s['good'])
        if len(valid):
            first = valid[0]
            for key, color in (('east_error_m', BLUE), ('north_error_m', ORANGE)):
                ax.plot(s['k'][first], s[key][first]/1000, 'D', mfc='white', color=color, ms=6, zorder=5)
        ax.axhline(0, color='#222222', lw=.8, ls='--', label='真实位置（误差为 0）')
        ax.axvline(original_k, color='#777777', lw=1., ls=':')
        ax.set(xlim=(.5, len(epochs)+.5), xlabel='定位历元 k（每历元 1 s）', ylabel='相对真值的位置分量 / km',
               title=f"TLE {meta['selected_tles'][g]['age_days']:.3f} 天")
        ax.grid(alpha=.18)
    fig.suptitle('联合定位结果随历元变化：东、北位置分量', fontsize=16, y=.98)
    fig.text(.5, .925, '固定地面终端 · 真值处 ENU 坐标 · 各面板纵轴独立，未平移或去均值', ha='center', fontsize=10)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, bbox_to_anchor=(.5, .055), fontsize=9)
    fig.text(.5, .018, '空心菱形：首次返回解；失败历元留空。曲线表示固定终端的估计位置变化。', ha='center', fontsize=9)
    save(fig, out, 'epoch_position_components')

    summary_rows = []
    for g in GROUPS:
        for method in METHODS:
            s = data[g, method]
            good = np.flatnonzero(s['good'])
            first, last = (s['rows'][good[0]], s['rows'][good[-1]]) if len(good) else (None, None)
            old = next((r for r in original if r['group'] == g and r['method'] == method and r['status'] == 'ok'), None)
            summary_rows.append(dict(group=g, method=method,
                first_epoch=int(first['epoch_index']) if first else None,
                first_since_launch_s=float(first['since_first_launch_s']) if first else None,
                first_observation_count=int(first['observation_count']) if first else None,
                first_error_m=1000*float(first['horizontal_error_km']) if first else None,
                original_first_error_m=1000*float(old['horizontal_error_km']) if old else None,
                last_error_m=1000*float(last['horizontal_error_km']) if last else None,
                valid_epochs=int(s['good'].sum()), scheduled_epochs=len(epochs)))
    with (out/'epoch_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    def number(value, digits=3):
        return '无有效解' if value is None else f'{value:.{digits}f}'
    table = '\n'.join(f"| {r['group']} | {'联合' if r['method']=='joint' else '纯多普勒'} | {r['first_epoch']} | "
        f"{number(r['first_since_launch_s'], 1)} | {r['first_observation_count']} | {number(r['first_error_m'])} | "
        f"{number(r['original_first_error_m'])} | {number(r['last_error_m'])} |" for r in summary_rows)
    diagnostics_table = '\n'.join(f"| {g} | {manifest['summary'][g]['joint']['solution_count']} | "
        f"{manifest['summary'][g]['joint']['status_counts'].get('solver_failed', 0)} | "
        f"{manifest['summary'][g]['joint']['status_counts'].get('insufficient_observations', 0)} | "
        f"{manifest['summary'][g]['joint']['boundary_count']} |" for g in GROUPS)
    truth = point(*meta['truth_llh'])
    lon, lat = np.deg2rad(meta['truth_llh'][:2])
    delta = point(*REF_LLH)-truth
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    prior_error = float(np.hypot(delta@east, delta@north))
    report = f'''# 观测累积历元下的定位变化

横轴是定位历元：每 1 s 累积已接收的伪距/多普勒配对观测并完成一次定位解算。它不是优化器内部迭代次数。原始 DD 观测来自 `{source.name}`，没有重生成或更改观测。

第一选中帧发射于过境起点后 {first_launch:.1f} s；本图 k=1 对应 {first_second} s（累计 {first_second-first_launch:.1f} s），最后 k={len(epochs)} 对应 {first_second+len(epochs)-1} s。最初不足 30 个配对帧的历元保留为无解灰区。各次定位只使用截止时刻前已经收齐的帧。

原图从 {original_first} s 开始，相当于累计 {original_first-first_launch:.1f} s，本图 k={original_k}。原图首点已有 144–145 个有效帧，并经过网格搜索、多起点优化与残差比较，所以不是远距离初始猜测。新图补上此前较短观测弧段的定位解，数值模型、权重、网格初始化与周期重搜索策略均沿用原实现。

![完整历元误差](epoch_horizontal_error.png)

![早期历元误差](epoch_early_error.png)

![前100个历元放大](epoch_first100_error.png)

| TLE 组 | 方法 | 首解历元 k | 首解累计时间/s | 首解观测数 | 本次首解误差/m | 原图首点误差/m | 本次末端误差/m |
|---|---|---:|---:|---:|---:|---:|---:|
{table}

早期短弧段出现数值求解失败和边界解，不能把这些结果当作稳定精度。约 1 天 TLE 的首个联合解达到经度搜索上界（119°），图中用红叉保留该诊断；其后存在失败历元，因此蓝色曲线不会跨越失败段强行连接。

| TLE 组 | 联合成功历元 | 联合优化失败 | 不足 30 帧 | 联合边界历元 |
|---|---:|---:|---:|---:|
{diagnostics_table}

独立核验完成 {verification['check_count']} 项检查，状态为 `{verification['status']}`；诊断标记被保留，末历元经独立网格复核。失败和不足观测的历元没有填入位置值。

首个有效定位点也是使用当时观测完成优化后的估计，不能保证它必然很远或以后误差单调下降。短观测弧段可能几何较弱；随着观测累积随机误差可减小，但旧 TLE 的系统误差会保留，个别组也可能变差。本次是单次过境结果，不能据此给出普遍的收敛速度保证。

接收机的粗参考位置 `{REF_LLH}` 距真值约 {prior_error/1000:.3f} km，它用于信号预补偿，并非该网格定位器的初始状态，因此没有将它作为伪造的 k=0 定位点接入曲线。第一历元的初始化仍由观测残差选择网格候选，未使用真值选初值。

![东、北位置分量](epoch_position_components.png)

位置分量为真值处的 ENU 误差，真实固定终端对应 E=N=0。显示的是估计位置变化，不是终端运动。失败历元留空，边界或病态标志保留，所有曲线使用原始逐历元结果，没有平滑、强制下降或按真值修正。

数据：`positions.csv`、`epoch_summary.csv`；核验：`epoch_verification.json`；来源和绘图校验和：`epoch_manifest.json`、`epoch_figure_metadata.json`。历史 30 s 起步的定位结果完整保留。
'''
    if is_orbit:
        report = report.replace('最初不足 30 个配对帧的历元保留为无解灰区。',
            '联合定位最初不足 30 帧或观测跨度不足 10 s 的历元保留为灰区；分支歧义、确认期及失败历元留空。')
        report = report.replace('新图补上此前较短观测弧段的定位解，数值模型、权重、网格初始化与周期重搜索策略均沿用原实现。',
            '本次联合定位改用起始短弧的轨道地面投影候选，默认 6 个分散初值；时延和多普勒联合估计钟差钟漂并评分。'
            '至少两个不同初值收敛到同一位置簇，并连续三个新增观测历元稳定后才锁定。'
            '存在远处分支且观测代价接近时继续保留歧义；锁定后只沿用选定分支。纯多普勒保持原网格方式作为对照。')
        report = report.replace('早期短弧段出现数值求解失败和边界解，不能把这些结果当作稳定精度。约 1 天 TLE 的首个联合解达到经度搜索上界（119°），图中用红叉保留该诊断；其后存在失败历元，因此蓝色曲线不会跨越失败段强行连接。',
            '初始候选、每次分支拟合、观测代价和锁定判断保存在 `initialization_diagnostics.json`。'
            '未收敛、边界或病态候选不能直接成为定位结果；初段的未确认结果不接入定位曲线。'
            '1 km 位置簇、代价差 9 是工程判据，不代表统计置信度或真实位置正确性证明。')
        report = report.replace('并非该网格定位器的初始状态', '并非轨道候选定位器的初始状态')
        report = report.replace('第一历元的初始化仍由观测残差选择网格候选', '初始化仅由因果观测和对应组卫星星历选择轨道投影候选')
    (out/'EPOCH_RESULTS.md').write_text(report, encoding='utf-8')
    names = [f'{stem}.{ext}' for stem in ('epoch_horizontal_error', 'epoch_early_error', 'epoch_first100_error', 'epoch_position_components')
             for ext in ('png', 'pdf')]+['epoch_summary.csv', 'EPOCH_RESULTS.md']
    dump(out/'epoch_figure_metadata.json', dict(
        source_hashes={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): digest(p) for p in (out/'positions.csv', out/'epoch_manifest.json',
            out/'epoch_verification.json', source/'positions.csv', source/'run_manifest.json',
            ROOT/'data/tle_age_comparison/pass.json', Path(__file__))},
        font=font_name, font_path=font_path, epoch_origin_s=first_second, original_plot_first_epoch=original_k,
        axis_meaning='One completed cumulative position solution per scheduled second; not optimizer iterations',
        smoothing=False, input_observations_modified=False, outputs={name:digest(out/name) for name in names}))
    print('EPOCH FIGURES COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
