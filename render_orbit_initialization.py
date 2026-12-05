"""Draw verified ground-track seeds and branch histories up to initialization lock."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from common import ROOT, digest, dump
from render_ntn_epoch_evolution import GROUPS, font, read_csv, read_json, save

COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#56B4E9', '#A56A00')


def validated_results(out):
    manifest = read_json(out/'epoch_manifest.json')
    verification = read_json(out/'epoch_verification.json')
    if (manifest.get('status') != 'complete' or manifest.get('initializer') != 'orbit'
            or verification.get('status') not in ('passed', 'passed_with_diagnostics')):
        raise ValueError('Complete verified orbit-initialization results are required')
    if (manifest['parameters'].get('confirmation_epochs', 0) < 3
            or manifest['parameters'].get('minimum_agreeing_candidates', 0) < 2):
        raise ValueError('Use the confirmed initialization run, not the superseded trial')
    for name in ('positions.csv', 'initialization_diagnostics.json'):
        if digest(out/name) != manifest['outputs'].get(name):
            raise ValueError('Result checksum mismatch: '+name)
    if verification.get('positions_sha256') != digest(out/'positions.csv'):
        raise ValueError('Position verification is stale')
    if verification.get('epoch_manifest_sha256') != digest(out/'epoch_manifest.json'):
        raise ValueError('Manifest verification is stale')
    if verification.get('initialization', {}).get('trace_sha256') != digest(out/'initialization_diagnostics.json'):
        raise ValueError('Initialization trace verification is stale')
    for name, source in manifest['sources'].items():
        if digest(ROOT/source['path']) != source['sha256']:
            raise ValueError('Source checksum mismatch: '+name)
    meta = read_json(ROOT/manifest['sources']['pass_metadata']['path'])
    return manifest, verification, read_csv(out/'positions.csv'), read_json(out/'initialization_diagnostics.json'), meta


def group_history(group, rows, traces):
    selected_rows = sorted((r for r in rows if r['group'] == group and r['method'] == 'joint'),
                           key=lambda r: int(r['epoch_index']))
    locked = next((r for r in selected_rows if r['status'] == 'ok'), None)
    cutoff = int(locked['elapsed_s']) if locked else int(selected_rows[-1]['elapsed_s'])
    history = sorted((t for t in traces if t['group'] == group and t['elapsed_s'] <= cutoff),
                     key=lambda t: t['elapsed_s'])
    initial = [t['initial'] for t in history if t.get('initial') is not None]
    if len(initial) != 1:
        raise ValueError(group+': expected exactly one frozen initial segment')
    seeds = np.asarray(initial[0]['seeds'], dtype=float)
    if seeds.ndim != 2 or seeds.shape[1] != 4 or not np.isfinite(seeds).all():
        raise ValueError(group+': invalid recorded initial states')
    return initial[0], seeds, history, locked


def draw_track(ax, track, *, arrows=True):
    frequency = np.asarray(track['frequency_ground_projection_lon_lat_deg'])
    ranging = np.asarray(track['range_ground_projection_lon_lat_deg'])
    ax.plot(ranging[:, 0], ranging[:, 1], color='#888888', lw=1.1, ls='--', zorder=2)
    ax.plot(frequency[:, 0], frequency[:, 1], color='#303030', lw=1.6, zorder=3)
    ax.scatter(frequency[[0, -1], 0], frequency[[0, -1], 1], s=13, color='#303030', zorder=4)
    if arrows and len(frequency) > 1:
        ax.annotate('', xy=frequency[-1], xytext=frequency[len(frequency)//2],
                    arrowprops=dict(arrowstyle='->', color='#303030', lw=1.4), zorder=4)
    return np.vstack((frequency, ranging))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.out.resolve()
    manifest, verification, rows, trace_data, meta = validated_results(out)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.unicode_minus': False, 'legend.frameon': False, 'pdf.fonttype': 42})
    font_name, font_path = font()
    fig = plt.figure(figsize=(16, 11))
    outer = fig.add_gridspec(2, 2, left=.055, right=.975, top=.87, bottom=.16, wspace=.19, hspace=.34)
    summaries = {}
    for index, group in enumerate(GROUPS):
        initial, seeds, history, locked = group_history(group, rows, trace_data['traces'])
        geometry = initial['geometry']
        track = geometry['ground_track']
        lon_bounds, lat_bounds = geometry['longitude_bounds_deg'], geometry['latitude_bounds_deg']
        inner = outer[index//2, index % 2].subgridspec(1, 2, width_ratios=(2.25, 1.), wspace=.35)
        ax = fig.add_subplot(inner[0, 0])
        context = fig.add_subplot(inner[0, 1])
        draw_track(ax, track)
        for branch_id, seed in enumerate(seeds):
            color = COLORS[branch_id % len(COLORS)]
            # Each segment uses one recorded successful fit's actual start and
            # endpoint. Failed attempts have no invented state or line. A later
            # success can start from a retained earlier state; no internal path
            # through the optimizer is inferred from these segments.
            rejected = []
            for trace in history:
                candidate = next((c for c in trace['candidates'] if c['branch_id'] == branch_id), None)
                good = (candidate is not None and candidate['state'] is not None
                        and candidate['diagnostics'].get('status') == 'ok')
                if good:
                    state = candidate['state']
                    start = candidate['start']
                    ax.plot([start[0], state[0]], [start[1], state[1]], color=color,
                            lw=1.15, alpha=.65, marker='.', ms=3, zorder=3)
                    d = candidate['diagnostics']
                    if d.get('boundary_hit') or d.get('ill_conditioned'):
                        rejected.append(state[:2])
            ax.scatter(seed[0], seed[1], s=68, facecolors='white', edgecolors=color, linewidths=1.7, zorder=6)
            ax.annotate(str(branch_id+1), xy=seed[:2], xytext=(7, 5 if branch_id % 2 == 0 else -11),
                        textcoords='offset points', color=color, fontsize=10, fontweight='bold', zorder=7,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.85, pad=.5))
            if rejected:
                rejected = np.asarray(rejected)
                ax.scatter(rejected[:, 0], rejected[:, 1], marker='x', s=20, color=color, linewidths=.9, zorder=5)
        # Truth is added only here, after verification and loading all histories.
        truth = np.asarray(meta['truth_llh'][:2])
        ax.scatter(*truth, marker='+', s=130, color='#AA3377', linewidths=1.8, zorder=8)
        if locked:
            xy = [float(locked['longitude_deg']), float(locked['latitude_deg'])]
            ax.scatter(*xy, marker='*', s=170, facecolors='black', edgecolors='white', linewidths=.6, zorder=9)
            lock_label = f"k={locked['epoch_index']} 锁定候选 {int(locked['selected_branch'])+1}"
        else:
            lock_label = '本次观测未完成锁定'
        span = initial['last_available_s']-initial['first_available_s']
        ax.set(xlim=(lon_bounds[0]-.12, lon_bounds[1]+.12), ylim=(lat_bounds[0]-.12, lat_bounds[1]+.12),
               xlabel='经度 / °E', ylabel='纬度 / °N',
               title=f"TLE {meta['selected_tles'][group]['age_days']:.3f} 天｜候选区域")
        ax.set_aspect(1/np.cos(np.deg2rad(np.mean(lat_bounds))), adjustable='box')
        ax.grid(alpha=.18)
        ax.text(.02, .025, f"起始 {span:.1f} s / {initial['observation_count']} 帧\n{lock_label}",
                transform=ax.transAxes, fontsize=8.7, va='bottom',
                bbox=dict(facecolor='white', edgecolor='none', alpha=.88))
        context_points = draw_track(context, track)
        context.add_patch(Rectangle((lon_bounds[0], lat_bounds[0]),
                          lon_bounds[1]-lon_bounds[0], lat_bounds[1]-lat_bounds[0],
                          facecolor='#D9EAF4', edgecolor='#0072B2', lw=1.1, alpha=.65))
        context.scatter(seeds[:, 0], seeds[:, 1], s=7, color='#0072B2', zorder=5)
        context.text(np.mean(lon_bounds), np.mean(lat_bounds), '候选\n区域', fontsize=8.5,
                     color='#00517D', ha='center', va='center')
        extents = np.vstack((context_points, [[lon_bounds[0], lat_bounds[0]], [lon_bounds[1], lat_bounds[1]]]))
        padding = np.maximum(np.ptp(extents, axis=0)*.12, .3)
        context.set(xlim=(extents[:, 0].min()-padding[0], extents[:, 0].max()+padding[0]),
                    ylim=(extents[:, 1].min()-padding[1], extents[:, 1].max()+padding[1]),
                    xlabel='经度 / °E', title='星下点概览')
        context.tick_params(labelsize=8)
        context.grid(alpha=.15)
        context.text(.5, -.16, '箭头：初段投影方向', transform=context.transAxes, fontsize=8, ha='center')
        summaries[group] = dict(initial_observation_count=initial['observation_count'], initial_span_s=float(span),
            candidate_count=len(seeds), recorded_prefit_epochs=len(history),
            lock_epoch=None if locked is None else int(locked['epoch_index']),
            selected_branch=None if locked is None else int(locked['selected_branch']))
    fig.suptitle('轨道地面投影初值与多分支迭代', fontsize=18, y=.97)
    fig.text(.5, .925, '初段 DD 伪距＋多普勒生成候选 · 各分支使用相同的累计观测 · 确认收敛后锁定',
             ha='center', fontsize=11)
    handles = [Line2D([], [], marker='o', color='#0072B2', markerfacecolor='white', ls='None', label='编号圆点：预选初值'),
               Line2D([], [], color='#0072B2', marker='.', lw=1.2, label='彩线：分支逐历元解'),
               Line2D([], [], color='black', marker='*', ms=11, ls='None', label='黑星：首次锁定解'),
               Line2D([], [], color='#AA3377', marker='+', ms=10, ls='None', label='紫＋：真值（仅评估）')]
    fig.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(.5, .086), fontsize=10)
    fig.text(.5, .055, '彩线连接每次成功求解的输入位置与输出位置；失败不画线。彩叉：边界或病态解，不作为合格锁定解。',
             ha='center', fontsize=9)
    fig.text(.5, .028, '编号 = 日志 branch_id + 1；连线不表示优化器内部迭代，也不表示终端运动。真值不参与候选生成、分支选择或锁定。',
             ha='center', fontsize=9)
    save(fig, out, 'orbit_initial_candidates')
    paths = [out/name for name in ('epoch_manifest.json', 'epoch_verification.json',
                                  'positions.csv', 'initialization_diagnostics.json')]
    paths += [ROOT/manifest['sources']['pass_metadata']['path'], Path(__file__), ROOT/'render_ntn_epoch_evolution.py']
    dump(out/'orbit_initial_figure_metadata.json', dict(
        source_hashes={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): digest(p) for p in paths},
        outputs={name: digest(out/name) for name in ('orbit_initial_candidates.png', 'orbit_initial_candidates.pdf')},
        font=font_name, font_path=font_path, summaries=summaries,
        verification_status=verification['status'], smoothing=False,
        trace_meaning='Each segment joins the recorded input and output of a successful fit; failed attempts have no line',
        truth_usage='Evaluation overlay only; does not affect initialization or branch selection'))
    print('ORBIT INITIALIZATION FIGURE COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
