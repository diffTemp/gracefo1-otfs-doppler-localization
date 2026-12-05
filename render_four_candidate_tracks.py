"""Longitude/latitude trajectories of four recorded initialization branches."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from common import ROOT, digest, dump
from render_ntn_epoch_evolution import GROUPS, font, save
from render_orbit_initialization import validated_results, group_history, COLORS


def collect_tracks(group, seeds, history, indices, epoch_origin):
    """Keep failed epochs as held input states, never fabricated fit outputs."""
    records, paths = [], {}
    first_k = history[0]['elapsed_s']-epoch_origin+1
    for index in indices:
        state = seeds[index].copy()
        paths[index] = [(first_k, state[:2].copy(), 'initial_seed')]
        records.append(dict(group=group, candidate=index+1, epoch_index=first_k,
            phase='before_fit', longitude_deg=float(state[0]), latitude_deg=float(state[1]),
            status='initial_seed', boundary_hit=False, ill_conditioned=False))
        for trace in history:
            item = next((c for c in trace['candidates'] if c['branch_id'] == index), None)
            if item is None:
                raise ValueError('Missing recorded branch before lock')
            np.testing.assert_allclose(item['start'], state, rtol=0, atol=1e-8)
            good = item['state'] is not None and item['diagnostics']['status'] == 'ok'
            if good:
                state = np.asarray(item['state'], dtype=float)
                paths[index].append((trace['elapsed_s']-epoch_origin+1, state[:2].copy(), 'fit_ok'))
            k = trace['elapsed_s']-epoch_origin+1
            records.append(dict(group=group, candidate=index+1, epoch_index=k,
                phase='after_fit', longitude_deg=float(state[0]), latitude_deg=float(state[1]),
                status='fit_ok' if good else 'held_after_failed_fit',
                boundary_hit=item['diagnostics'].get('boundary_hit', False),
                ill_conditioned=item['diagnostics'].get('ill_conditioned', False)))
    return paths, records


def draw_paths(ax, paths, *, zoom=False):
    for index, path in paths.items():
        color = COLORS[index]
        coords = np.array([entry[1] for entry in path])
        if not zoom:
            ax.scatter(*coords[0], s=76, marker='o', facecolors='white', edgecolors=color,
                       linewidths=1.8, zorder=6, clip_on=False)
            label = f"初值 {index+1}"
            if len(path) == 1:
                label += '\n未成功更新'
            ax.annotate(label, coords[0], xytext=(6, 9 if index % 2 == 0 else -19),
                        textcoords='offset points', color=color, fontsize=9, zorder=7)
        line_coords = coords[1:] if zoom else coords
        ax.plot(line_coords[:, 0], line_coords[:, 1], color=color, lw=1.45, alpha=.8, zorder=3)
        if len(path) > 1:
            ax.scatter(coords[1:, 0], coords[1:, 1], s=17 if zoom else 10,
                       color=color, edgecolors='white', linewidths=.25, zorder=5)
        for j in range(1, len(path)):
            if zoom and j == 1:
                continue  # The distant seed lies outside the detail viewport.
            if np.linalg.norm(coords[j]-coords[j-1]) > 1e-8:
                ax.annotate('', xy=coords[j], xytext=.55*coords[j-1]+.45*coords[j],
                    arrowprops=dict(arrowstyle='->', lw=1.1, color=color, mutation_scale=8, clip_on=True),
                    annotation_clip=True, zorder=4)
        if zoom and len(path) > 1:
            # First successful epochs distinguish branch entry times; the
            # common lock epoch is annotated separately to avoid overlapping
            # terminal labels when several branches agree on one position.
            offset = {0:(10, 14), 2:(12, -4), 3:(-12, -22), 4:(10, 32)}.get(index, (10, 14))
            ax.annotate(f"{index+1}: k={path[1][0]}", coords[1], xytext=offset,
                        textcoords='offset points', fontsize=7.5, color=color,
                        ha='right' if offset[0] < 0 else 'left',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.8), zorder=7)
    ax.set(xlabel='经度 / °E', ylabel='纬度 / °N')
    ax.ticklabel_format(useOffset=False, style='plain', axis='both')
    ax.grid(alpha=.18)


def fit_limits(ax, points, padding=.15, minimum=.01):
    points = np.asarray(points)
    lo, hi = points.min(axis=0), points.max(axis=0)
    extent = np.maximum(hi-lo, minimum)
    middle = .5*(lo+hi)
    ax.set_xlim(middle[0]-(.5+padding)*extent[0], middle[0]+(.5+padding)*extent[0])
    ax.set_ylim(middle[1]-(.5+padding)*extent[1], middle[1]+(.5+padding)*extent[1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidates', default='1,3,4,5', help='Four one-based candidate IDs')
    args = parser.parse_args(argv)
    indices = [int(value)-1 for value in args.candidates.split(',')]
    if len(indices) != 4 or len(set(indices)) != 4:
        parser.error('Exactly four distinct candidate IDs are required')
    out = args.out.resolve()
    manifest, verification, rows, trace_data, meta = validated_results(out)
    candidate_count = manifest['parameters']['orbit_candidate_count']
    if not all(0 <= index < candidate_count for index in indices):
        parser.error('Candidate ID outside the actual run')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.unicode_minus': False, 'legend.frameon': False, 'pdf.fonttype': 42})
    font_name, font_path = font()
    fig = plt.figure(figsize=(16, 11.8))
    layout = fig.add_gridspec(2, 2, left=.055, right=.98, bottom=.16, top=.85, wspace=.22, hspace=.45)
    records, summaries = [], {}
    origin = manifest['elapsed_seconds_schedule'][0]
    for panel, group in zip(layout, GROUPS):
        initial, seeds, history, locked = group_history(group, rows, trace_data['traces'])
        paths, group_records = collect_tracks(group, seeds, history, indices, origin)
        records.extend(group_records)
        inner = panel.subgridspec(1, 2, width_ratios=(1, 1.1), wspace=.42)
        full, zoom = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        draw_paths(full, paths)
        draw_paths(zoom, paths, zoom=True)
        full.set_title(f"TLE {meta['selected_tles'][group]['age_days']:.3f} 天\n四个候选的完整轨迹", fontsize=12)
        zoom.set_title('成功更新位置放大\n箭头沿历元增加方向', fontsize=11)
        all_points = np.vstack([entry[1] for path in paths.values() for entry in path])
        updates = [entry[1] for path in paths.values() for entry in path[1:]]
        lock_point = None
        if locked:
            lock_point = [float(locked['longitude_deg']), float(locked['latitude_deg'])]
            updates.append(lock_point)
            for ax in (full, zoom):
                ax.scatter(*lock_point, marker='*', s=145, c='#111111', edgecolors='white', linewidths=.7, zorder=8)
            full.text(.02, .02, f"初值生成 k={history[0]['elapsed_s']-origin+1}\n"
                      f"k={locked['epoch_index']} 锁定候选 {int(locked['selected_branch'])+1}",
                      transform=full.transAxes, va='bottom', fontsize=8,
                      bbox=dict(facecolor='white', edgecolor='none', alpha=.8))
            zoom.text(.98, .98, f"★ 锁定 k={locked['epoch_index']}", transform=zoom.transAxes,
                      ha='right', va='top', fontsize=8, bbox=dict(facecolor='white', edgecolor='none', alpha=.8))
        fit_limits(full, all_points, padding=.2, minimum=.02)
        fit_limits(zoom, updates if updates else all_points, padding=.28, minimum=.008)
        summaries[group] = dict(displayed_candidates=[i+1 for i in indices], actual_candidate_count=candidate_count,
            first_attempt_epoch=history[0]['elapsed_s']-origin+1,
            lock_epoch=None if locked is None else int(locked['epoch_index']),
            selected_candidate=None if locked is None else int(locked['selected_branch'])+1,
            successful_updates={str(i+1): len(paths[i])-1 for i in indices})
    fig.suptitle('四个候选位置随历元增加的移动轨迹', fontsize=20, y=.975)
    fig.text(.5, .925, '横轴：经度　纵轴：纬度　·　同一历元的累计观测，分别更新各候选', ha='center', fontsize=12)
    handles = [Line2D([], [], color=COLORS[i], marker='o', ms=4, label=f'候选 {i+1}') for i in indices]
    handles += [Line2D([], [], color='black', marker='*', ms=11, ls='none', label='首次锁定位置')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .09), ncol=5)
    fig.text(.5, .066, '空心圆：预选初值；实心点：成功求解后的逐历元位置；箭头：更新方向；k：观测累积历元。', ha='center', fontsize=10)
    fig.text(.5, .039, '求解失败时保留上一状态，未补造迭代位置；锁定后仅保留选中分支，因此四分支轨迹截至锁定历元。', ha='center', fontsize=9.5)
    fig.text(.5, .014, f'本次实际计算 {candidate_count} 个候选，图中显示 {len(indices)} 个；连线仅连接历元状态，不代表优化器内部路径或终端运动。', ha='center', fontsize=9)
    save(fig, out, 'four_candidate_epoch_tracks')
    with (out/'four_candidate_epoch_tracks.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    sources = [out/name for name in ('epoch_manifest.json', 'epoch_verification.json', 'positions.csv', 'initialization_diagnostics.json')]
    sources += [Path(__file__), ROOT/'render_orbit_initialization.py', ROOT/'render_ntn_epoch_evolution.py']
    outputs = ['four_candidate_epoch_tracks'+ext for ext in ('.png', '.pdf', '.csv')]
    dump(out/'four_candidate_tracks_metadata.json', dict(
        source_hashes={p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        outputs={name:digest(out/name) for name in outputs}, font=font_name, font_path=font_path,
        summaries=summaries, smoothing=False, failure_policy='Hold prior state; do not invent failed optimizer endpoints',
        epoch_meaning='Observation accumulation epoch, not inner least-squares iterations'))
    print('FOUR CANDIDATE TRACKS COMPLETE', out)


if __name__ == '__main__':
    main()
