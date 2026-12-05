"""Render verified station simulations, including provisional adaptive positions.

No orbit propagation, measurement synthesis, optimization or truth-based branch
selection is performed. Truth enters only a posthoc horizontal-error audit.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from common import ROOT, HEIGHT, point, digest, dump


GROUPS = ('tle1', 'tle3', 'tle7', 'tle14')
COLORS = dict(zip(GROUPS, ('#0072B2', '#D55E00', '#009E73', '#CC79A7')))
CANDIDATES = (0, 2, 3, 4)  # fixed one-based display IDs 1, 3, 4, 5
TARGETS = (1000, 500, 100)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def number(value):
    if value in (None, ''):
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def has_position(row):
    return number(row.get('longitude_deg')) is not None and number(row.get('latitude_deg')) is not None


def yes(value):
    return value is True or str(value).lower() == 'true'


def checked_manifest(directory, name):
    manifest = read_json(directory/name)
    if manifest.get('status') != 'complete':
        raise ValueError('Incomplete input: '+str(directory/name))
    if not manifest.get('outputs'):
        raise ValueError('Missing output hashes: '+str(directory/name))
    for filename, checksum in manifest['outputs'].items():
        path = (directory/filename).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file() or digest(path) != checksum:
            raise ValueError('Missing, escaped or changed output: '+str(path))
    return manifest


def verify_status(directory, name, expected=None):
    value = read_json(directory/name)
    if value.get('status') not in ('passed', 'passed_with_diagnostics'):
        raise ValueError('Verification did not pass: '+str(directory/name))
    for key, checksum in (expected or {}).items():
        if value.get(key) != checksum:
            raise ValueError('Stale verification '+key+': '+str(directory/name))
    return value


def audit_error(rows, truth_llh):
    """Verify stored error against coordinates; retain missing scheduled epochs."""
    truth = point(*truth_llh)
    lon, lat = np.deg2rad(truth_llh[:2])
    en = np.array([[-np.sin(lon), np.cos(lon), 0.],
                   [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)]])
    output = []
    for source in rows:
        row = dict(source)
        row['epoch_index'] = int(row['epoch_index'])
        if has_position(row):
            computed = float(np.linalg.norm(en@(point(float(row['longitude_deg']),
                                                     float(row['latitude_deg']), HEIGHT)-truth)))
            existing = number(row.get('horizontal_error_m'))
            if existing is None and number(row.get('horizontal_error_km')) is not None:
                existing = 1000*float(row['horizontal_error_km'])
            if existing is None or not np.isclose(computed, existing, rtol=1e-9, atol=1e-5):
                raise ValueError('Stored position error does not match coordinates')
            row['error_m'] = computed
        else:
            row['error_m'] = None
        output.append(row)
    return sorted(output, key=lambda row: row['epoch_index'])


def first_epoch(rows, predicate):
    found = next((r for r in rows if predicate(r)), None)
    return None if found is None else found['epoch_index']


def summarize(group, adaptive, legacy, meta):
    successful = [r for r in adaptive if has_position(r)]
    locked = [r for r in legacy if r['status'] == 'ok' and has_position(r)]
    final = adaptive[-1]
    thresholds = {}
    for target in TARGETS:
        sustained = None
        for row in reversed(adaptive):
            if row['error_m'] is None or row['error_m'] > target:
                break
            sustained = row['epoch_index']
        thresholds[str(target)] = dict(
            first_true_accuracy_epoch=first_epoch(adaptive, lambda r: r['error_m'] is not None and r['error_m'] <= target),
            sustained_true_accuracy_epoch=sustained,
            first_formal_gate_epoch=first_epoch(adaptive, lambda r: yes(r.get(f'model_pass_{target}'))),
            first_confirmed_epoch=first_epoch(adaptive, lambda r: yes(r.get(f'confirmed_{target}'))))
    return dict(group=group, tle_age_days=meta['selected_tles'][group]['age_days'],
        scheduled_epochs=len(adaptive), first_provisional_epoch=successful[0]['epoch_index'] if successful else None,
        first_provisional_error_m=successful[0]['error_m'] if successful else None,
        legacy_first_lock_epoch=locked[0]['epoch_index'] if locked else None,
        legacy_first_lock_error_m=locked[0]['error_m'] if locked else None,
        terminal_epoch=final['epoch_index'], terminal_valid=has_position(final),
        terminal_error_m=final['error_m'],
        terminal_lon_lat_deg=[float(final[k]) for k in ('longitude_deg', 'latitude_deg')] if has_position(final) else None,
        last_available_epoch=successful[-1]['epoch_index'] if successful else None,
        thresholds=thresholds)


def save_figure(fig, out, name):
    fig.savefig(out/(name+'.png'), dpi=190, bbox_inches='tight')
    fig.savefig(out/(name+'.svg'), bbox_inches='tight')
    plt.close(fig)


def fit_limits(ax, points, minimum=.01, padding=.12, latitude=None):
    points = np.asarray(points, dtype=float)
    lo, hi = points.min(axis=0), points.max(axis=0)
    extent = np.maximum(hi-lo, minimum)
    if latitude is not None:
        # Extend the limits, not the data, to a square in local east/north
        # distance. A nearly constant longitude must not collapse the axes.
        east_scale = np.cos(np.deg2rad(latitude))
        physical_span = max(extent[0]*east_scale, extent[1])
        extent = np.array([physical_span/east_scale, physical_span])
    centre = (lo+hi)/2
    ax.set_xlim(centre[0]-(.5+padding)*extent[0], centre[0]+(.5+padding)*extent[0])
    ax.set_ylim(centre[1]-(.5+padding)*extent[1], centre[1]+(.5+padding)*extent[1])


def decorate_map(ax, truth, title):
    ax.scatter(truth[0], truth[1], marker='*', s=170, color='#111111', edgecolors='white', lw=.8, zorder=10)
    ax.set(title=title, xlabel='Longitude (deg E)', ylabel='Latitude (deg N)')
    ax.ticklabel_format(style='plain', useOffset=False, axis='both')
    ax.grid(alpha=.2)
    ax.set_aspect(1/np.cos(np.deg2rad(truth[1])), adjustable='box')


def plot_errors(out, station, subtitle, histories, legacy, summaries):
    for limit, name in ((None, 'horizontal_error_full'), (100, 'horizontal_error_first100')):
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.4), sharex=True)
        for ax, group in zip(axes.flat, GROUPS):
            rows = [r for r in histories[group] if limit is None or r['epoch_index'] <= limit]
            # Missing estimates are NaN so a gap is never shown as a valid track.
            x = [r['epoch_index'] for r in rows]
            y = [max(r['error_m'], 1e-3) if r['error_m'] is not None else np.nan for r in rows]
            ax.plot(x, y, color=COLORS[group], lw=1.6, label='Adaptive provisional position')
            lock = next((r for r in legacy[group] if r['status']=='ok' and r['error_m'] is not None), None)
            if lock is not None and (limit is None or lock['epoch_index']<=limit):
                ax.scatter(lock['epoch_index'], max(lock['error_m'],1e-3), marker='D', color='black',
                           s=28, zorder=5, label=f"Original lock: k={lock['epoch_index']}")
            for target in TARGETS:
                ax.axhline(target, color='#777777', ls=':', lw=.8, alpha=.7)
            ax.set(title=f"TLE {summaries[group]['tle_age_days']:.2f} days",
                   xlabel='Observation epoch (1 s)', ylabel='True horizontal error (m)', yscale='log')
            ax.legend(fontsize=8, loc='best')
            ax.grid(alpha=.15)
        fig.suptitle(f'{station}: DD-pilot pseudorange + Doppler positioning', fontsize=15)
        fig.text(.5, .925, subtitle+'; dotted thresholds: 1 km / 500 m / 100 m', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .025, 1, .91))
        fig.text(.5, .008, 'Provisional output and original stability lock do not guarantee true accuracy.',
                 ha='center', fontsize=9)
        save_figure(fig, out, name)


def plot_maps(out, station, truth, histories, summaries):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
    all_points, late_points = [truth[:2]], [truth[:2]]
    late_start = max(30, max((s['legacy_first_lock_epoch'] or 0) for s in summaries.values()))
    for group in GROUPS:
        rows = [r for r in histories[group] if has_position(r)]
        xy = np.array([[float(r['longitude_deg']),float(r['latitude_deg'])] for r in rows])
        if not len(xy):
            continue
        axes[0].plot(xy[:,0],xy[:,1],color=COLORS[group],lw=1.2,label=f'TLE {group[3:]} d')
        axes[0].scatter(*xy[0],facecolors='white',edgecolors=COLORS[group],s=45,zorder=4)
        axes[0].annotate(f"k={rows[0]['epoch_index']}",xy[0],xytext=(4,5),textcoords='offset points',fontsize=8,color=COLORS[group])
        for ax in axes:
            ax.scatter(*xy[-1],marker='s',color=COLORS[group],s=35,zorder=6)
        all_points.extend(xy)
        late = np.array([[float(r['longitude_deg']),float(r['latitude_deg'])] for r in rows if r['epoch_index']>=late_start])
        if len(late):
            axes[1].plot(late[:,0],late[:,1],color=COLORS[group],lw=1.5)
            late_points.extend(late)
        # Include terminal points even when an unusually short pass has no late segment.
        late_points.append(xy[-1])
    decorate_map(axes[0],truth,'All provisional estimates (open circle: first)')
    decorate_map(axes[1],truth,f'Detail: estimates from epoch {late_start}')
    fit_limits(axes[0],all_points,minimum=.02,latitude=truth[1])
    fit_limits(axes[1],late_points,minimum=.005,latitude=truth[1])
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    handles = [Line2D([],[],color=COLORS[g],label=f'TLE {g[3:]} d') for g in GROUPS]
    handles.extend([Line2D([],[],marker='*',color='black',ls='none',markersize=10,label='Station truth'),
                    Line2D([],[],marker='s',color='#555555',ls='none',label='Last available estimate')])
    fig.legend(handles=handles,loc='lower center',ncol=6,bbox_to_anchor=(.5,.035),fontsize=9)
    fig.suptitle(f'{station}: estimated longitude / latitude trajectories',fontsize=15)
    fig.text(.5,.925,f'Truth: {truth[0]:.6f} deg E, {truth[1]:.6f} deg N, ellipsoidal height {truth[2]:g} m',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.10,1,.90))
    fig.text(.5,.01,'Each panel preserves local east/north scale; panels use different zoom levels.\n'
             'Connected estimates show observation accumulation, not receiver motion or optimizer-internal iterations.',ha='center',fontsize=9)
    save_figure(fig,out,'longitude_latitude_tracks')


def plot_candidates(out, station, truth, traces, epoch_origin):
    colors = ('#0072B2','#D55E00','#009E73','#CC79A7')
    fig, axes = plt.subplots(2,2,figsize=(12.5,9.2))
    records=[]
    for ax,group in zip(axes.flat,GROUPS):
        history = sorted(traces[group],key=lambda t:t['elapsed_s'])
        points=[truth[:2]]
        for candidate,color in zip(CANDIDATES,colors):
            path=[]
            initial=next((t['initial'] for t in history if t.get('initial')),None)
            if initial is not None:
                seed=np.asarray(initial['seeds'][candidate])[:2]
                path.append(seed)
                ax.scatter(*seed,s=55,facecolors='white',edgecolors=color,lw=1.3,zorder=5)
                ax.annotate(f'C{candidate+1}',seed,xytext=(4,5),textcoords='offset points',fontsize=8,color=color)
            for t in history:
                item=next((c for c in t['candidates'] if c['branch_id']==candidate),None)
                if item is not None and item['state'] is not None and item['diagnostics'].get('status')=='ok':
                    xy=np.asarray(item['state'])[:2]
                    path.append(xy)
                    records.append(dict(group=group,candidate_id=candidate+1,
                        epoch_index=int(round(t['elapsed_s']-epoch_origin+1)),longitude_deg=float(xy[0]),latitude_deg=float(xy[1])))
            if path:
                xy=np.array(path)
                ax.plot(xy[:,0],xy[:,1],color=color,lw=1.2,alpha=.75)
                if len(path)>1:
                    ax.scatter(*xy[-1],s=30,marker='s',color=color,zorder=6)
                    for index in np.unique(np.linspace(1,len(path)-1,min(6,len(path)-1)).astype(int)):
                        if np.linalg.norm(xy[index]-xy[index-1])>1e-6:
                            ax.annotate('',xy=xy[index],xytext=xy[index-1],
                                arrowprops=dict(arrowstyle='->',color=color,lw=.8))
                points.extend(path)
        decorate_map(ax,truth,f'TLE {group[3:]} days')
        fit_limits(ax,points,minimum=.02)
    handles=[Line2D([],[],color=color,label=f'Candidate {c+1}') for c,color in zip(CANDIDATES,colors)]
    handles.append(Line2D([],[],marker='*',color='black',ls='none',markersize=10,label='Station truth'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.045),ncol=5)
    fig.suptitle(f'{station}: four displayed candidate trajectories',fontsize=15)
    fig.text(.5,.925,'Six candidates calculated; fixed displayed IDs 1, 3, 4, 5. Open circles are observation-derived seeds.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.10,1,.91))
    fig.text(.5,.012,'Lines connect successful fits only; arrows follow increasing epochs. No fabricated failed-fit endpoints.',ha='center',fontsize=9)
    save_figure(fig,out,'four_candidate_tracks')
    with (out/'four_candidate_tracks.csv').open('w',encoding='utf-8',newline='') as stream:
        fields=['group','candidate_id','epoch_index','longitude_deg','latitude_deg']
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--epoch',type=Path,required=True)
    parser.add_argument('--adaptive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--station-name',default='Wuhan')
    parser.add_argument('--adaptive-variant',default='adaptive_3s')
    args=parser.parse_args(argv)
    raw,ep,ad,out=(p.resolve() for p in (args.input,args.epoch,args.adaptive,args.out))
    if any(out==p or p.is_relative_to(out) for p in (raw,ep,ad)):
        raise ValueError('Plot directory must be separate from the input directories and their ancestors')
    meta_path=ROOT/'data/tle_age_comparison/pass.json'
    meta=read_json(meta_path)
    run=checked_manifest(raw,'run_manifest.json')
    baseline=checked_manifest(raw,'positioning_manifest.json')
    epoch=checked_manifest(ep,'epoch_manifest.json')
    adaptive=checked_manifest(ad,'manifest.json')
    verify_status(raw,'verification.json')
    verify_status(ep,'epoch_verification.json')
    verify_status(ad,'verification.json',{'manifest_sha256':digest(ad/'manifest.json')})
    if baseline['sources']['pass_metadata']['sha256']!=digest(meta_path):
        raise ValueError('Positioning baseline uses different station metadata')
    if epoch['sources']['pass_metadata']['sha256']!=digest(meta_path):
        raise ValueError('Epoch data uses different station metadata')
    if (adaptive['input_pass_metadata_sha256']!=digest(meta_path)
            or adaptive['input_observations_sha256']!=digest(raw/'observations.csv')
            or epoch['sources']['observations']['sha256']!=digest(raw/'observations.csv')):
        raise ValueError('Mixed scenes or receiver observation inputs')
    truth=meta['truth_llh']
    if float(truth[2]) != HEIGHT:
        raise ValueError('Renderer fixed height differs from station metadata')
    epoch_rows=read_csv(ep/'positions.csv')
    adaptive_rows=read_csv(ad/'epochs.csv')
    legacy={g:audit_error([r for r in epoch_rows if r['group']==g and r['method']=='joint'],truth) for g in GROUPS}
    histories={g:audit_error([r for r in adaptive_rows if r['group']==g and r['kind']=='real_dd'
                             and r['variant']==args.adaptive_variant],truth) for g in GROUPS}
    summaries={}
    for group in GROUPS:
        if not histories[group] or not legacy[group]:
            raise ValueError('Missing requested trajectory: '+group)
        schedule=[r['epoch_index'] for r in histories[group]]
        if schedule!=list(range(1,len(schedule)+1)) or schedule!=[r['epoch_index'] for r in legacy[group]]:
            raise ValueError('Incomplete or mismatched epoch schedule: '+group)
        summaries[group]=summarize(group,histories[group],legacy[group],meta)
    traces={g:read_json(ad/f'trace_{g}_{args.adaptive_variant}.json') for g in GROUPS}
    measurements=read_json(raw/'measurement_summary.json')['groups']
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'legend.frameon':False,'svg.fonttype':'none'})
    subtitle=f'Truth: {truth[0]:.6f} deg E, {truth[1]:.6f} deg N, h={truth[2]:g} m'
    plot_errors(out,args.station_name,subtitle,histories,legacy,summaries)
    plot_maps(out,args.station_name,truth,histories,summaries)
    plot_candidates(out,args.station_name,truth,traces,epoch['elapsed_seconds_schedule'][0])
    summary=dict(station=args.station_name,truth_llh=truth,reference_llh=meta['reference_llh'],
        adaptive_variant=args.adaptive_variant,start_utc=meta['start_utc'],end_utc=meta['end_utc'],
        peak_elevation_deg=meta['peak_elevation_deg'],frame_count=run['expected_frames'],
        paired_valid_counts=baseline['paired_valid_counts'],measurements=measurements,groups=summaries,
        epoch_definition='One scheduled observation accumulation cutoff per second, not optimizer iterations',
        accuracy_definition='Truth horizontal EN projection, evaluated posthoc; sustained requires every remaining scheduled epoch to pass',
        precision_policy='Formal gate and stability lock are not true-error guarantees; unknown bias does not confirm precision')
    dump(out/'summary.json',summary)
    def fmt(value,digits=1):
        if value is None:return '未达到/无解'
        return f'{value:.{digits}f}' if isinstance(value,float) else str(value)
    lines=['# 武汉终端仿真结果','',
        f'真值坐标：{truth[0]:.6f}°E、{truth[1]:.6f}°N，椭球高 {truth[2]:g} m。',
        f"过境：{meta['start_utc']} 至 {meta['end_utc']}，峰值仰角 {meta['peak_elevation_deg']:.3f}°。",
        f"每个 TLE 组接收处理 {run['expected_frames']} 帧；联合定位采用 DD 导频伪距与多普勒。",'',
        '| TLE组 | 请求帧数 | 有效配对帧数 | 接收失败 | 信道失败 | 时序失败 |',
        '|---|---:|---:|---:|---:|---:|']
    for g in GROUPS:
        lines.append('| '+' | '.join([g]+[str(measurements[g][k]) for k in
            ('requested_frames','paired_valid','receiver_failed','channel_failed','timing_failed')])+' |')
    lines.extend(['',
        '| TLE约龄 | 原稳定锁定历元 | 新首次暂定历元 | 首次暂定误差(m) | 末端误差(m) | 末端经度 | 末端纬度 |',
        '|---|---:|---:|---:|---:|---:|---:|'])
    for g in GROUPS:
        s=summaries[g];ll=s['terminal_lon_lat_deg'] or [None,None]
        lines.append('| '+' | '.join([fmt(s['tle_age_days'],3),fmt(s['legacy_first_lock_epoch']),
            fmt(s['first_provisional_epoch']),fmt(s['first_provisional_error_m']),fmt(s['terminal_error_m']),
            fmt(ll[0],8),fmt(ll[1],8)])+' |')
    lines.extend(['','| TLE组 | 目标精度(m) | 首次真实误差达标 | 此后持续真实误差达标 | 首次形式门控通过 | 首次确认 |',
                  '|---|---:|---:|---:|---:|---:|'])
    for g in GROUPS:
        for target in TARGETS:
            s=summaries[g]['thresholds'][str(target)]
            lines.append('| '+' | '.join([g,str(target)]+[fmt(s[k]) for k in
                ('first_true_accuracy_epoch','sustained_true_accuracy_epoch','first_formal_gate_epoch','first_confirmed_epoch')])+' |')
    lines.extend(['','“持续达标”仅指本次有限观测区间内从该历元到末端每个历元均有位置且真实误差不超阈值，属于事后统计。',
        '原稳定性锁定、新暂定位置、形式误差门控与真实精度是不同概念；未知星历系统偏差时不会确认精度。',
        '终端固定不动，图中轨迹表示估计位置随观测累积更新，不是终端运动或优化器内部迭代。',
        '四候选图只显示固定编号1、3、4、5，实际仍求解六候选；连线只连接成功拟合位置。','',
        '- 全历元误差：horizontal_error_full.png / .svg',
        '- 前100历元误差：horizontal_error_first100.png / .svg',
        '- 经纬度轨迹与稳定阶段放大：longitude_latitude_tracks.png / .svg',
        '- 四候选经纬度轨迹：four_candidate_tracks.png / .svg'])
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    sources=[meta_path,Path(__file__),raw/'run_manifest.json',raw/'positioning_manifest.json',raw/'verification.json',
             ep/'epoch_manifest.json',ep/'epoch_verification.json',ep/'positions.csv',
             ad/'manifest.json',ad/'verification.json',ad/'epochs.csv']
    sources.extend(ad/f'trace_{g}_{args.adaptive_variant}.json' for g in GROUPS)
    names=['summary.json','RESULTS.md','four_candidate_tracks.csv']
    names.extend(name+suffix for name in ('horizontal_error_full','horizontal_error_first100','longitude_latitude_tracks','four_candidate_tracks')
                 for suffix in ('.png','.svg'))
    dump(out/'figure_manifest.json',dict(status='complete',sources={str(p):digest(p) for p in sources},
         outputs={name:digest(out/name) for name in names},smoothing=False,displayed_candidates=[1,3,4,5],
         actual_candidate_count=6,station=args.station_name,truth_llh=truth))
    print(json.dumps(dict(status='complete',output=str(out),groups=summaries),ensure_ascii=False))


if __name__=='__main__':
    main()
