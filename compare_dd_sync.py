"""Audit stored DD/sync ranging experiments without re-solving or altering inputs.

Only the standard library is required. Historical source signatures need not
match current code: their stored checksums and output relationships are checked.
"""
import argparse
import bisect
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


ESTIMATORS = {'sync': 'known_sync_fractional_complex_LS', 'dd_pilot': 'dd_pilot_fractional_LS'}
METHODS = ('joint', 'doppler_same_frames')
FREQUENCY_FIELDS = ('status', 'time_s', 'residual_hz', 'predicted_hz', 'time_scale',
                    'pilot_residual_rx_hz', 'observed_hz', 'variance_hz2',
                    'pilot_guard_snr_db', 'estimator', 'sync_score', 'training_snr_db')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def verify_outputs(out, manifest):
    checked = []
    for name, checksum in manifest.get('outputs', {}).items():
        path = (out/name).resolve()
        require(path.is_relative_to(out), 'Output checksum path escapes result directory: '+name)
        require(digest(path) == checksum, 'Output checksum mismatch: '+str(path))
        checked.append(name)
    return sorted(checked)


def same_csv_value(text, value):
    if value is None:
        return text == ''
    if isinstance(value, bool):
        return text == str(value)
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(float(text)) and float(text) == value
        except ValueError:
            return False
    if isinstance(value, (dict, list)):
        return json.loads(text) == value
    return text == value


def paired(row):
    return row['status'] == 'ok' and row.get('timing_status') == 'ok'


def load_experiment(out, source):
    run = read_json(out/'run_manifest.json')
    require(run.get('experiment') == 'ntn_receiver' and run.get('status') == 'complete'
            and run.get('is_full_run') is True and not run.get('smoke'),
            f'{out}: complete full receiver run required')
    require(run.get('range_source', 'sync') == source, f'{out}: wrong ranging source')
    if 'range_estimator' in run:
        require(run['range_estimator'] == ESTIMATORS[source], f'{out}: wrong declared estimator')
    require(json_hash(run['signature']) == run['signature_sha256'], f'{out}: corrupt stored signature')
    checks = {'receiver_outputs': verify_outputs(out, run)}
    indices, groups = run['selected_indices'], run['groups']
    require(indices and indices == sorted(set(indices)) and all(type(i) is int and i >= 0 for i in indices)
            and len(indices) == run['expected_frames'] == run['eligible_frames'],
            f'{out}: incomplete or invalid requested frame set')
    require(groups and len(groups) == len(set(groups)), f'{out}: invalid group list')
    files = {path.name for path in (out/'frames').glob('*.json')}
    require(files == {f'{index:05d}.json' for index in indices}, f'{out}: frame files differ from requested set')
    observations = read_csv(out/'observations.csv')
    rows = {(int(row['index']), row['group']): row for row in observations}
    expected = {(index, group) for index in indices for group in groups}
    require(len(rows) == len(observations) and set(rows) == expected,
            f'{out}: missing, duplicate, or unexpected CSV observations')
    frames = {}
    for index in indices:
        record = read_json(out/'frames'/f'{index:05d}.json')
        checksum = record.pop('record_sha256')
        require(json_hash(record) == checksum, f'{out}: frame checksum mismatch at {index}')
        require(record['index'] == index and record['signature_sha256'] == run['signature_sha256']
                and record['channel_config'] == run['channel_config']
                and record.get('range_source', 'sync') == source
                and set(record['observations']) == set(groups), f'{out}: inconsistent frame {index}')
        iq_hash = record['input_iq_sha256']
        if record['generation_status'] == 'ok':
            require(isinstance(iq_hash, str) and len(iq_hash) == 64
                    and all(c in '0123456789abcdef' for c in iq_hash), f'{out}: missing IQ hash at {index}')
        for group in groups:
            observed, row = record['observations'][group], rows[index, group]
            require(observed['input_iq_sha256'] == iq_hash, f'{out}: inconsistent IQ hash at {index}/{group}')
            values = dict(index=index, group=group, launch_s=record['launch_s'], **observed)
            require(all(same_csv_value(row.get(key, ''), values.get(key)) for key in set(row) | set(values)),
                    f'{out}: CSV/frame disagreement at {index}/{group}')
            if paired(row):
                require(row['range_estimator'] == ESTIMATORS[source],
                        f'{out}: mixed ranging estimator at {index}/{group}')
        frames[index] = record
    measurement = read_json(out/'measurement_summary.json')['groups']
    for group in groups:
        selected = [rows[index, group] for index in indices]
        counts = dict(requested_frames=len(selected), frequency_valid=sum(row['status'] == 'ok' for row in selected),
                      paired_valid=sum(paired(row) for row in selected))
        for name, count in counts.items():
            require(measurement[group][name] == count == run['measurement_counts'][group][name],
                    f'{out}: measurement count mismatch at {group}/{name}')
        for name, count in [('range_error_m', counts['paired_valid']), ('frequency_error_hz', counts['frequency_valid'])]:
            stats = measurement[group][name]
            require(stats['count'] == count and (stats['rmse'] is None if count == 0 else
                    isinstance(stats['rmse'], (int, float)) and math.isfinite(stats['rmse']) and stats['rmse'] >= 0),
                    f'{out}: invalid measurement statistics at {group}/{name}')
    positioning = read_json(out/'positioning_manifest.json')
    require(positioning.get('status') == 'complete' and positioning['groups'] == groups
            and set(positioning['methods']) == set(METHODS)
            and positioning['receiver_signature_sha256'] == run['signature_sha256'],
            f'{out}: incomplete or unrelated positioning run')
    checks['positioning_outputs'] = verify_outputs(out, positioning)
    for name in ('observations', 'run_manifest'):
        if name in positioning.get('sources', {}):
            filename = 'observations.csv' if name == 'observations' else 'run_manifest.json'
            require(digest(out/filename) == positioning['sources'][name]['sha256'],
                    f'{out}: positioning input checksum mismatch: {filename}')
    positions, position_summary = read_csv(out/'positions.csv'), read_json(out/'position_summary.json')
    position_rows = {(row['group'], row['method'], int(row['elapsed_s'])): row for row in positions}
    schedule = positioning['elapsed_seconds_schedule']
    require(schedule and schedule == sorted(set(schedule)), f'{out}: invalid positioning schedule')
    expected_positions = {(group, method, epoch) for group in groups for method in METHODS for epoch in schedule}
    require(len(position_rows) == len(positions) == positioning['solution_count']
            and set(position_rows) == expected_positions, f'{out}: incomplete positioning rows')
    for group in groups:
        pairs = [rows[index, group] for index in indices if paired(rows[index, group])]
        availability = sorted(max(float(row['time_s']), float(row['range_time_s'])) for row in pairs)
        for method in METHODS:
            track = [position_rows[group, method, epoch] for epoch in schedule]
            good = [row for row in track if row['status'] == 'ok']
            summary = position_summary[group][method]
            require(summary['solution_count'] == len(good) and summary['failed_count'] == len(track)-len(good)
                    and summary['terminal_valid'] == (track[-1]['status'] == 'ok'),
                    f'{out}: position summary mismatch at {group}/{method}')
            last = summary['last_valid']
            require((not good and last is None) or (good and last is not None and
                    all(same_csv_value(good[-1].get(key, ''), value) for key, value in last.items())),
                    f'{out}: last valid position disagrees with CSV at {group}/{method}')
            for row in track:
                count = bisect.bisect_right(availability, positioning['reference_time_s']+int(row['elapsed_s']))
                require(int(row['observation_count']) == count, f'{out}: noncausal observation count at {group}/{method}/{row["elapsed_s"]}')
    checks['frame_record_hashes'] = len(frames)
    checks['csv_frame_observations'] = len(rows)
    return dict(out=out, run=run, frames=frames, rows=rows, measurement=measurement,
                positioning=positioning, positions=position_rows, summary=position_summary, checks=checks)


def terminal_position(experiment, group, method):
    epoch = experiment['positioning']['elapsed_seconds_schedule'][-1]
    row = experiment['positions'][group, method, epoch]
    last = experiment['summary'][group][method]['last_valid']
    return dict(elapsed_s=epoch, status=row['status'], observation_count=int(row['observation_count']),
                horizontal_error_m=float(row['horizontal_error_km'])*1000 if row['status'] == 'ok' else None,
                last_valid_elapsed_s=last['elapsed_s'] if last else None,
                last_valid_horizontal_error_m=last['horizontal_error_km']*1000 if last else None)


def compare(sync, dd):
    require(sync['out'] != dd['out'], 'Sync and DD result directories must differ')
    require(sync['run']['selected_indices'] == dd['run']['selected_indices'], 'Requested frame sets differ')
    require(sync['run']['groups'] == dd['run']['groups'], 'TLE group sets differ')
    require(sync['run']['channel_config'] == dd['run']['channel_config'], 'Channel configurations differ')
    require(sync['positioning']['reference_time_s'] == dd['positioning']['reference_time_s'], 'Pass origins differ')
    indices, groups = sync['run']['selected_indices'], sync['run']['groups']
    for index in indices:
        a, b = sync['frames'][index], dd['frames'][index]
        for field in ('input_iq_sha256', 'generation_status', 'launch_s', 't0_s', 'sample_count'):
            require(a[field] == b[field], f'Frame {index}: {field} changed between sync and DD')
        for group in groups:
            a, b = sync['rows'][index, group], dd['rows'][index, group]
            for field in FREQUENCY_FIELDS:
                require(a.get(field, '') == b.get(field, ''), f'Frequency field changed: {index}/{group}/{field}')
    report = dict(experiment='dd_sync_comparison', status='complete',
        sync_out=str(sync['out']), dd_out=str(dd['out']),
        requested_frames=len(indices), frame_group_rows=len(indices)*len(groups),
        checks=dict(requested_frame_sets_identical=True, stored_iq_hashes_identical=True,
                    frequency_fields_and_status_identical=True, frequency_fields=list(FREQUENCY_FIELDS),
                    sync=sync['checks'], dd=dd['checks']),
        frames_without_generated_iq=[index for index in indices if sync['frames'][index]['generation_status'] != 'ok'],
        source_signatures=dict(sync=sync['run']['signature_sha256'], dd=dd['run']['signature_sha256'],
                               interpretation='Different receiver source signatures are expected and are not compared to current code.'),
        measurement_reference='Stored POD-evaluated direct-path geometric range and Doppler RMSE; each source uses its own valid observations.',
        iq_evidence='Per-frame recorded SHA-256 values, validated against frame records and observations; this comparison does not reread IQ archives.',
        groups={})
    common_epochs = sorted(set(sync['positioning']['elapsed_seconds_schedule']) & set(dd['positioning']['elapsed_seconds_schedule']))
    for group in groups:
        sets = {name: {index for index in indices if paired(experiment['rows'][index, group])}
                for name, experiment in [('sync', sync), ('dd', dd)]}
        pair_sets_equal = sets['sync'] == sets['dd']
        different_epochs = []
        for epoch in common_epochs:
            available = {}
            for name, experiment in [('sync', sync), ('dd', dd)]:
                limit = experiment['positioning']['reference_time_s']+epoch
                available[name] = {index for index in sets[name] if max(float(experiment['rows'][index, group]['time_s']),
                                  float(experiment['rows'][index, group]['range_time_s'])) <= limit}
            if available['sync'] != available['dd']:
                different_epochs.append(epoch)
        errors = {}
        for method in METHODS:
            a, b = terminal_position(sync, group, method), terminal_position(dd, group, method)
            same_epoch = a['elapsed_s'] == b['elapsed_s']
            errors[method] = dict(sync=a, dd=b, same_terminal_epoch=same_epoch,
                dd_minus_sync_terminal_error_m=(b['horizontal_error_m']-a['horizontal_error_m']
                    if same_epoch and a['horizontal_error_m'] is not None and b['horizontal_error_m'] is not None else None))
        report['groups'][group] = dict(frequency_valid=sync['measurement'][group]['frequency_valid'],
            sync_paired_count=len(sets['sync']), dd_paired_count=len(sets['dd']), common_paired_count=len(sets['sync'] & sets['dd']),
            sync_only_indices=sorted(sets['sync']-sets['dd']), dd_only_indices=sorted(sets['dd']-sets['sync']),
            same_paired_frames=pair_sets_equal, common_solution_epochs=len(common_epochs),
            differing_cumulative_pair_epochs=different_epochs,
            strictly_same_paired_trajectory=(pair_sets_equal and not different_epochs and
                sync['positioning']['elapsed_seconds_schedule'] == dd['positioning']['elapsed_seconds_schedule']),
            measurement_rmse=dict(sync={name: sync['measurement'][group][name]['rmse'] for name in ('range_error_m', 'frequency_error_hz')},
                                  dd={name: dd['measurement'][group][name]['rmse'] for name in ('range_error_m', 'frequency_error_hz')}),
            terminal_errors=errors)
    report['strictly_same_paired_frames_all_groups'] = all(item['same_paired_frames'] for item in report['groups'].values())
    report['strictly_same_paired_trajectory_all_groups'] = all(item['strictly_same_paired_trajectory'] for item in report['groups'].values())
    return report


def markdown(report):
    def number(value):
        return '无有效结果' if value is None else f'{value:.6g}'
    lines = ['# DD 导频与同步序列测距比较', '',
        f'同步测距结果：`{report["sync_out"]}`。', f'DD 导频测距结果：`{report["dd_out"]}`。', '',
        f'已核对 {report["requested_frames"]} 个请求帧、{report["frame_group_rows"]} 条帧/星历组观测：'
        '帧索引、记录的 IQ SHA-256、频率观测字段及接收状态完全一致。已验证现有输出校验和、逐帧记录校验和及 CSV 与记录的一致性。', '',
        '这里核对的是记录中的 IQ 哈希；未重新读取全部 IQ 归档。历史代码签名与当前代码无需一致，两种接收机的代码签名允许不同。', '']
    if report['strictly_same_paired_trajectory_all_groups']:
        lines.append('全部星历组的有效配对帧集合及各共同定位历元使用的配对帧一致，可进行严格同帧轨迹比较。')
    else:
        lines.append('**本比较并非严格同帧轨迹比较。** 部分有效配对帧、累计可用帧或定位历元不同；以下定位差异同时包含测距方法和观测选择的影响。未补算共同帧解。')
    lines += ['', '| 星历组 | 同步有效配对帧 | DD 有效配对帧 | 共同帧 | 仅同步 | 仅 DD | 累计帧不同的共同定位历元数 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for group, item in report['groups'].items():
        lines.append(f'| {group} | {item["sync_paired_count"]} | {item["dd_paired_count"]} | {item["common_paired_count"]} | '
                     f'{len(item["sync_only_indices"])} | {len(item["dd_only_indices"])} | {len(item["differing_cumulative_pair_epochs"])} |')
    lines += ['', '测量 RMSE 使用已保存的 POD 评估结果，参考直接路径几何距离及多普勒；'
              '伪距 RMSE 分别使用各自的有效帧，有效帧不同时并非共同子集上的 RMSE。', '',
              '| 星历组 | 同步伪距 RMSE（m） | DD 伪距 RMSE（m） | 同步频率 RMSE（Hz） | DD 频率 RMSE（Hz） |',
              '|---|---:|---:|---:|---:|']
    for group, item in report['groups'].items():
        a, b = item['measurement_rmse']['sync'], item['measurement_rmse']['dd']
        lines.append(f'| {group} | {number(a["range_error_m"])} | {number(b["range_error_m"])} | '
                     f'{number(a["frequency_error_hz"])} | {number(b["frequency_error_hz"])} |')
    lines += ['', '下表为各次运行末历元的水平定位误差；末历元无解时不使用更早的有效解替代。'
              '“多普勒”均使用对应运行自身的有效配对帧，帧集合不同时不是共同帧控制组。', '',
              '| 星历组 | 方法 | 同步末历元（s） | DD 末历元（s） | 同步误差（m） | DD 误差（m） | DD−同步（m） |',
              '|---|---|---:|---:|---:|---:|---:|']
    for group, item in report['groups'].items():
        for method, label in [('joint', '联合'), ('doppler_same_frames', '多普勒')]:
            errors = item['terminal_errors'][method]
            a, b = errors['sync'], errors['dd']
            lines.append(f'| {group} | {label} | {a["elapsed_s"]} | {b["elapsed_s"]} | '
                         f'{number(a["horizontal_error_m"])} | {number(b["horizontal_error_m"])} | '
                         f'{number(errors["dd_minus_sync_terminal_error_m"])} |')
    lines += ['', '差值仅在两次运行末历元相同且均有效时给出，负值表示 DD 的该项末历元误差更小。'
              '完整帧差集、定位状态和最近有效解记录见 `dd_vs_sync_comparison.json`。', '']
    return '\n'.join(lines)


def main(argv=None):
    root = Path(__file__).resolve().parent/'results_ntn'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sync-out', type=Path, default=root/'los_multipath_full_20261120')
    parser.add_argument('--dd-out', type=Path, default=root/'los_multipath_dd_pilot_20261120')
    args = parser.parse_args(argv)
    try:
        sync = load_experiment(args.sync_out.resolve(), 'sync')
        dd = load_experiment(args.dd_out.resolve(), 'dd_pilot')
        report = compare(sync, dd)
        outputs = {'dd_vs_sync_comparison.json': json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n',
                   'DD_VS_SYNC.md': markdown(report)}
        for name, content in outputs.items():
            path = dd['out']/name
            temporary = path.with_suffix(path.suffix+'.tmp')
            temporary.write_text(content, encoding='utf-8')
            temporary.replace(path)
        print(json.dumps(dict(status='complete', requested_frames=report['requested_frames'],
            strictly_same_paired_frames=report['strictly_same_paired_frames_all_groups'],
            strictly_same_paired_trajectory=report['strictly_same_paired_trajectory_all_groups'],
            outputs=[str(dd['out']/name) for name in outputs]), ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
