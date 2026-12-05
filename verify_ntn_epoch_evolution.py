"""Audit early cumulative DD localization without replaying or changing IQ.

Orbit evaluation uses only each group's saved TLE arrays. Truth is used here
solely to independently check the recorded ENU evaluation. No astronomy package
is required, so downloaded output can also be checked on the local workspace.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.io import loadmat

from common import ROOT, C, FC, FS, HEIGHT, digest, dump, point
from positioning import predict as predict_frequency
from positioning_joint import predict_joint, solve_joint

GROUPS = ('tle1', 'tle3', 'tle7', 'tle14')
METHODS = ('joint', 'doppler_same_frames')
DATA = ROOT/'data/tle_age_comparison'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def flag(value):
    return str(value).lower() in ('true', '1')


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def csv_value(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True)
    return '' if value is None else str(value)


def paired_arrays(observations, group):
    rows = sorted((r for r in observations if r['group'] == group
                   and r['status'] == 'ok' and r.get('timing_status') == 'ok'),
                  key=lambda r: float(r['time_s']))
    def values(key):
        return np.array([float(r[key]) for r in rows])
    return dict(rows=rows, times=values('time_s'), range_times=values('range_time_s'),
                frequency=values('observed_hz'), frequency_variance=values('variance_hz2'),
                pseudorange=values('pseudorange_m'), range_variance=values('variance_m2'),
                availability=np.maximum(values('time_s'), values('range_time_s')))


def audit(input_dir, out):
    if input_dir == out:
        raise ValueError('Input baseline and epoch output must differ')
    run = read_json(input_dir/'run_manifest.json')
    original = read_json(input_dir/'positioning_manifest.json')
    manifest = read_json(out/'epoch_manifest.json')
    meta = read_json(DATA/'pass.json')
    observations = read_csv(input_dir/'observations.csv')
    positions = read_csv(out/'positions.csv')
    orbit_initialization = manifest.get('initializer') == 'orbit'
    checks, warnings, checkpoints, summaries = [], [], [], {}

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    check('Complete DD baseline', run['status'] == 'complete' and run['is_full_run']
          and not run['smoke'] and run['range_source'] == 'dd_pilot')
    check('Stored receiver signature', json_hash(run['signature']) == run['signature_sha256'])
    check('Completed early own-TLE run', manifest['experiment'] == 'ntn_epoch_evolution'
          and manifest['status'] == 'complete' and manifest['orbit_source'] == 'per_group_tle'
          and manifest['range_source'] == 'dd_pilot'
          and manifest['range_estimator'] == 'dd_pilot_fractional_LS'
          and manifest['receiver_signature_sha256'] == run['signature_sha256'])
    check('Original baseline complete', original['status'] == 'complete'
          and original['orbit_source'] == 'per_group_tle' and original['range_source'] == 'dd_pilot')
    check('Group and method identities', manifest['groups'] == list(GROUPS)
          and manifest['methods'] == list(METHODS))
    check('Preserved units, threshold and reference', manifest['reference_time_s'] == meta['start_s']
          and manifest['parameters']['carrier_hz'] == FC
          and manifest['parameters']['receiver_height_m'] == HEIGHT
          and manifest['parameters']['minimum_valid_frames'] == 30
          and manifest['parameters']['output_period_s'] == 1
          and manifest['smoothing'] is False)
    check('Baseline input identity', (ROOT/manifest['input_directory']).resolve() == input_dir)
    check('Frame count preserved', manifest['selected_frame_count'] == run['expected_frames'])
    for name, checksum in run['signature']['files'].items():
        check('Receiver source/input '+name, digest(ROOT/name) == checksum)
    for label, stored, directory in (('receiver', run, input_dir),
                                      ('baseline', original, input_dir),
                                      ('epoch', manifest, out)):
        for name, checksum in stored['outputs'].items():
            check(label+' output '+name, digest(directory/name) == checksum)
    for name, source in manifest['sources'].items():
        check('Epoch source '+name, digest(ROOT/source['path']) == source['sha256'])
    period = float(run['signature']['frame_period_s'])
    first_launch = run['selected_indices'][0]*period
    schedule = list(range(math.ceil(first_launch), original['elapsed_seconds_schedule'][-1]+1))
    check('Early one-second schedule', manifest['elapsed_seconds_schedule'] == schedule)
    check('One-based epoch indices', manifest['epoch_index_schedule'] == list(range(1, len(schedule)+1)))
    check('Public launch origin', manifest['observation_window']['first_selected_launch_elapsed_s'] == first_launch)
    expected = {(g, m, t) for g in GROUPS for m in METHODS for t in schedule}
    actual = {(r['group'], r['method'], int(r['elapsed_s'])) for r in positions}
    check('Complete unique position grid', actual == expected and len(positions) == len(expected)
          and manifest['position_rows'] == len(positions))
    expected_obs = {(g, i) for g in GROUPS for i in run['selected_indices']}
    check('Complete observation grid', len(observations) == len(expected_obs)
          and {(r['group'], int(r['index'])) for r in observations} == expected_obs)

    # Read only the length and sample rate of the declared public waveform.
    waveform_case = run['signature']['waveform_case']
    protocol = loadmat(ROOT/'data'/f'protocol_{waveform_case}s.mat',
                       simplify_cells=True, variable_names=['f'])['f']
    check('Public waveform sample rate', float(protocol['config']['fs']) == FS)
    waveform_duration = len(protocol['txIQ'])/FS
    del protocol
    truth = point(*meta['truth_llh'])
    lon, lat = np.deg2rad(meta['truth_llh'][:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])

    with np.load(DATA/'orbits.npz', allow_pickle=False) as archive:
        for group in GROUPS:
            data = paired_arrays(observations, group)
            tf, tr, available = data['times'], data['range_times'], data['availability']
            yf, vf = data['frequency'], data['frequency_variance']
            yr, vr = data['pseudorange'], data['range_variance']
            check(group+' finite positive paired measurements',
                  all(np.isfinite(v).all() for k, v in data.items() if k != 'rows')
                  and np.all(vf > 0) and np.all(vr > 0) and np.all(np.diff(available) > 0))
            check(group+' paired total', len(tf) == manifest['paired_valid_counts'][group]
                  == run['measurement_counts'][group]['paired_valid'])
            check(group+' paired DD provenance', all(r['range_estimator'] == 'dd_pilot_fractional_LS'
                                                       for r in data['rows']))
            check(group+' reconstructed frequency', np.allclose(yf,
                  [float(r['predicted_hz'])+float(r['time_scale'])*float(r['residual_hz'])
                   for r in data['rows']], atol=1e-8, rtol=0))
            times = archive[group+'_t']
            check(group+' TLE interpolation bounds', min(tf.min(), tr.min()) >= times[0]
                  and max(tf.max(), tr.max()) <= times[-1])
            spline = CubicHermiteSpline(times, archive[group+'_p'], archive[group+'_v'], extrapolate=False)
            pr, pf, vel = spline(tr), spline(tf), spline(tf, 1)
            summaries[group] = {}
            for method in METHODS:
                rows = sorted((r for r in positions if r['group'] == group and r['method'] == method),
                              key=lambda r: int(r['elapsed_s']))
                summary = manifest['summary'][group][method]
                valid = [r for r in rows if r['status'] == 'ok']
                status_counts = dict(Counter(r['status'] for r in rows))
                check(group+'/'+method+' summary counts', summary['status_counts'] == status_counts
                      and summary['solution_count'] == len(valid) and summary['scheduled_count'] == len(rows)
                      and summary['terminal_valid'] == (rows[-1]['status'] == 'ok'))
                for label, selected in (('first_valid', valid[0] if valid else None),
                                        ('last_valid', valid[-1] if valid else None), ('terminal', rows[-1])):
                    saved = summary[label]
                    check(group+'/'+method+' summary '+label, saved is None if selected is None else
                          saved is not None and all(selected[k] == csv_value(v) for k, v in saved.items()))
                diagnostics = {}
                for key in ('boundary_hit', 'ill_conditioned'):
                    count_flag = sum(flag(r.get(key, False)) for r in rows)
                    diagnostics[key] = count_flag
                    summary_key = 'boundary_count' if key == 'boundary_hit' else 'ill_conditioned_count'
                    check(group+'/'+method+' '+summary_key, summary[summary_key] == count_flag)
                    if count_flag:
                        warnings.append(f'{group}/{method}: {count_flag} {key} epochs retained')
                for epoch, row in enumerate(rows, start=1):
                    second = int(row['elapsed_s'])
                    cutoff = meta['start_s']+second
                    count = int(np.searchsorted(available, cutoff, side='right'))
                    label = f'{group}/{method}/{epoch}'
                    check(label+' epoch/time indexing', int(row['epoch_index']) == epoch
                          and second == schedule[epoch-1]
                          and abs(float(row['since_first_launch_s'])-(second-first_launch)) < 1e-10)
                    check(label+' paired causal prefix', int(row['observation_count']) == count)
                    if count:
                        check(label+' complete waveform before cutoff', available[count-1]+waveform_duration <= cutoff)
                    allowed_statuses = ('ok', 'insufficient_observations', 'solver_failed')
                    if orbit_initialization and method == 'joint':
                        allowed_statuses += ('waiting_initialization', 'initialization_unresolved', 'initialization_ambiguous', 'initialization_confirming')
                    check(label+' supported status', row['status'] in allowed_statuses)
                    check(label+' minimum-observation policy',
                          (row['status'] == 'insufficient_observations') == (count < 30))
                    if row['status'] != 'ok':
                        check(label+' no fabricated failed solution', all(not row.get(k) for k in
                              ('longitude_deg', 'latitude_deg', 'horizontal_error_km')))
                        continue
                    xy = [float(row['longitude_deg']), float(row['latitude_deg'])]
                    delta = point(*xy, HEIGHT)-truth
                    check(label+' ENU evaluation',
                          abs(float(row['east_error_m'])-delta@east) < 1e-6
                          and abs(float(row['north_error_m'])-delta@north) < 1e-6
                          and abs(float(row['horizontal_error_km'])-np.hypot(delta@east, delta@north)/1000) < 1e-9)
                    check(label+' last observation epoch', abs(float(row['latest_observation_elapsed_s'])
                                                              -(available[count-1]-meta['start_s'])) < 1e-8)
                    if method == 'doppler_same_frames':
                        model, _ = predict_frequency(xy+[float(row['frequency_bias_hz'])], pf[:count], vel[:count])
                        cost = float(np.sum((model-yf[:count])**2/vf[:count]))
                    else:
                        state = xy+[float(row['clock_bias_m']), float(row['clock_drift_mps'])]
                        r, f, _, _ = predict_joint(state, tr[:count], pr[:count], pf[:count], vel[:count], meta['start_s'])
                        re, fe = r-yr[:count], f-yf[:count]
                        rcost, fcost = float(np.sum(re**2/vr[:count])), float(np.sum(fe**2/vf[:count]))
                        cost = rcost+fcost
                        check(label+' separated weighted costs',
                              np.isclose(rcost, float(row['range_cost']), rtol=1e-8, atol=1e-6)
                              and np.isclose(fcost, float(row['frequency_cost']), rtol=1e-8, atol=1e-6))
                        check(label+' raw residual RMS',
                              np.isclose(np.sqrt(np.mean(re**2)), float(row['range_rms_m']), rtol=1e-9, atol=1e-7)
                              and np.isclose(np.sqrt(np.mean(fe**2)), float(row['frequency_rms_hz']), rtol=1e-9, atol=1e-7))
                        check(label+' clock-to-frequency conversion', abs(float(row['frequency_bias_hz'])+FC/C*state[3]) < 1e-8)
                        if second == schedule[-1]:
                            _, cold = solve_joint(yr[:count], vr[:count], tr[:count], pr[:count],
                                yf[:count], vf[:count], pf[:count], vel[:count], meta['start_s'], regrid=True)
                            checkpoints.append(dict(group=group, recorded_cost=cost, cold=cold))
                            if cold['status'] != 'ok' or cold['cost'] < cost-max(1e-4, 1e-5*cost):
                                warnings.append(group+' final cold-grid fit differs; inspect checkpoint')
                    check(label+' own-TLE weighted residual', np.isclose(cost, float(row['cost']), rtol=1e-8, atol=1e-6))
                check(group+'/'+method+' all frames at final epoch', int(rows[-1]['observation_count']) == len(tf))
                first = valid[0] if valid else None
                earlier = bool(first and int(first['elapsed_s']) < original['elapsed_seconds_schedule'][0])
                if not earlier:
                    warnings.append(group+'/'+method+': no successful epoch before the original 30 s warmup output')
                summaries[group][method] = dict(status_counts=status_counts, diagnostics=diagnostics,
                    first_valid=first, terminal=rows[-1], earlier_than_original_first_output=earlier)

    initialization_report = None
    if orbit_initialization:
        from verify_orbit_initialization import audit_initialization
        initialization_report = audit_initialization(input_dir, out, manifest, positions, observations, meta)
        checks.extend(initialization_report['checks'])
        warnings.extend(initialization_report['warnings'])
    report = dict(status='passed_with_diagnostics' if warnings else 'passed',
        check_count=len(checks), position_rows=len(positions), scheduled_epochs=len(schedule),
        elapsed_seconds_schedule=schedule, epoch_definition=manifest['epoch_definition'],
        range_source='dd_pilot', full_waveform_duration_s=waveform_duration,
        summaries=summaries, warnings=warnings, checkpoints=checkpoints, checks=checks,
        positions_sha256=digest(out/'positions.csv'), epoch_manifest_sha256=digest(out/'epoch_manifest.json'),
        observations_sha256=digest(input_dir/'observations.csv'), script_sha256=digest(Path(__file__)))
    if initialization_report is not None:
        report['initialization'] = initialization_report
    temporary = out/'epoch_verification.json.tmp'
    dump(temporary, report)
    temporary.replace(out/'epoch_verification.json')
    print('EPOCH VERIFICATION', report['status'], len(checks), 'checks', flush=True)
    for warning in warnings:
        print('DIAGNOSTIC', warning, flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    audit(args.input.resolve(), args.out.resolve())
