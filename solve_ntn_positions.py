"""Cumulative fixed-terminal positioning from a complete NTN receiver run.

The numerical estimators are unchanged. Elapsed seconds retain the original
pass origin; solving starts 30 seconds after the first selected frame and ends
at the next integer second containing the last selected receive observation.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
import time

import numpy as np

from common import ROOT, C, FC, HEIGHT, point, digest
from positioning import solve as solve_doppler
from positioning_joint import solve_joint, predict_joint, MAX_FUNCTION_EVALUATIONS
from ntn_channel import ChannelConfig
import run_ntn_simulation as receiver_run

from run_joint_simulation import GROUPS
METHODS = ('joint', 'doppler_same_frames')


def declared_range_source(run):
    # Historical manifests used sync ranging. Their old source signature still
    # fails validation; this fallback must not authorize reusing old outputs.
    source = run.get('range_source', 'sync')
    if source not in receiver_run.RANGE_ESTIMATORS:
        raise ValueError('Unknown declared pseudorange source')
    expected = receiver_run.RANGE_ESTIMATORS[source]
    if 'range_source' in run and run.get('range_estimator') != expected:
        raise ValueError('Manifest pseudorange estimator differs from declared source')
    return source


def validate_run(out, run):
    """Require intact, complete NTN inputs without editing their manifest."""
    if (run.get('experiment') != 'ntn_receiver' or run.get('status') != 'complete'
            or run.get('smoke') or run.get('is_full_run') is not True):
        raise ValueError('A complete full NTN receiver run is required')
    if run.get('groups') != list(GROUPS):
        raise ValueError('Expected the four historical TLE groups')
    config = ChannelConfig.from_dict(run['channel_config'])
    current = receiver_run.signature(config, run['min_elevation_deg'], declared_range_source(run))
    if run['signature'] != current or run['signature_sha256'] != receiver_run.json_hash(current):
        raise ValueError('NTN scientific source/input/configuration signature changed')
    required = {'observations.csv', 'channel_metrics.csv', 'measurement_summary.json'}
    if set(run.get('outputs', {})) != required:
        raise ValueError('Missing NTN receiver output checksums')
    for name, checksum in run['outputs'].items():
        if digest(out/name) != checksum:
            raise ValueError('NTN output checksum mismatch: '+name)


def validate_observations(rows, run, reference_time, period):
    estimator = receiver_run.RANGE_ESTIMATORS[declared_range_source(run)]
    indices = run['selected_indices']
    if (not indices or indices != sorted(set(indices))
            or any(type(index) is not int or index < 0 for index in indices)
            or len(indices) != run['expected_frames']
            or len(indices) != run['eligible_frames']):
        raise ValueError('Invalid complete selected frame set')
    expected = {(index, group) for index in indices for group in GROUPS}
    actual = {(int(row['index']), row['group']) for row in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError('Missing, duplicate, or unexpected frame/group observation')
    for row in rows:
        launch = reference_time+int(row['index'])*period
        if abs(float(row['launch_s'])-launch) > 1e-7:
            raise ValueError('Observation launch time differs from public schedule')
        if row['status'] not in ('ok', 'receiver_failed', 'channel_failed'):
            raise ValueError('Unknown receiver observation status')
        if row['status'] == 'ok' and row.get('timing_status') not in ('ok', 'timing_failed'):
            raise ValueError('Missing explicit timing observation status')
        if (row['status'] == 'ok' and row.get('timing_status') == 'ok'
                and row.get('range_estimator') != estimator):
            raise ValueError('Observation pseudorange estimator differs from declared source')
    for group in GROUPS:
        selected = [row for row in rows if row['group'] == group]
        frequency = sum(row['status'] == 'ok' for row in selected)
        paired = sum(row['status'] == 'ok' and row.get('timing_status') == 'ok' for row in selected)
        counts = run['measurement_counts'][group]
        if (counts['requested_frames'] != len(selected) or counts['frequency_valid'] != frequency
                or counts['paired_valid'] != paired):
            raise ValueError('NTN measurement count mismatch: '+group)


def joint_observations(observations, key, period=.2):
    """Extract paired observables without imposing an order on their epochs."""
    good = sorted((row for row in observations if row['group'] == key and row['status'] == 'ok'
                   and row.get('timing_status') == 'ok'), key=lambda row: float(row['time_s']))

    def values(name):
        return np.array([float(row[name]) for row in good])

    frequency = values('predicted_hz')+values('time_scale')*values('residual_hz')
    if not np.allclose(frequency, values('observed_hz'), rtol=0, atol=1e-8):
        raise ValueError('Frequency reconstruction differs from receiver observation')
    a = dict(good=good, times=values('time_s'), frequency=frequency,
             frequency_variance=values('variance_hz2'), range_times=values('range_time_s'),
             pseudorange=values('pseudorange_m'), range_variance=values('variance_m2'))
    a['availability_times'] = np.maximum(a['times'], a['range_times'])
    if not all(np.isfinite(value).all() for key, value in a.items() if key != 'good'):
        raise ValueError('Nonfinite paired receiver observation')
    if (not np.all(np.diff(a['times']) > 0)
            or not np.all(np.diff(a['availability_times']) > 0)):
        raise ValueError('Paired receiver epochs must be strictly increasing')
    if not np.all(a['range_variance'] > 0) or not np.all(a['frequency_variance'] > 0):
        raise ValueError('Receiver observation variances must be positive')
    launch = values('launch_s')
    # Both measurements must belong to this public transmission frame. A DD
    # delay estimate may place its receive epoch just after the frequency epoch.
    if (not np.isfinite(launch).all() or not np.isfinite(period) or period <= 0
            or any(np.any(epoch < launch) or np.any(epoch >= launch+period)
                   for epoch in (a['times'], a['range_times']))):
        raise ValueError('Receiver epoch is outside its associated transmission frame')
    return a


def positioning_schedule(run, rows, reference_time, period):
    first_launch = run['selected_indices'][0]*period
    last_launch = run['selected_indices'][-1]*period
    receive_elapsed = [float(row['time_s'])-reference_time for row in rows if row['status'] == 'ok']
    receive_elapsed.extend(float(row['range_time_s'])-reference_time for row in rows
                           if row['status'] == 'ok' and row.get('timing_status') == 'ok')
    if not np.isfinite(receive_elapsed).all():
        raise ValueError('Nonfinite receiver measurement time')
    last_receive = max([last_launch]+receive_elapsed)
    first, last = math.ceil(first_launch+30.), math.ceil(last_receive)
    if first > last:
        raise ValueError('Selected interval is shorter than the 30-second positioning warmup')
    return list(range(first, last+1)), dict(
        elapsed_origin='original pass start, not elevation-mask entry',
        first_selected_launch_elapsed_s=first_launch,
        last_selected_launch_elapsed_s=last_launch,
        last_selected_receive_elapsed_s=last_receive,
        first_solution_elapsed_s=first, last_solution_elapsed_s=last,
        warmup_after_first_selected_frame_s=30,
        end_policy='ceil of last selected launch/valid receive epoch; no extrapolated tail')


def solve_track(group, method, a, pr, pf, vf, schedule, reference_time):
    rows, previous = [], None
    availability_times = np.maximum(a['times'], a['range_times'])
    for second in schedule:
        count = int(np.searchsorted(availability_times, reference_time+second, side='right'))
        row = dict(group=group, method=method, elapsed_s=second, observation_count=count)
        if count < 30:
            row['status'] = 'insufficient_observations'
            rows.append(row)
            continue
        yr, vr, tr = a['pseudorange'][:count], a['range_variance'][:count], a['range_times'][:count]
        yf, vfreq = a['frequency'][:count], a['frequency_variance'][:count]
        try:
            if method == 'joint':
                x, diagnostics = solve_joint(yr, vr, tr, pr[:count], yf, vfreq, pf[:count], vf[:count],
                    reference_time, previous, regrid=second % 30 == 0, carrier_hz=FC, height_m=HEIGHT)
            else:
                x, diagnostics = solve_doppler(yf, vfreq, pf[:count], vf[:count], previous,
                                               regrid=second % 30 == 0)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            x, diagnostics = None, dict(status='solver_failed', message=str(exc))
        row.update(diagnostics)
        if x is not None:
            previous = x
            row.update(longitude_deg=float(x[0]), latitude_deg=float(x[1]),
                       latest_observation_elapsed_s=float(availability_times[count-1]-reference_time))
            if method == 'joint':
                row.update(clock_bias_m=float(x[2]), clock_drift_mps=float(x[3]),
                    clock_bias_s=float(x[2]/C), clock_drift_s_per_s=float(x[3]/C),
                    frequency_bias_hz=float(-FC/C*x[3]))
                predicted_r, predicted_f, _, _ = predict_joint(x, tr, pr[:count], pf[:count], vf[:count], reference_time)
                row.update(range_rms_m=float(np.sqrt(np.mean((predicted_r-yr)**2))),
                           frequency_rms_hz=float(np.sqrt(np.mean((predicted_f-yf)**2))))
            else:
                row['frequency_bias_hz'] = float(x[2])
        rows.append(row)
        if second % 60 == 0 or second == schedule[-1]:
            print('POSITION', group, method, second, diagnostics, flush=True)
    return rows


def evaluate_positions(rows, truth_llh):
    """Ground truth is introduced only after all estimation jobs finish."""
    truth = point(*truth_llh)
    lon, lat = np.deg2rad(truth_llh[:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    for row in rows:
        if row['status'] == 'ok':
            delta = point(row['longitude_deg'], row['latitude_deg'], HEIGHT)-truth
            row.update(east_error_m=float(delta@east), north_error_m=float(delta@north),
                       horizontal_error_km=float(np.hypot(delta@east, delta@north)/1000))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'results_ntn/wuhan_dd_pilot_20261121')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    # Astronomy imports are deferred so schedule/integrity tests need no orbit files.
    from run_joint_simulation import DATA, PERIOD, load_age_orbits, atomic_json

    out = args.out.resolve()
    with receiver_run.output_lock(out):
        run = json.loads((out/'run_manifest.json').read_text(encoding='utf-8'))
        validate_run(out, run)
        range_source = declared_range_source(run)
        meta = json.loads((DATA/'pass.json').read_text(encoding='utf-8'))
        with (out/'observations.csv').open(newline='', encoding='utf-8') as stream:
            observations = list(csv.DictReader(stream))
        validate_observations(observations, run, meta['start_s'], PERIOD)
        schedule, window = positioning_schedule(run, observations, meta['start_s'], PERIOD)
        names = ('solve_ntn_positions.py', 'positioning_joint.py',
                 'positioning.py', 'common.py', 'orbits.py', 'run_joint_simulation.py',
                 'receiver_joint.py', 'receiver_dd_joint.py', 'dd_pilot_ranging.py',
                 'run_ntn_simulation.py', 'ntn_channel.py')
        paths = {name: ROOT/name for name in names}
        paths.update(pass_metadata=DATA/'pass.json', orbits=DATA/'orbits.npz',
                     observations=out/'observations.csv', run_manifest=out/'run_manifest.json')
        manifest = dict(experiment='ntn_positioning', status='running', orbit_source='per_group_tle_or_cpf',
            sources={name: dict(path=str(path.relative_to(ROOT)), sha256=digest(path)) for name, path in paths.items()},
            receiver_signature_sha256=run['signature_sha256'], channel_config=run['channel_config'],
            range_source=range_source, range_estimator=receiver_run.RANGE_ESTIMATORS[range_source],
            reference_time_s=meta['start_s'], groups=list(GROUPS), methods=list(METHODS),
            elapsed_seconds_schedule=schedule, observation_window=window,
            frequency_formula='predicted_hz + time_scale * residual_hz',
            range_formula=('C * (DD_pilot_arrival_time - known_UTC_DD_pilot_transmit_time)'
                           if range_source == 'dd_pilot' else
                           'C * (known_sync_arrival_time - known_UTC_sync_transmit_time)'),
            joint_model=dict(pseudorange='range_TLE + b0_m + q_mps * (range_time - reference_time)',
                             doppler='-carrier_hz/C * (range_rate_TLE + q_mps)'),
            covariance=('Diagonal waveform-variance approximation; DD-pilot range and frequency use the same '
                        'pilot; their cross-covariance is not modeled' if range_source == 'dd_pilot' else
                        'Diagonal waveform variances; residual range-frequency cross-covariance not modeled'),
            parameters=dict(carrier_hz=FC, receiver_height_m=HEIGHT, longitude_bounds=meta['longitude_bounds'],
                latitude_bounds=meta['latitude_bounds'], clock_bias_bounds_m=[-300000,300000], frequency_bias_bounds_hz=[-6000,6000],
                start_after_s=30, minimum_valid_frames=30, output_period_s=1,
                grid_step_deg=.25, grid_best_candidates=5, regrid_period_s=30,
                joint_max_function_evaluations=MAX_FUNCTION_EVALUATIONS),
            paired_valid_counts={group: run['measurement_counts'][group]['paired_valid'] for group in GROUPS},
            truth_access='POD not supplied to estimator; terminal truth accessed for position error only after all fits',
            control='Original Doppler solver rerun on exactly the same paired valid frames',
            workers=args.workers)
        atomic_json(out/'positioning_manifest.json', manifest)
        started = time.monotonic()
        try:
            orbits = load_age_orbits()
            jobs = []
            for group in GROUPS:
                a = joint_observations(observations, group, PERIOD)
                a.pop('good')
                pr, _ = orbits[group].state(a['range_times'])
                pf, vf = orbits[group].state(a['times'])
                jobs.extend((group, method, a, pr, pf, vf, schedule, meta['start_s']) for method in METHODS)
            if args.workers == 1:
                rows = [row for job in jobs for row in solve_track(*job)]
            else:
                rows = []
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    futures = [pool.submit(solve_track, *job) for job in jobs]
                    for future in as_completed(futures):
                        rows.extend(future.result())
            rows.sort(key=lambda row: (GROUPS.index(row['group']), METHODS.index(row['method']), row['elapsed_s']))
            evaluate_positions(rows, meta['truth_llh'])
            fields = list(dict.fromkeys(key for row in rows for key in row))
            temporary = out/'positions.csv.tmp'
            with temporary.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fields)
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(out/'positions.csv')
            summary = {}
            for group in GROUPS:
                summary[group] = {}
                for method in METHODS:
                    rr = [row for row in rows if row['group'] == group and row['method'] == method]
                    good = [row for row in rr if row['status'] == 'ok']
                    summary[group][method] = dict(solution_count=len(good), failed_count=len(rr)-len(good),
                        boundary_count=sum(row.get('boundary_hit', False) for row in rr),
                        ill_conditioned_count=sum(row.get('ill_conditioned', False) for row in rr),
                        last_valid=good[-1] if good else None, terminal_valid=rr[-1]['status'] == 'ok')
            atomic_json(out/'position_summary.json', summary)
            manifest.update(status='complete', solution_count=len(rows), elapsed_seconds=time.monotonic()-started,
                            outputs={name: digest(out/name) for name in ('positions.csv', 'position_summary.json')})
            atomic_json(out/'positioning_manifest.json', manifest)
            print(json.dumps(summary), flush=True)
        except BaseException as exc:
            manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}',
                            elapsed_seconds=time.monotonic()-started)
            atomic_json(out/'positioning_manifest.json', manifest)
            raise


if __name__ == '__main__':
    main()
