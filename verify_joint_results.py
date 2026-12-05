"""Verify measured timing/Doppler, paired IQ, and both TLE localization methods.

POD and the terminal reference position are used only by this post-run audit
to evaluate measurement and position errors. They never replace observations.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import csv
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

from common import ROOT, C, FC, FS, HEIGHT, SEED, REF_LLH, point, geometry, digest
from interpolation import INTERPOLATION_BACKEND
from positioning import predict as predict_frequency
from positioning_joint import predict_joint, solve_joint
from run_joint_simulation import (GROUPS, DATA, PERIOD, BASELINE, load_age_orbits,
                                  frame_indices, signature, atomic_json)
from solve_joint_positions import joint_observations
from waveform import frame


METHODS = ('joint', 'doppler_same_frames')
FREQUENCY_FIELDS = ('time_s', 'predicted_hz', 'residual_hz', 'time_scale',
                    'pilot_residual_rx_hz', 'observed_hz', 'variance_hz2')
RANGE_FIELDS = ('range_time_s', 'range_launch_s', 'range_transmit_offset_s',
                'delay_s', 'pseudorange_m', 'variance_m2', 'range_predicted_m',
                'range_residual_m', 'range_time_scale', 'variance_samples2',
                'sync_reference_sample', 'range_sync_quality')


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def statistics(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(count=0, bias=None, rmse=None, std=None,
                    median_abs=None, p95_abs=None, max_abs=None)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite measurement error in post-run evaluation')
    return dict(count=len(values), bias=float(values.mean()),
                rmse=float(np.sqrt(np.mean(values**2))), std=float(values.std()),
                median_abs=float(np.median(abs(values))),
                p95_abs=float(np.percentile(abs(values), 95)),
                max_abs=float(np.max(abs(values))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results_joint')
    out = parser.parse_args().out.resolve()
    checks, warnings = [], []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    run = json.loads((out / 'run_manifest.json').read_text())
    manifest = json.loads((out / 'positioning_manifest.json').read_text())
    meta = json.loads((DATA / 'pass.json').read_text())
    summary = json.loads((out / 'position_summary.json').read_text())
    check('Complete full paired-IQ run', run['status'] == 'complete' and not run['smoke'])
    check('Current measurement source signature', run['signature'] == signature())
    check('Complete per-group TLE positioning', manifest['status'] == 'complete'
          and manifest['orbit_source'] == 'per_group_tle')
    check('Clock reference is pass start', manifest['reference_time_s'] == meta['start_s'])
    carrier = float(manifest['parameters']['carrier_hz'])
    height = float(manifest['parameters']['receiver_height_m'])
    check('Preserved 2 GHz carrier and 50 m receiver height', carrier == FC and height == HEIGHT)
    for name, source in manifest['sources'].items():
        check('Source hash '+name, digest(ROOT / source['path']) == source['sha256'])
    for name, checksum in manifest['outputs'].items():
        check('Output hash '+name, digest(out / name) == checksum)
    check('Observation CSV hash', digest(out / 'observations.csv') == run['observations_sha256'])
    observations = read_csv(out / 'observations.csv')
    baseline_rows = read_csv(BASELINE / 'observations.csv')
    solutions = read_csv(out / 'positions.csv')
    by_frame = {(int(row['index']), row['group']): row for row in observations}
    baseline = {(int(row['index']), row['group']): row for row in baseline_rows}
    indices = frame_indices(meta)
    expected_count = len(indices)*len(GROUPS)
    check('All four groups and complete frame count', run['expected_frames'] == len(indices)
          and len(observations) == expected_count == len(baseline_rows))
    check('No duplicate frame-group records', len(by_frame) == len(baseline) == expected_count)
    public_frame = frame(120)
    expected_sync_reference = (len(public_frame['sync'])-1)/2
    expected_transmit_offset = (int(public_frame['meta']['offsets']['sync'])+expected_sync_reference)/FS
    retained = {indices[0], indices[len(indices)//2], indices[-1]}
    saved_iq = []
    same_iq_frames = 0
    same_doppler_observations = 0
    timing_count = 0
    for index in indices:
        record = json.loads((out / 'frames' / f'{index:05d}.json').read_text())
        old_record = json.loads((BASELINE / 'frames' / f'{index:05d}.json').read_text())
        check(f'Frame {index} identity and groups', record['index'] == index
              and set(record['observations']) == set(GROUPS))
        check(f'Frame {index} public launch and seed',
              abs(record['launch_s']-(meta['start_s']+index*PERIOD)) < 1e-8
              and record['seed'] == SEED+index)
        check(f'Frame {index} identical frozen IQ and window',
              record['input_iq_sha256'] == old_record['input_iq_sha256']
              and record['t0_s'] == old_record['t0_s']
              and record['sample_count'] == old_record['sample_count'])
        same_iq_frames += 1
        failed = False
        for key in GROUPS:
            row, old, saved = by_frame[index, key], baseline[index, key], record['observations'][key]
            check(f'Frame {index} {key} common IQ hash',
                  saved['input_iq_sha256'] == row['input_iq_sha256']
                  == old['input_iq_sha256'] == record['input_iq_sha256'])
            check(f'Frame {index} {key} unchanged Doppler status',
                  row['status'] == saved['status'] == old['status'])
            failed |= row['status'] != 'ok' or row.get('timing_status') != 'ok'
            if row['status'] != 'ok':
                continue
            check(f'Frame {index} {key} frequency record fidelity',
                  all(float(row[name]) == saved[name] for name in FREQUENCY_FIELDS))
            check(f'Frame {index} {key} frozen original frequency observation',
                  all(abs(float(row[name])-float(old[name])) < 1e-9 for name in FREQUENCY_FIELDS))
            same_doppler_observations += 1
            check(f'Frame {index} {key} restored Doppler sum',
                  abs(float(row['observed_hz'])-float(row['predicted_hz'])
                      -float(row['time_scale'])*float(row['residual_hz'])) < 1e-8)
            check(f'Frame {index} {key} explicit timing status',
                  row.get('timing_status') in ('ok', 'timing_failed')
                  and row['timing_status'] == saved['timing_status'])
            if row['timing_status'] != 'ok':
                continue
            timing_count += 1
            check(f'Frame {index} {key} range record fidelity',
                  all(float(row[name]) == saved[name] for name in RANGE_FIELDS))
            rtime, launch, offset = (float(row[name]) for name in
                                     ('range_time_s', 'range_launch_s', 'range_transmit_offset_s'))
            delay, pseudorange = float(row['delay_s']), float(row['pseudorange_m'])
            check(f'Frame {index} {key} public sync transmit reference',
                  launch == record['launch_s'] and offset == expected_transmit_offset
                  and float(row['sync_reference_sample']) == expected_sync_reference)
            check(f'Frame {index} {key} timing from measured receive epoch',
                  abs(((rtime-launch)-offset)-delay) < 1e-15)
            check(f'Frame {index} {key} range-delay identity',
                  np.isfinite(delay) and delay > 0 and abs(pseudorange-C*delay) < 1e-8)
            check(f'Frame {index} {key} range compensation sum',
                  abs(float(row['range_predicted_m'])+float(row['range_residual_m'])-pseudorange) < 1e-8)
            check(f'Frame {index} {key} positive finite range variance',
                  np.isfinite(float(row['variance_m2'])) and float(row['variance_m2']) > 0)
            check(f'Frame {index} {key} inverse timewarp variance recovery',
                  np.isclose(float(row['variance_m2']), float(row['variance_samples2'])
                             *(C/(FS*float(row['range_time_scale'])))**2, rtol=1e-12, atol=1e-15))
            check(f'Frame {index} {key} timing earlier than payload frequency', rtime <= float(row['time_s']))
        iq_path = out / 'iq' / f'frame_{index:05d}.npz'
        if failed or index in retained:
            check(f'Frame {index} retained first/middle/last or failed IQ', iq_path.exists())
        if iq_path.exists():
            with np.load(iq_path) as archive:
                checksum = hashlib.sha256(archive['iq'].tobytes()).hexdigest()
                check(f'Frame {index} retained IQ bytes', checksum == record['input_iq_sha256']
                      == str(archive['input_iq_sha256']))
                check(f'Frame {index} retained IQ metadata',
                      float(archive['t0_s']) == record['t0_s']
                      and float(archive['launch_s']) == record['launch_s']
                      and len(archive['iq']) == record['sample_count'])
            saved_iq.append(dict(index=index, sha256=checksum))

    orbits = load_age_orbits()
    truth = point(*meta['truth_llh'])
    reference = point(*REF_LLH)
    lon, lat = np.deg2rad(meta['truth_llh'][:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    expected_seconds = list(range(30, int(np.floor(meta['duration_s']))+1))
    check('Complete group/method/second output grid',
          len(solutions) == len(expected_seconds)*len(GROUPS)*len(METHODS)
          and len({(row['group'], row['method'], row['elapsed_s']) for row in solutions}) == len(solutions))
    diagnostics, measurement_groups = [], {}
    for key in GROUPS:
        data = joint_observations(observations, key)
        times, frequency, fvariance = data['times'], data['frequency'], data['frequency_variance']
        rt, ranges, rvariance = data['range_times'], data['pseudorange'], data['range_variance']
        check(key+' finite paired observations',
              all(np.isfinite(a).all() for a in (times, frequency, fvariance, rt, ranges, rvariance))
              and np.all(fvariance > 0) and np.all(rvariance > 0)
              and len(times) == len(rt) == run['joint_valid_counts'][key])
        check(key+' ordered frequency epochs', np.all(np.diff(times) > 0))
        pr, vr = orbits[key].state(rt)
        pf, vf = orbits[key].state(times)
        check(key+' both measurement epochs within own TLE support',
              all(np.isfinite(a).all() for a in (pr, vr, pf, vf)))
        if len(times):
            reference_ranges, reference_rate = geometry(pr, vr, reference)
            measured_prior = np.array([float(row['range_predicted_m']) for row in data['good']])
            measured_scale = np.array([float(row['range_time_scale']) for row in data['good']])
            check(key+' delay compensation uses own TLE and coarse reference',
                  np.allclose(reference_ranges, measured_prior, rtol=0, atol=1e-7))
            check(key+' delay scale uses own TLE rate',
                  np.allclose(1-reference_rate/C, measured_scale, rtol=0, atol=1e-12))
        for method in METHODS:
            group = [row for row in solutions if row['group'] == key and row['method'] == method]
            check(f'{key} {method} complete cumulative schedule',
                  [int(row['elapsed_s']) for row in group] == expected_seconds)
            good = [row for row in group if row['status'] == 'ok']
            detail = summary[key][method]
            check(f'{key} {method} summary solution counts', len(good) == detail['solution_count']
                  and len(group)-len(good) == detail['failed_count'])
            check(f'{key} {method} summary diagnostics',
                  sum(row.get('boundary_hit') == 'True' for row in group) == detail['boundary_count']
                  and sum(row.get('ill_conditioned') == 'True' for row in group) == detail['ill_conditioned_count'])
            for row in group:
                second = int(row['elapsed_s'])
                label = f'{key} {method} {second}'
                count = int(np.searchsorted(times, meta['start_s']+second, side='right'))
                check(label+' identical paired-frame count', int(row['observation_count']) == count)
                if row['status'] != 'ok':
                    continue
                check(label+' minimum paired frames', count >= 30)
                estimate = [float(row['longitude_deg']), float(row['latitude_deg'])]
                delta = point(*estimate, height)-truth
                check(label+' evaluated ENU error',
                      abs(float(row['east_error_m'])-delta@east) < 1e-6
                      and abs(float(row['north_error_m'])-delta@north) < 1e-6
                      and abs(float(row['horizontal_error_km'])-np.hypot(delta@east, delta@north)/1000) < 1e-9)
                if method == 'doppler_same_frames':
                    prediction, _ = predict_frequency(estimate+[float(row['frequency_bias_hz'])], pf[:count], vf[:count])
                    cost = float(np.sum((prediction-frequency[:count])**2/fvariance[:count]))
                    check(label+' own TLE Doppler cost', np.isclose(cost, float(row['cost']), rtol=1e-8, atol=1e-6))
                    continue
                state = estimate+[float(row['clock_bias_m']), float(row['clock_drift_mps'])]
                rmodel, fmodel, _, _ = predict_joint(state, rt[:count], pr[:count], pf[:count], vf[:count],
                                                     manifest['reference_time_s'], carrier_hz=carrier, height_m=height)
                re, fe = rmodel-ranges[:count], fmodel-frequency[:count]
                rcost = float(np.sum(re**2/rvariance[:count]))
                fcost = float(np.sum(fe**2/fvariance[:count]))
                check(label+' separate range and frequency cost',
                      np.isclose(rcost, float(row['range_cost']), rtol=1e-8, atol=1e-6)
                      and np.isclose(fcost, float(row['frequency_cost']), rtol=1e-8, atol=1e-6)
                      and np.isclose(rcost+fcost, float(row['cost']), rtol=1e-8, atol=1e-6))
                check(label+' shared clock drift and frequency offset',
                      abs(float(row['frequency_bias_hz'])+carrier/C*state[3]) < 1e-8
                      and abs(float(row['clock_bias_s'])-state[2]/C) < 1e-15
                      and abs(float(row['clock_drift_s_per_s'])-state[3]/C) < 1e-15)
                check(label+' recorded raw postfit residual RMS',
                      np.isclose(np.sqrt(np.mean(re**2)), float(row['range_rms_m']), rtol=1e-9, atol=1e-7)
                      and np.isclose(np.sqrt(np.mean(fe**2)), float(row['frequency_rms_hz']), rtol=1e-9, atol=1e-7))
                if second in (30, 324, 648):
                    independent, status = solve_joint(ranges[:count], rvariance[:count], rt[:count], pr[:count],
                                                       frequency[:count], fvariance[:count], pf[:count], vf[:count],
                                                       manifest['reference_time_s'], regrid=True,
                                                       carrier_hz=carrier, height_m=height)
                    result = dict(group=key, elapsed_s=second, recorded_cost=rcost+fcost,
                                  independent_status=status['status'], independent_cost=status.get('cost'))
                    if independent is None:
                        warnings.append(label+' independent grid did not converge')
                    else:
                        result['independent_estimate'] = independent.tolist()
                        result['independent_improvement'] = rcost+fcost-status['cost']
                        if status['cost'] < rcost+fcost-max(1e-4, 1e-5*(rcost+fcost)):
                            warnings.append(label+' independent grid found a lower weighted residual')
                    diagnostics.append(result)
        # Only diagnostic calculations below use the POD orbit and reference terminal.
        if len(times):
            pod_range, _ = geometry(*orbits['pod'].state(rt), truth)
            _, pod_rate = geometry(*orbits['pod'].state(times), truth)
            range_error = ranges-pod_range
            frequency_error = frequency+carrier/C*pod_rate
            covariance = float(np.cov(range_error, frequency_error, ddof=1)[0, 1]) if len(times) > 1 else None
            correlation = (float(np.corrcoef(range_error, frequency_error)[0, 1])
                           if len(times) > 1 and np.std(range_error) > 0 and np.std(frequency_error) > 0 else None)
            measurement_groups[key] = dict(
                count=len(times), range_error_m=statistics(range_error),
                delay_error_ns=statistics(range_error/C*1e9), frequency_error_hz=statistics(frequency_error),
                range_normalized_error=statistics(range_error/np.sqrt(rvariance)),
                frequency_normalized_error=statistics(frequency_error/np.sqrt(fvariance)),
                range_sigma_m=statistics(np.sqrt(rvariance)),
                frequency_sigma_hz=statistics(np.sqrt(fvariance)),
                empirical_error_covariance_m_hz=covariance, empirical_error_correlation=correlation,
                covariance_note='Across-epoch error diagnostic including systematic errors; not used to tune solver weights')
        else:
            measurement_groups[key] = dict(count=0, status='no_joint_valid_observations',
                                           range_error_m=statistics([]), frequency_error_hz=statistics([]))
            warnings.append(key+' has no paired timing/frequency observations')
    atomic_json(out / 'measurement_validation.json', dict(
        orbit_source='pod_evaluation_only', groups=measurement_groups,
        range_observation='c * ((measured sync receive time - known frame launch time) - known sync transmit offset)',
        frequency_observation='TLE precompensation prediction + time_scale * DD pilot residual',
        covariance_assumption='Diagonal approximation; sync and DD payload samples are disjoint but share acquisition and timewarp'))
    report = dict(status='passed_with_diagnostics' if warnings else 'passed', check_count=len(checks),
                  same_iq_frames=same_iq_frames, unchanged_original_frequency_observations=same_doppler_observations,
                  timing_observation_count=timing_count, warnings=warnings,
                  checkpoints=diagnostics, retained_iq=saved_iq, checks=checks,
                  runtime=dict(interpolation_backend=INTERPOLATION_BACKEND,
                               packages={name: version(name) for name in ('numpy', 'scipy', 'astropy', 'sgp4', 'numba')}),
                  script_sha256=digest(Path(__file__)))
    atomic_json(out / 'verification.json', report)
    print('JOINT VERIFICATION', report['status'], report['check_count'], 'checks', flush=True)
    for warning in warnings:
        print('DIAGNOSTIC', warning, flush=True)
    print(json.dumps(measurement_groups), flush=True)


if __name__ == '__main__':
    main()
