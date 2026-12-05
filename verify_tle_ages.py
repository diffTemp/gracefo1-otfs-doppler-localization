"""Audit paired IQ, restored pilot observations and per-group TLE localization."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import csv
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from common import ROOT, C, FC, HEIGHT, SEED, point, geometry, digest
from interpolation import INTERPOLATION_BACKEND
from positioning import predict, solve
from run_tle_ages import GROUPS, DATA, PERIOD, load_age_orbits, frame_indices, signature, atomic_json
from solve_tle_ages import reconstructed_observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results_tle_ages')
    args = parser.parse_args()
    out = args.out.resolve()
    checks, warnings = [], []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    run = json.loads((out / 'run_manifest.json').read_text())
    manifest = json.loads((out / 'positioning_manifest.json').read_text())
    meta = json.loads((DATA / 'pass.json').read_text())
    summary = json.loads((out / 'position_summary.json').read_text())
    check('Complete full IQ run', run['status'] == 'complete' and not run['smoke'])
    check('Current scientific signal source signature', run['signature'] == signature())
    check('Per-group TLE localization completed', manifest['status'] == 'complete' and manifest['orbit_source'] == 'per_group_tle')
    check('Explicit restored frequency formula', manifest['observation_formula'] == 'predicted_hz + time_scale * residual_hz')
    check('Station height and carrier', manifest['parameters']['receiver_height_m'] == HEIGHT and manifest['parameters']['carrier_hz'] == FC)
    for name, source in manifest['sources'].items():
        check('Source hash '+name, digest(ROOT / source['path']) == source['sha256'])
    for name, checksum in manifest['outputs'].items():
        check('Output hash '+name, digest(out / name) == checksum)
    check('Observation CSV hash', digest(out / 'observations.csv') == run['observations_sha256'])
    with (out / 'observations.csv').open() as stream:
        observations = list(csv.DictReader(stream))
    with (out / 'positions.csv').open() as stream:
        solutions = list(csv.DictReader(stream))
    indices = frame_indices(meta)
    check('Complete frame count', run['expected_frames'] == len(indices))
    check('Four observations per frame', len(observations) == len(indices)*len(GROUPS))
    by_frame = {(int(row['index']), row['group']): row for row in observations}
    check('Unique frame/group observations', len(by_frame) == len(observations))
    retained = {indices[0], indices[len(indices)//2], indices[-1]}
    saved_iq = []
    for index in indices:
        record = json.loads((out / 'frames' / f'{index:05d}.json').read_text())
        check(f'Frame {index} identity and groups', record['index'] == index and set(record['observations']) == set(GROUPS))
        check(f'Frame {index} launch and seed', abs(record['launch_s']-(meta['start_s']+PERIOD*index)) < 1e-8 and record['seed'] == SEED+index)
        failed = False
        for key in GROUPS:
            csv_row, frame_row = by_frame[index, key], record['observations'][key]
            check(f'Frame {index} {key} common IQ', frame_row['input_iq_sha256'] == csv_row['input_iq_sha256'] == record['input_iq_sha256'])
            check(f'Frame {index} {key} status', csv_row['status'] == frame_row['status'])
            failed |= frame_row['status'] != 'ok'
            if frame_row['status'] == 'ok':
                fields = ('time_s', 'predicted_hz', 'residual_hz', 'time_scale', 'pilot_residual_rx_hz', 'observed_hz', 'variance_hz2')
                check(f'Frame {index} {key} observation fidelity', all(float(csv_row[name]) == frame_row[name] for name in fields))
        iq_path = out / 'iq' / f'frame_{index:05d}.npz'
        if index in retained or failed:
            check(f'Frame {index} retained IQ', iq_path.exists())
        if iq_path.exists():
            with np.load(iq_path) as cache:
                checksum = hashlib.sha256(cache['iq'].tobytes()).hexdigest()
                check(f'Frame {index} saved IQ hash', checksum == str(cache['input_iq_sha256']) == record['input_iq_sha256'])
                check(f'Frame {index} saved IQ timing', float(cache['t0_s']) == record['t0_s'] and float(cache['launch_s']) == record['launch_s'])
                check(f'Frame {index} saved IQ samples', len(cache['iq']) == record['sample_count'])
            saved_iq.append(dict(index=index, sha256=checksum))
    orbits = load_age_orbits()
    truth = point(*meta['truth_llh'])
    lon, lat = np.deg2rad(meta['truth_llh'][:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    checkpoints, frequency_groups = [], {}
    expected_seconds = list(range(30, int(np.floor(meta['duration_s']))+1))
    check('Complete solution row count', len(solutions) == manifest['solution_count'] == len(expected_seconds)*len(GROUPS))
    for key in GROUPS:
        times, measured, variance = reconstructed_observations(observations, key)
        check(key+' receiver counts', len(times) == run['receiver_counts'][key]['ok'] and
              len(indices)-len(times) == run['receiver_counts'][key]['receiver_failed'])
        satellite_p, satellite_v = orbits[key].state(times)
        check(key+' no orbit extrapolation', np.isfinite(satellite_p).all() and np.isfinite(satellite_v).all())
        group = [row for row in solutions if row['group'] == key]
        check(key+' complete one-second cumulative schedule', [int(row['elapsed_s']) for row in group] == expected_seconds)
        good = [row for row in group if row['status'] == 'ok']
        check(key+' summary counts', len(good) == summary[key]['solution_count'] and len(group)-len(good) == summary[key]['failed_count'])
        check(key+' boundary count', sum(row.get('boundary_hit') == 'True' for row in group) == summary[key]['boundary_count'])
        check(key+' condition count', sum(row.get('ill_conditioned') == 'True' for row in group) == summary[key]['ill_conditioned_count'])
        for row in group:
            second = int(row['elapsed_s'])
            count = int(np.searchsorted(times, meta['start_s']+second, side='right'))
            check(f'{key} cumulative observations {second}', count == int(row['observation_count']))
            if row['status'] != 'ok':
                continue
            estimate = np.array([float(row[name]) for name in ('longitude_deg', 'latitude_deg', 'frequency_bias_hz')])
            check(f'{key} observation minimum {second}', count >= 30)
            delta = point(estimate[0], estimate[1], HEIGHT) - truth
            check(f'{key} ENU {second}', abs(float(row['east_error_m'])-delta@east) < 1e-6 and
                  abs(float(row['north_error_m'])-delta@north) < 1e-6 and
                  abs(float(row['horizontal_error_km'])-np.hypot(delta@east, delta@north)/1000) < 1e-9)
            model, _ = predict(estimate, satellite_p[:count], satellite_v[:count])
            cost = float(np.sum((model-measured[:count])**2/variance[:count]))
            check(f'{key} own TLE fit cost {second}', np.isclose(cost, float(row['cost']), rtol=1e-8, atol=1e-6))
            if second in (30, 324, 648):
                independent, diagnostics = solve(measured[:count], variance[:count], satellite_p[:count], satellite_v[:count], regrid=True)
                checkpoint = dict(group=key, elapsed_s=second, recorded_cost=cost,
                                  independent_status=diagnostics['status'], independent_cost=diagnostics.get('cost'))
                if independent is None:
                    warnings.append(f'{key} independent regrid did not converge at {second} s')
                else:
                    checkpoint['independent_estimate'] = independent.tolist()
                    checkpoint['independent_improvement'] = cost-diagnostics['cost']
                    if diagnostics['cost'] < cost-max(1e-4, 1e-5*cost):
                        warnings.append(f'{key} independent regrid found lower cost at {second} s: {cost:.12g} -> {diagnostics["cost"]:.12g}')
                checkpoints.append(checkpoint)
        # POD is read exclusively for post-estimation measurement-quality evaluation.
        if len(times) == 0:
            frequency_groups[key] = dict(count=0, status='no_valid_observations', bias_hz=None,
                                        rmse_hz=None, median_abs_hz=None, p95_abs_hz=None, max_abs_hz=None,
                                        predicted_minus_pod_rmse_hz=None, predicted_minus_pod_bias_hz=None)
            warnings.append(key+' has no valid frequency observations; all failed frames are retained')
            continue
        _, rate = geometry(*orbits['pod'].state(times), truth)
        pod_frequency = -FC/C*rate
        predicted = np.array([float(row['predicted_hz']) for row in sorted(
            (row for row in observations if row['group'] == key and row['status'] == 'ok'), key=lambda row: float(row['time_s']))])
        error, prior_error = measured-pod_frequency, predicted-pod_frequency
        frequency_groups[key] = dict(count=len(times), bias_hz=float(np.mean(error)),
                                    rmse_hz=float(np.sqrt(np.mean(error**2))), median_abs_hz=float(np.median(abs(error))),
                                    p95_abs_hz=float(np.percentile(abs(error), 95)), max_abs_hz=float(np.max(abs(error))),
                                    predicted_minus_pod_rmse_hz=float(np.sqrt(np.mean(prior_error**2))),
                                    predicted_minus_pod_bias_hz=float(np.mean(prior_error)))
    atomic_json(out / 'frequency_validation.json', dict(orbit_source='pod_evaluation_only',
                observation_formula=manifest['observation_formula'], groups=frequency_groups))
    try:
        numba_version = version('numba')
    except PackageNotFoundError:
        numba_version = None
    runtime = dict(interpolation_backend=INTERPOLATION_BACKEND, numba_version=numba_version,
                   packages={name: version(name) for name in ('numpy', 'scipy', 'astropy', 'sgp4')},
                   scope='Verifier runtime; interpolation source is bound by the simulation signature')
    report = dict(status='passed_with_diagnostics' if warnings else 'passed', check_count=len(checks),
                  warnings=warnings, checkpoints=checkpoints, retained_iq=saved_iq, checks=checks,
                  runtime=runtime,
                  script_sha256=digest(Path(__file__)))
    atomic_json(out / 'verification.json', report)
    print('TLE AGE VERIFICATION', report['status'], len(checks), 'checks', flush=True)
    for warning in warnings:
        print('DIAGNOSTIC', warning, flush=True)
    print(json.dumps(frequency_groups), flush=True)


if __name__ == '__main__':
    main()
