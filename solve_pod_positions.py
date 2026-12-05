"""Locate the receiver using measured OTFS Doppler and known POD satellite states."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from common import FC, HEIGHT, LAT_BOUNDS, LON_BOUNDS, ROOT, digest, dump, point
from orbits import load_orbits
from positioning import solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, default=ROOT / 'results_pilot')
    parser.add_argument('--out', type=Path, default=ROOT / 'results_pod')
    args = parser.parse_args()
    source_dir, out = args.observations.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source_paths = {
        'observations': source_dir / 'observations.csv',
        'source_run_manifest': source_dir / 'run_manifest.json',
        'orbits': ROOT / 'data/orbits.npz',
        'pass_metadata': ROOT / 'data/pass.json',
        'solver_driver': Path(__file__).resolve(),
        'positioning': ROOT / 'positioning.py',
        'common': ROOT / 'common.py',
        'orbit_interpolator': ROOT / 'orbits.py',
    }
    sources = {key: {'path': os.path.relpath(path, ROOT).replace(os.sep, '/'),
                     'sha256': digest(path)} for key, path in source_paths.items()}
    meta = json.loads(source_paths['pass_metadata'].read_text())
    source_run = json.loads(source_paths['source_run_manifest'].read_text())
    assert source_run['status'] == 'complete' and not source_run['smoke']
    for key in ('data/orbits.npz', 'data/pass.json', 'common.py', 'orbits.py'):
        assert digest(ROOT / key) == source_run['signature']['files'][key], key
    with source_paths['observations'].open(newline='') as stream:
        all_observations = list(csv.DictReader(stream))
    expected_frames = source_run['expected_frames']
    assert len(all_observations) == 2 * expected_frames
    assert len({(row['group'], row['index']) for row in all_observations}) == len(all_observations)
    if source_paths['observations'] != out / 'observations.csv':
        shutil.copyfile(source_paths['observations'], out / 'observations.csv')

    manifest = {
        'status': 'running',
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'orbit_source': 'pod',
        'observation_formula': 'predicted_hz + time_scale * residual_hz',
        'source_observations_dir': os.path.relpath(source_dir, ROOT).replace(os.sep, '/'),
        'sources': sources,
        'parameters': {
            'carrier_hz': FC, 'receiver_height_m': HEIGHT,
            'longitude_bounds_deg': list(LON_BOUNDS), 'latitude_bounds_deg': list(LAT_BOUNDS),
            'frequency_bias_bounds_hz': [-6000, 6000], 'grid_step_deg': .25,
            'grid_candidates': 5, 'grid_recheck_s': 30, 'first_solution_s': 30,
            'solution_interval_s': 1, 'minimum_observations': 30,
            'seed': source_run['signature']['seed'], 'snr_db': source_run['signature']['snr_db'],
            'receiver_position_truth_use': 'post-estimation ENU evaluation only',
        },
    }
    dump(out / 'positioning_manifest.json', manifest)
    pod = load_orbits(source_paths['orbits'])['pod']
    rows, counts = [], {}
    start = meta['start_s']
    for key in ('tle7', 'tle14'):
        group = [row for row in all_observations if row['group'] == key]
        assert len(group) == expected_frames
        observations = sorted((row for row in group if row['status'] == 'ok'),
                              key=lambda row: float(row['time_s']))
        counts[key] = {'ok': len(observations), 'failed': len(group) - len(observations)}
        assert counts[key]['ok'] == source_run['receiver_counts'][key]['ok']
        def values(name):
            return np.array([float(row[name]) for row in observations])
        times, variance = values('time_s'), values('variance_hz2')
        residual_rx = values('time_scale') * values('residual_hz')
        measured = values('predicted_hz') + residual_rx
        np.testing.assert_allclose(residual_rx, values('pilot_residual_rx_hz'), rtol=0, atol=1e-8)
        np.testing.assert_allclose(measured, values('observed_hz'), rtol=0, atol=1e-8)
        assert np.isfinite(times).all() and np.isfinite(measured).all()
        assert np.isfinite(variance).all() and np.all(variance > 0)
        positions, velocities = pod.state(times)
        previous = None
        for second in range(30, int(np.floor(meta['duration_s'])) + 1):
            count = int(np.searchsorted(times, start + second, side='right'))
            row = dict(group=key, elapsed_s=second, observation_count=count)
            if count < 30:
                row['status'] = 'insufficient_observations'
                rows.append(row)
                continue
            estimate, diagnostics = solve(measured[:count], variance[:count], positions[:count],
                                          velocities[:count], previous, regrid=second % 30 == 0)
            row.update(diagnostics)
            if estimate is not None:
                previous = estimate
                row.update(longitude_deg=float(estimate[0]), latitude_deg=float(estimate[1]),
                           frequency_bias_hz=float(estimate[2]))
            rows.append(row)
            if second % 60 == 0:
                print('POSITION', key, second, diagnostics, flush=True)

    # Receiver truth is used after both groups have completed estimation.
    truth = point(*meta['truth_llh'])
    lon, lat = np.deg2rad(meta['truth_llh'][:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    for row in rows:
        if row['status'] == 'ok':
            delta = point(row['longitude_deg'], row['latitude_deg']) - truth
            row.update(east_error_m=float(delta @ east), north_error_m=float(delta @ north),
                       horizontal_error_km=float(np.hypot(delta @ east, delta @ north) / 1000))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / 'positions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for key in ('tle7', 'tle14'):
        group = [row for row in rows if row['group'] == key]
        good = [row for row in group if row['status'] == 'ok']
        summary[key] = dict(solution_count=len(good), failed_count=len(group)-len(good),
                            boundary_count=sum(row.get('boundary_hit', False) for row in group),
                            ill_conditioned_count=sum(row.get('ill_conditioned', False) for row in group),
                            last_valid=good[-1] if good else None, terminal_valid=group[-1]['status'] == 'ok')
    dump(out / 'position_summary.json', summary)
    for key, path in source_paths.items():
        assert digest(path) == sources[key]['sha256'], f'Input changed while solving: {key}'
    manifest.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(),
                    observation_counts=counts, solution_count=len(rows),
                    outputs={name: digest(out / name) for name in
                             ('observations.csv', 'positions.csv', 'position_summary.json')})
    dump(out / 'positioning_manifest.json', manifest)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
