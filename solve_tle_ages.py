"""Locate from restored OTFS Doppler using each group's own old TLE states."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from common import ROOT, HEIGHT, FC, LON_BOUNDS, LAT_BOUNDS, point, digest
from positioning import solve
from run_tle_ages import GROUPS, DATA, load_age_orbits, signature, atomic_json


def reconstructed_observations(observations, key):
    good = sorted((row for row in observations if row['group'] == key and row['status'] == 'ok'),
                  key=lambda row: float(row['time_s']))
    def values(name):
        return np.array([float(row[name]) for row in good])
    times, variance = values('time_s'), values('variance_hz2')
    restored_residual = values('time_scale') * values('residual_hz')
    measured = values('predicted_hz') + restored_residual
    assert np.isfinite(times).all() and np.all(np.diff(times) > 0)
    assert np.isfinite(measured).all() and np.isfinite(variance).all() and np.all(variance > 0)
    assert np.allclose(restored_residual, values('pilot_residual_rx_hz'), atol=1e-8, rtol=0)
    assert np.allclose(measured, values('observed_hz'), atol=1e-8, rtol=0)
    return times, measured, variance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results_tle_ages')
    args = parser.parse_args()
    out = args.out.resolve()
    run_manifest = json.loads((out / 'run_manifest.json').read_text())
    assert run_manifest['status'] == 'complete' and not run_manifest['smoke']
    assert run_manifest['signature'] == signature(), 'Signal inputs/source no longer match the completed run'
    assert digest(out / 'observations.csv') == run_manifest['observations_sha256']
    meta = json.loads((DATA / 'pass.json').read_text())
    with (out / 'observations.csv').open() as stream:
        observations = list(csv.DictReader(stream))
    source_paths = {name: ROOT / name for name in ('solve_tle_ages.py', 'positioning.py', 'common.py', 'orbits.py', 'run_tle_ages.py')}
    source_paths.update(pass_metadata=DATA / 'pass.json', orbits=DATA / 'orbits.npz',
                        observations=out / 'observations.csv', run_manifest=out / 'run_manifest.json')
    sources = {}
    for name, path in source_paths.items():
        try:
            relative = str(path.relative_to(ROOT))
        except ValueError:
            relative = str(path)
        sources[name] = dict(path=relative, sha256=digest(path))
    manifest = dict(status='running', orbit_source='per_group_tle',
                    observation_formula='predicted_hz + time_scale * residual_hz',
                    groups=list(GROUPS), sources=sources, observation_counts=run_manifest['receiver_counts'],
                    parameters=dict(carrier_hz=FC, receiver_height_m=HEIGHT, longitude_bounds=list(LON_BOUNDS),
                                    latitude_bounds=list(LAT_BOUNDS), frequency_bias_bounds_hz=[-6000, 6000],
                                    start_after_s=30, minimum_valid_frames=30, output_period_s=1,
                                    grid_step_deg=.25, grid_best_candidates=5, regrid_period_s=30),
                    truth_access='Evaluation only, after all four estimation branches finish')
    atomic_json(out / 'positioning_manifest.json', manifest)
    orbits = load_age_orbits()
    rows = []
    started = time.monotonic()
    for key in GROUPS:
        times, measured, variance = reconstructed_observations(observations, key)
        satellite_p, satellite_v = orbits[key].state(times)
        previous = None
        for second in range(30, int(np.floor(meta['duration_s']))+1):
            count = int(np.searchsorted(times, meta['start_s']+second, side='right'))
            row = dict(group=key, elapsed_s=second, observation_count=count)
            if count < 30:
                row['status'] = 'insufficient_observations'
                rows.append(row)
                continue
            try:
                estimate, diagnostics = solve(measured[:count], variance[:count], satellite_p[:count],
                                              satellite_v[:count], previous, regrid=second % 30 == 0)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                estimate, diagnostics = None, dict(status='solver_failed', message=str(exc))
            row.update(diagnostics)
            if estimate is not None:
                previous = estimate
                row.update(longitude_deg=float(estimate[0]), latitude_deg=float(estimate[1]),
                           frequency_bias_hz=float(estimate[2]))
            rows.append(row)
            if second % 60 == 0:
                print('POSITION', key, second, diagnostics, flush=True)
    # Neither POD satellite states nor the receiver truth enters the calls to solve above.
    truth = point(*meta['truth_llh'])
    lon, lat = np.deg2rad(meta['truth_llh'][:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    for row in rows:
        if row['status'] == 'ok':
            delta = point(row['longitude_deg'], row['latitude_deg'], HEIGHT) - truth
            row.update(east_error_m=float(delta@east), north_error_m=float(delta@north),
                       horizontal_error_km=float(np.hypot(delta@east, delta@north)/1000))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = out / 'positions.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out / 'positions.csv')
    summary = {}
    for key in GROUPS:
        group = [row for row in rows if row['group'] == key]
        good = [row for row in group if row['status'] == 'ok']
        summary[key] = dict(solution_count=len(good), failed_count=len(group)-len(good),
                            boundary_count=sum(row.get('boundary_hit', False) for row in group),
                            ill_conditioned_count=sum(row.get('ill_conditioned', False) for row in group),
                            last_valid=good[-1] if good else None, terminal_valid=group[-1]['status'] == 'ok')
    atomic_json(out / 'position_summary.json', summary)
    manifest.update(status='complete', solution_count=len(rows), elapsed_seconds=time.monotonic()-started,
                    outputs={name: digest(out / name) for name in ('positions.csv', 'position_summary.json')})
    atomic_json(out / 'positioning_manifest.json', manifest)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
