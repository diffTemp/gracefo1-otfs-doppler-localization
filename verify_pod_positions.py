"""Verify POD geometry, reconstructed frequency inputs, schedules and selected WLS fits."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from common import HEIGHT, ROOT, digest, dump, point
from positioning import predict, solve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results_pod')
    args = parser.parse_args()
    out = args.out.resolve()
    manifest = json.loads((out / 'positioning_manifest.json').read_text())
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    check('Complete POD localization', manifest['status'] == 'complete' and manifest['orbit_source'] == 'pod')
    check('Reconstructed Doppler formula', manifest['observation_formula'] == 'predicted_hz + time_scale * residual_hz')
    for name, source in manifest['sources'].items():
        check('Source hash ' + name, digest(ROOT / source['path']) == source['sha256'])
    for name, checksum in manifest['outputs'].items():
        check('Output hash ' + name, digest(out / name) == checksum)
    check('Copied original observations', digest(out / 'observations.csv') == manifest['sources']['observations']['sha256'])
    meta = json.loads((ROOT / manifest['sources']['pass_metadata']['path']).read_text())
    with (out / 'observations.csv').open() as stream:
        observations = list(csv.DictReader(stream))
    with (out / 'positions.csv').open() as stream:
        solutions = list(csv.DictReader(stream))
    summary = json.loads((out / 'position_summary.json').read_text())
    with np.load(ROOT / manifest['sources']['orbits']['path']) as archive:
        pod = CubicHermiteSpline(archive['pod_t'], archive['pod_p'], archive['pod_v'], extrapolate=False)
    source_dir = ROOT / manifest['source_observations_dir']
    attribution_path = source_dir / 'attribution.json'
    attribution = json.loads(attribution_path.read_text()) if attribution_path.exists() else None
    truth = point(*meta['truth_llh'])
    lon, lat = np.deg2rad(meta['truth_llh'][:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    check('Fixed station height', manifest['parameters']['receiver_height_m'] == HEIGHT)
    check('Saved solution count', len(solutions) == manifest['solution_count'])
    checkpoints = []
    for key in ('tle7', 'tle14'):
        valid = sorted((row for row in observations if row['group'] == key and row['status'] == 'ok'),
                       key=lambda row: float(row['time_s']))
        def values(name):
            return np.array([float(row[name]) for row in valid])
        times, variance = values('time_s'), values('variance_hz2')
        residual = values('time_scale') * values('residual_hz')
        measured = values('predicted_hz') + residual
        check(key + ' finite valid observations', np.isfinite(measured).all() and np.isfinite(variance).all() and np.all(variance > 0))
        check(key + ' pilot scale', np.allclose(residual, values('pilot_residual_rx_hz'), atol=1e-8, rtol=0))
        check(key + ' frequency sum', np.allclose(measured, values('observed_hz'), atol=1e-8, rtol=0))
        check(key + ' accepted observation count', len(valid) == manifest['observation_counts'][key]['ok'])
        satellite_p, satellite_v = pod(times), pod(times, 1)
        check(key + ' no orbit extrapolation', np.isfinite(satellite_p).all() and np.isfinite(satellite_v).all())
        group = [row for row in solutions if row['group'] == key]
        check(key + ' complete second schedule', [int(row['elapsed_s']) for row in group] ==
              list(range(30, int(np.floor(meta['duration_s'])) + 1)))
        good = [row for row in group if row['status'] == 'ok']
        check(key + ' solution summary counts', len(good) == summary[key]['solution_count'] and
              len(group)-len(good) == summary[key]['failed_count'])
        for row in group:
            second = int(row['elapsed_s'])
            count = int(np.searchsorted(times, meta['start_s'] + second, side='right'))
            check(f'{key} cumulative observations {second}', count == int(row['observation_count']))
            if row['status'] != 'ok':
                continue
            estimate = np.array([float(row[name]) for name in ('longitude_deg', 'latitude_deg', 'frequency_bias_hz')])
            delta = point(estimate[0], estimate[1]) - truth
            error_km = float(np.hypot(delta @ east, delta @ north) / 1000)
            check(f'{key} ENU error {second}', abs(error_km-float(row['horizontal_error_km'])) < 1e-9)
            predicted, _ = predict(estimate, satellite_p[:count], satellite_v[:count])
            cost = float(np.sum((predicted-measured[:count])**2 / variance[:count]))
            check(f'{key} recorded POD fit cost {second}', np.isclose(cost, float(row['cost']), rtol=1e-8, atol=1e-6))
            if second in (30, 324, 648):
                independent, diagnostics = solve(measured[:count], variance[:count], satellite_p[:count],
                                                 satellite_v[:count], regrid=True)
                check(f'{key} independent solution {second}', independent is not None)
                check(f'{key} independent grid cost {second}', np.isclose(cost, diagnostics['cost'], rtol=1e-5, atol=1e-4))
                checkpoints.append(dict(group=key, elapsed_s=second, recorded_cost=cost,
                                        independent_cost=diagnostics['cost']))
        if attribution is not None:
            last = summary[key]['last_valid']
            reference = attribution[key]['measured_with_pod']
            check(key + ' independent terminal frame count', last['observation_count'] == attribution[key]['frame_count'])
            check(key + ' independent terminal error', abs(last['horizontal_error_km']*1000-reference['horizontal_error_m']) < .01)
            check(key + ' independent terminal bias', abs(last['frequency_bias_hz']-reference['frequency_bias_hz']) < 1e-3)
    dump(out / 'verification.json', dict(status='passed', check_count=len(checks), checkpoints=checkpoints,
                                         checks=checks, script_sha256=digest(Path(__file__))))
    print('POD VERIFICATION PASSED', len(checks), flush=True)


if __name__ == '__main__':
    main()
