"""Reproduce and ablate joint localization using saved observations only."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import least_squares

from common import C, FC, HEIGHT, point
from positioning import solve as solve_doppler
from positioning_joint import predict_joint, solve_joint, parameter_bounds


def fit_calibrated_clock(data):
    """Diagnostic for the generator's known zero clock bias and drift."""
    yr, vr, tr, pr, yf, vf, pf, vel, reference = data
    sr, sf = np.sqrt(vr), np.sqrt(vf)

    def residual(position):
        model_range, model_frequency, _, _ = predict_joint(
            [*position, 0., 0.], tr, pr, pf, vel, reference)
        return np.r_[(model_range - yr) / sr, (model_frequency - yf) / sf]

    def jacobian(position):
        _, _, jr, jf = predict_joint([*position, 0., 0.], tr, pr, pf, vel, reference)
        return np.vstack((jr[:, :2] / sr[:, None], jf[:, :2] / sf[:, None]))

    low, high = parameter_bounds()
    candidates = []
    for lon in np.arange(low[0], high[0] + .01, .25):
        for lat in np.arange(low[1], high[1] + .01, .25):
            value = residual([lon, lat])
            candidates.append((float(value @ value), [lon, lat]))
    fits = []
    for _, initial in sorted(candidates)[:5]:
        fit = least_squares(residual, initial, jac=jacobian, bounds=(low[:2], high[:2]),
                            ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=2000)
        if fit.success:
            fits.append(fit)
    if not fits:
        raise RuntimeError('Calibrated-clock fit did not converge')
    best = min(fits, key=lambda fit: fit.cost)
    return np.r_[best.x, 0., 0.]


def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    paths = [root / 'results_joint/observations.csv', root / 'results_joint/positions.csv',
             root / 'data/tle_age_comparison/pass.json', root / 'data/tle_age_comparison/orbits.npz',
             root / 'positioning.py', root / 'positioning_joint.py', root / 'common.py',
             Path(__file__).resolve()]
    manifest = {'sources': {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in paths},
                'evaluation_second': 648,
                'policy': 'POD orbit and calibrated clocks are explicitly conditional diagnostics. '
                          'Range floors are a predeclared sensitivity sweep, never selected by truth.'}
    with paths[0].open(newline='', encoding='utf-8') as handle:
        observations = list(csv.DictReader(handle))
    with paths[1].open(newline='', encoding='utf-8') as handle:
        positions = list(csv.DictReader(handle))
    meta = json.loads(paths[2].read_text(encoding='utf-8'))
    with np.load(paths[3]) as archive:
        orbits = {key: CubicHermiteSpline(archive[key+'_t'], archive[key+'_p'], archive[key+'_v'],
                                         extrapolate=False)
                  for key in ('pod', 'tle1', 'tle3', 'tle7', 'tle14')}
    results = []
    diagnostics = []
    for group in ('tle1', 'tle3', 'tle7', 'tle14'):
        selected = sorted((row for row in observations if row['group'] == group
                           and row['status'] == 'ok' and row['timing_status'] == 'ok'
                           and float(row['time_s']) <= meta['start_s'] + 648),
                          key=lambda row: float(row['time_s']))
        def values(name):
            return np.array([float(row[name]) for row in selected])
        yr = values('pseudorange_m')
        vr = values('variance_m2')
        tr = values('range_time_s')
        yf = values('observed_hz')
        vf = values('variance_hz2')
        tf = values('time_s')
        orbit = orbits[group]
        pr, pf, vel = orbit(tr), orbit(tf), orbit(tf, 1)
        data = (yr, vr, tr, pr, yf, vf, pf, vel, meta['start_s'])
        baseline, baseline_info = solve_joint(*data)
        if baseline is None:
            raise RuntimeError(f'{group} baseline failed')
        saved = next(row for row in positions if row['group'] == group
                     and row['method'] == 'joint' and int(row['elapsed_s']) == 648)
        difference = np.linalg.norm(point(*baseline[:2]) -
                                    point(float(saved['longitude_deg']), float(saved['latitude_deg'])))
        if difference > .1:
            raise AssertionError(f'{group} reproduction differs by {difference} m')

        def record(method, state, solver_data, **details):
            if state is None:
                raise RuntimeError(f'{group} {method} failed')
            model_range, model_frequency, jr, jf = predict_joint(
                state, solver_data[2], solver_data[3], solver_data[6], solver_data[7], solver_data[8])
            results.append(dict(group=group, method=method, count=len(yr),
                                longitude_deg=float(state[0]), latitude_deg=float(state[1]),
                                clock_bias_m=float(state[2]), clock_drift_mps=float(state[3]),
                                range_rms_m=float(np.sqrt(np.mean((model_range-yr)**2))),
                                frequency_rms_hz=float(np.sqrt(np.mean((model_frequency-yf)**2))),
                                **details))

        record('original', baseline, data, reproduction_difference_m=float(difference))
        _, _, jr, jf = predict_joint(baseline, tr, pr, pf, vel, meta['start_s'])
        scaled_jr = jr / np.sqrt(vr)[:, None]
        # Remove the subspace explained by the two clock parameters.
        position_jac = scaled_jr[:, :2]
        clock_jac = scaled_jr[:, 2:]
        remaining = position_jac - clock_jac @ np.linalg.lstsq(clock_jac, position_jac, rcond=None)[0]
        range_information_retained = float(np.linalg.norm(remaining)**2 / np.linalg.norm(position_jac)**2)
        diagnostics.append(dict(group=group, range_sigma_m=float(np.median(np.sqrt(vr))),
                                range_reduced_chi_square=baseline_info['range_cost'] / max(len(yr)-4, 1),
                                frequency_reduced_chi_square=baseline_info['frequency_cost'] / max(len(yf)-4, 1),
                                range_cost_fraction=baseline_info['range_cost'] / baseline_info['cost'],
                                range_position_jacobian_energy_retained_after_clock_projection=range_information_retained))
        for floor in (1., 10., 30., 100., 300.):
            adjusted = (yr, vr + floor**2, tr, pr, yf, vf, pf, vel, meta['start_s'])
            state, _ = solve_joint(*adjusted, previous=baseline, regrid=True)
            record(f'range_model_sigma_{floor:g}m', state, adjusted)
        record('known_zero_clock', fit_calibrated_clock(data), data)
        pod = orbits['pod']
        pod_data = (yr, vr, tr, pod(tr), yf, vf, pod(tf), pod(tf, 1), meta['start_s'])
        pod_state, _ = solve_joint(*pod_data)
        record('pod_joint_control', pod_state, pod_data)
        doppler_state, _ = solve_doppler(yf, vf, pod(tf), pod(tf, 1))
        if doppler_state is None:
            raise RuntimeError('POD Doppler control failed')
        results.append(dict(group=group, method='pod_doppler_control', count=len(yr),
                            longitude_deg=float(doppler_state[0]), latitude_deg=float(doppler_state[1]),
                            frequency_bias_hz=float(doppler_state[2])))
        newest = orbits['tle1']
        newest_data = (yr, vr, tr, newest(tr), yf, vf, newest(tf), newest(tf, 1), meta['start_s'])
        state, _ = solve_joint(*newest_data)
        record('newest_available_tle_joint', state, newest_data)
        print(f'Completed {group}', flush=True)

    # Ground truth enters only after every estimation and method selection has finished.
    truth = point(*meta['truth_llh'])
    lon, lat = np.deg2rad(meta['truth_llh'][:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    for row in results:
        delta = point(row['longitude_deg'], row['latitude_deg'], HEIGHT) - truth
        row['horizontal_error_m'] = float(np.hypot(delta @ east, delta @ north))
    for filename, rows in (('ablation_results.csv', results), ('weight_diagnostics.csv', diagnostics)):
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (output / filename).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    manifest['status'] = 'complete'
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for row in results:
        print(f"{row['group']:5s} {row['method']:28s} {row['horizontal_error_m']:.6f} m")
    print(json.dumps(diagnostics, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    run(root, args.output or root / 'diagnostics/joint_review_20261119')
