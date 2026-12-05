"""Joint waveform TOA/Doppler localization with own TLE and matched-frame control."""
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

from common import ROOT, C, FC, HEIGHT, point, digest
from positioning import solve as solve_doppler
from positioning_joint import solve_joint, predict_joint, MAX_FUNCTION_EVALUATIONS
from run_joint_simulation import GROUPS, DATA, load_age_orbits, signature, atomic_json

METHODS = ('joint', 'doppler_same_frames')


def joint_observations(observations, key):
    good = sorted((r for r in observations if r['group'] == key and r['status'] == 'ok'
                   and r.get('timing_status') == 'ok'), key=lambda r: float(r['time_s']))
    def values(name):
        return np.array([float(r[name]) for r in good])
    frequency = values('predicted_hz') + values('time_scale') * values('residual_hz')
    assert np.allclose(frequency, values('observed_hz'), rtol=0, atol=1e-8)
    a = dict(good=good, times=values('time_s'), frequency=frequency,
             frequency_variance=values('variance_hz2'), range_times=values('range_time_s'),
             pseudorange=values('pseudorange_m'), range_variance=values('variance_m2'))
    assert all(np.isfinite(v).all() for k, v in a.items() if k != 'good')
    assert np.all(np.diff(a['times']) > 0)
    assert np.all(a['range_times'] <= a['times'])
    assert np.all(a['range_variance'] > 0) and np.all(a['frequency_variance'] > 0)
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'results_joint')
    out = parser.parse_args().out.resolve()
    run = json.loads((out/'run_manifest.json').read_text())
    assert run['status'] == 'complete' and not run['smoke']
    assert run['signature'] == signature(), 'Scientific source/input changed'
    assert digest(out/'observations.csv') == run['observations_sha256']
    meta = json.loads((DATA/'pass.json').read_text())
    with (out/'observations.csv').open() as f:
        observations = list(csv.DictReader(f))
    paths = {name: ROOT/name for name in ('solve_joint_positions.py', 'positioning_joint.py',
             'positioning.py', 'common.py', 'orbits.py', 'run_joint_simulation.py', 'receiver_joint.py')}
    paths.update(pass_metadata=DATA/'pass.json', orbits=DATA/'orbits.npz',
                 observations=out/'observations.csv', run_manifest=out/'run_manifest.json')
    manifest = dict(status='running', orbit_source='per_group_tle',
        sources={name: dict(path=str(path.relative_to(ROOT)), sha256=digest(path)) for name,path in paths.items()},
        reference_time_s=meta['start_s'], groups=list(GROUPS), methods=list(METHODS),
        frequency_formula='predicted_hz + time_scale * residual_hz',
        range_formula='C * (known_sync_arrival_time - known_UTC_sync_transmit_time)',
        joint_model=dict(pseudorange='range_TLE + b0_m + q_mps * (range_time - reference_time)',
                         doppler='-carrier_hz/C * (range_rate_TLE + q_mps)'),
        covariance='Diagonal waveform variances; residual range-frequency cross-covariance not modeled',
        parameters=dict(carrier_hz=FC, receiver_height_m=HEIGHT, longitude_bounds=[113,119],
            latitude_bounds=[37,43], clock_bias_bounds_m=[-300000,300000], frequency_bias_bounds_hz=[-6000,6000],
            start_after_s=30, minimum_valid_frames=30, output_period_s=1,
            grid_step_deg=.25, grid_best_candidates=5, regrid_period_s=30,
            joint_max_function_evaluations=MAX_FUNCTION_EVALUATIONS),
        paired_valid_counts=run['joint_valid_counts'],
        truth_access='POD not supplied to solver; terminal truth accessed only after all fits',
        control='Original Doppler solver rerun on exactly the same paired valid frames')
    atomic_json(out/'positioning_manifest.json', manifest)
    orbits = load_age_orbits()
    rows = []
    started = time.monotonic()
    for group in GROUPS:
        a = joint_observations(observations, group)
        pr, _ = orbits[group].state(a['range_times'])
        pf, vf = orbits[group].state(a['times'])
        for method in METHODS:
            previous = None
            for second in range(30, int(np.floor(meta['duration_s']))+1):
                count = int(np.searchsorted(a['times'], meta['start_s']+second, side='right'))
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
                            meta['start_s'], previous, regrid=second % 30 == 0, carrier_hz=FC, height_m=HEIGHT)
                    else:
                        x, diagnostics = solve_doppler(yf, vfreq, pf[:count], vf[:count], previous,
                                                       regrid=second % 30 == 0)
                except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    x, diagnostics = None, dict(status='solver_failed', message=str(exc))
                row.update(diagnostics)
                if x is not None:
                    previous = x
                    row.update(longitude_deg=float(x[0]), latitude_deg=float(x[1]))
                    if method == 'joint':
                        row.update(clock_bias_m=float(x[2]), clock_drift_mps=float(x[3]),
                            clock_bias_s=float(x[2]/C), clock_drift_s_per_s=float(x[3]/C),
                            frequency_bias_hz=float(-FC/C*x[3]))
                        predicted_r, predicted_f, _, _ = predict_joint(x, tr, pr[:count], pf[:count], vf[:count], meta['start_s'])
                        row.update(range_rms_m=float(np.sqrt(np.mean((predicted_r-yr)**2))),
                                   frequency_rms_hz=float(np.sqrt(np.mean((predicted_f-yf)**2))))
                    else:
                        row['frequency_bias_hz'] = float(x[2])
                rows.append(row)
                if second % 60 == 0:
                    print('POSITION', group, method, second, diagnostics, flush=True)
    # Evaluation is deliberately separated from estimation above.
    truth = point(*meta['truth_llh'])
    lon, lat = np.deg2rad(meta['truth_llh'][:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    for row in rows:
        if row['status'] == 'ok':
            delta = point(row['longitude_deg'], row['latitude_deg'], HEIGHT)-truth
            row.update(east_error_m=float(delta@east), north_error_m=float(delta@north),
                       horizontal_error_km=float(np.hypot(delta@east, delta@north)/1000))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = out/'positions.csv.tmp'
    with temporary.open('w', newline='') as f:
        writer=csv.DictWriter(f, fields); writer.writeheader(); writer.writerows(rows)
    temporary.replace(out/'positions.csv')
    summary = {}
    for group in GROUPS:
        summary[group] = {}
        for method in METHODS:
            rr = [r for r in rows if r['group'] == group and r['method'] == method]
            good = [r for r in rr if r['status'] == 'ok']
            summary[group][method] = dict(solution_count=len(good), failed_count=len(rr)-len(good),
                boundary_count=sum(r.get('boundary_hit', False) for r in rr),
                ill_conditioned_count=sum(r.get('ill_conditioned', False) for r in rr),
                last_valid=good[-1] if good else None, terminal_valid=rr[-1]['status'] == 'ok')
    atomic_json(out/'position_summary.json', summary)
    manifest.update(status='complete', solution_count=len(rows), elapsed_seconds=time.monotonic()-started,
                    outputs={name:digest(out/name) for name in ('positions.csv','position_summary.json')})
    atomic_json(out/'positioning_manifest.json', manifest)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
