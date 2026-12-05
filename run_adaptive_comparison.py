"""Server experiment: causal early initialization, precision gates, and noise replicates.

Real DD replay and observation-domain Gaussian simulations are separate strata.
POD/truth enter only the synthetic observation generator and post-fit evaluation.
Unknown horizontal systematic error never produces an accuracy confirmation.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from importlib.metadata import version
import json
from pathlib import Path
import platform
import socket
import time
import numpy as np
from common import ROOT, HEIGHT, point, digest, dump
import solve_ntn_epoch_evolution as epoch
import solve_ntn_positions as baseline

TARGETS = (1000, 500, 100)


def evaluate_all_positions(rows, truth_llh):
    """Posthoc audit includes provisional states, without changing solver status."""
    truth = point(*truth_llh)
    lon, lat = np.deg2rad(truth_llh[:2])
    en = np.array([[-np.sin(lon), np.cos(lon), 0.],
                   [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)]])
    for row in rows:
        if 'longitude_deg' in row:
            error = en@(point(row['longitude_deg'], row['latitude_deg'], HEIGHT)-truth)
            row['horizontal_error_m'] = float(np.linalg.norm(error))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def synthetic_observations(a, pod, truth_llh, reference_time, seed):
    """Independent conditional Gaussian replicate; no waveform/channel rerun."""
    from positioning_joint import predict_joint
    result = {k: np.array(v, copy=True) for k, v in a.items()}
    pr, _ = pod.state(a['range_times'])
    pf, vf = pod.state(a['times'])
    planted = np.array([*truth_llh[:2], 12000., 3.])
    r, f, _, _ = predict_joint(planted, a['range_times'], pr, pf, vf, reference_time)
    rng = np.random.default_rng(seed)
    result['pseudorange'] = r+rng.normal(size=len(r))*np.sqrt(a['range_variance'])
    result['frequency'] = f+rng.normal(size=len(f))*np.sqrt(a['frequency_variance'])
    return result


def estimate_case(payload):
    # Payload intentionally has only measurements and estimator ephemeris.
    from positioning_adaptive import solve_adaptive_track
    from positioning_orbit import solve_orbit_track
    group, kind, seed, a, pr, pf, vf, schedule, reference_time, windows, bias = payload
    outputs = []
    for label, window in [('legacy', 10.)]+[(f'adaptive_{w:g}s', w) for w in windows]:
        started = time.perf_counter()
        if label == 'legacy':
            rows = solve_orbit_track(group, 'joint', a, pr, pf, vf, schedule, reference_time)
        else:
            rows = solve_adaptive_track(group, 'joint', a, pr, pf, vf, schedule, reference_time,
                initialization_window_s=window, minimum_valid_frames=12,
                targets_m=TARGETS, horizontal_bias_bound_m=bias)
        duration = time.perf_counter()-started
        traces = [r.pop('_initialization_trace') for r in rows if '_initialization_trace' in r]
        for i, row in enumerate(rows, 1):
            row.update(kind=kind, seed=seed, variant=label, epoch_index=i)
        outputs.append(dict(group=group, kind=kind, seed=seed, variant=label,
                            duration_s=duration, rows=rows, traces=traces))
    return outputs


def summarize(result):
    rows = result['rows']
    valid = [r for r in rows if 'longitude_deg' in r]
    common = {k: result[k] for k in ('group', 'kind', 'seed', 'variant', 'duration_s')}
    output = []
    for target in TARGETS:
        passes = [r for r in valid if (r.get(f'model_pass_{target}', False)
                  if result['variant'] != 'legacy' else r['status'] == 'ok')]
        confirmed = [r for r in valid if r.get(f'confirmed_{target}', False)]
        first = passes[0] if passes else None
        actual = [r for r in valid if r['horizontal_error_m'] <= target]
        # Suffix stability is posthoc, within this experiment horizon only.
        stable = None
        for row in reversed(rows):
            if 'horizontal_error_m' not in row or row['horizontal_error_m'] > target:
                break
            stable = row['epoch_index']
        output.append(dict(**common, target_m=target,
            first_provisional_epoch=valid[0]['epoch_index'] if valid else None,
            first_gate_epoch=first['epoch_index'] if first else None,
            gate_label='legacy_stability_lock' if result['variant']=='legacy' else 'model_only',
            first_gate_error_m=first['horizontal_error_m'] if first else None,
            false_first_gate=bool(first['horizontal_error_m'] > target) if first else None,
            first_actual_accuracy_epoch=actual[0]['epoch_index'] if actual else None,
            sustained_actual_accuracy_epoch=stable,
            first_confirmed_epoch=confirmed[0]['epoch_index'] if confirmed else None,
            first_provisional_error_m=valid[0]['horizontal_error_m'] if valid else None,
            terminal_error_m=rows[-1].get('horizontal_error_m'),
            model_pass_count=len(passes), scheduled_count=len(rows)))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=epoch.DEFAULT_INPUT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--windows', type=float, nargs='+', default=[3., 5., 7., 10.])
    parser.add_argument('--noise-seeds', type=int, default=8)
    parser.add_argument('--noise-epochs', type=int, default=100)
    parser.add_argument('--horizontal-bias-bound-m', type=float)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.noise_seeds < 0 or args.noise_epochs < 1:
        parser.error('Workers/epochs must be positive and seeds nonnegative')
    if not all(np.isfinite(w) and w > 0 for w in args.windows) or len(set(args.windows)) != len(args.windows):
        parser.error('Windows must be unique positive finite values')
    if args.horizontal_bias_bound_m is not None and (not np.isfinite(args.horizontal_bias_bound_m) or args.horizontal_bias_bound_m < 0):
        parser.error('Systematic horizontal bias bound must be nonnegative and finite')
    input_dir, out = args.input.resolve(), args.out.resolve()
    epoch.guard_output(input_dir, out)
    from run_joint_simulation import DATA, PERIOD, load_age_orbits
    run = epoch.read_json(input_dir/'run_manifest.json')
    positioning = epoch.read_json(input_dir/'positioning_manifest.json')
    epoch.validate_baseline(input_dir, run, positioning)
    meta = epoch.read_json(DATA/'pass.json')
    observations = epoch.read_csv(input_dir/'observations.csv')
    baseline.validate_observations(observations, run, meta['start_s'], PERIOD)
    schedule, window = epoch.early_schedule(run, observations, meta['start_s'], PERIOD,
                                          positioning['elapsed_seconds_schedule'])
    orbit = load_age_orbits()
    names = ['run_adaptive_comparison.py', 'positioning_adaptive.py', 'positioning_confidence.py',
             'positioning_profiled.py', 'positioning_joint.py', 'positioning_orbit.py',
             'orbit_initialization.py', 'solve_ntn_epoch_evolution.py', 'solve_ntn_positions.py']
    manifest = dict(status='running', experiment='adaptive_precision_gates', hostname=socket.gethostname(),
        platform=platform.platform(), packages={k: version(k) for k in ('numpy', 'scipy', 'astropy', 'sgp4')},
        sources={n: digest(ROOT/n) for n in names},
        input_observations_sha256=digest(input_dir/'observations.csv'),
        input_orbits_sha256=digest(DATA/'orbits.npz'),
        input_pass_metadata_sha256=digest(DATA/'pass.json'),
        input_run_manifest_sha256=digest(input_dir/'run_manifest.json'),
        input_positioning_manifest_sha256=digest(input_dir/'positioning_manifest.json'),
        windows_s=args.windows, minimum_valid_frames=12, targets_m=list(TARGETS),
        horizontal_bias_bound_m=args.horizontal_bias_bound_m,
        reference_time_s=meta['start_s'], observation_window=window,
        noise_seeds=list(range(202611200, 202611200+args.noise_seeds)), noise_epochs=args.noise_epochs,
        synthetic_model='POD geometry + b=12000m,q=3m/s + independent Gaussian receiver variances; observation domain, not waveform/channel Monte Carlo',
        sampling_limit='All replicates use one pass and its existing paired-valid mask; seeds shared across TLE groups, not independent passes',
        covariance_assumptions='diagonal temporal/paired covariance; variance inflated by max(1,reduced_chi2); systematic bias unknown unless externally provided',
        truth_policy='POD only used for synthetic measurement generation; receiver truth evaluated after estimation; no truth in solver payload',
        unknown_bias_policy='model_pass is diagnostic only; confirmed remains false',
        workers=args.workers)
    with baseline.receiver_run.output_lock(out):
        epoch.guard_output(input_dir, out)
        dump(out/'manifest.json', manifest)
        started = time.perf_counter()
        try:
            jobs = []
            for group in baseline.GROUPS:
                a = baseline.joint_observations(observations, group, PERIOD)
                a.pop('good')
                pr, _ = orbit[group].state(a['range_times'])
                pf, vf = orbit[group].state(a['times'])
                for seed in [None]+manifest['noise_seeds']:
                    kind = 'real_dd' if seed is None else 'synthetic_gaussian'
                    data = a if seed is None else synthetic_observations(a, orbit['pod'], meta['truth_llh'], meta['start_s'], seed)
                    cutoffs = schedule if seed is None else schedule[:args.noise_epochs]
                    jobs.append((group, kind, seed, data, pr, pf, vf, cutoffs, meta['start_s'], args.windows, args.horizontal_bias_bound_m))
            results = []
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                pending = [pool.submit(estimate_case, job) for job in jobs]
                for completed, future in enumerate(as_completed(pending), 1):
                    batches = future.result()
                    for batch in batches:
                        evaluate_all_positions(batch['rows'], meta['truth_llh'])
                        if batch['kind'] == 'real_dd':
                            dump(out/f"trace_{batch['group']}_{batch['variant']}.json", batch['traces'])
                        batch.pop('traces')
                    results.extend(batches)
                    dump(out/'progress.json', dict(completed=completed, total=len(jobs), elapsed_s=time.perf_counter()-started))
                    print('COMPLETED', completed, '/', len(jobs), flush=True)
            results.sort(key=lambda b: (b['kind'], b['seed'] or -1, b['group'], b['variant']))
            rows = [r for b in results for r in b['rows']]
            summaries = [s for b in results for s in summarize(b)]
            write_csv(out/'epochs.csv', rows)
            write_csv(out/'summary.csv', summaries)
            dump(out/'summary.json', summaries)
            manifest.update(status='complete', elapsed_seconds=time.perf_counter()-started,
                cases=len(results), rows=len(rows), outputs={p.name:digest(p) for p in out.iterdir() if p.suffix in ('.csv','.json') and p.name not in ('manifest.json','progress.json')})
            dump(out/'manifest.json', manifest)
        except BaseException as exc:
            manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            dump(out/'manifest.json', manifest)
            raise


if __name__ == '__main__':
    main()
