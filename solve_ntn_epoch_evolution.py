"""Replay cumulative DD positioning from the first eligible observation epoch.

The default joint initializer uses a short causal observation arc and satellite
ground-track candidates. The legacy grid initializer remains an explicit
comparison option. Epoch indices count observation accumulation steps.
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

from common import ROOT, FC, HEIGHT, digest, dump
import solve_ntn_positions as baseline

GROUPS, METHODS = baseline.GROUPS, baseline.METHODS
DEFAULT_INPUT = ROOT/'results_ntn/wuhan_dd_pilot_20261121'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def source_path(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def source_record(path):
    return dict(path=source_path(path), sha256=digest(path))


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    dump(temporary, value)
    temporary.replace(path)


def validate_baseline(input_dir, run, positioning):
    """Read-only validation of the completed baseline and its frozen sources."""
    baseline.validate_run(input_dir, run)
    if baseline.declared_range_source(run) != 'dd_pilot':
        raise ValueError('This epoch evolution requires DD-pilot pseudorange input')
    if (positioning.get('experiment') != 'ntn_positioning'
            or positioning.get('status') != 'complete'
            or positioning.get('orbit_source') != 'per_group_tle'
            or positioning.get('range_source') != 'dd_pilot'
            or positioning.get('range_estimator') != run['range_estimator']
            or positioning.get('receiver_signature_sha256') != run['signature_sha256']):
        raise ValueError('Completed matching DD positioning baseline is required')
    if positioning.get('groups') != list(GROUPS) or positioning.get('methods') != list(METHODS):
        raise ValueError('Unexpected baseline groups or methods')
    for name, item in positioning['sources'].items():
        if digest(ROOT/item['path']) != item['sha256']:
            raise ValueError('Baseline source hash changed: '+name)
    if set(positioning.get('outputs', {})) != {'positions.csv', 'position_summary.json'}:
        raise ValueError('Baseline positioning outputs are incomplete')
    for name, checksum in positioning['outputs'].items():
        if digest(input_dir/name) != checksum:
            raise ValueError('Baseline output hash changed: '+name)
    verified = read_json(input_dir/'verification.json')
    if (verified.get('status') not in ('passed', 'passed_with_diagnostics')
            or verified.get('positions_sha256') != digest(input_dir/'positions.csv')
            or verified.get('observations_sha256') != digest(input_dir/'observations.csv')):
        raise ValueError('Baseline observation/position verification is missing or stale')


def early_schedule(run, observations, reference_time, period, baseline_schedule):
    expected, original_window = baseline.positioning_schedule(run, observations, reference_time, period)
    if baseline_schedule != expected:
        raise ValueError('Baseline epoch schedule differs from its public observation window')
    first_launch = run['selected_indices'][0]*period
    schedule = list(range(math.ceil(first_launch), expected[-1]+1))
    window = dict(original_window)
    window.pop('first_solution_elapsed_s', None)
    window.pop('last_solution_elapsed_s', None)
    window.update(first_scheduled_elapsed_s=schedule[0], last_scheduled_elapsed_s=schedule[-1],
        first_baseline_solution_elapsed_s=expected[0],
        warmup_after_first_selected_frame_s=0,
        epoch_index_origin='1 at the first integer-second cutoff at/after first eligible launch',
        elapsed_origin='original pass start',
        minimum_observation_policy='Each method waits for 30 paired observations; early scheduled epochs remain insufficient_observations')
    return schedule, window


def prepare_jobs(observations, orbits, schedule, reference_time, period):
    """Only observations and each group's TLE states are passed to the solver."""
    jobs = []
    for group in GROUPS:
        data = baseline.joint_observations(observations, group, period)
        data.pop('good')
        pr, _ = orbits[group].state(data['range_times'])
        pf, vf = orbits[group].state(data['times'])
        jobs.extend((group, method, data, pr, pf, vf, schedule, reference_time)
                    for method in METHODS)
    return jobs


def solve_job(job, initializer, initialization_window_s, candidate_count,
              joint_initialization_solver='profiled'):
    if initializer == 'orbit' and job[1] == 'joint':
        from positioning_orbit import solve_orbit_track
        return solve_orbit_track(*job, initialization_window_s=initialization_window_s,
                                 candidate_count=candidate_count,
                                 joint_initialization_solver=joint_initialization_solver)
    return baseline.solve_track(*job)


def solve_jobs(jobs, workers, initializer='grid', initialization_window_s=10., candidate_count=6,
               joint_initialization_solver='profiled'):
    if workers == 1:
        return [row for job in jobs for row in solve_job(job, initializer, initialization_window_s,
                                                       candidate_count, joint_initialization_solver)]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(solve_job, job, initializer, initialization_window_s,
                               candidate_count, joint_initialization_solver) for job in jobs]
        for future in as_completed(futures):
            rows.extend(future.result())
    return rows


def index_epochs(rows, schedule, first_launch_elapsed):
    indices = {second: index for index, second in enumerate(schedule, start=1)}
    rows.sort(key=lambda row: (GROUPS.index(row['group']), METHODS.index(row['method']), row['elapsed_s']))
    for row in rows:
        row['epoch_index'] = indices[row['elapsed_s']]
        row['since_first_launch_s'] = row['elapsed_s']-first_launch_elapsed
    return rows


def track_summary(rows):
    summary = {}
    for group in GROUPS:
        summary[group] = {}
        for method in METHODS:
            selected = [row for row in rows if row['group'] == group and row['method'] == method]
            valid = [row for row in selected if row['status'] == 'ok']
            statuses = {status: sum(row['status'] == status for row in selected)
                        for status in sorted({row['status'] for row in selected})}
            summary[group][method] = dict(scheduled_count=len(selected), solution_count=len(valid),
                status_counts=statuses, first_valid=valid[0] if valid else None,
                last_valid=valid[-1] if valid else None, terminal=selected[-1],
                terminal_valid=selected[-1]['status'] == 'ok',
                boundary_count=sum(bool(row.get('boundary_hit', False)) for row in selected),
                ill_conditioned_count=sum(bool(row.get('ill_conditioned', False)) for row in selected))
    return summary


def guard_output(input_dir, out):
    if out == input_dir or input_dir.is_relative_to(out):
        raise ValueError('Output must not be the input directory or its ancestor')
    # A fresh directory makes this diagnostic independent of the baseline and
    # prevents partially replacing a previously reviewed set of epoch plots.
    if out.exists() and any(path.name != '.run.lock' for path in out.iterdir()):
        raise ValueError('Epoch output directory must be empty; choose a new --out')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--initializer', choices=('orbit', 'grid'), default='orbit')
    parser.add_argument('--joint-initialization-solver', choices=('profiled', '4d'), default='profiled',
        help='Local solver for orbit candidates before lock; tracking and legacy grid remain 4d')
    parser.add_argument('--initialization-window-s', type=float, default=10.)
    parser.add_argument('--candidate-count', type=int, default=6)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')
    if not math.isfinite(args.initialization_window_s) or args.initialization_window_s <= 0 or not 4 <= args.candidate_count <= 16:
        parser.error('Initialization window must be positive and candidate count must be 4 to 16')
    input_dir, out = args.input.resolve(), args.out.resolve()
    guard_output(input_dir, out)
    # Import astronomy only for execution; local scheduling tests need no
    # astropy/SGP4 installations or actual orbit files.
    from run_joint_simulation import DATA, PERIOD, load_age_orbits

    run, positioning = read_json(input_dir/'run_manifest.json'), read_json(input_dir/'positioning_manifest.json')
    validate_baseline(input_dir, run, positioning)
    meta = read_json(DATA/'pass.json')
    observations = read_csv(input_dir/'observations.csv')
    baseline.validate_observations(observations, run, meta['start_s'], PERIOD)
    schedule, window = early_schedule(run, observations, meta['start_s'], PERIOD,
                                      positioning['elapsed_seconds_schedule'])
    sources = dict(positioning['sources'])
    sources.update({name: source_record(path) for name, path in {
        'solve_ntn_epoch_evolution.py': Path(__file__),
        'baseline_positioning_manifest': input_dir/'positioning_manifest.json',
        'baseline_positions': input_dir/'positions.csv',
        'baseline_verification': input_dir/'verification.json',
    }.items()})
    if args.initializer == 'orbit':
        sources.update({name: source_record(ROOT/name) for name in
                        ('positioning_orbit.py', 'orbit_initialization.py')})
        if args.joint_initialization_solver == 'profiled':
            sources['positioning_profiled.py'] = source_record(ROOT/'positioning_profiled.py')
    manifest = dict(experiment='ntn_epoch_evolution', status='running',
        input_directory=source_path(input_dir), sources=sources,
        receiver_signature_sha256=run['signature_sha256'], orbit_source='per_group_tle',
        range_source='dd_pilot', range_estimator=run['range_estimator'],
        channel_config=run['channel_config'], selected_frame_count=run['expected_frames'],
        groups=list(GROUPS), methods=list(METHODS), reference_time_s=meta['start_s'],
        elapsed_seconds_schedule=schedule, epoch_index_schedule=list(range(1, len(schedule)+1)),
        observation_window=window, paired_valid_counts=positioning['paired_valid_counts'],
        parameters=dict(carrier_hz=FC, receiver_height_m=HEIGHT, minimum_valid_frames=30,
            output_period_s=1, warmup_after_first_selected_frame_s=0,
            grid_step_deg=.25, grid_best_candidates=5, regrid_period_s=30),
        initialization=('Unchanged solver: previous=None at the first solve; public-bounds 0.25-degree '
            'grid with profiled clock parameters supplies five candidates; choose converged minimum '
            'weighted residual. Later successful states warm-start the next solve, with original '
            'regridding every 30 elapsed seconds. REF_LLH is a receiver precompensation reference, '
            'not the optimizer initial state.'),
        epoch_definition='One integer-second cumulative observation cutoff, not optimizer iteration',
        truth_access='Truth used by evaluate_positions only after all estimation jobs finish',
        control='Both methods use identical causal paired observation prefixes',
        covariance=positioning['covariance'], smoothing=False,
        failure_policy='Keep insufficient/failed/boundary/ill-conditioned epochs; do not replace with truth',
        workers=args.workers)
    manifest['initializer'] = args.initializer
    manifest['joint_initialization_solver'] = (args.joint_initialization_solver
                                               if args.initializer == 'orbit' else '4d')
    manifest['joint_tracking_solver'] = '4d'
    manifest['requested_joint_initialization_solver'] = args.joint_initialization_solver
    if args.initializer == 'orbit':
        from positioning_orbit import AMBIGUITY_COST_GAP, AMBIGUITY_DISTANCE_M, CONFIRMATION_EPOCHS, MINIMUM_AGREEING_CANDIDATES
        manifest['parameters'].update(initialization_window_s=args.initialization_window_s,
            joint_initialization_solver=args.joint_initialization_solver, joint_tracking_solver='4d',
            orbit_candidate_count=args.candidate_count, ambiguity_cost_gap=AMBIGUITY_COST_GAP,
            ambiguity_distance_m=AMBIGUITY_DISTANCE_M, joint_regrid_period_s=None,
            confirmation_epochs=CONFIRMATION_EPOCHS, minimum_agreeing_candidates=MINIMUM_AGREEING_CANDIDATES)
        manifest['initialization'] = ('Joint: causal initial arc spanning at least the configured window '
            'and 30 paired frames; ground-track-aligned candidates profiled for clock bias/drift. '
            f'Independently fit all branches to each cumulative prefix using {args.joint_initialization_solver}. '
            'Select minimum weighted cost '
            'among interior, conditioned converged fits; retain spatially separated near-cost hypotheses. '
            'Require two agreeing original seeds and three stable epochs with additional observations. '
            'After selection use that branch as the next warm start in the original four-dimensional '
            'TRF solver, with no periodic grid restart. '
            'Doppler-only control retains legacy grid initialization.')
        manifest['observation_window']['minimum_observation_policy'] = (
            'Both methods need 30 paired frames; joint also waits for the initial arc span. '
            'Unresolved/ambiguous initialization epochs remain without a position.')
    with baseline.receiver_run.output_lock(out):
        guard_output(input_dir, out)
        atomic_json(out/'epoch_manifest.json', manifest)
        started = time.monotonic()
        try:
            jobs = prepare_jobs(observations, load_age_orbits(), schedule, meta['start_s'], PERIOD)
            rows = solve_jobs(jobs, args.workers, args.initializer, args.initialization_window_s,
                              args.candidate_count, args.joint_initialization_solver)
            traces = [row.pop('_initialization_trace') for row in rows if '_initialization_trace' in row]
            if args.initializer == 'orbit':
                dump(out/'initialization_diagnostics.json', dict(parameters=dict(
                    window_s=args.initialization_window_s, candidate_count=args.candidate_count,
                    joint_initialization_solver=args.joint_initialization_solver, joint_tracking_solver='4d',
                    ambiguity_distance_m=AMBIGUITY_DISTANCE_M, ambiguity_cost_gap=AMBIGUITY_COST_GAP,
                    confirmation_epochs=CONFIRMATION_EPOCHS, minimum_agreeing_candidates=MINIMUM_AGREEING_CANDIDATES),
                    traces=sorted(traces, key=lambda item: (item['group'], item['elapsed_s']))))
            index_epochs(rows, schedule, window['first_selected_launch_elapsed_s'])
            baseline.evaluate_positions(rows, meta['truth_llh'])
            fields = list(dict.fromkeys(key for row in rows for key in row))
            temporary = out/'positions.csv.tmp'
            with temporary.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fields)
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(out/'positions.csv')
            summary = track_summary(rows)
            manifest.update(status='complete', position_rows=len(rows), summary=summary,
                            elapsed_seconds=time.monotonic()-started,
                            outputs={'positions.csv': digest(out/'positions.csv')})
            if args.initializer == 'orbit':
                manifest['outputs']['initialization_diagnostics.json'] = digest(out/'initialization_diagnostics.json')
            atomic_json(out/'epoch_manifest.json', manifest)
            print(json.dumps(dict(status='complete', out=str(out), scheduled_epochs=len(schedule),
                position_rows=len(rows), first_valid={g: summary[g]['joint']['first_valid'] for g in GROUPS})), flush=True)
        except BaseException as exc:
            manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}',
                            elapsed_seconds=time.monotonic()-started)
            atomic_json(out/'epoch_manifest.json', manifest)
            raise


if __name__ == '__main__':
    main()
