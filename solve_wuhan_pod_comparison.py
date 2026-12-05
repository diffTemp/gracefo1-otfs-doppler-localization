"""Replay the four TLE-precompensated Wuhan DD streams using POD positioning."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import solve_ntn_positions as baseline
import solve_ntn_epoch_evolution as epoch
from common import ROOT, digest, dump
from run_adaptive_comparison import write_csv
from run_joint_simulation import DATA, PERIOD, load_age_orbits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=epoch.DEFAULT_INPUT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    source, out = args.input.resolve(), args.out.resolve()
    if out.exists() or source in out.parents or args.workers < 1:
        parser.error('Choose a fresh output outside the input and a positive worker count')

    run = epoch.read_json(source / 'run_manifest.json')
    positioning = epoch.read_json(source / 'positioning_manifest.json')
    epoch.validate_baseline(source, run, positioning)
    meta = epoch.read_json(DATA / 'pass.json')
    observations = epoch.read_csv(source / 'observations.csv')
    start = meta['start_s']
    baseline.validate_observations(observations, run, start, PERIOD)
    schedule, window = epoch.early_schedule(
        run, observations, start, PERIOD, positioning['elapsed_seconds_schedule'])
    pod = load_age_orbits()['pod']
    jobs = []
    for group in epoch.GROUPS:
        paired = baseline.joint_observations(observations, group, PERIOD)
        paired.pop('good')
        range_positions, _ = pod.state(paired['range_times'])
        frequency_positions, frequency_velocities = pod.state(paired['times'])
        for method in epoch.METHODS:
            jobs.append((group, method, paired, range_positions, frequency_positions,
                         frequency_velocities, schedule, start))

    rows = epoch.solve_jobs(jobs, args.workers, initializer='orbit',
                            initialization_window_s=10., candidate_count=6,
                            joint_initialization_solver='profiled')
    epoch.index_epochs(rows, schedule, window['first_selected_launch_elapsed_s'])
    baseline.evaluate_positions(rows, meta['truth_llh'])
    for row in rows:
        if 'horizontal_error_km' in row:
            row['horizontal_error_m'] = 1000 * row['horizontal_error_km']

    terminal = [r for r in rows if r['elapsed_s'] == schedule[-1]]
    for job, last in zip(jobs, terminal, strict=True):
        group, method, paired, pr, pf, vf, _, _ = job
        if ((last['group'], last['method']) != (group, method) or last['status'] != 'ok'
                or last['observation_count'] != len(paired['times'])):
            raise ValueError(f'Incomplete final solution for {group}/{method}')
        # An independent cold grid start uses the same terminal observation prefix.
        cold = baseline.solve_track(group, method, paired, pr, pf, vf, [schedule[-1]], start)[0]
        if (cold['status'] != 'ok'
                or max(abs(cold[k] - last[k]) for k in ('longitude_deg', 'latitude_deg')) > 1e-8):
            raise ValueError(f'Cold-start verification failed for {group}/{method}')

    fields = ('group', 'method', 'epoch_index', 'elapsed_s', 'since_first_launch_s',
              'observation_count', 'status', 'longitude_deg', 'latitude_deg', 'east_error_m',
              'north_error_m', 'horizontal_error_m', 'boundary_hit', 'ill_conditioned')
    clean_rows = [{k: row.get(k) for k in fields} for row in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        staging = Path(temporary) / 'result'
        staging.mkdir()
        write_csv(staging / 'positions.csv', clean_rows)
        write_csv(staging / 'terminal_positions.csv',
                  [r for r in clean_rows if r['elapsed_s'] == schedule[-1]])
        dump(staging / 'manifest.json', dict(
            experiment='wuhan_tle_precompensation_pod_positioning',
            receiver_input=str(source), signature=run['signature_sha256'],
            observation_sha256=digest(source / 'observations.csv'),
            ephemeris_sha256=digest(DATA / 'orbits.npz'), receiver_tles=meta['selected_tles'],
            solver_ephemeris='pod', oracle_geometry='POD also used by Wuhan IQ simulator',
            truth_llh_evaluation_only=meta['truth_llh'], reference_time_s=start,
            joint_initializer='orbit, 10 s, 6 candidates, profiled clock, 4D tracking',
            doppler_control='same paired frames, original Doppler-only solver',
            selected_frames=run['expected_frames'], observation_window=window,
            scheduled_epochs=len(schedule), final_cold_start_agreement_deg=1e-8,
            sources={n: digest(ROOT / n) for n in (
                'solve_wuhan_pod_comparison.py', 'positioning.py', 'positioning_joint.py',
                'positioning_orbit.py', 'positioning_profiled.py', 'solve_ntn_epoch_evolution.py')},
            outputs={n: digest(staging / n) for n in ('positions.csv', 'terminal_positions.csv')}))
        staging.rename(out)
    print(f'Saved {len(rows)} scheduled rows and {len(terminal)} terminal estimates to {out}')


if __name__ == '__main__':
    main()
