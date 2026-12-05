"""Check early observation epochs without changing solver initialization/data."""
import copy
from contextlib import contextmanager
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from common import digest
import solve_ntn_epoch_evolution as early


@pytest.mark.parametrize('solver', ['profiled', '4d'])
@pytest.mark.parametrize('workers', [1, 2])
def test_orbit_solver_option_reaches_jobs_but_not_doppler_control(monkeypatch, solver, workers):
    import positioning_orbit
    calls = []

    def orbit(*args, **kwargs):
        calls.append(('orbit', args, kwargs))
        return [dict(group=args[0], method=args[1])]

    def baseline(*args):
        calls.append(('baseline', args, {}))
        return [dict(group=args[0], method=args[1])]

    class Future:
        def __init__(self, value):
            self.value = value

        def result(self):
            return self.value

    class Pool:
        def __init__(self, max_workers):
            assert max_workers == 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def submit(self, fn, *args):
            return Future(fn(*args))

    monkeypatch.setattr(positioning_orbit, 'solve_orbit_track', orbit)
    monkeypatch.setattr(early.baseline, 'solve_track', baseline)
    monkeypatch.setattr(early, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(early, 'as_completed', lambda futures: futures)
    jobs = [('tle1', 'joint'), ('tle1', 'doppler')]
    result = early.solve_jobs(jobs, workers, 'orbit', 12., 6, solver)
    assert len(result) == 2
    assert calls == [('orbit', jobs[0], dict(initialization_window_s=12., candidate_count=6,
                                            joint_initialization_solver=solver)),
                     ('baseline', jobs[1], {})]
    calls.clear()
    early.solve_jobs(jobs, workers, 'grid', 12., 6, solver)
    assert calls == [('baseline', job, {}) for job in jobs]


@pytest.mark.parametrize('initializer,solver', [('orbit', 'profiled'), ('orbit', '4d'), ('grid', 'profiled')])
def test_main_records_actual_solver_and_only_used_profiled_source(tmp_path, monkeypatch, initializer, solver):
    data, input_dir, out = tmp_path/'data', tmp_path/'input', tmp_path/'output'
    data.mkdir()
    input_dir.mkdir()
    run = dict(signature_sha256='fixture', range_estimator='dd_pilot_fractional_LS',
               channel_config={}, expected_frames=4)
    positioning = dict(sources={}, elapsed_seconds_schedule=[1], covariance={}, paired_valid_counts={})
    for name, value in [('run_manifest.json', run), ('positioning_manifest.json', positioning),
                         ('verification.json', {})]:
        (input_dir/name).write_text(json.dumps(value), encoding='utf-8')
    (input_dir/'positions.csv').write_text('baseline', encoding='utf-8')
    (input_dir/'observations.csv').write_text('group,index\n', encoding='utf-8')
    (data/'pass.json').write_text(json.dumps(dict(start_s=0., truth_llh=[116., 40., 50.])))
    monkeypatch.setitem(sys.modules, 'run_joint_simulation', SimpleNamespace(
        DATA=data, PERIOD=.2, load_age_orbits=lambda: {}))
    monkeypatch.setattr(early, 'validate_baseline', lambda *args: None)
    monkeypatch.setattr(early.baseline, 'validate_observations', lambda *args: None)
    monkeypatch.setattr(early, 'early_schedule', lambda *args:
                        ([1], dict(first_selected_launch_elapsed_s=0.)))
    monkeypatch.setattr(early, 'prepare_jobs', lambda *args: [])
    monkeypatch.setattr(early.baseline, 'evaluate_positions', lambda *args: None)
    captured = []

    def solve(*args):
        captured.append(args)
        return [dict(group=g, method=m, elapsed_s=1, status='insufficient_observations')
                for g in early.GROUPS for m in early.METHODS]

    @contextmanager
    def output_lock(directory):
        directory.mkdir()
        yield

    monkeypatch.setattr(early, 'solve_jobs', solve)
    monkeypatch.setattr(early.baseline.receiver_run, 'output_lock', output_lock)
    arguments = ['--input', str(input_dir), '--out', str(out), '--workers', '1', '--initializer', initializer]
    if solver != 'profiled':
        arguments += ['--joint-initialization-solver', solver]
    early.main(arguments)
    manifest = json.loads((out/'epoch_manifest.json').read_text(encoding='utf-8'))
    assert manifest['status'] == 'complete'
    assert captured == [([], 1, initializer, 10., 6, solver)]
    assert manifest['joint_initialization_solver'] == (solver if initializer == 'orbit' else '4d')
    assert manifest['joint_tracking_solver'] == '4d'
    assert manifest['requested_joint_initialization_solver'] == solver
    assert ('positioning_profiled.py' in manifest['sources']) == (initializer == 'orbit' and solver == 'profiled')
    if initializer == 'orbit':
        trace = json.loads((out/'initialization_diagnostics.json').read_text(encoding='utf-8'))
        assert trace['parameters']['joint_initialization_solver'] == solver
        assert trace['parameters']['joint_tracking_solver'] == '4d'
    else:
        assert not (out/'initialization_diagnostics.json').exists()


def observations(indices, reference=1000., period=.2):
    return [dict(index=str(index), group=group, launch_s=reference+index*period,
        time_s=reference+index*period+.006,
        range_time_s=reference+index*period+.00600001,
        predicted_hz=100., time_scale=1.01, residual_hz=10., observed_hz=110.1,
        variance_hz2=1., pseudorange_m=1e6+index, variance_m2=.04,
        status='ok', timing_status='ok') for index in indices for group in early.GROUPS]


def test_schedule_includes_initial_accumulation_and_keeps_public_origin():
    run = dict(selected_indices=list(range(667, 2584)))
    rows = observations([667, 2583])
    original = copy.deepcopy((run, rows))
    schedule, window = early.early_schedule(run, rows, 1000., .2, list(range(164, 518)))
    assert schedule == list(range(134, 518)) and len(schedule) == 384
    assert window['first_selected_launch_elapsed_s'] == pytest.approx(133.4)
    assert window['first_scheduled_elapsed_s'] == 134
    assert window['first_baseline_solution_elapsed_s'] == 164
    assert window['warmup_after_first_selected_frame_s'] == 0
    assert schedule[-1] >= window['last_selected_receive_elapsed_s']
    assert (run, rows) == original
    with pytest.raises(ValueError, match='Baseline epoch schedule'):
        early.early_schedule(run, rows, 1000., .2, list(range(164, 517)))


@pytest.mark.parametrize('method', early.METHODS)
def test_early_jobs_keep_minimum_pair_count_and_original_initialization(monkeypatch, method):
    rows = observations(range(40))
    original = copy.deepcopy(rows)
    schedule = list(range(1, 10))
    states = np.array([115.8, 39.6, 0., 0.])
    calls = []

    class Orbit:
        def __init__(self, group):
            self.group = group

        def state(self, times):
            # Distinct first component allows the fake solver to identify
            # each group's states; second component retains its own epoch.
            p = np.column_stack((np.full(len(times), early.GROUPS.index(self.group)),
                                 times, np.zeros(len(times))))
            return p, p+.1

    class ForbiddenTruthOrbit:
        def state(self, times):
            raise AssertionError('POD must never be requested by positioning')

    def fake_joint(yr, vr, tr, pr, yf, vf, pf, vel, reference, previous, **kwargs):
        assert len(yr) >= 30 and reference == 1000.
        np.testing.assert_array_equal(pr[:, 1], tr)
        assert np.all(pr[:, 1] > pf[:, 1])
        group = int(pr[0, 0])
        calls.append((group, len(yr), previous is None, kwargs['regrid']))
        return states.copy(), dict(status='ok')

    def fake_doppler(yf, variance, pf, vel, previous, **kwargs):
        assert len(yf) >= 30
        group = int(pf[0, 0])
        calls.append((group, len(yf), previous is None, kwargs['regrid']))
        return states[:3].copy(), dict(status='ok')

    monkeypatch.setattr(early.baseline, 'solve_joint', fake_joint)
    monkeypatch.setattr(early.baseline, 'solve_doppler', fake_doppler)
    monkeypatch.setattr(early.baseline, 'predict_joint',
        lambda x, tr, *args: (1e6+np.arange(len(tr)), np.full(len(tr), 110.1), None, None))
    orbits = {group: Orbit(group) for group in early.GROUPS}
    orbits['pod'] = ForbiddenTruthOrbit()
    jobs = early.prepare_jobs(rows, orbits, schedule, 1000., .2)
    result = early.solve_jobs([job for job in jobs if job[1] == method], 1)
    early.index_epochs(result, schedule, 0.)
    assert rows == original
    for index, group in enumerate(early.GROUPS):
        selected = [row for row in result if row['group'] == group]
        assert [row['epoch_index'] for row in selected] == schedule
        assert [row['since_first_launch_s'] for row in selected] == schedule
        assert [row['observation_count'] for row in selected] == [5, 10, 15, 20, 25, 30, 35, 40, 40]
        assert all(row['status'] == 'insufficient_observations' and 'longitude_deg' not in row
                   for row in selected[:5])
        assert [row['status'] for row in selected[5:]] == ['ok']*4
        group_calls = [call for call in calls if call[0] == index]
        assert [call[1] for call in group_calls] == [30, 35, 40, 40]
        # None triggers original grid starts; subsequent states warm-start.
        assert [call[2] for call in group_calls] == [True, False, False, False]
        assert not any(call[3] for call in group_calls)


def test_guard_does_not_modify_existing_baseline(tmp_path):
    input_dir = tmp_path/'baseline'
    input_dir.mkdir()
    data = input_dir/'positions.csv'
    data.write_text('original measurements and positions', encoding='utf-8')
    checksum = digest(data)
    for out in (input_dir, tmp_path):
        with pytest.raises(ValueError, match='input directory or its ancestor'):
            early.guard_output(input_dir, out)
    child = input_dir/'epoch_evolution'
    early.guard_output(input_dir, child)
    assert not child.exists() and digest(data) == checksum
    child.mkdir()
    (child/'positions.csv').write_text('previous diagnostic')
    with pytest.raises(ValueError, match='must be empty'):
        early.guard_output(input_dir, child)
    assert digest(data) == checksum


def test_baseline_validation_is_read_only_and_rejects_tampered_positions(tmp_path, monkeypatch):
    run = dict(range_source='dd_pilot', range_estimator='dd_pilot_fractional_LS', signature_sha256='fixture')
    positioning = dict(experiment='ntn_positioning', status='complete', orbit_source='per_group_tle',
        range_source='dd_pilot', range_estimator=run['range_estimator'], receiver_signature_sha256='fixture',
        groups=list(early.GROUPS), methods=list(early.METHODS), sources={}, outputs={})
    for name in ('positions.csv', 'observations.csv', 'position_summary.json'):
        (tmp_path/name).write_text(name)
    source = tmp_path/'frozen_solver.py'
    source.write_text('# frozen solver')
    positioning['sources']['solver'] = early.source_record(source)
    positioning['outputs'] = {name: digest(tmp_path/name) for name in ('positions.csv', 'position_summary.json')}
    (tmp_path/'verification.json').write_text(json.dumps(dict(status='passed',
        positions_sha256=digest(tmp_path/'positions.csv'), observations_sha256=digest(tmp_path/'observations.csv'))))
    monkeypatch.setattr(early.baseline, 'validate_run', lambda input_dir, run: None)
    hashes = {path.name: digest(path) for path in tmp_path.iterdir()}
    early.validate_baseline(tmp_path, run, positioning)
    assert {path.name: digest(path) for path in tmp_path.iterdir()} == hashes
    (tmp_path/'positions.csv').write_text('modified result')
    with pytest.raises(ValueError, match='Baseline output hash changed: positions.csv'):
        early.validate_baseline(tmp_path, run, positioning)


def test_summary_keeps_missing_and_failed_epochs_separate():
    rows = []
    for group in early.GROUPS:
        for method in early.METHODS:
            for epoch, status in enumerate(('insufficient_observations', 'ok', 'solver_failed'), 1):
                rows.append(dict(group=group, method=method, epoch_index=epoch, status=status,
                                 boundary_hit=(epoch == 2), ill_conditioned=(epoch == 2)))
    summary = early.track_summary(rows)
    track = summary['tle1']['joint']
    assert track['scheduled_count'] == 3 and track['solution_count'] == 1
    assert track['status_counts'] == {'insufficient_observations': 1, 'ok': 1, 'solver_failed': 1}
    assert track['first_valid']['epoch_index'] == track['last_valid']['epoch_index'] == 2
    assert track['terminal']['status'] == 'solver_failed' and not track['terminal_valid']
    assert track['boundary_count'] == track['ill_conditioned_count'] == 1
