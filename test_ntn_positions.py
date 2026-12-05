"""Prevent mixed NTN inputs, future-data use, and truncated receive endpoints."""
import copy

import numpy as np
import pytest

from common import digest
from ntn_channel import ChannelConfig
import solve_ntn_positions as solver


def manifest(indices):
    return dict(experiment='ntn_receiver', status='complete', smoke=False, is_full_run=True,
        groups=list(solver.GROUPS), channel_config=ChannelConfig(profile='los_multipath').to_dict(),
        range_source='dd_pilot', range_estimator=solver.receiver_run.RANGE_ESTIMATORS['dd_pilot'],
        min_elevation_deg=10, selected_indices=indices, expected_frames=len(indices), eligible_frames=len(indices),
        measurement_counts={group: dict(requested_frames=len(indices), frequency_valid=len(indices),
                                       paired_valid=len(indices)) for group in solver.GROUPS})


def records(indices, reference=1000., period=.2):
    return [dict(index=str(index), group=group, launch_s=str(reference+index*period),
                 time_s=str(reference+index*period+.006), range_time_s=str(reference+index*period+.00600001),
                 range_estimator=solver.receiver_run.RANGE_ESTIMATORS['dd_pilot'],
                 predicted_hz=100., time_scale=1.01, residual_hz=10., observed_hz=110.1,
                 variance_hz2=1., pseudorange_m=1e6, variance_m2=4., status='ok', timing_status='ok')
            for index in indices for group in solver.GROUPS]


def test_complete_signature_and_csv_integrity(tmp_path, monkeypatch):
    run = manifest([100, 101])
    signature = {'fixture': 'source-data-config'}
    monkeypatch.setattr(solver.receiver_run, 'signature', lambda config, elevation, range_source: signature)
    run['signature'] = signature
    run['signature_sha256'] = solver.receiver_run.json_hash(signature)
    run['outputs'] = {}
    for name in ('observations.csv', 'channel_metrics.csv', 'measurement_summary.json'):
        (tmp_path/name).write_text('{}')
        run['outputs'][name] = digest(tmp_path/name)
    solver.validate_run(tmp_path, run)
    for key, value in [('is_full_run', False), ('smoke', True), ('status', 'running')]:
        changed = copy.deepcopy(run)
        changed[key] = value
        with pytest.raises(ValueError, match='complete full NTN'):
            solver.validate_run(tmp_path, changed)
    changed = copy.deepcopy(run)
    changed['signature_sha256'] = 'altered'
    with pytest.raises(ValueError, match='signature changed'):
        solver.validate_run(tmp_path, changed)
    (tmp_path/'observations.csv').write_text('tampered')
    with pytest.raises(ValueError, match='checksum mismatch: observations.csv'):
        solver.validate_run(tmp_path, run)


def test_observation_identity_counts_and_schedule_validation():
    indices = [667, 668, 2583]
    run, rows = manifest(indices), records(indices)
    solver.validate_observations(rows, run, 1000., .2)
    for broken in (rows[:-1], rows+[rows[0]], [dict(row, index='669') if i == 0 else row for i, row in enumerate(rows)]):
        with pytest.raises(ValueError, match='frame/group'):
            solver.validate_observations(broken, run, 1000., .2)
    changed = copy.deepcopy(rows)
    changed[0]['launch_s'] = '0'
    with pytest.raises(ValueError, match='public schedule'):
        solver.validate_observations(changed, run, 1000., .2)
    changed = copy.deepcopy(rows)
    changed[0]['timing_status'] = 'timing_failed'
    with pytest.raises(ValueError, match='measurement count mismatch'):
        solver.validate_observations(changed, run, 1000., .2)


def test_schedule_keeps_original_origin_and_last_receive_observation():
    indices = list(range(667, 2584))
    schedule, window = solver.positioning_schedule(manifest(indices), records(indices), 1000., .2)
    assert schedule[0] == 164 and schedule[-1] == 517
    assert len(schedule) == 354
    assert window['first_selected_launch_elapsed_s'] == pytest.approx(133.4)
    assert schedule[-1] >= window['last_selected_receive_elapsed_s']
    assert schedule[-1]-window['last_selected_receive_elapsed_s'] < 1
    # A receive epoch just past an exact integer must not lose the final frame.
    exact_indices = list(range(100, 401))
    exact, _ = solver.positioning_schedule(manifest(exact_indices), records(exact_indices), 1000., .2)
    assert exact[0] == 50 and exact[-1] == 81
    late_range = records(exact_indices)
    for row in late_range:
        if row['index'] == '400':
            row['time_s'] = '1080.0'
            row['range_time_s'] = '1080.00000001'
    exact, _ = solver.positioning_schedule(manifest(exact_indices), late_range, 1000., .2)
    assert exact[-1] == 81
    with pytest.raises(ValueError, match='shorter'):
        solver.positioning_schedule(manifest([0, 1]), records([0, 1]), 1000., .2)


@pytest.mark.parametrize('method', solver.METHODS)
def test_track_excludes_future_frames_and_preserves_separate_epochs(monkeypatch, method):
    times = 1000.+np.arange(35)+.25
    a = dict(times=times, range_times=times-.1, pseudorange=np.arange(35)+1e6,
             range_variance=np.full(35, .1), frequency=np.arange(35)+50., frequency_variance=np.full(35, .01))
    positions, velocities = np.ones((35, 3)), np.zeros((35, 3))
    counts = []
    state = np.array([116., 40., 0., 0.])

    def fake_joint(yr, vr, tr, pr, yf, vf, pf, velocity, reference, previous, **kwargs):
        counts.append(len(yr))
        np.testing.assert_array_equal(tr, a['range_times'][:len(yr)])
        np.testing.assert_array_equal(yf, a['frequency'][:len(yr)])
        assert reference == 1000.
        assert (previous is None) == (len(counts) == 1)
        return state.copy(), dict(status='ok')

    def fake_doppler(yf, variance, pf, vf, previous, **kwargs):
        counts.append(len(yf))
        np.testing.assert_array_equal(yf, a['frequency'][:len(yf)])
        assert (previous is None) == (len(counts) == 1)
        return state[:3].copy(), dict(status='ok')

    monkeypatch.setattr(solver, 'solve_joint', fake_joint)
    monkeypatch.setattr(solver, 'solve_doppler', fake_doppler)
    monkeypatch.setattr(solver, 'predict_joint', lambda x, tr, *args:
                        (a['pseudorange'][:len(tr)], a['frequency'][:len(tr)], None, None))
    rows = solver.solve_track('tle1', method, a, positions, positions, velocities, [29, 30, 35], 1000.)
    assert rows[0]['status'] == 'insufficient_observations'
    assert counts == [30, 35]
    assert [row['observation_count'] for row in rows] == [29, 30, 35]
    assert rows[-1]['latest_observation_elapsed_s'] == 34.25


def test_postfit_truth_evaluation_does_not_fill_failed_states():
    rows = [dict(status='ok', longitude_deg=116., latitude_deg=40.),
            dict(status='ok', longitude_deg=116.001, latitude_deg=40.),
            dict(status='solver_failed')]
    solver.evaluate_positions(rows, [116., 40., 50.])
    assert rows[0]['horizontal_error_km'] == 0
    assert 85 < rows[1]['east_error_m'] < 86
    assert abs(rows[1]['north_error_m']) < .01
    assert 'horizontal_error_km' not in rows[2]


@pytest.mark.parametrize('source', ['dd_pilot', 'sync'])
def test_paired_ranges_must_match_declared_source(source):
    run, rows = manifest([100, 101]), records([100, 101])
    run.update(range_source=source, range_estimator=solver.receiver_run.RANGE_ESTIMATORS[source])
    for row in rows:
        row['range_estimator'] = run['range_estimator']
    solver.validate_observations(rows, run, 1000., .2)
    rows[0]['range_estimator'] = solver.receiver_run.RANGE_ESTIMATORS[
        'sync' if source == 'dd_pilot' else 'dd_pilot']
    with pytest.raises(ValueError, match='pseudorange estimator differs'):
        solver.validate_observations(rows, run, 1000., .2)


def test_joint_observations_accepts_dd_range_after_frequency_with_frame_bounds():
    rows = records([100, 101, 102])
    a = solver.joint_observations(rows, 'tle1')
    assert np.all(a['range_times'] > a['times'])
    np.testing.assert_array_equal(a['availability_times'], a['range_times'])
    np.testing.assert_array_equal(a['pseudorange'], np.full(3, 1e6))
    rows[0]['range_time_s'] = float(rows[0]['launch_s'])+.201
    with pytest.raises(ValueError, match='outside its associated'):
        solver.joint_observations(rows, 'tle1')


@pytest.mark.parametrize('field,value,match', [
    ('variance_m2', 0, 'variances must be positive'),
    ('variance_hz2', -1, 'variances must be positive'),
    ('pseudorange_m', float('nan'), 'Nonfinite'),
    ('observed_hz', 0, 'Frequency reconstruction'),
])
def test_joint_observations_rejects_invalid_measurements(field, value, match):
    rows = records([100, 101])
    rows[0][field] = value
    with pytest.raises(ValueError, match=match):
        solver.joint_observations(rows, 'tle1')


@pytest.mark.parametrize('method', solver.METHODS)
def test_track_waits_for_both_receive_epochs(monkeypatch, method):
    times = 1000.+np.arange(30)+.25
    times[-1] = 1030.-1e-8
    ranges = times.copy()
    ranges[-1] = 1030.+1e-8
    a = dict(times=times, range_times=ranges, pseudorange=np.ones(30)*1e6,
             range_variance=np.ones(30), frequency=np.ones(30), frequency_variance=np.ones(30))
    positions, velocities = np.ones((30, 3)), np.zeros((30, 3))
    calls = []
    def fake_solve(*args, **kwargs):
        calls.append(len(args[0]))
        return np.array([116., 40., 0., 0.]), dict(status='ok')
    monkeypatch.setattr(solver, 'solve_joint', fake_solve)
    monkeypatch.setattr(solver, 'solve_doppler', fake_solve)
    monkeypatch.setattr(solver, 'predict_joint', lambda *args: (a['pseudorange'], a['frequency'], None, None))
    rows = solver.solve_track('tle1', method, a, positions, positions, velocities, [30, 31], 1000.)
    assert [row['observation_count'] for row in rows] == [29, 30]
    assert calls == [30]
    assert rows[1]['latest_observation_elapsed_s'] > 30.
