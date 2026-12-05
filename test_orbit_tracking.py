"""Causal initialization, ambiguity retention and branch warm-start tests."""
import numpy as np
import pytest

from common import LAT_BOUNDS, LON_BOUNDS


REGION_LON, REGION_LAT = np.mean(LON_BOUNDS), np.mean(LAT_BOUNDS)

import orbit_initialization
import positioning_orbit as tracking


def fit(branch, longitude, cost, *, boundary=False, ill=False):
    return dict(branch_id=branch, state=[longitude, REGION_LAT, 0., 0.],
                diagnostics=dict(status='ok', cost=cost, boundary_hit=boundary,
                                 ill_conditioned=ill))


def test_selection_retains_separated_near_equal_branches_and_merges_same_root():
    candidates = [fit(0, (REGION_LON-1.), 1.), fit(1, REGION_LON, 2.), fit(2, (REGION_LON+1.), 30.)]
    selected, status, info = tracking.select_branch(candidates)
    assert selected is None and status == 'initialization_ambiguous'
    assert info['ambiguous_branch_ids'] == [1]
    candidates[1]['state'][0] = (REGION_LON-1.+.000001)
    selected, status, info = tracking.select_branch(candidates)
    assert status == 'ok' and selected['branch_id'] == 0
    assert info['selected_branch'] == 0


def test_boundary_or_ill_conditioned_lower_cost_does_not_force_interior_lock():
    for keyword in ('boundary', 'ill'):
        candidates = [fit(0, (REGION_LON-1.), 1., **{keyword: True}), fit(1, REGION_LON, 30.)]
        selected, status, info = tracking.select_branch(candidates)
        assert selected is None and status == 'initialization_unresolved'
        assert info['eligible_candidate_count'] == 1
    selected, status, _ = tracking.select_branch([
        dict(branch_id=0, state=None, diagnostics={'status': 'solver_failed'})])
    assert selected is None and status == 'initialization_unresolved'


def test_single_success_cannot_lock_and_far_rejected_equal_cost_stays_ambiguous():
    failures = [dict(branch_id=i, state=None, diagnostics={'status': 'solver_failed'}) for i in range(1, 6)]
    selected, status, info = tracking.select_branch([fit(0, (REGION_LON-1.), 1.)]+failures)
    assert selected is None and status == 'initialization_unresolved'
    assert info['supporting_branch_ids'] == [0]
    for keyword in ('boundary', 'ill'):
        selected, status, info = tracking.select_branch([
            fit(0, (REGION_LON-1.), 1.), fit(1, (REGION_LON-1.+.000001), 2.), fit(2, REGION_LON, 2., **{keyword: True})])
        assert selected is None and status == 'initialization_ambiguous'
        assert info['ambiguous_branch_ids'] == [2]


def inputs(count=100):
    times = np.arange(count)*.2+.005
    data = dict(times=times, range_times=times+.0001,
                pseudorange=np.arange(count, dtype=float), range_variance=np.ones(count),
                frequency=np.arange(count, dtype=float)*2, frequency_variance=np.ones(count))
    pr = np.column_stack((times+.0001, np.ones(count), np.zeros(count)))
    pf = np.column_stack((times, np.ones(count), np.zeros(count)))
    return data, pr, pf, np.zeros((count, 3))


def install_predict(monkeypatch):
    monkeypatch.setattr(tracking, 'predict_joint', lambda state, tr, *args, **kwargs:
                        (np.arange(len(tr), dtype=float), np.arange(len(tr), dtype=float)*2, None, None))


def test_initial_prefix_is_causal_fixed_and_success_warm_starts(monkeypatch):
    data, pr, pf, vel = inputs()
    original = {key: value.copy() for key, value in data.items()}
    seed_calls, fit_calls = [], []

    def generate(yr, vr, tr, satellite_range, yf, variance, satellite_frequency, velocity,
                 reference, **kwargs):
        seed_calls.append(len(yr))
        assert len(yr) == 51 and tr[-1]-tr[0] >= 10.
        np.testing.assert_array_equal(yr, np.arange(51))
        np.testing.assert_array_equal(satellite_range[:, 0], tr)
        np.testing.assert_array_equal(satellite_frequency[:, 0], data['times'][:51])
        return [np.array([(REGION_LON-1.)+i*.2, REGION_LAT, float(i), 0.]) for i in range(6)], {'fixture': True}

    def solve(yr, vr, tr, satellite_range, yf, variance, satellite_frequency, velocity,
              reference, previous, **kwargs):
        fit_calls.append((len(yr), np.asarray(previous).copy()))
        assert kwargs['regrid'] is False
        np.testing.assert_array_equal(yr, np.arange(len(yr)))
        assert len(yr) <= 70
        branch = round(previous[2])
        state = np.array([(REGION_LON-1.), REGION_LAT, float(branch), 0.])
        return state, dict(status='ok', cost=branch*2.,
            boundary_hit=False, ill_conditioned=False)

    monkeypatch.setattr(orbit_initialization, 'generate_orbit_candidates', generate)
    monkeypatch.setattr(tracking, 'solve_joint', solve)
    install_predict(monkeypatch)
    rows = tracking.solve_orbit_track('tle1', 'joint', data, pr, pf, vel, range(1, 15), 0.,
                                     joint_initialization_solver='4d')
    assert [row['status'] for row in rows[:5]] == ['insufficient_observations']*5
    assert [row['status'] for row in rows[5:10]] == ['waiting_initialization']*5
    assert [row['status'] for row in rows[10:]] == ['initialization_confirming']*2+['ok']*2
    assert seed_calls == [51]
    assert [n for n, _ in fit_calls] == [55]*6+[60]*6+[65]*6+[70]
    assert rows[10]['_initialization_trace']['initial']['observation_count'] == 51
    assert [row['confirmation_count'] for row in rows[10:13]] == [1, 2, 3]
    assert all('longitude_deg' not in row for row in rows[10:12])
    assert all(row['selected_branch'] == 0 for row in rows[12:])
    assert '_initialization_trace' not in rows[13]
    for _, start in fit_calls[18:]:
        np.testing.assert_array_equal(start, [(REGION_LON-1.), REGION_LAT, 0., 0.])
    for key in data:
        np.testing.assert_array_equal(data[key], original[key])


def test_ambiguity_continues_failed_branch_retries_and_lock_failure_keeps_state(monkeypatch):
    data, pr, pf, vel = inputs()
    seeds = [np.array([(REGION_LON-1.)+i*.2, REGION_LAT, float(i), 0.]) for i in range(4)]
    monkeypatch.setattr(orbit_initialization, 'generate_orbit_candidates',
                        lambda *args, **kwargs: (seeds, {}))
    calls = []

    def solve(yr, vr, tr, satellite_range, yf, variance, satellite_frequency, velocity,
              reference, previous, **kwargs):
        n = len(yr)
        branch = round(previous[2])
        calls.append((n, branch, np.asarray(previous).copy()))
        if (n == 60 and branch == 0) or n == 80:
            return None, {'status': 'solver_failed'}
        state = np.asarray(previous).copy()
        state[1] += .001
        if n >= 65:
            state[0] = (REGION_LON-1.)
        cost = 1. if n < 65 else branch*2.
        return state, dict(status='ok', cost=cost, boundary_hit=False, ill_conditioned=False)

    monkeypatch.setattr(tracking, 'solve_joint', solve)
    install_predict(monkeypatch)
    rows = tracking.solve_orbit_track('tle1', 'joint', data, pr, pf, vel,
                                     range(11, 18), 0., candidate_count=4, joint_initialization_solver='4d')
    assert [row['status'] for row in rows] == [
        'initialization_ambiguous', 'initialization_ambiguous', 'initialization_confirming',
        'initialization_confirming', 'ok', 'solver_failed', 'ok']
    assert all('longitude_deg' not in row for row in (rows[0], rows[1], rows[2], rows[3], rows[5]))
    branch0 = {n: state for n, branch, state in calls if branch == 0}
    np.testing.assert_array_equal(branch0[60], branch0[65])
    np.testing.assert_array_equal(branch0[80], branch0[85])
    assert rows[4]['selected_branch'] == rows[6]['selected_branch'] == 0


def test_sparse_prefix_extends_to_thirtieth_valid_frame(monkeypatch):
    data, pr, pf, vel = inputs(40)
    data['times'] = np.arange(40)*1.5
    data['range_times'] = data['times']+.001
    captured = []

    def generate(*args, **kwargs):
        captured.append(len(args[0]))
        return [np.array([(REGION_LON-1.), REGION_LAT, 0., 0.])]*6, {}

    monkeypatch.setattr(orbit_initialization, 'generate_orbit_candidates', generate)
    monkeypatch.setattr(tracking, 'solve_joint', lambda *args, **kwargs:
        (np.asarray(args[9]), dict(status='ok', cost=0., boundary_hit=False, ill_conditioned=False)))
    install_predict(monkeypatch)
    rows = tracking.solve_orbit_track('tle1', 'joint', data, pr, pf, vel, [10, 30, 44, 45], 0.,
                                     joint_initialization_solver='4d')
    assert captured == [30]
    assert rows[0]['status'] == rows[1]['status'] == 'insufficient_observations'
    assert rows[2]['status'] == 'initialization_confirming'


def test_repeated_cutoff_without_new_observations_does_not_confirm(monkeypatch):
    data, pr, pf, vel = inputs()
    data['times'][55:] += 1.
    data['range_times'][55:] += 1.
    monkeypatch.setattr(orbit_initialization, 'generate_orbit_candidates',
                        lambda *args, **kwargs: ([np.array([(REGION_LON-1.), REGION_LAT, 0., 0.])]*6, {}))
    monkeypatch.setattr(tracking, 'solve_joint', lambda *args, **kwargs:
        (np.asarray(args[9]), dict(status='ok', cost=0., boundary_hit=False, ill_conditioned=False)))
    install_predict(monkeypatch)
    rows = tracking.solve_orbit_track('tle1', 'joint', data, pr, pf, vel, [11, 12, 13, 14], 0.,
                                     joint_initialization_solver='4d')
    assert [row['observation_count'] for row in rows] == [55, 55, 60, 65]
    assert [row['confirmation_count'] for row in rows] == [1, 1, 2, 3]
    assert [row['status'] for row in rows] == ['initialization_confirming']*3+['ok']


def test_intervening_ambiguity_resets_consecutive_confirmation(monkeypatch):
    data, pr, pf, vel = inputs()
    seeds = [np.array([(REGION_LON-1.)+i*.2, REGION_LAT, float(i), 0.]) for i in range(4)]
    monkeypatch.setattr(orbit_initialization, 'generate_orbit_candidates', lambda *args, **kwargs: (seeds, {}))

    def solve(*args, **kwargs):
        branch = round(args[9][2])
        lon = REGION_LON if len(args[0]) == 60 and branch == 2 else (REGION_LON-1.)
        return np.array([lon, REGION_LAT, float(branch), 0.]), dict(
            status='ok', cost=float(branch), boundary_hit=False, ill_conditioned=False)

    monkeypatch.setattr(tracking, 'solve_joint', solve)
    install_predict(monkeypatch)
    rows = tracking.solve_orbit_track('tle1', 'joint', data, pr, pf, vel,
                                     [11, 12, 13, 14, 15], 0., candidate_count=4,
                                     joint_initialization_solver='4d')
    assert [row['confirmation_count'] for row in rows] == [1, 0, 1, 2, 3]
    assert [row['status'] for row in rows] == ['initialization_confirming', 'initialization_ambiguous',
        'initialization_confirming', 'initialization_confirming', 'ok']
    assert all('longitude_deg' not in row for row in rows[:-1])


@pytest.mark.parametrize('kwargs', [{'initialization_window_s': 0}, {'candidate_count': 1},
                                  {'joint_initialization_solver': 'invalid'}])
def test_invalid_initialization_controls_are_rejected(kwargs):
    data, pr, pf, vel = inputs()
    with pytest.raises(ValueError):
        tracking.solve_orbit_track('tle1', 'joint', data, pr, pf, vel, [1], 0., **kwargs)


def test_profiled_default_switches_to_4d_after_lock_and_preserves_failure_state(monkeypatch):
    import positioning_profiled
    data, pr, pf, vel = inputs()
    seeds = [np.array([(REGION_LON-1.)+i*.2, REGION_LAT, float(i), 0.]) for i in range(6)]
    monkeypatch.setattr(orbit_initialization, 'generate_orbit_candidates',
                        lambda *args, **kwargs: (seeds, {}))
    install_predict(monkeypatch)
    calls = {'profiled': [], '4d': []}
    clock = iter(np.arange(1000)*.25)
    monkeypatch.setattr(tracking, 'perf_counter', lambda: next(clock))

    def profiled(*args, **kwargs):
        n, previous = len(args[0]), np.asarray(args[9])
        branch = int(previous[2])
        calls['profiled'].append((n, branch, previous.copy()))
        # A failed finite last iterate is diagnostic only; all six original
        # seeds must be retried, and failure cannot start confirmation.
        diagnostics = dict(status='solver_failed', nfev=2000,
                           last_state=[(REGION_LON+2.), (REGION_LAT+2.), float(branch), 1.],
                           attempts=[{'success': False}])
        if n == 55:
            return None, diagnostics
        diagnostics.update(status='ok', nfev=5, cost=float(branch),
                           boundary_hit=False, ill_conditioned=False)
        return np.array([(REGION_LON-1.), REGION_LAT, float(branch), 0.]), diagnostics

    def original(*args, **kwargs):
        n, previous = len(args[0]), np.asarray(args[9])
        calls['4d'].append((n, previous.copy()))
        if n == 80:
            return None, dict(status='solver_failed')
        state = previous.copy()
        state[1] += .0001
        return state, dict(status='ok', cost=0., boundary_hit=False, ill_conditioned=False)

    monkeypatch.setattr(positioning_profiled, 'solve_joint_profiled', profiled)
    monkeypatch.setattr(tracking, 'solve_joint', original)
    rows = tracking.solve_orbit_track('tle1', 'joint', data, pr, pf, vel, range(11, 18), 0.)
    assert [r['status'] for r in rows] == ['initialization_unresolved',
        'initialization_confirming', 'initialization_confirming', 'ok', 'ok', 'solver_failed', 'ok']
    assert [r['solver'] for r in rows] == ['profiled']*4+['4d']*3
    assert [r['epoch_solver_elapsed_s'] for r in rows] == [1.5]*4+[.25]*3
    assert len(calls['profiled']) == 24 and [n for n, _ in calls['4d']] == [75, 80, 85]
    for (_, branch, start), seed in zip(calls['profiled'][6:12], seeds):
        np.testing.assert_array_equal(start, seed)
    np.testing.assert_array_equal(calls['4d'][0][1], [(REGION_LON-1.), REGION_LAT, 0., 0.])
    np.testing.assert_array_equal(calls['4d'][1][1], calls['4d'][2][1])
    assert all('longitude_deg' not in rows[i] for i in (0, 1, 2, 5))
    assert all('attempts' not in row and 'last_state' not in row for row in rows)
    trace = rows[0]['_initialization_trace']
    assert trace['solver'] == 'profiled'
    assert all(item['state'] is None and item['diagnostics']['last_state']
               and item['diagnostics']['solver_elapsed_s'] == .25 for item in trace['candidates'])
    assert rows[3]['_initialization_trace']['candidates'][0]['diagnostics']['attempts']
    assert all(r['joint_initialization_solver'] == 'profiled' and r['joint_tracking_solver'] == '4d'
               for r in rows)
