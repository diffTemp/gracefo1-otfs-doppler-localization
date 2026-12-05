"""Causality and publication semantics independent of the numerical solver."""
import numpy as np
import pytest

from common import LAT_BOUNDS, LON_BOUNDS


REGION_LON, REGION_LAT = np.mean(LON_BOUNDS), np.mean(LAT_BOUNDS)

import positioning_adaptive as tracking


def inputs(count=100):
    times = np.arange(count)*.2+.005
    a = dict(times=times, range_times=times+.0001,
             pseudorange=np.arange(count, dtype=float), range_variance=np.ones(count),
             frequency=np.arange(count, dtype=float)*2, frequency_variance=np.ones(count))
    pr = np.column_stack((times+.0001, np.ones(count), np.zeros(count)))
    pf = np.column_stack((times, np.ones(count), np.zeros(count)))
    return a, pr, pf, np.zeros((count, 3))


def install(monkeypatch, *, radius=80., predictions=None):
    events = []
    prediction_results = iter(predictions) if predictions is not None else None

    def generate(yr, vr, tr, pr, yf, vf, pf, vel, ref, **kwargs):
        events.append(('seed', len(yr)))
        np.testing.assert_array_equal(yr, np.arange(len(yr)))
        np.testing.assert_array_equal(pr[:, 0], tr)
        assert tr[-1]-tr[0] >= 3.
        return [np.array([(REGION_LON-1.)+i*.2, REGION_LAT, float(i), 0.]) for i in range(6)], {}

    def solve(yr, vr, tr, pr, yf, vf, pf, vel, ref, previous, **kwargs):
        events.append(('fit', len(yr), previous.copy()))
        np.testing.assert_array_equal(yr, np.arange(len(yr)))
        assert kwargs['regrid'] is False
        return np.array([(REGION_LON-1.), REGION_LAT, previous[2], 0.]), dict(
            status='ok', cost=float(previous[2]), boundary_hit=False, ill_conditioned=False)

    def confidence(state, yr, vr, tr, pr, yf, vf, pf, vel, ref, **kwargs):
        events.append(('confidence', len(yr)))
        bound = kwargs['horizontal_bias_bound_m']
        return dict(valid=True, status='ok', observation_count=2*len(yr), cost=123.,
                    formal_horizontal_radius95_m=radius,
                    effective_radius95_m=None if bound is None else radius+bound,
                    covariance_state=np.eye(4).tolist(), covariance_en=np.eye(2).tolist(),
                    reduced_chi2=1., rank=4, accuracy_confirmable=bound is not None)

    def prediction(state, covariance, yr, vr, tr, pr, yf, vf, pf, vel, ref, **kwargs):
        events.append(('predict', yr.copy()))
        passed = True if prediction_results is None else next(prediction_results)
        return dict(passed=passed, pvalue=.5 if passed else .0001,
                    count=len(yr), valid=True, nis=1., dof=2*len(yr))

    monkeypatch.setattr(tracking, 'generate_orbit_candidates', generate)
    monkeypatch.setattr(tracking, 'solve_joint_profiled', solve)
    monkeypatch.setattr(tracking, 'confidence_metrics', confidence)
    monkeypatch.setattr(tracking, 'predictive_check', prediction)
    return events, solve


def test_early_prefix_and_prediction_are_causal_and_unknown_bias_never_confirms(monkeypatch):
    a, pr, pf, vel = inputs()
    a['pseudorange'][25:] = 999999.
    original = {k: v.copy() for k, v in a.items()}
    events, _ = install(monkeypatch)
    rows = tracking.solve_adaptive_track('tle1', 'joint', a, pr, pf, vel, [1, 2, 3, 4, 5], 0.)
    assert [r['status'] for r in rows] == [
        'insufficient_observations', 'insufficient_observations', 'waiting_initialization',
        'provisional', 'provisional']
    assert events[0] == ('seed', 16)
    fits = [e for e in events if e[0] == 'fit']
    assert [e[1] for e in fits] == [20]*6+[25]*6
    predict_index = next(i for i, e in enumerate(events) if e[0] == 'predict')
    assert all(e[1] == 20 for e in events[:predict_index] if e[0] == 'fit')
    np.testing.assert_array_equal(events[predict_index][1], np.arange(20, 25))
    for e in fits[6:]:
        np.testing.assert_array_equal(e[2][:2], [(REGION_LON-1.), REGION_LAT])
    assert rows[-1]['model_pass_100']
    assert not any(r['confirmed_1000'] or r['initialization_locked'] for r in rows)
    assert rows[-1]['effective_radius95_m'] is None
    assert rows[-1]['observation_count'] == 25
    assert rows[-1]['confidence_observation_count'] == 50
    assert rows[-1]['cost'] == 0. and rows[-1]['confidence_cost'] == 123.
    assert rows[-1]['_initialization_trace']['prediction']['new_start_index'] == 20
    assert rows[-1]['_initialization_trace']['prediction']['new_end_index'] == 25
    for key, value in a.items():
        np.testing.assert_array_equal(value, original[key])


def test_no_new_frames_does_not_create_predictive_evidence(monkeypatch):
    a, pr, pf, vel = inputs()
    events, _ = install(monkeypatch)
    rows = tracking.solve_adaptive_track('tle1', 'joint', a, pr, pf, vel,
        [4., 4.001, 5.], 0., horizontal_bias_bound_m=0.)
    assert [r['observation_count'] for r in rows] == [20, 20, 25]
    assert [r['status'] for r in rows] == ['provisional', 'provisional', 'ok']
    assert len([e for e in events if e[0] == 'predict']) == 1
    assert not rows[1]['model_pass_1000'] and not rows[1]['confirmed_1000']
    assert rows[1]['_initialization_trace']['prediction']['reason'] == 'no_new_observations'


def test_failed_prediction_revokes_all_precision_targets(monkeypatch):
    a, pr, pf, vel = inputs()
    install(monkeypatch, predictions=[True, False, True])
    rows = tracking.solve_adaptive_track('tle1', 'joint', a, pr, pf, vel,
        [4, 5, 6, 7], 0., horizontal_bias_bound_m=0.)
    assert [r['status'] for r in rows] == ['provisional', 'ok', 'provisional', 'ok']
    for target in (1000, 500, 100):
        assert [r['confirmed_'+str(target)] for r in rows] == [False, True, False, True]
    assert rows[2]['prediction_pvalue'] == .0001


def test_failed_branch_retries_last_success_not_failed_last_iterate(monkeypatch):
    a, pr, pf, vel = inputs()
    events, solve = install(monkeypatch)

    def sometimes_fail(*args, **kwargs):
        state, diagnostics = solve(*args, **kwargs)
        if len(args[0]) == 25 and round(args[9][2]) == 0:
            return None, dict(status='solver_failed', last_state=[(REGION_LON+2.), (REGION_LAT+2.), 0., 100.])
        return state, diagnostics

    monkeypatch.setattr(tracking, 'solve_joint_profiled', sometimes_fail)
    rows = tracking.solve_adaptive_track('tle1', 'joint', a, pr, pf, vel, [4, 5, 6], 0.)
    branch_zero = [e for e in events if e[0] == 'fit' and e[2][2] == 0]
    np.testing.assert_array_equal(branch_zero[1][2], branch_zero[2][2])
    failed = rows[1]['_initialization_trace']['candidates'][0]
    assert failed['state'] is None and failed['diagnostics']['last_state'][0] == (REGION_LON+2.)
    assert all(len(r['_initialization_trace']['candidates']) == 6 for r in rows)


def test_ambiguous_epoch_cannot_inherit_validation_or_publish_position(monkeypatch):
    a, pr, pf, vel = inputs()
    _, solve = install(monkeypatch)

    def ambiguous(*args, **kwargs):
        state, diagnostics = solve(*args, **kwargs)
        if len(args[0]) == 25 and round(args[9][2]) == 2:
            state[0] = REGION_LON
        return state, diagnostics

    monkeypatch.setattr(tracking, 'solve_joint_profiled', ambiguous)
    rows = tracking.solve_adaptive_track('tle1', 'joint', a, pr, pf, vel,
        [4, 5, 6, 7], 0., horizontal_bias_bound_m=0.)
    assert [r['status'] for r in rows] == [
        'provisional', 'initialization_ambiguous', 'provisional', 'ok']
    assert 'longitude_deg' not in rows[1]
    assert rows[2]['prediction_new_count'] == 0


def test_new_separated_basin_does_not_inherit_old_prediction(monkeypatch):
    a, pr, pf, vel = inputs()
    _, solve = install(monkeypatch)

    def jumping(*args, **kwargs):
        state, diagnostics = solve(*args, **kwargs)
        if len(args[0]) >= 25:
            state[0] = REGION_LON
        return state, diagnostics

    monkeypatch.setattr(tracking, 'solve_joint_profiled', jumping)
    rows = tracking.solve_adaptive_track('tle1', 'joint', a, pr, pf, vel,
        [4, 5, 6], 0., horizontal_bias_bound_m=0.)
    assert [r['status'] for r in rows] == ['provisional', 'provisional', 'ok']
    assert rows[1]['_initialization_trace']['prediction']['passed']
    assert not rows[1]['same_prediction_cluster'] and not rows[1]['prediction_passed']


def test_targets_and_systematic_bias_bound_are_independent(monkeypatch):
    a, pr, pf, vel = inputs()
    install(monkeypatch, radius=800.)
    rows = tracking.solve_adaptive_track('tle1', 'joint', a, pr, pf, vel,
        [4, 5], 0., horizontal_bias_bound_m=300.)
    assert rows[1]['model_pass_1000']
    assert not rows[1]['model_pass_500']
    assert rows[1]['effective_radius95_m'] == 1100.
    assert not rows[1]['confirmed_1000']


@pytest.mark.parametrize('kwargs', [
    {'minimum_valid_frames': 3}, {'candidate_count': True}, {'candidate_count': 3},
    {'initialization_window_s': 0.}, {'targets_m': (100., 100.)},
    {'correlation': 1.}, {'uncertainty_scale': .5}, {'horizontal_bias_bound_m': -1.},
])
def test_invalid_controls_rejected(kwargs):
    a, pr, pf, vel = inputs()
    with pytest.raises(ValueError):
        tracking.solve_adaptive_track('tle1', 'joint', a, pr, pf, vel, [1], 0., **kwargs)
