"""Bounded variable-projection validation against independent linear solves."""
import json

import numpy as np
import pytest
from scipy.optimize import lsq_linear

from common import C, point
import positioning_profiled as profiled
from positioning_joint import parameter_bounds, predict_joint, solve_joint as baseline, STATE_SCALE
from test_positioning_joint import experiment


def inputs(carrier_hz=2e9, height_m=50., *, noise=False):
    state, tr, pr, pf, vel, yr, yf = experiment(carrier_hz, height_m)
    vr = np.linspace(1., 9., len(yr))
    vf = np.linspace(.25, 1., len(yf))
    if noise:
        random = np.random.default_rng(119021)
        yr = yr+random.normal(size=len(yr))*np.sqrt(vr)
        yf = yf+random.normal(size=len(yf))*np.sqrt(vf)
    return state, (yr, vr, tr, pr, yf, vf, pf, vel)


def problem(arrays, reference=0., carrier=2e9, height=50.):
    low, high = parameter_bounds(carrier)
    return profiled._ProfiledProblem(arrays, reference, carrier_hz=carrier,
                                     height_m=height, low=low, high=high)


def constrained_case(active):
    """Construct a requested clock face using its independent KKT equations."""
    state, arrays = inputs()
    initial = problem(arrays)
    zero = np.r_[state[:2], 0., 0.]
    r, f, _, _ = predict_joint(zero, arrays[2], arrays[3], arrays[6], arrays[7], 0.)
    theta = np.array([1234., .2])
    signs = np.asarray(active, dtype=float)
    for i, sign in enumerate(signs):
        if sign:
            theta[i] = sign*initial.high[i+2]
    # With residual=-offset, A.T@residual has the correct sign at each bound
    # and zero component for a free clock. Mixed corners need this construction;
    # simply clipping an arbitrary unconstrained pair is generally incorrect.
    offset = np.linalg.lstsq(initial.A.T, signs*1e7, rcond=None)[0]
    target = initial.A@theta+offset
    synthetic = list(arrays)
    nr = len(r)
    synthetic[0] = r+target[:nr]*initial.sr
    synthetic[4] = f+target[nr:]*initial.sf
    return problem(tuple(synthetic)), state[:2], r, f, theta


@pytest.mark.parametrize('active', [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1),
                                    (1, 1), (-1, -1), (1, -1), (-1, 1)])
def test_profile_matches_bvls_and_jacobian_on_every_clock_face(active):
    p, xy, r, f, theta = constrained_case(active)
    result = p.evaluate(xy)
    target = np.r_[(p.yr-r)/p.sr, (p.yf-f)/p.sf]
    independent = lsq_linear(p.A, target, bounds=(p.low[2:], p.high[2:]),
                             method='bvls', tol=1e-12, max_iter=1000)
    assert independent.success
    np.testing.assert_allclose(result['state'][2:], independent.x, rtol=1e-10, atol=1e-5)
    np.testing.assert_allclose(result['state'][2:], theta, rtol=1e-10, atol=1e-5)
    assert result['free_clocks'] == tuple(sign == 0 for sign in active)
    independent_cost = np.sum((p.A@independent.x-target)**2)
    np.testing.assert_allclose(result['residual']@result['residual'], independent_cost,
                               rtol=1e-10, atol=1e-7)
    finite_difference = np.empty_like(result['jacobian'])
    step = 1e-5
    for column in range(2):
        direction = np.zeros(2)
        direction[column] = step
        plus, minus = p.evaluate(xy+direction), p.evaluate(xy-direction)
        assert plus['free_clocks'] == minus['free_clocks'] == result['free_clocks']
        finite_difference[:, column] = (plus['residual']-minus['residual'])/(2*step)
    relative_error = np.linalg.norm(finite_difference-result['jacobian'])/np.linalg.norm(finite_difference)
    assert relative_error < 1e-5
    assert p.A.shape == (len(p.yr)+len(p.yf), 2)  # independent sample counts


def test_active_switch_is_continuous_and_does_not_reuse_a_stale_jacobian():
    state, arrays = inputs()
    p = problem(arrays)
    r, f, _, _ = predict_joint(np.r_[state[:2], p.high[2], 0.],
                               arrays[2], arrays[3], arrays[6], arrays[7], 0.)
    synthetic = list(arrays)
    synthetic[0], synthetic[4] = r, f
    p = problem(tuple(synthetic))
    centre = p.evaluate(state[:2])
    distances = []
    faces = set()
    for step in (1e-4, 1e-5, 1e-6):
        pair = [p.evaluate(state[:2]+[sign*step, 0.]) for sign in (-1., 1.)]
        assert all(np.all(np.abs(v['state'][2:]) <= p.high[2:]) for v in pair)
        faces.update(v['free_clocks'] for v in pair)
        distances.append([np.linalg.norm(v['residual']-centre['residual']) for v in pair])
    assert (True, True) in faces and (False, True) in faces
    assert p.active_set_changes >= 2
    assert np.all(np.array(distances[1:]) < .2*np.array(distances[:-1]))


def test_cache_reuses_geometry_and_isolated_outputs_cannot_corrupt_it():
    state, arrays = inputs()
    p, xy = problem(arrays), state[:2].copy()
    original = p.residual(xy)
    jac = p.jacobian(xy)
    assert p.model_evaluations == 1
    original[:] = 999.
    jac[:] = 999.
    assert not np.all(p.residual(xy) == 999.)
    assert not np.all(p.jacobian(xy) == 999.)
    assert p.model_evaluations == 1
    xy[0] += .01
    p.residual(xy)
    assert p.model_evaluations == 2


@pytest.mark.parametrize('carrier,height,reference,noise', [(2e9, 50., 0., False),
                                                          (1.35e9, 350., 250., True)])
def test_full_solver_matches_baseline_and_preserves_full_state_metrics(carrier, height, reference, noise):
    expected, arrays = inputs(carrier, height, noise=noise)
    expected[2] += reference*expected[3]
    start = expected+np.array([.2, -.15, 1000., 1.])
    options = dict(previous=start, carrier_hz=carrier, height_m=height)
    actual, diag = profiled.solve_joint_profiled(*arrays, reference, **options)
    original, old_diag = baseline(*arrays, reference, **options)
    assert diag['status'] == old_diag['status'] == 'ok'
    assert actual.shape == (4,)
    assert np.linalg.norm(point(*actual[:2], height)-point(*original[:2], height)) < .01
    np.testing.assert_allclose(actual[2:], original[2:], rtol=1e-7, atol=1e-3)
    np.testing.assert_allclose(diag['cost'], old_diag['cost'], rtol=1e-8, atol=1e-7)
    p = problem(arrays, reference, carrier, height)
    evaluated = p.evaluate(actual[:2])
    singular = np.linalg.svd(evaluated['full_jacobian']*STATE_SCALE, compute_uv=False)
    np.testing.assert_allclose(diag['condition_number'], singular[0]/singular[-1], rtol=1e-12)
    margin = np.minimum(actual-p.low, p.high-actual)/(p.high-p.low)
    assert diag['boundary_hit'] == bool(np.any(margin < 1e-6))
    assert diag['ill_conditioned'] == (diag['condition_number'] > 1e8)
    assert diag['frequency_bias_hz'] == -carrier/C*actual[3]
    assert diag['candidate_count'] == 1
    assert diag['failed_candidate_count'] == 0
    assert diag['optimizer_model_evaluations'] <= diag['nfev']+diag['njev']
    assert diag['optimizer_model_evaluations'] < diag['nfev']+diag['njev']
    assert diag['model_evaluations'] >= diag['optimizer_model_evaluations']
    if carrier == 2e9 and height == 50.:
        # This audit's exact numerical path is also used for branch selection.
        from verify_orbit_initialization import _metrics as audit_metrics
        audit_data = dict(range_times=arrays[2], pseudorange=arrays[0], range_variance=arrays[1],
                          frequency=arrays[4], frequency_variance=arrays[5])
        audit = audit_metrics(actual, audit_data, arrays[3], arrays[6], arrays[7], reference, len(arrays[0]))
        assert diag['cost'] == audit['cost']
        assert diag['condition_number'] == audit['condition_number']
        assert diag['boundary_hit'] == audit['boundary_hit']
    json.dumps(diag, allow_nan=False)


def test_no_previous_uses_same_five_grid_candidates_and_regrid_adds_previous():
    expected, arrays = inputs()
    state, diag = profiled.solve_joint(*arrays, 0.)
    assert diag['status'] == 'ok' and diag['candidate_count'] == 5
    assert np.linalg.norm(point(*state[:2])-point(*expected[:2])) < .001
    _, repeated = profiled.solve_joint(*arrays, 0., previous=expected, regrid=True)
    assert repeated['candidate_count'] == 6
    assert repeated['total_nfev'] == sum(a['nfev'] for a in repeated['attempts'])
    assert repeated['model_evaluations'] == sum(a['model_evaluations'] for a in repeated['attempts'])


def test_iteration_limit_keeps_finite_failed_state_only_in_diagnostics(monkeypatch):
    expected, arrays = inputs()
    monkeypatch.setattr(profiled, 'MAX_FUNCTION_EVALUATIONS', 1)
    state, diag = profiled.solve_joint(*arrays, 0., previous=expected+[1., -.5, 0., 0.])
    assert state is None
    assert diag['status'] == 'solver_failed'
    assert diag['failed_candidate_count'] == diag['candidate_count'] == 1
    assert diag['total_nfev'] == diag['nfev'] == 1
    assert np.isfinite(diag['last_state']).all()
    assert np.isfinite(diag['last_cost'])
    assert not diag['attempts'][0]['success']
    assert diag['attempts'][0]['status'] == 0
    json.dumps(diag, allow_nan=False)


def test_model_exception_is_explicit_and_never_becomes_a_valid_state(monkeypatch):
    expected, arrays = inputs()

    def failing_model(*args, **kwargs):
        raise FloatingPointError('injected numerical model failure')

    monkeypatch.setattr(profiled, 'predict_joint', failing_model)
    state, diag = profiled.solve_joint(*arrays, 0., previous=expected)
    assert state is None and diag['status'] == 'solver_failed'
    assert diag['last_state'] is None
    assert diag['model_evaluations'] == 1
    assert diag['attempts'][0]['exception_type'] == 'FloatingPointError'
    assert diag['failures'] == ['injected numerical model failure']
    json.dumps(diag, allow_nan=False)


def test_invalid_inputs_keep_baseline_validation_behavior():
    expected, arrays = inputs()
    invalid = list(arrays)
    invalid[1] = np.zeros_like(invalid[1])
    with pytest.raises(ValueError, match='variances must be positive'):
        profiled.solve_joint(*invalid, 0., previous=expected)
    with pytest.raises(ValueError, match='four-parameter'):
        profiled.solve_joint(*arrays, 0., previous=expected[:2])
    with pytest.raises(ValueError, match='height must be finite'):
        profiled.solve_joint(*arrays, 0., previous=expected, height_m=np.nan)
