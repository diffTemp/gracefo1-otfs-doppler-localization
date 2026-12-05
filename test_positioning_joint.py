"""Independent clock/geometry and Jacobian checks for joint localization."""
import numpy as np
import pytest
from scipy.optimize import lsq_linear

from common import C, LAT_BOUNDS, LON_BOUNDS, point
from positioning_joint import predict_joint, solve_joint, _profile_clock


REGION_CENTRE = np.array([np.mean(LON_BOUNDS), np.mean(LAT_BOUNDS)])


def independent_orbit(times):
    """A deterministic inclined circular path, independent of POD/TLE inputs."""
    times = np.asarray(times)
    anchor = point(*(REGION_CENTRE+[-.2, -.6]), 0.)
    radial = anchor / np.linalg.norm(anchor)
    east = np.array([-radial[1], radial[0], 0.])
    east /= np.linalg.norm(east)
    normal = np.cross(radial, east)
    tangent = .35*east + np.sqrt(1-.35**2)*normal
    omega, radius = 7_600./6_900_000., 6_900_000.
    angle = omega*(times-300.)
    p = radius*(np.cos(angle)[:, None]*radial + np.sin(angle)[:, None]*tangent)
    v = radius*omega*(-np.sin(angle)[:, None]*radial + np.cos(angle)[:, None]*tangent)
    return p, v


def experiment(carrier_hz=2e9, height_m=50.):
    range_times = np.linspace(0., 600., 91)
    frequency_times = np.linspace(.001, 599.001, 87)
    pr, _ = independent_orbit(range_times)
    pf, vf = independent_orbit(frequency_times)
    state = np.r_[REGION_CENTRE+[.294567, -.150228], 7_321.5, .18]
    receiver = point(state[0], state[1], height_m)
    distance = np.sqrt(np.sum((pr-receiver)**2, axis=1))
    delta = pf-receiver
    rate = np.sum(delta*vf, axis=1)/np.sqrt(np.sum(delta**2, axis=1))
    # Reference equations are written here independently of predict_joint.
    yr = distance + state[2] + state[3]*range_times
    yf = -carrier_hz/C*(rate+state[3])
    return state, range_times, pr, pf, vf, yr, yf


@pytest.mark.parametrize('carrier_hz,height_m', [(2e9, 50.), (1.35e9, 350.)])
def test_joint_noiseless_location_and_shared_clock(carrier_hz, height_m):
    state, times, pr, pf, vf, yr, yf = experiment(carrier_hz, height_m)
    actual, diag = solve_joint(yr, np.full(len(yr), 9.), times, pr,
                               yf, np.full(len(yf), .25), pf, vf, 0.,
                               regrid=True, carrier_hz=carrier_hz, height_m=height_m)
    assert diag['status'] == 'ok'
    assert diag['candidate_count'] == 5
    assert np.linalg.norm(point(*actual[:2], height_m)-point(*state[:2], height_m)) < .001
    np.testing.assert_allclose(actual[2:], state[2:], rtol=0, atol=1e-5)
    assert diag['cost'] < 1e-10
    assert diag['frequency_bias_hz'] == -carrier_hz/C*actual[3]


def test_joint_jacobian_and_separate_measurement_epochs():
    state, times, pr, pf, vf, _, _ = experiment(1.57e9, 250.)
    options = dict(carrier_hz=1.57e9, height_m=250.)
    _, _, jr, jf = predict_joint(state, times, pr, pf, vf, 123., **options)
    for column, step in enumerate((1e-5, 1e-5, .01, 1e-4)):
        direction = np.zeros(4)
        direction[column] = step
        plus = predict_joint(state+direction, times, pr, pf, vf, 123., **options)
        minus = predict_joint(state-direction, times, pr, pf, vf, 123., **options)
        np.testing.assert_allclose(jr[:, column], (plus[0]-minus[0])/(2*step), rtol=3e-6, atol=3e-5)
        np.testing.assert_allclose(jf[:, column], (plus[1]-minus[1])/(2*step), rtol=3e-6, atol=3e-5)
    np.testing.assert_array_equal(jr[:, 3], times-123.)
    np.testing.assert_allclose(jf[:, 3], -1.57e9/C, rtol=0, atol=0)


@pytest.mark.parametrize('bias,drift', [(3., .02), (200., .02), (3., 10.), (-200., -10.)])
def test_bounded_clock_profiling_matches_independent_linear_solver(bias, drift):
    rng = np.random.default_rng(891)
    times = np.linspace(100., 600., 41)
    wr, wf = 1/rng.uniform(1., 4., (2, len(times)))
    factor = 2e9/C
    yr = bias+drift*times+rng.normal(size=len(times))
    yf = -factor*drift+rng.normal(size=len(times))
    cost, b, q = _profile_clock(yr, yf, times, wr, wf, factor, 100., 2.)
    A = np.vstack((np.column_stack((np.ones(len(times)), times))*np.sqrt(wr)[:, None],
                   np.column_stack((np.zeros(len(times)), np.full(len(times), -factor)))*np.sqrt(wf)[:, None]))
    y = np.r_[yr*np.sqrt(wr), yf*np.sqrt(wf)]
    fit = lsq_linear(A, y, bounds=([-100., -2.], [100., 2.]), tol=1e-12)
    np.testing.assert_allclose([b, q], fit.x, rtol=1e-7, atol=1e-6)
    np.testing.assert_allclose(cost, np.sum((A@fit.x-y)**2), rtol=1e-10, atol=1e-7)


def test_reference_time_changes_clock_bias_not_location():
    state, times, pr, pf, vf, yr, yf = experiment()
    reference = 250.
    expected = state.copy()
    expected[2] += reference*state[3]
    start = expected + np.array([.02, -.02, 100., .05])
    actual, diag = solve_joint(yr, np.ones(len(yr)), times, pr,
                               yf, np.ones(len(yf)), pf, vf, reference, previous=start)
    assert diag['candidate_count'] == 1
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)


def test_rejects_invalid_range_variance():
    state, times, pr, pf, vf, yr, yf = experiment()
    with pytest.raises(ValueError, match='variances must be positive'):
        solve_joint(yr, np.zeros(len(yr)), times, pr, yf, np.ones(len(yf)), pf, vf, 0., previous=state)
