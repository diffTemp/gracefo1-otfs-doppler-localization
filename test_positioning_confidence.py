"""Independent covariance, unit, and held-out prediction checks."""
import json

import numpy as np
import pytest
from scipy.stats import chi2

import positioning_confidence as confidence
from positioning_joint import STATE_SCALE


def linear_case(monkeypatch, *, rank_deficient=False):
    rng = np.random.default_rng(41021)
    n = 12
    variances = np.linspace(.5, 3., 2*n)
    j = rng.normal(size=(2*n, 4))*np.sqrt(variances[:, None])/STATE_SCALE
    if rank_deficient:
        j[:, 3] = 2*j[:, 0]

    def model(state, tr, pr, pf, vel, reference, **kwargs):
        return np.zeros(n), np.zeros(n), j[:n].copy(), j[n:].copy()

    monkeypatch.setattr(confidence, 'predict_joint', model)
    state = np.array([116., 39., 1000., .2])
    arrays = (np.zeros(n), variances[:n], np.arange(n), np.zeros((n, 3)),
              np.zeros(n), variances[n:], np.zeros((n, 3)), np.zeros((n, 3)))
    return state, arrays, j, variances


def reference_covariance(j, variances, rho):
    n = len(variances)//2
    r = np.diag(variances)
    r[np.arange(n), n+np.arange(n)] = rho*np.sqrt(variances[:n]*variances[n:])
    r[n+np.arange(n), np.arange(n)] = rho*np.sqrt(variances[:n]*variances[n:])
    w = np.diag(1/variances)
    h = j.T@w@j
    influence = np.linalg.solve(h, j.T@w)
    return influence@r@influence.T, r


@pytest.mark.parametrize('rho', [0., .65, -.7])
def test_diagonal_wls_sandwich_matches_independent_linear_reference(monkeypatch, rho):
    state, arrays, j, variances = linear_case(monkeypatch)
    result = confidence.confidence_metrics(state, *arrays, 0., correlation=rho)
    expected, _ = reference_covariance(j, variances, rho)
    assert result['valid'] and result['rank'] == 4
    np.testing.assert_allclose(result['covariance_state'], expected, rtol=2e-12, atol=1e-10)
    assert result['covariance_inflation'] == 1
    # Unknown clocks must not be treated as fixed when computing position risk.
    known_clock_cov = np.linalg.inv(j[:, :2].T@(j[:, :2]/variances[:, None]))
    if rho == 0:
        assert np.trace(expected[:2, :2]) > np.trace(known_clock_cov)
    json.dumps(result, allow_nan=False)


def test_enu_conversion_uses_degrees_and_wgs84_curvature(monkeypatch):
    state, arrays, _, _ = linear_case(monkeypatch)
    h = 375.
    result = confidence.confidence_metrics(state, *arrays, 0., height_m=h)
    latitude = np.deg2rad(state[1])
    e2 = (1/298.257223563)*(2-1/298.257223563)
    n = 6378137/np.sqrt(1-e2*np.sin(latitude)**2)
    m = 6378137*(1-e2)/(1-e2*np.sin(latitude)**2)**1.5
    conversion = np.diag([(n+h)*np.cos(latitude), m+h])*np.pi/180
    expected = conversion@np.asarray(result['covariance_state'])[:2, :2]@conversion.T
    np.testing.assert_allclose(result['covariance_en'], expected, rtol=2e-13)
    expected_radius = np.sqrt(chi2.ppf(.95, 2)*np.linalg.eigvalsh(expected)[-1])
    np.testing.assert_allclose(result['formal_horizontal_radius95_m'], expected_radius)


def test_unknown_bias_is_not_zero_and_cannot_confirm_accuracy(monkeypatch):
    state, arrays, _, _ = linear_case(monkeypatch)
    unknown = confidence.confidence_metrics(state, *arrays, 0.)
    zero = confidence.confidence_metrics(state, *arrays, 0., horizontal_bias_bound_m=0.)
    known = confidence.confidence_metrics(state, *arrays, 0., horizontal_bias_bound_m=500.)
    assert unknown['valid'] and not unknown['accuracy_confirmable']
    assert unknown['effective_radius95_m'] is None
    assert zero['accuracy_confirmable']
    assert zero['effective_radius95_m'] == zero['formal_horizontal_radius95_m']
    assert known['effective_radius95_m'] == zero['effective_radius95_m']+500.


def test_residual_variance_can_only_inflate_covariance(monkeypatch):
    state, arrays, _, _ = linear_case(monkeypatch)
    base = confidence.confidence_metrics(state, *arrays, 0.)
    scaled = confidence.confidence_metrics(state, *arrays, 0., uncertainty_scale=2.)
    np.testing.assert_allclose(scaled['covariance_state'], 4*np.asarray(base['covariance_state']))
    noisy = list(arrays)
    noisy[0] = np.full(len(arrays[0]), 10.)
    inflated = confidence.confidence_metrics(state, *noisy, 0.)
    assert inflated['reduced_chi2'] > 1
    np.testing.assert_allclose(inflated['covariance_state'],
                               inflated['reduced_chi2']*np.asarray(base['covariance_state']))


def test_rank_defect_does_not_report_pseudoinverse_precision(monkeypatch):
    state, arrays, _, _ = linear_case(monkeypatch, rank_deficient=True)
    result = confidence.confidence_metrics(state, *arrays, 0., horizontal_bias_bound_m=0.)
    assert not result['valid'] and result['rank'] == 3
    assert result['covariance_state'] is None
    assert result['formal_horizontal_radius95_m'] is None
    assert not result['accuracy_confirmable']


@pytest.mark.parametrize('rho,scale', [(0., 1.), (.65, 2.), (-.45, 1.5)])
def test_prediction_matches_dense_innovation_covariance(monkeypatch, rho, scale):
    state, arrays, j, variances = linear_case(monkeypatch)
    trained = confidence.confidence_metrics(state, *arrays, 0., correlation=rho,
                                             uncertainty_scale=scale)
    covariance = np.asarray(trained['covariance_state'])
    rng = np.random.default_rng(2026)
    residual = rng.normal(size=len(variances))*np.sqrt(variances)
    new = list(arrays)
    new[0], new[4] = np.split(residual, 2)
    result = confidence.predictive_check(state, covariance, *new, 0.,
                                          correlation=rho, uncertainty_scale=scale)
    _, r = reference_covariance(j, variances, rho)
    innovation_covariance = r*scale**2+j@covariance@j.T
    expected_nis = residual@np.linalg.solve(innovation_covariance, residual)
    np.testing.assert_allclose(result['nis'], expected_nis, rtol=1e-13)
    np.testing.assert_allclose(result['pvalue'], chi2.sf(expected_nis, len(variances)))
    assert result['valid'] and result['count'] == len(new[0])
    json.dumps(result, allow_nan=False)


def test_prediction_rejects_new_observation_offset_and_invalid_covariance(monkeypatch):
    state, arrays, _, _ = linear_case(monkeypatch)
    good = confidence.predictive_check(state, np.zeros((4, 4)), *arrays, 0.)
    assert good['passed'] and good['pvalue'] == 1
    new = list(arrays)
    new[0] = np.full(len(arrays[0]), 100.)
    bad = confidence.predictive_check(state, np.zeros((4, 4)), *new, 0.)
    assert bad['valid'] and not bad['passed'] and not bad['pass']
    assert bad['pvalue'] < .01
    invalid = confidence.predictive_check(state, np.diag([1., 1., -1., 1.]), *arrays, 0.)
    assert not invalid['valid'] and not invalid['passed']
    missing = confidence.predictive_check(state, None, *arrays, 0.)
    assert not missing['valid'] and not missing['passed']


def test_no_new_observations_cannot_count_as_predictive_success():
    empty = np.array([])
    vectors = np.empty((0, 3))
    result = confidence.predictive_check([116., 39., 0., 0.], np.eye(4),
        empty, empty, empty, vectors, empty, empty, vectors, vectors, 0.)
    assert not result['passed'] and result['status'] == 'no_new_observations'


@pytest.mark.parametrize('options', [dict(correlation=1.), dict(correlation=np.nan),
    dict(uncertainty_scale=.99), dict(uncertainty_scale=np.inf),
    dict(horizontal_bias_bound_m=-1.), dict(horizontal_bias_bound_m=np.nan)])
def test_invalid_uncertainty_options_raise(monkeypatch, options):
    state, arrays, _, _ = linear_case(monkeypatch)
    with pytest.raises(ValueError):
        confidence.confidence_metrics(state, *arrays, 0., **options)


def test_real_orbit_and_unequal_time_sequences_remain_supported():
    from test_positioning_joint import experiment
    state, tr, pr, pf, vel, yr, yf = experiment()
    arrays = (yr, np.full(len(yr), 9.), tr, pr, yf, np.full(len(yf), .25), pf, vel)
    result = confidence.confidence_metrics(state, *arrays, 0.)
    assert result['valid'] and result['formal_horizontal_radius95_m'] > 0
    with pytest.raises(ValueError, match='paired'):
        confidence.confidence_metrics(state, *arrays, 0., correlation=.5)
