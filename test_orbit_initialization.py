"""Physical, clock-aware checks of ground-track initialization."""
import json

import numpy as np
import pytest
from scipy.optimize import least_squares

from common import C, FC, LAT_BOUNDS, LON_BOUNDS, point
from orbit_initialization import generate_orbit_candidates, ground_projection
from positioning_joint import parameter_bounds, predict_joint


REGION_LON, REGION_LAT = np.mean(LON_BOUNDS), np.mean(LAT_BOUNDS)


def observations(lon=REGION_LON+.6, lat=REGION_LAT+.2, bias=14_000., drift=.3):
    """Independent circular ephemeris and geometric measurement equations."""
    times = np.linspace(100., 220., 61)
    anchor = point(REGION_LON, REGION_LAT, 0.)
    up = anchor/np.linalg.norm(anchor)
    east = np.array([-up[1], up[0], 0.])
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    tangent = .8*east+.6*north
    radius, speed = 6_950_000., 7600.

    def orbit(t):
        angle = (t-160.)*speed/radius
        p = radius*(np.cos(angle)[:, None]*up+np.sin(angle)[:, None]*tangent)
        v = speed*(-np.sin(angle)[:, None]*up+np.cos(angle)[:, None]*tangent)
        return p, v

    pr, _ = orbit(times)
    pf, vf = orbit(times+.003)
    receiver = point(lon, lat, 50.)
    yr = np.linalg.norm(pr-receiver, axis=1)+bias+drift*times
    delta = pf-receiver
    yf = -FC/C*(np.sum(delta*vf, axis=1)/np.linalg.norm(delta, axis=1)+drift)
    args = [yr, np.full(len(yr), 4.), times, pr,
            yf, np.full(len(yf), .25), pf, vf, 0.]
    return args, np.array([lon, lat, bias, drift])


def test_wgs84_projection_recovers_geodetic_subsatellite_points():
    ll = np.array([[LON_BOUNDS[0], LAT_BOUNDS[0]], [REGION_LON, REGION_LAT],
                   [LON_BOUNDS[1], LAT_BOUNDS[1]]])
    xyz = np.array([point(lon, lat, 550_000.) for lon, lat in ll])
    np.testing.assert_allclose(ground_projection(xyz), ll, atol=2e-7, rtol=0)


def test_candidates_cover_track_sides_and_boundary_with_spatial_diversity():
    args, _ = observations()
    starts, diag = generate_orbit_candidates(*args)
    assert len(starts) == 6
    assert diag['scored_location_count'] > 100
    assert diag['range_observation_count'] == len(args[0])
    assert diag['pseudorange_is_clock_free'] is False
    candidates = diag['candidates']
    assert any(c['cross_track_m'] < 0 for c in candidates)
    assert any(c['cross_track_m'] > 0 for c in candidates)
    assert any(c['boundary'] for c in candidates)
    ac = np.array([[c['along_track_m'], c['cross_track_m']] for c in candidates])
    distances = np.linalg.norm(ac[:, None]-ac[None, :], axis=-1)
    assert np.min(distances[np.triu_indices(len(starts), k=1)]) >= 40_000.-1e-6
    low, high = parameter_bounds()
    assert np.all(np.array(starts) >= low)
    assert np.all(np.array(starts) <= high)
    json.dumps(diag, allow_nan=False)
    repeated, repeated_diag = generate_orbit_candidates(*args)
    np.testing.assert_array_equal(starts, repeated)
    assert repeated_diag == diag


@pytest.mark.parametrize('lon,lat', [(REGION_LON+.6, REGION_LAT+.2),
                                    (REGION_LON-.5, REGION_LAT+.6)])
def test_multistart_can_recover_physical_receiver_on_either_track_side(lon, lat):
    args, expected = observations(lon, lat)
    starts, _ = generate_orbit_candidates(*args)
    yr, vr, times, pr, yf, vf, pf, velocity, reference = args
    low, high = parameter_bounds()

    def residual(state):
        r, f, _, _ = predict_joint(state, times, pr, pf, velocity, reference)
        return np.r_[(r-yr)/np.sqrt(vr), (f-yf)/np.sqrt(vf)]

    fits = [least_squares(residual, np.clip(start, low+1e-8, high-1e-8),
                          bounds=(low, high), x_scale=[1., 1., 1e5, 100.],
                          ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=2000)
            for start in starts]
    successful = [fit for fit in fits if fit.success]
    assert successful
    best = min(successful, key=lambda fit: fit.cost)
    assert np.linalg.norm(point(*best.x[:2], 50.)-point(*expected[:2], 50.)) < .05
    np.testing.assert_allclose(best.x[2:], expected[2:], atol=.05, rtol=0)


def test_clock_offset_is_profiled_instead_of_used_as_geometric_range():
    args, _ = observations()
    starts, diag = generate_orbit_candidates(*args)
    changed = list(args)
    changed[0] = args[0]+12_345.
    shifted, shifted_diag = generate_orbit_candidates(*changed)
    # The same locations remain preferred while their clock-bias seeds move.
    np.testing.assert_allclose(np.array(starts)[:, :2], np.array(shifted)[:, :2], atol=1e-10, rtol=0)
    np.testing.assert_allclose(np.array(shifted)[:, 2]-np.array(starts)[:, 2], 12_345., atol=1e-6, rtol=0)
    np.testing.assert_allclose(np.array(starts)[:, 3], np.array(shifted)[:, 3], atol=1e-8, rtol=0)
    np.testing.assert_allclose([c['initial_cost'] for c in diag['candidates']],
                               [c['initial_cost'] for c in shifted_diag['candidates']], rtol=1e-8, atol=.01)


def test_custom_clock_bounds_are_enforced():
    args, _ = observations(bias=350_000., drift=1200.)
    starts, diag = generate_orbit_candidates(*args, range_bias_bound_m=1000., frequency_bias_bound_hz=2.)
    assert np.all(np.abs(np.array(starts)[:, 2]) <= 1000.)
    assert np.all(np.abs(np.array(starts)[:, 3]) <= 2.*C/FC)
    assert diag['clock_bias_bound_m'] == 1000.


@pytest.mark.parametrize('kind', ['nonfinite', 'variance', 'time_order', 'stationary', 'interior', 'candidate_count'])
def test_rejects_invalid_observations_and_degenerate_tracks(kind):
    args, _ = observations()
    kwargs = {}
    if kind == 'nonfinite':
        args[0][0] = np.nan
    elif kind == 'variance':
        args[1][0] = 0.
    elif kind == 'time_order':
        args[2] = args[2][::-1]
    elif kind == 'stationary':
        args[6][:] = args[6][0]
        args[7][:] = 0.
    elif kind == 'interior':
        args[6][:] = 0.
    elif kind == 'candidate_count':
        kwargs['candidate_count'] = 1
    with pytest.raises(ValueError):
        generate_orbit_candidates(*args, **kwargs)


def test_generator_has_no_truth_or_receiver_reference_inputs(monkeypatch):
    import common
    monkeypatch.setattr(common, 'REF_LLH', (0., 0., 0.))
    args, _ = observations()
    first, first_diag = generate_orbit_candidates(*args)
    monkeypatch.setattr(common, 'REF_LLH', (180., -80., 10_000.))
    second, second_diag = generate_orbit_candidates(*args)
    np.testing.assert_array_equal(first, second)
    assert first_diag == second_diag
