import numpy as np
import pytest

from common import HEIGHT, REF_LLH, point
from prepare_station_scene import DEFAULT_TRUTH, select_visible_pass, validate_station


class GeometricPass:
    """Analytic non-orbital geometry with known horizon crossings."""
    def __init__(self, truth, support=(0., 2000.)):
        self.t = np.asarray(support)
        self.receiver = point(*truth)
        lon, lat = np.deg2rad(truth[:2])
        self.up = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
        self.east = np.array([-np.sin(lon), np.cos(lon), 0.])

    def state(self, t):
        t = np.asarray(t)
        if np.any(t < self.t[0]) or np.any(t > self.t[-1]):
            raise ValueError('Extrapolation')
        dt = t-500.
        position = self.receiver+(100000.-20.*dt**2)[..., None]*self.up+(2000.*dt)[..., None]*self.east
        return position, np.zeros_like(position)


def test_station_matches_model_and_is_not_reference_truth():
    np.testing.assert_array_equal(validate_station(DEFAULT_TRUTH), DEFAULT_TRUTH)
    assert tuple(DEFAULT_TRUTH) != tuple(REF_LLH)


@pytest.mark.parametrize('truth',[(114.,31.,HEIGHT+1), (114.,39.,HEIGHT), (float('nan'),31.,HEIGHT), (114.,91.,HEIGHT)])
def test_incompatible_station_rejected(truth):
    with pytest.raises(ValueError):
        validate_station(truth)


def test_full_pass_reselected_from_geometry_with_known_roots():
    expected_half_span = np.sqrt(100000./20.)
    selection, fine = select_visible_pass(GeometricPass(DEFAULT_TRUTH), DEFAULT_TRUTH)
    assert selection['start_s'] == pytest.approx(500.-expected_half_span, abs=1e-7)
    assert selection['end_s'] == pytest.approx(500.+expected_half_span, abs=1e-7)
    assert selection['peak_s'] == pytest.approx(500., abs=2e-5)
    assert selection['peak_elevation_deg'] == pytest.approx(90., abs=1e-3)
    assert fine[0] < selection['start_s'] < selection['peak_s'] < selection['end_s'] < fine[-1]
    np.testing.assert_allclose(np.diff(fine), .5)


def test_station_change_changes_visible_pass():
    orbit = GeometricPass(DEFAULT_TRUTH)
    original, _ = select_visible_pass(orbit, DEFAULT_TRUTH)
    shifted, _ = select_visible_pass(orbit, [DEFAULT_TRUTH[0]+.05, DEFAULT_TRUTH[1], HEIGHT])
    assert abs(original['peak_s']-shifted['peak_s']) > .5


def test_partial_pass_cannot_silently_replace_full_pass():
    with pytest.raises(ValueError, match='full horizon'):
        select_visible_pass(GeometricPass(DEFAULT_TRUTH, support=(450.,550.)), DEFAULT_TRUTH)
