import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from common import C, FS, point
from light_time_geometry import OMEGA_E, light_time_geometry, waveform_light_time_geometry
import ntn_channel as channel
from test_ntn_channel import install_small_window, scene


class QuadraticOrbit:
    def state(self, times):
        t = np.asarray(times)[..., None]
        p = np.array([6.85e6, 1.1e6, .4e6])
        v = np.array([-950., 6300., 3500.])
        a = np.array([-7.5, -1.2, -.45])
        return p + t * v + .5 * t**2 * a, v + t * a


def inertial_range(orbit, reception, receiver):
    def inertial(epoch, ecef):
        return Rotation.from_rotvec([0., 0., OMEGA_E * epoch]).apply(ecef)

    rx = inertial(reception, receiver)
    def closure(tau):
        emission = reception - tau
        tx = inertial(emission, orbit.state(emission)[0])
        return np.linalg.norm(tx - rx) - C * tau

    return C * brentq(closure, 0., .1, xtol=1e-15)


def test_range_and_rate_against_independent_inertial_path():
    orbit, rx = QuadraticOrbit(), point(10., 7.)
    times = np.array([0., 1., 60., 80.])
    pos, distance, rate = light_time_geometry(orbit, times, rx)
    expected = [inertial_range(orbit, t, rx) for t in times]
    h = .01
    derivative = [(inertial_range(orbit, t+h, rx) - inertial_range(orbit, t-h, rx)) / (2*h)
                  for t in times]
    np.testing.assert_allclose(distance, expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.linalg.norm(pos-rx, axis=-1), expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose(rate, derivative, rtol=0, atol=2e-5)


def test_dense_receive_grid_agrees_with_exact_path():
    orbit, rx = QuadraticOrbit(), point(10., 7.)
    times = 80. + np.arange(170001) / FS
    actual = waveform_light_time_geometry(orbit, times, rx)
    expected = light_time_geometry(orbit, times[::61], rx)
    for interpolated, exact, tolerance in zip(actual, expected, (3e-6, 1e-7, 1e-5)):
        np.testing.assert_allclose(interpolated[::61], exact, rtol=0, atol=tolerance)


def test_corrected_channel_uses_transmit_time_for_payload(monkeypatch):
    rx, orbit, frame = scene(velocity=4200.)
    install_small_window(monkeypatch, rx, orbit)
    _, _, diag = channel.generate_ntn(1, 0., frame, orbit, rx, [orbit], 1e6,
                                      channel.ChannelConfig(propagation_geometry="light_time"), 0.)
    expected = inertial_range(orbit, diag["diagnostic_time_s"], rx)
    assert abs(diag["range_m"] - expected) < 1e-7
    assert abs(diag["range_m"] - np.linalg.norm(orbit.state(diag["diagnostic_time_s"])[0] - rx)) > 10.
