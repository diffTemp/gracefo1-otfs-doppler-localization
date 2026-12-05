"""One-way vacuum light time for a fixed receiver and time-tagged ECEF orbits."""
import numpy as np
from scipy.interpolate import CubicHermiteSpline

from common import C


OMEGA_E = 7.292115e-5  # nominal terrestrial rotation, rad/s


def _in_reception_frame(vector, flight_time):
    angle = OMEGA_E * flight_time
    cosine, sine = np.cos(angle), np.sin(angle)
    x, y, z = np.moveaxis(vector, -1, 0)
    return np.stack((cosine * x + sine * y, -sine * x + cosine * y, z), axis=-1)


def light_time_geometry(orbit, receive_times, receiver):
    """Return apparent ECEF satellite position, vacuum range and d(range)/d(receive time).

    Satellite epochs use the orbit's seconds scale. The fixed terrestrial receiver and
    apparent satellite positions are expressed in the ECEF frame at reception.
    """
    times = np.asarray(receive_times, dtype=float)
    receiver = np.asarray(receiver, dtype=float)
    pos, _ = orbit.state(times)
    flight_time = np.linalg.norm(pos - receiver, axis=-1) / C
    # For LEO the fixed-point contraction is below 3e-5. Three updates bring
    # even a 100 m initial simultaneous-range error below numeric precision.
    for _ in range(3):
        pos, vel = orbit.state(times - flight_time)
        apparent = _in_reception_frame(pos, flight_time)
        delta = apparent - receiver
        distance = np.linalg.norm(delta, axis=-1)
        flight_time = distance / C
    los = delta / distance[..., None]
    tx_velocity = _in_reception_frame(vel, flight_time)
    earth_velocity = np.stack((-OMEGA_E * apparent[..., 1],
                               OMEGA_E * apparent[..., 0],
                               np.zeros_like(distance)), axis=-1)
    # Differentiate rho=|R(-omega*tau) p(t-tau)-receiver|, tau=rho/c.
    numerator = np.sum(los * tx_velocity, axis=-1)
    denominator = 1. + np.sum(los * (tx_velocity + earth_velocity), axis=-1) / C
    return apparent, distance, numerator / denominator


def waveform_light_time_geometry(orbit, times, receiver):
    """Interpolate dense IQ windows on <=1 ms nodes, keeping range and phase smooth."""
    if times.size < 2:
        return light_time_geometry(orbit, times, receiver)
    intervals = max(1, int(np.ceil((times[-1] - times[0]) / .001)))
    nodes = np.linspace(times[0], times[-1], intervals + 1)
    pos, distance, rate = light_time_geometry(orbit, nodes, receiver)
    curve = CubicHermiteSpline(nodes, distance, rate)
    # Only elevation uses apparent positions here. Interpolating over 1 ms
    # bounds LEO Cartesian curvature error to a few micrometres.
    apparent = np.column_stack([np.interp(times, nodes, column) for column in pos.T])
    return apparent, curve(times), curve(times, 1)
