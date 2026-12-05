"""WGS84 pseudorange/Doppler WLS with a shared clock bias and drift.

The state is [longitude_deg, latitude_deg, clock_bias_m, clock_drift_mps].
Height is fixed. At the range measurement epoch the clock adds b0 + q * dt;
at the frequency measurement epoch it adds -carrier_hz / C * q. This is the
range/range-rate clock model used by the reference joint-localization method,
expressed in metres and hertz. It assumes one shared clock drift, not an
additional independent oscillator frequency offset. Range and frequency can
have different measurement epochs and different numbers of valid samples.

Weights form a diagonal covariance: timing is measured from the known sync
sequence and frequency from the separate OTFS payload pilot. Their residual
cross-covariance is not estimated by this solver. No orbit source or receiver
truth is accessed here; callers provide only measurements and satellite states.
"""
import numpy as np
from scipy.optimize import least_squares

from common import C, FC, HEIGHT, LON_BOUNDS, LAT_BOUNDS
from positioning import point_jac


RANGE_BIAS_BOUND_M = 300_000.0
FREQUENCY_BIAS_BOUND_HZ = 6_000.0
GRID_STEP_DEG = .25
GRID_CANDIDATES = 5
MAX_FUNCTION_EVALUATIONS = 2000
STATE_SCALE = np.array([1., 1., 100_000., 100.])


def parameter_bounds(carrier_hz=FC, range_bias_bound_m=RANGE_BIAS_BOUND_M,
                     frequency_bias_bound_hz=FREQUENCY_BIAS_BOUND_HZ):
    """Use a declared +/-300 km clock-bias prior and +/-6 kHz drift prior."""
    if not all(np.isfinite(value) and value > 0 for value in
               (carrier_hz, range_bias_bound_m, frequency_bias_bound_hz)):
        raise ValueError('Carrier and clock bounds must be finite and positive')
    drift_bound = frequency_bias_bound_hz * C / carrier_hz
    low = np.array([LON_BOUNDS[0], LAT_BOUNDS[0], -range_bias_bound_m, -drift_bound])
    high = np.array([LON_BOUNDS[1], LAT_BOUNDS[1], range_bias_bound_m, drift_bound])
    return low, high


def predict_joint(x, range_times, p_range, p_freq, v_freq, reference_time,
                  *, carrier_hz=FC, height_m=HEIGHT):
    """Return range [m], Doppler [Hz], and their analytic four-column Jacobians."""
    x = np.asarray(x, dtype=float)
    dt = np.asarray(range_times, dtype=float) - reference_time
    receiver, jac_position = point_jac(x[0], x[1], height_m)
    delta_range = np.asarray(p_range, dtype=float) - receiver
    distance_range = np.linalg.norm(delta_range, axis=1)
    delta_freq = np.asarray(p_freq, dtype=float) - receiver
    velocity_freq = np.asarray(v_freq, dtype=float)
    distance_freq = np.linalg.norm(delta_freq, axis=1)
    if np.any(distance_range <= 0) or np.any(distance_freq <= 0):
        raise ValueError('Satellite and candidate receiver must not coincide')
    dot = np.sum(delta_freq * velocity_freq, axis=1)
    rate = dot / distance_freq
    factor = carrier_hz / C
    range_model = distance_range + x[2] + x[3] * dt
    freq_model = -factor * (rate + x[3])
    range_position_jac = -(delta_range / distance_range[:, None]) @ jac_position
    rate_position_gradient = (-velocity_freq / distance_freq[:, None]
                              + dot[:, None] * delta_freq / distance_freq[:, None]**3)
    freq_position_jac = -factor * rate_position_gradient @ jac_position
    range_jac = np.column_stack((range_position_jac, np.ones(len(dt)), dt))
    freq_jac = np.column_stack((freq_position_jac, np.zeros(len(rate)),
                                np.full(len(rate), -factor)))
    return range_model, freq_model, range_jac, freq_jac


def _validate_inputs(y_range, var_range, range_times, p_range,
                     y_freq, var_freq, p_freq, v_freq, reference_time):
    arrays = tuple(np.asarray(value, dtype=float) for value in
                   (y_range, var_range, range_times, p_range,
                    y_freq, var_freq, p_freq, v_freq))
    yr, vr, tr, pr, yf, vf, pf, vel = arrays
    if not np.isfinite(reference_time) or not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Measurements, times, satellite states and reference time must be finite')
    if yr.ndim != 1 or yf.ndim != 1 or len(yr) == 0 or len(yf) == 0:
        raise ValueError('Joint localization requires nonempty one-dimensional range and frequency observations')
    if vr.shape != yr.shape or tr.shape != yr.shape or vf.shape != yf.shape:
        raise ValueError('Observation variances and range epochs must match their observation vectors')
    if pr.shape != (len(yr), 3) or pf.shape != (len(yf), 3) or vel.shape != pf.shape:
        raise ValueError('Each satellite state must match its measurement epoch')
    if np.any(vr <= 0) or np.any(vf <= 0):
        raise ValueError('Observation variances must be positive')
    return arrays


def _profile_clock(range_difference, frequency_difference, dt, range_weights,
                   frequency_weights, factor, bias_bound, drift_bound):
    """Exactly minimize the two-clock linear WLS problem within rectangular bounds.

    A centred-time expression avoids cancellation in the unconstrained solution.
    If it violates a bound, the optimum is on one of the four edges; each edge
    is a one-variable quadratic whose clipped minimizer also covers corners.
    """
    total = range_weights.sum()
    mean_time = np.dot(range_weights, dt) / total
    mean_difference = np.dot(range_weights, range_difference) / total
    centred = dt - mean_time
    denominator = np.dot(range_weights, centred**2) + factor**2 * frequency_weights.sum()
    q = (np.dot(range_weights * centred, range_difference)
         - factor * np.dot(frequency_weights, frequency_difference)) / denominator
    b = mean_difference - mean_time * q
    candidates = []
    if abs(b) <= bias_bound and abs(q) <= drift_bound:
        candidates.append((b, q))
    for fixed_q in (-drift_bound, drift_bound):
        candidates.append((np.clip(mean_difference-mean_time*fixed_q, -bias_bound, bias_bound), fixed_q))
    denominator_edge = np.dot(range_weights, dt**2) + factor**2 * frequency_weights.sum()
    for fixed_b in (-bias_bound, bias_bound):
        edge_q = (np.dot(range_weights * dt, range_difference-fixed_b)
                  - factor * np.dot(frequency_weights, frequency_difference)) / denominator_edge
        candidates.append((fixed_b, np.clip(edge_q, -drift_bound, drift_bound)))
    scored = []
    for b, q in candidates:
        cost = (np.dot(range_weights, (range_difference-b-dt*q)**2)
                + np.dot(frequency_weights, (frequency_difference+factor*q)**2))
        scored.append((float(cost), float(b), float(q)))
    return min(scored, key=lambda item: item[0])


def grid_candidates_joint(y_range, var_range, range_times, p_range,
                          y_freq, var_freq, p_freq, v_freq, reference_time,
                          *, carrier_hz=FC, height_m=HEIGHT,
                          range_bias_bound_m=RANGE_BIAS_BOUND_M,
                          frequency_bias_bound_hz=FREQUENCY_BIAS_BOUND_HZ):
    """Return the five minimum-residual 0.25-degree grid points with profiled clocks."""
    low, high = parameter_bounds(carrier_hz, range_bias_bound_m, frequency_bias_bound_hz)
    dt = np.asarray(range_times) - reference_time
    wr, wf = 1/np.asarray(var_range), 1/np.asarray(var_freq)
    candidates = []
    for lon in np.arange(low[0], high[0] + .01, GRID_STEP_DEG):
        for lat in np.arange(low[1], high[1] + .01, GRID_STEP_DEG):
            r, f, _, _ = predict_joint([lon, lat, 0., 0.], range_times, p_range,
                                      p_freq, v_freq, reference_time,
                                      carrier_hz=carrier_hz, height_m=height_m)
            cost, bias, drift = _profile_clock(y_range-r, y_freq-f, dt, wr, wf,
                                               carrier_hz/C, high[2], high[3])
            candidates.append((cost, np.array([lon, lat, bias, drift])))
    return [state for _, state in sorted(candidates, key=lambda item: item[0])[:GRID_CANDIDATES]]


def solve_joint(y_range, var_range, range_times, p_range,
                y_freq, var_freq, p_freq, v_freq, reference_time,
                previous=None, regrid=False, *, carrier_hz=FC, height_m=HEIGHT,
                range_bias_bound_m=RANGE_BIAS_BOUND_M,
                frequency_bias_bound_hz=FREQUENCY_BIAS_BOUND_HZ):
    """Joint WLS, with separate satellite states at the range and Doppler epochs.

    The caller enforces the accumulation schedule and observation minimum.
    All local candidates are selected only by whitened observation residual.
    """
    arrays = _validate_inputs(y_range, var_range, range_times, p_range,
                              y_freq, var_freq, p_freq, v_freq, reference_time)
    yr, vr, tr, pr, yf, vf, pf, vel = arrays
    if not np.isfinite(height_m):
        raise ValueError('Fixed receiver height must be finite')
    low, high = parameter_bounds(carrier_hz, range_bias_bound_m, frequency_bias_bound_hz)
    sr, sf = np.sqrt(vr), np.sqrt(vf)

    def model(state):
        return predict_joint(state, tr, pr, pf, vel, reference_time,
                             carrier_hz=carrier_hz, height_m=height_m)

    def residual(state):
        r, f, _, _ = model(state)
        return np.r_[(r-yr)/sr, (f-yf)/sf]

    def jacobian(state):
        _, _, jr, jf = model(state)
        return np.vstack((jr/sr[:, None], jf/sf[:, None]))

    starts = []
    if previous is not None:
        previous = np.asarray(previous, dtype=float)
        if previous.shape != (4,) or not np.isfinite(previous).all():
            raise ValueError('Warm start must be a finite four-parameter state')
        starts.append(previous)
    if regrid or previous is None:
        starts.extend(grid_candidates_joint(yr, vr, tr, pr, yf, vf, pf, vel, reference_time,
                                             carrier_hz=carrier_hz, height_m=height_m,
                                             range_bias_bound_m=range_bias_bound_m,
                                             frequency_bias_bound_hz=frequency_bias_bound_hz))
    candidates, failures = [], []
    for start in starts:
        try:
            fit = least_squares(residual, np.clip(start, low+1e-9, high-1e-9),
                                jac=jacobian, bounds=(low, high), method='trf',
                                x_scale=STATE_SCALE, max_nfev=MAX_FUNCTION_EVALUATIONS,
                                ftol=1e-10, xtol=1e-10, gtol=1e-10)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            failures.append(str(exc))
            continue
        if fit.success and np.isfinite(fit.x).all() and np.isfinite(fit.cost):
            candidates.append(fit)
        else:
            failures.append(str(fit.message))
    if not candidates:
        return None, dict(status='solver_failed', candidate_count=len(starts),
                          failed_candidate_count=len(failures), failures=failures)
    best = min(candidates, key=lambda fit: fit.cost)
    scaled = best.jac * STATE_SCALE[None, :]
    singular = np.linalg.svd(scaled, compute_uv=False)
    denominator = max(float(singular[-1]), np.finfo(float).tiny)
    condition = min(float(singular[0])/denominator, np.finfo(float).max)
    all_residual = residual(best.x)
    range_cost = float(np.dot(all_residual[:len(yr)], all_residual[:len(yr)]))
    frequency_cost = float(np.dot(all_residual[len(yr):], all_residual[len(yr):]))
    normalized_margin = np.minimum(best.x-low, high-best.x) / (high-low)
    return best.x, dict(status='ok', cost=range_cost+frequency_cost,
                       range_cost=range_cost, frequency_cost=frequency_cost,
                       range_observation_count=len(yr), frequency_observation_count=len(yf),
                       condition_number=condition, ill_conditioned=condition > 1e8,
                       boundary_hit=bool(np.any(normalized_margin < 1e-6)),
                       nfev=best.nfev, optimality=float(best.optimality),
                       candidate_count=len(starts), failed_candidate_count=len(failures),
                       clock_bias_s=float(best.x[2]/C), clock_drift_s_per_s=float(best.x[3]/C),
                       frequency_bias_hz=float(-carrier_hz/C*best.x[3]))
