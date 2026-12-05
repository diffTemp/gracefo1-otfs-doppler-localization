"""Bounded joint-clock variable projection for the existing WGS84 WLS model.

Only longitude and latitude are nonlinear optimization variables. At every
position the shared range bias b and drift q are minimized together, subject to
the same rectangular clock bounds as positioning_joint.solve_joint. The range
and Doppler time tags, weights, fixed height and returned four-state convention
are unchanged. No truth coordinates, alternative oscillator offset, automatic
fallback, or branch-selection policy is introduced here.
"""
import numpy as np
from scipy.optimize import least_squares

from common import C, FC, HEIGHT
from positioning_joint import (
    RANGE_BIAS_BOUND_M, FREQUENCY_BIAS_BOUND_HZ, MAX_FUNCTION_EVALUATIONS,
    STATE_SCALE, _validate_inputs, _profile_clock, grid_candidates_joint,
    parameter_bounds, predict_joint,
)


_NUMERICAL_ERRORS = (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError)


def _finite_float(value):
    value = float(value)
    return value if np.isfinite(value) else None


class _ProfiledProblem:
    """Per-solve immutable clock design, with one-position residual/J cache."""

    def __init__(self, arrays, reference_time, *, carrier_hz, height_m, low, high):
        self.yr, vr, self.tr, self.pr, self.yf, vf, self.pf, self.vel = arrays
        self.reference_time = reference_time
        self.carrier_hz, self.height_m = carrier_hz, height_m
        self.low, self.high = low, high
        self.sr, self.sf = np.sqrt(vr), np.sqrt(vf)
        self.wr, self.wf = 1/vr, 1/vf
        self.dt, self.factor = self.tr-reference_time, carrier_hz/C
        self.A = np.vstack((
            np.column_stack((np.ones(len(self.yr)), self.dt))/self.sr[:, None],
            np.column_stack((np.zeros(len(self.yf)), np.full(len(self.yf), -self.factor)))/self.sf[:, None],
        ))
        # A is independent of position. Thin QR for each possible free-clock
        # set avoids both normal equations and an observation-sized projector.
        self.free_q = {}
        for free in ((False, False), (True, False), (False, True), (True, True)):
            self.free_q[free] = (np.linalg.qr(self.A[:, list(free)], mode='reduced')[0]
                                 if any(free) else np.empty((len(self.A), 0)))
        self.reset_attempt()

    def reset_attempt(self):
        self._cached_xy = self._cached = self.last_finite = None
        self.model_evaluations = self.residual_evaluations = self.jacobian_evaluations = 0
        self.active_set_changes = 0
        self._last_free = None

    def evaluate(self, xy):
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError('Profiled position must contain two finite coordinates')
        if self._cached_xy is not None and np.array_equal(xy, self._cached_xy):
            return self._cached
        self.model_evaluations += 1
        r, f, jr, jf = predict_joint(np.r_[xy, 0., 0.], self.tr, self.pr,
                                     self.pf, self.vel, self.reference_time,
                                     carrier_hz=self.carrier_hz, height_m=self.height_m)
        _, bias, drift = _profile_clock(self.yr-r, self.yf-f, self.dt, self.wr, self.wf,
                                        self.factor, self.high[2], self.high[3])
        clocks = np.array([bias, drift])
        # The bounded edge enumeration sets active clock values exactly. A
        # broad isclose band would erroneously project out a still-free column.
        free = tuple(bool(abs(clocks[i]) < self.high[i+2]) for i in range(2))
        residual = np.r_[(r+bias+drift*self.dt-self.yr)/self.sr,
                         (f-self.factor*drift-self.yf)/self.sf]
        full_jacobian = np.vstack((jr/self.sr[:, None], jf/self.sf[:, None]))
        j_position = full_jacobian[:, :2]
        q = self.free_q[free]
        jacobian = j_position-q@(q.T@j_position)
        state = np.r_[xy, clocks]
        if not all(np.isfinite(value).all() for value in (state, residual, jacobian, full_jacobian)):
            raise FloatingPointError('Nonfinite profiled state, residual, or Jacobian')
        if not np.isfinite(np.dot(residual, residual)):
            raise FloatingPointError('Nonfinite profiled squared residual')
        if self._last_free is not None and free != self._last_free:
            self.active_set_changes += 1
        self._last_free = free
        self._cached_xy = xy.copy()
        self._cached = dict(state=state, residual=residual, jacobian=jacobian,
                            full_jacobian=full_jacobian, free_clocks=free)
        self.last_finite = self._cached
        return self._cached

    def residual(self, xy):
        self.residual_evaluations += 1
        return self.evaluate(xy)['residual'].copy()

    def jacobian(self, xy):
        self.jacobian_evaluations += 1
        return self.evaluate(xy)['jacobian'].copy()

    def metrics(self, evaluation):
        state = evaluation['state']
        # Reproduce the baseline/verifier's full-state floating-point path.
        # In particular -factor*(rate+q) can round differently from f0-factor*q;
        # even tiny cost changes can swap near-identical converged candidates.
        self.model_evaluations += 1
        r, f, jr, jf = predict_joint(state, self.tr, self.pr, self.pf, self.vel,
                                     self.reference_time, carrier_hz=self.carrier_hz,
                                     height_m=self.height_m)
        residual = np.r_[(r-self.yr)/self.sr, (f-self.yf)/self.sf]
        full_jacobian = np.vstack((jr/self.sr[:, None], jf/self.sf[:, None]))
        if not np.isfinite(residual).all() or not np.isfinite(full_jacobian).all():
            raise FloatingPointError('Nonfinite full-state diagnostic residual or Jacobian')
        scaled = full_jacobian*STATE_SCALE[None, :]
        singular = np.linalg.svd(scaled, compute_uv=False)
        denominator = max(float(singular[-1]), np.finfo(float).tiny)
        condition = min(float(singular[0])/denominator, np.finfo(float).max)
        nr = len(self.yr)
        range_cost = float(np.dot(residual[:nr], residual[:nr]))
        frequency_cost = float(np.dot(residual[nr:], residual[nr:]))
        margin = np.minimum(state-self.low, self.high-state)/(self.high-self.low)
        gradient = scaled.T@residual
        bound_tolerance = 1e-8*(self.high-self.low)
        violation = np.where(state-self.low <= bound_tolerance, np.minimum(gradient, 0.),
                             np.where(self.high-state <= bound_tolerance, np.maximum(gradient, 0.), gradient))
        z = state/STATE_SCALE
        projected_gradient = z-np.clip(z-gradient, self.low/STATE_SCALE, self.high/STATE_SCALE)
        return dict(cost=range_cost+frequency_cost, range_cost=range_cost,
                    frequency_cost=frequency_cost, condition_number=condition,
                    ill_conditioned=condition > 1e8, boundary_hit=bool(np.any(margin < 1e-6)),
                    full_4d_scaled_kkt_inf=_finite_float(np.max(np.abs(violation))),
                    full_4d_scaled_projected_gradient_inf=_finite_float(np.max(np.abs(projected_gradient))))


def solve_joint_profiled(y_range, var_range, range_times, p_range,
                         y_freq, var_freq, p_freq, v_freq, reference_time,
                         previous=None, regrid=False, *, carrier_hz=FC, height_m=HEIGHT,
                         range_bias_bound_m=RANGE_BIAS_BOUND_M,
                         frequency_bias_bound_hz=FREQUENCY_BIAS_BOUND_HZ):
    """Return (four-state solution or None, diagnostics), like solve_joint.

    ``previous`` retains its four-element interface; its position is the outer
    start and its clocks are reoptimized with the current data. Grid seeding is
    identical to the baseline when previous is absent or regrid is requested.
    A failed local fit can have a finite diagnostics-only ``last_state``. It is
    never returned as a usable state and is never considered in best selection.
    ``optimality`` is the two-dimensional SciPy measure; common four-dimensional
    KKT diagnostics are supplied separately for meaningful solver comparisons.
    """
    arrays = _validate_inputs(y_range, var_range, range_times, p_range,
                              y_freq, var_freq, p_freq, v_freq, reference_time)
    yr, vr, tr, pr, yf, vf, pf, vel = arrays
    if not np.isfinite(height_m):
        raise ValueError('Fixed receiver height must be finite')
    low, high = parameter_bounds(carrier_hz, range_bias_bound_m, frequency_bias_bound_hz)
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
    problem = _ProfiledProblem(arrays, reference_time, carrier_hz=carrier_hz,
                               height_m=height_m, low=low, high=high)
    attempts, candidates = [], []
    for index, start in enumerate(starts):
        problem.reset_attempt()
        fit = None
        attempt = dict(candidate_index=index, success=False, status=None, nfev=0, njev=0,
                       optimality=None, last_state=None, cost=None)
        try:
            fit = least_squares(problem.residual, np.clip(start[:2], low[:2]+1e-9, high[:2]-1e-9),
                                jac=problem.jacobian, bounds=(low[:2], high[:2]), method='trf',
                                x_scale=STATE_SCALE[:2], max_nfev=MAX_FUNCTION_EVALUATIONS,
                                ftol=1e-10, xtol=1e-10, gtol=1e-10)
            attempt.update(status=int(fit.status), message=str(fit.message), nfev=int(fit.nfev),
                           njev=int(fit.njev or 0), optimality=_finite_float(fit.optimality))
            attempt['optimizer_model_evaluations'] = problem.model_evaluations
            if not np.isfinite(fit.cost):
                raise FloatingPointError('Nonfinite optimizer cost')
            evaluation = problem.evaluate(fit.x)
            attempt.update(problem.metrics(evaluation), last_state=evaluation['state'].tolist())
            if fit.success and np.isfinite(fit.cost) and np.isfinite(fit.x).all():
                attempt['success'] = True
                candidates.append((attempt['cost'], evaluation['state'].copy(), attempt))
        except _NUMERICAL_ERRORS as error:
            attempt.update(success=False, message=str(error), exception_type=type(error).__name__)
            if fit is None:
                attempt.update(nfev=problem.residual_evaluations, njev=problem.jacobian_evaluations)
            if problem.last_finite is not None:
                attempt['last_state'] = problem.last_finite['state'].tolist()
                residual = problem.last_finite['residual']
                attempt['cost'] = _finite_float(np.dot(residual, residual))
        attempt.setdefault('optimizer_model_evaluations', problem.model_evaluations)
        attempt.update(model_evaluations=problem.model_evaluations,
                       residual_evaluations=problem.residual_evaluations,
                       jacobian_evaluations=problem.jacobian_evaluations,
                       active_set_changes=problem.active_set_changes)
        attempts.append(attempt)

    failures = [attempt['message'] for attempt in attempts if not attempt['success']]
    common = dict(solver='profiled_trf', candidate_count=len(starts), failed_candidate_count=len(failures),
                  failures=failures, attempts=attempts,
                  total_nfev=sum(a['nfev'] for a in attempts), total_njev=sum(a['njev'] for a in attempts),
                  model_evaluations=sum(a['model_evaluations'] for a in attempts),
                  optimizer_model_evaluations=sum(a['optimizer_model_evaluations'] for a in attempts),
                  residual_evaluations=sum(a['residual_evaluations'] for a in attempts),
                  jacobian_evaluations=sum(a['jacobian_evaluations'] for a in attempts),
                  optimality_space='profiled longitude/latitude degrees',
                  model_evaluations_scope='local fits and diagnostic reconstruction; grid scoring excluded',
                  range_observation_count=len(yr), frequency_observation_count=len(yf))
    if not candidates:
        last = attempts[-1] if attempts else {}
        return None, dict(common, status='solver_failed', nfev=common['total_nfev'],
                          optimality=last.get('optimality'), last_state=last.get('last_state'),
                          last_cost=last.get('cost'))
    _, state, best = min(candidates, key=lambda item: item[0])
    diagnostic_names = ('cost', 'range_cost', 'frequency_cost', 'condition_number', 'ill_conditioned',
                        'boundary_hit', 'full_4d_scaled_kkt_inf', 'full_4d_scaled_projected_gradient_inf',
                        'nfev', 'njev', 'optimality')
    return state, dict(common, **{name: best[name] for name in diagnostic_names}, status='ok',
                       selected_candidate_index=best['candidate_index'],
                       selected_model_evaluations=best['model_evaluations'],
                       clock_bias_s=float(state[2]/C), clock_drift_s_per_s=float(state[3]/C),
                       frequency_bias_hz=float(-carrier_hz/C*state[3]))


# Drop-in name for callers that inject a solve_joint-compatible implementation.
solve_joint = solve_joint_profiled
