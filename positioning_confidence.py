"""Local uncertainty and held-out prediction checks for diagonal joint WLS.

No truth or orbit reference products are accessed here. The covariance includes
both unknown clock parameters. It is conditional on a local linearization, a
fixed receiver height, and the supplied observation noise model. The caller is
responsible for distinct-basin ambiguity and temporal noise dependence.

An unknown horizontal systematic-error bound deliberately leaves the effective
radius undefined. A formal ellipse alone cannot certify geographic accuracy.
"""
import numpy as np
from scipy.stats import chi2

from common import FC, HEIGHT
from positioning import point_jac
from positioning_joint import STATE_SCALE, _validate_inputs, predict_joint


def _options(correlation, uncertainty_scale, carrier_hz, height_m):
    if not np.isfinite(correlation) or abs(correlation) >= 1:
        raise ValueError('Correlation must be finite and strictly between -1 and 1')
    if not np.isfinite(uncertainty_scale) or uncertainty_scale < 1:
        raise ValueError('Uncertainty scale must be finite and at least one')
    if not np.isfinite(carrier_hz) or carrier_hz <= 0 or not np.isfinite(height_m):
        raise ValueError('Carrier must be positive and height finite')


def _observables(state, yr, vr, tr, pr, yf, vf, pf, vel, reference_time,
                 correlation, carrier_hz, height_m):
    state = np.asarray(state, dtype=float)
    if state.shape != (4,) or not np.isfinite(state).all():
        raise ValueError('State must contain four finite values')
    yr, vr, tr, pr, yf, vf, pf, vel = _validate_inputs(
        yr, vr, tr, pr, yf, vf, pf, vel, reference_time)
    if correlation and len(yr) != len(yf):
        raise ValueError('Correlated observations require equally sized paired arrays')
    r, f, jr, jf = predict_joint(state, tr, pr, pf, vel, reference_time,
                                 carrier_hz=carrier_hz, height_m=height_m)
    sigma = np.sqrt(np.r_[vr, vf])
    residual = np.r_[yr-r, yf-f]/sigma
    jacobian = np.vstack((jr, jf))/sigma[:, None]
    if not np.isfinite(residual).all() or not np.isfinite(jacobian).all():
        raise ValueError('Nonfinite residual or Jacobian')
    return state, residual, jacobian, len(yr), len(yf)


def _enu_map(state, height_m):
    lon, lat = np.deg2rad(state[:2])
    east_north = np.array([[-np.sin(lon), np.cos(lon), 0.],
                          [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)]])
    _, position_jac = point_jac(*state[:2], height_m)
    # point_jac differentiates with respect to degrees, matching the state.
    return east_north@position_jac


def confidence_metrics(state, yr, vr, tr, pr, yf, vf, pf, vel, reference_time,
                       *, correlation=0., uncertainty_scale=1.,
                       horizontal_bias_bound_m=None, carrier_hz=FC, height_m=HEIGHT):
    """Return local 95% horizontal ellipse and full clock-inclusive covariance.

    The estimator itself uses diagonal WLS. For nonzero paired correlation the
    returned covariance is its sandwich covariance, not a GLS covariance. No
    covariance between different frames is inferred. ``reduced_chi2`` refers to
    diagonal-weight residual energy; with correlation it is an inflation
    diagnostic, not an exactly chi-square-distributed fit test.

    ``horizontal_bias_bound_m`` must be an externally justified bound on net
    horizontal systematic error. It is not a satellite orbit-position sigma.
    """
    _options(correlation, uncertainty_scale, carrier_hz, height_m)
    if horizontal_bias_bound_m is not None and (
            not np.isfinite(horizontal_bias_bound_m) or horizontal_bias_bound_m < 0):
        raise ValueError('Horizontal bias bound must be nonnegative and finite, or None')
    state, residual, jacobian, nr, nf = _observables(
        state, yr, vr, tr, pr, yf, vf, pf, vel, reference_time,
        correlation, carrier_hz, height_m)
    scaled = jacobian*STATE_SCALE
    u, singular, vh = np.linalg.svd(scaled, full_matrices=False)
    tolerance = max(scaled.shape)*np.finfo(float).eps*singular[0]
    rank = int(np.sum(singular > tolerance))
    dof = nr+nf-4
    cost = float(residual@residual)
    reduced = cost/dof if dof > 0 else None
    result = dict(valid=False, rank=rank, dof=dof, observation_count=nr+nf,
                  reduced_chi2=reduced, cost=cost, covariance_state=None,
                  covariance_en=None, formal_horizontal_radius95_m=None,
                  effective_radius95_m=None, accuracy_confirmable=False,
                  horizontal_bias_bound_m=horizontal_bias_bound_m,
                  correlation=float(correlation), uncertainty_scale=float(uncertainty_scale),
                  covariance_model='diagonal_wls_sandwich' if correlation else 'diagonal_wls',
                  status='rank_deficient' if rank < 4 else 'insufficient_degrees_of_freedom')
    if rank != 4 or dof <= 0:
        return result
    inflation = max(1., reduced)*uncertainty_scale**2
    # Influence maps diagonal-standardized noise into native state units.
    # This is the SVD pseudoinverse, with no normal-equation inversion.
    influence = (STATE_SCALE[:, None]*vh.T/singular)@u.T
    covariance = influence@influence.T
    if correlation:
        cross = influence[:, :nr]@influence[:, nr:].T
        covariance += correlation*(cross+cross.T)
    covariance = (covariance+covariance.T)*(.5*inflation)
    en_map = _enu_map(state, height_m)
    en = en_map@covariance[:2, :2]@en_map.T
    en = (en+en.T)*.5
    eigen = np.linalg.eigvalsh(en)
    if not np.isfinite(covariance).all() or not np.isfinite(eigen).all() or eigen[0] < 0:
        result['status'] = 'invalid_covariance'
        return result
    radius = float(np.sqrt(chi2.ppf(.95, 2)*eigen[-1]))
    effective = None if horizontal_bias_bound_m is None else radius+float(horizontal_bias_bound_m)
    result.update(valid=True, status='ok', covariance_state=covariance.tolist(),
                  covariance_en=en.tolist(), formal_horizontal_radius95_m=radius,
                  effective_radius95_m=effective,
                  accuracy_confirmable=horizontal_bias_bound_m is not None,
                  covariance_inflation=float(inflation))
    return result


def predictive_check(state, covariance_state, yr, vr, tr, pr, yf, vf, pf, vel,
                     reference_time, *, correlation=0., uncertainty_scale=1.,
                     alpha=.01, carrier_hz=FC, height_m=HEIGHT):
    """Test new, not-yet-fitted data using R_new + J_new P_previous J_new.T.

    P_previous already includes training-side inflation. Only the new R is
    multiplied by uncertainty_scale**2 here. The chi-square tail probability
    assumes the supplied noise model, local linearization, and independence
    between the previous fit and this new block. It is a diagnostic and is not
    an anytime-valid probability for a repeated stopping rule.
    """
    _options(correlation, uncertainty_scale, carrier_hz, height_m)
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('Alpha must be strictly between zero and one')
    result = dict(valid=False, passed=False, pvalue=None, nis=None, dof=0,
                  count=len(yr), observation_count=len(yr)+len(yf), alpha=float(alpha),
                  status='invalid_covariance')
    result['pass'] = False
    if len(yr) == 0 or len(yf) == 0:
        result['status'] = 'no_new_observations'
        return result
    state, residual, jacobian, nr, nf = _observables(
        state, yr, vr, tr, pr, yf, vf, pf, vel, reference_time,
        correlation, carrier_hz, height_m)
    covariance = np.asarray(covariance_state, dtype=float)
    if covariance.shape != (4, 4) or not np.isfinite(covariance).all():
        return result
    scaled_covariance = covariance/STATE_SCALE[:, None]/STATE_SCALE[None, :]
    if not np.allclose(scaled_covariance, scaled_covariance.T, rtol=1e-9, atol=1e-14):
        return result
    eigen, vectors = np.linalg.eigh((scaled_covariance+scaled_covariance.T)*.5)
    tolerance = 100*np.finfo(float).eps*max(float(np.max(np.abs(eigen))), np.finfo(float).tiny)
    if eigen[0] < -tolerance:
        return result
    root = STATE_SCALE[:, None]*vectors*np.sqrt(np.maximum(eigen, 0.))
    # First diagonal-whiten, then whiten each paired correlation block.
    residual = residual/uncertainty_scale
    jacobian = jacobian/uncertainty_scale
    if correlation:
        denominator = np.sqrt(1-correlation**2)
        residual[nr:] = (residual[nr:]-correlation*residual[:nr])/denominator
        jacobian[nr:] = (jacobian[nr:]-correlation*jacobian[:nr])/denominator
    u, singular, _ = np.linalg.svd(jacobian@root, full_matrices=False)
    projected = u.T@residual
    orthogonal = residual-u@projected
    # Equivalent to solving the full innovation covariance, using only four
    # low-rank columns. This avoids both N-by-N allocation and cancellation.
    nis = float(orthogonal@orthogonal+np.sum(projected**2/(1+singular**2)))
    dof = nr+nf
    pvalue = float(chi2.sf(nis, dof))
    passed = bool(np.isfinite(nis) and pvalue >= alpha)
    result.update(valid=np.isfinite(nis).item(), passed=passed, pvalue=pvalue,
                  nis=nis, dof=dof, status='ok' if passed else 'prediction_rejected')
    result['pass'] = passed
    return result
