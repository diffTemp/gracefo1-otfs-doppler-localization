"""Observation-ranked initial states in coordinates of a satellite ground track.

Only the supplied observation prefix and its ephemeris states are used. A
ground-track projection defines the sampling geometry; it is not itself an
estimate of the receiver. At every trial location both clock parameters are
fitted before comparing pseudorange and Doppler residuals. Thus a pseudorange
is never assumed to be a clock-free geometric range.
"""
import numpy as np

from common import C, FC, HEIGHT
from positioning_joint import (
    FREQUENCY_BIAS_BOUND_HZ, RANGE_BIAS_BOUND_M, _profile_clock,
    _validate_inputs, parameter_bounds, predict_joint,
)

SAMPLING_STEP_M = 25_000.0
MIN_SEPARATION_M = 40_000.0
DEFAULT_CANDIDATE_COUNT = 6


def ground_projection(positions):
    """WGS84 geodetic longitude/latitude of ECEF positions, in degrees.

    Bowring's ellipsoid conversion is sufficiently accurate for constructing
    seeds. All candidate residuals use the exact existing WGS84 forward model.
    """
    p = np.asarray(positions, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('Satellite positions must be a finite N by 3 array')
    radial = np.linalg.norm(p, axis=1)
    if np.any(radial < 6_300_000.):
        raise ValueError('Satellite position is not outside the terrestrial interior')
    a = 6378137.0
    b = a*(1-1/298.257223563)
    e2 = 1-b*b/(a*a)
    ep2 = a*a/(b*b)-1
    planar = np.hypot(p[:, 0], p[:, 1])
    theta = np.arctan2(p[:, 2]*a, planar*b)
    lat = np.arctan2(p[:, 2]+ep2*b*np.sin(theta)**3,
                     planar-e2*a*np.cos(theta)**3)
    return np.rad2deg(np.column_stack((np.arctan2(p[:, 1], p[:, 0]), lat)))


def _track_coordinates(p_range, p_freq, v_freq):
    projections = ground_projection(p_freq)
    middle = len(projections)//2
    origin = projections[middle]
    latitude = np.deg2rad(origin[1])
    e2 = (1/298.257223563)*(2-1/298.257223563)
    denominator = 1-e2*np.sin(latitude)**2
    scale = np.deg2rad(1.)*np.array([
        6378137./np.sqrt(denominator)*np.cos(latitude),
        6378137.*(1-e2)/denominator**1.5])
    if scale[0] < 1.:
        raise ValueError('Ground-track chart is singular at the geographic pole')

    def east_north(ll):
        difference = np.asarray(ll)-origin
        difference[..., 0] = (difference[..., 0]+180.) % 360.-180.
        return difference*scale

    direction = east_north(projections[-1])-east_north(projections[0])
    direction_source = 'first_to_last_ground_projection'
    if np.linalg.norm(direction) < 1.:
        projected_velocity = ground_projection(np.stack((
            p_freq[middle]-.5*v_freq[middle], p_freq[middle]+.5*v_freq[middle])))
        direction = np.diff(east_north(projected_velocity), axis=0)[0]
        direction_source = 'projected_ephemeris_velocity'
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        raise ValueError('Ephemeris does not define a moving ground track')
    along = direction/norm
    cross = np.array([-along[1], along[0]])
    basis = np.column_stack((along, cross))

    def to_track(ll):
        return east_north(ll)@basis

    def to_ll(ac):
        return np.asarray(ac)@basis.T/scale+origin

    return to_track, to_ll, dict(
        origin_lon_lat_deg=origin.tolist(), along_unit_east_north=along.tolist(),
        cross_unit_east_north=cross.tolist(), direction_source=direction_source,
        frequency_ground_projection_lon_lat_deg=projections.tolist(),
        range_ground_projection_lon_lat_deg=ground_projection(p_range).tolist(),
        chart='local WGS84 tangent coordinates; exact WGS84 measurement scoring')


def generate_orbit_candidates(y_range, var_range, range_times, p_range,
                              y_freq, var_freq, p_freq, v_freq, reference_time,
                              *, carrier_hz=FC, height_m=HEIGHT,
                              candidate_count=DEFAULT_CANDIDATE_COUNT,
                              range_bias_bound_m=RANGE_BIAS_BOUND_M,
                              frequency_bias_bound_hz=FREQUENCY_BIAS_BOUND_HZ):
    """Return spatially distinct [lon, lat, clock bias, drift] initial states.

    The caller supplies only the initial observation segment. Six starts are
    used by default: the best score, the best separated samples on either side
    of the projected track when those sides intersect the declared region, a
    boundary sample, and the remaining best separated samples. A candidate is
    an initial hypothesis, not a claim that its branch is correctly localized.
    """
    yr, vr, tr, pr, yf, vf, pf, vel = _validate_inputs(
        y_range, var_range, range_times, p_range,
        y_freq, var_freq, p_freq, v_freq, reference_time)
    if not np.isfinite(height_m):
        raise ValueError('Fixed receiver height must be finite')
    if (isinstance(candidate_count, bool) or not isinstance(candidate_count, (int, np.integer))
            or candidate_count < 4 or candidate_count > 16):
        raise ValueError('candidate_count must be an integer from 4 to 16')
    if len(tr) > 1 and np.any(np.diff(tr) <= 0):
        raise ValueError('Initial range observation times must be strictly increasing')
    low, high = parameter_bounds(carrier_hz, range_bias_bound_m, frequency_bias_bound_hz)
    to_track, to_ll, track = _track_coordinates(pr, pf, vel)
    corners = np.array([[low[0], low[1]], [high[0], low[1]],
                        [high[0], high[1]], [low[0], high[1]]])
    extent = to_track(corners)
    minimum, maximum = extent.min(axis=0), extent.max(axis=0)
    along_values, cross_values = [np.unique(np.r_[
        np.arange(np.floor(lo/SAMPLING_STEP_M), np.ceil(hi/SAMPLING_STEP_M)+1)*SAMPLING_STEP_M,
        lo, hi, np.clip(0., lo, hi)]) for lo, hi in zip(minimum, maximum)]
    a, c = np.meshgrid(along_values, cross_values, indexing='ij')
    samples = {}

    def add(ll, source):
        ll = np.asarray(ll, dtype=float)
        if np.any(ll < low[:2]-1e-9) or np.any(ll > high[:2]+1e-9):
            return
        ll = np.clip(ll, low[:2], high[:2])
        key = tuple(np.round(ll, 10))
        if key not in samples:
            ac = to_track(ll)
            boundary = bool(np.any(np.minimum(ll-low[:2], high[:2]-ll) < 1e-8))
            samples[key] = dict(ll=ll, ac=ac, source=source, boundary=boundary)

    for ll in to_ll(np.column_stack((a.ravel(), c.ravel()))):
        add(ll, 'ground_track_lattice')
    for ll in np.vstack((track['frequency_ground_projection_lon_lat_deg'],
                         track['range_ground_projection_lon_lat_deg'])):
        add(ll, 'satellite_ground_projection')
    for i in range(4):
        begin, end = corners[i], corners[(i+1) % 4]
        n = int(np.ceil(np.linalg.norm(to_track(end)-to_track(begin))/SAMPLING_STEP_M))+1
        for ll in np.linspace(begin, end, n):
            add(ll, 'region_boundary')

    dt, wr, wf = tr-reference_time, 1/vr, 1/vf

    def score_pending():
        for trial in samples.values():
            if 'cost' in trial:
                continue
            lon, lat = trial['ll']
            r, f, _, _ = predict_joint([lon, lat, 0., 0.], tr, pr, pf, vel,
                                      reference_time, carrier_hz=carrier_hz, height_m=height_m)
            cost, bias, drift = _profile_clock(yr-r, yf-f, dt, wr, wf,
                                               carrier_hz/C, high[2], high[3])
            trial.update(cost=cost, state=np.array([lon, lat, bias, drift]))

    score_pending()
    # Refine separate low-residual regions without running the position solver.
    coarse = sorted(samples.values(), key=lambda item: item['cost'])
    centres = []
    for trial in coarse:
        if all(np.linalg.norm(trial['ac']-other['ac']) >= MIN_SEPARATION_M for other in centres):
            centres.append(trial)
        if len(centres) == 12:
            break
    for centre in centres:
        for da in (-SAMPLING_STEP_M/2, -SAMPLING_STEP_M/4, 0., SAMPLING_STEP_M/4, SAMPLING_STEP_M/2):
            for dc in (-SAMPLING_STEP_M/2, -SAMPLING_STEP_M/4, 0., SAMPLING_STEP_M/4, SAMPLING_STEP_M/2):
                add(to_ll(centre['ac']+[da, dc]), 'observation_selected_track_refinement')
    score_pending()
    ranked = sorted(samples.values(), key=lambda item: item['cost'])
    selected = []

    def pick(predicate, reason):
        for trial in ranked:
            if (predicate(trial) and all(np.linalg.norm(trial['ac']-other['ac']) >= MIN_SEPARATION_M
                                         for other in selected)):
                selected.append(dict(trial, selection_reason=reason))
                return True
        return False

    pick(lambda _: True, 'minimum_profiled_observation_residual')
    for sign in (-1, 1):
        if not any(sign*t['ac'][1] > 1. for t in selected):
            pick(lambda t, sign=sign: sign*t['ac'][1] > 1., f'ground_track_side_{sign:+d}')
    if not any(t['boundary'] for t in selected):
        pick(lambda t: t['boundary'], 'region_boundary')
    while len(selected) < candidate_count:
        if not pick(lambda _: True, 'minimum_residual_with_spatial_separation'):
            raise RuntimeError('Declared region cannot supply distinct orbit-based initial states')

    states = [t['state'].copy() for t in selected]
    diagnostics = dict(
        method='ground_track_observation_profile_v1', candidate_count=len(states),
        range_observation_count=len(yr), frequency_observation_count=len(yf),
        first_range_time_s=float(tr[0]), last_range_time_s=float(tr[-1]),
        sampling_step_m=SAMPLING_STEP_M, minimum_separation_m=MIN_SEPARATION_M,
        scored_location_count=len(samples), ground_track=track,
        longitude_bounds_deg=[float(low[0]), float(high[0])],
        latitude_bounds_deg=[float(low[1]), float(high[1])],
        clock_bias_bound_m=float(high[2]), clock_drift_bound_mps=float(high[3]),
        pseudorange_is_clock_free=False,
        candidates=[dict(candidate_id=i, state=t['state'].tolist(),
                         initial_cost=float(t['cost']), along_track_m=float(t['ac'][0]),
                         cross_track_m=float(t['ac'][1]), boundary=bool(t['boundary']),
                         source=t['source'], selection_reason=t['selection_reason'])
                    for i, t in enumerate(selected)])
    return states, diagnostics
