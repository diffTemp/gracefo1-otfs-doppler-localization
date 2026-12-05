"""Causal early multi-start positioning with explicitly conditional precision.

All starts fit the same growing prefix. An epoch is first predicted with the
previous selected fit, then included in a new fit. Formal local uncertainty is
not a bound on TLE bias: confirmed accuracy requires a declared bias bound.
"""
from time import perf_counter

import numpy as np

from common import C, FC, HEIGHT, point
from orbit_initialization import generate_orbit_candidates
from positioning_orbit import select_branch, AMBIGUITY_DISTANCE_M
from positioning_profiled import solve_joint_profiled
from positioning_confidence import confidence_metrics, predictive_check


_ERRORS = (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError)


def target_suffix(target):
    return format(float(target), 'g').replace('.', '_')


def solve_adaptive_track(group, method, a, pr, pf, vf, schedule, reference_time,
                         *, initialization_window_s=3., minimum_valid_frames=12,
                         candidate_count=6, targets_m=(1000., 500., 100.),
                         correlation=0., uncertainty_scale=1.,
                         horizontal_bias_bound_m=None):
    """Return every epoch, including provisional positions and rejected gates.

The six branches remain independent throughout this diagnostic, so changing a
precision target cannot change the estimated trajectory. No truth, future
observations, or alternative ephemerides enter any decision. A target flag is
current availability, not a permanent latch; failures revoke it.
    """
    targets = tuple(float(t) for t in targets_m)
    if method != 'joint':
        raise ValueError('Adaptive tracking requires paired joint observations')
    if not np.isfinite(initialization_window_s) or initialization_window_s <= 0:
        raise ValueError('Initialization window must be positive')
    if (isinstance(minimum_valid_frames, bool)
            or not isinstance(minimum_valid_frames, (int, np.integer))
            or minimum_valid_frames < 4):
        raise ValueError('minimum_valid_frames must be an integer of at least four')
    if (isinstance(candidate_count, bool)
            or not isinstance(candidate_count, (int, np.integer))
            or not 4 <= candidate_count <= 16):
        raise ValueError('candidate_count must be an integer from four to sixteen')
    if (not targets or not all(np.isfinite(t) and t > 0 for t in targets)
            or len(set(map(target_suffix, targets))) != len(targets)):
        raise ValueError('Precision targets must be distinct positive finite values')
    if not np.isfinite(correlation) or abs(correlation) >= 1:
        raise ValueError('Correlation must be strictly between minus and plus one')
    if not np.isfinite(uncertainty_scale) or uncertainty_scale < 1:
        raise ValueError('Uncertainty scale cannot reduce the declared noise')
    if (horizontal_bias_bound_m is not None
            and (not np.isfinite(horizontal_bias_bound_m) or horizontal_bias_bound_m < 0)):
        raise ValueError('Declared horizontal bias bound must be nonnegative')
    available = np.maximum(a['times'], a['range_times'])
    if not np.isfinite(available).all() or np.any(np.diff(available) < 0):
        raise ValueError('Paired observations must be sorted by availability')
    schedule = list(schedule)
    if (not np.isfinite(reference_time) or not np.isfinite(schedule).all()
            or np.any(np.diff(schedule) < 0)):
        raise ValueError('Schedule must be finite and nondecreasing')
    for key in ('pseudorange', 'range_variance', 'range_times', 'frequency',
                'frequency_variance', 'times'):
        if np.asarray(a[key]).shape != available.shape:
            raise ValueError('Every observation array must have matching length')
    if any(np.asarray(p).shape != (len(available), 3) for p in (pr, pf, vf)):
        raise ValueError('Every ephemeris array must match the paired observations')

    def arrays(begin, end):
        return (a['pseudorange'][begin:end], a['range_variance'][begin:end],
                a['range_times'][begin:end], pr[begin:end],
                a['frequency'][begin:end], a['frequency_variance'][begin:end],
                pf[begin:end], vf[begin:end])

    rows, branches, initial_count, predictor = [], None, None, None
    for second in schedule:
        count = int(np.searchsorted(available, reference_time+second, side='right'))
        row = dict(group=group, method=method, elapsed_s=second, observation_count=count,
                   initialization_method='adaptive_orbit_groundtrack',
                   initialization_locked=False, selected_branch=None,
                   solver='profiled', joint_initialization_solver='profiled',
                   joint_tracking_solver='profiled', epoch_solver_elapsed_s=0.,
                   prediction_passed=False, prediction_pvalue=None, prediction_new_count=0,
                   same_prediction_cluster=False, formal_horizontal_radius95_m=None,
                   effective_radius95_m=None,
                   horizontal_bias_bound_m=horizontal_bias_bound_m,
                   accuracy_confirmable=horizontal_bias_bound_m is not None)
        for target in targets:
            row['model_pass_'+target_suffix(target)] = False
            row['confirmed_'+target_suffix(target)] = False
        if count < minimum_valid_frames:
            row['status'] = 'insufficient_observations'
            rows.append(row)
            continue
        if branches is None and available[count-1]-available[0] < initialization_window_s:
            row['status'] = 'waiting_initialization'
            rows.append(row)
            continue
        initial = None
        if branches is None:
            initial_count = max(minimum_valid_frames, int(np.searchsorted(
                available[:count], available[0]+initialization_window_s, side='left'))+1)
            try:
                seeds, metadata = generate_orbit_candidates(*arrays(0, initial_count),
                    reference_time, carrier_hz=FC, height_m=HEIGHT,
                    candidate_count=candidate_count)
            except _ERRORS as exc:
                row.update(status='initialization_unresolved', initialization_error=str(exc))
                rows.append(row)
                continue
            branches = [np.asarray(seed, dtype=float).copy() for seed in seeds]
            if len(branches) != candidate_count or any(s.shape != (4,) for s in branches):
                raise ValueError('Initializer returned an unexpected set of states')
            initial = dict(observation_count=initial_count,
                           first_available_s=float(available[0]),
                           last_available_s=float(available[initial_count-1]),
                           seeds=[s.tolist() for s in branches], geometry=metadata)

        # This call precedes all fitting with the current observation prefix.
        prediction = dict(passed=False, reason='no_previous_predictor',
                          new_start_index=None, new_end_index=count, count=0)
        if predictor is not None:
            begin = predictor['count']
            prediction.update(new_start_index=begin, previous_fit_count=begin,
                              previous_state=predictor['state'].tolist(),
                              previous_supporting_branch_ids=predictor['supporting'],
                              count=count-begin)
            if count > begin:
                try:
                    prediction.update(predictive_check(predictor['state'], predictor['covariance'],
                        *arrays(begin, count), reference_time, correlation=correlation,
                        uncertainty_scale=uncertainty_scale, carrier_hz=FC, height_m=HEIGHT))
                    prediction['reason'] = 'new_frame_prediction'
                except _ERRORS as exc:
                    prediction.update(passed=False, reason='prediction_failed', error=str(exc))
            else:
                prediction['reason'] = 'no_new_observations'
        row.update(prediction_pvalue=prediction.get('pvalue'),
                   prediction_new_count=int(prediction['count']))

        fits = []
        for branch_id, start in enumerate(branches):
            started = perf_counter()
            try:
                state, diagnostics = solve_joint_profiled(*arrays(0, count), reference_time,
                    start.copy(), regrid=False, carrier_hz=FC, height_m=HEIGHT)
            except _ERRORS as exc:
                state, diagnostics = None, dict(status='solver_failed', message=str(exc))
            diagnostics = dict(diagnostics)
            if (state is not None and (diagnostics.get('status') != 'ok'
                    or np.asarray(state).shape != (4,) or not np.isfinite(state).all())):
                state = None
                diagnostics['status'] = 'solver_failed'
            diagnostics.update(solver='profiled', solver_elapsed_s=perf_counter()-started)
            row['epoch_solver_elapsed_s'] += diagnostics['solver_elapsed_s']
            fits.append(dict(branch_id=branch_id, start=start.tolist(),
                             state=None if state is None else np.asarray(state).tolist(),
                             diagnostics=diagnostics))
            if state is not None:
                branches[branch_id] = np.asarray(state).copy()
        selected, status, selection = select_branch(fits)
        row.update(selection, initialization_observation_count=initial_count,
                   initialization_branch_count=len(branches))
        confidence = None
        next_predictor = None
        if selected is not None:
            state = np.asarray(selected['state'])
            try:
                confidence = confidence_metrics(state, *arrays(0, count), reference_time,
                    correlation=correlation, uncertainty_scale=uncertainty_scale,
                    horizontal_bias_bound_m=horizontal_bias_bound_m,
                    carrier_hz=FC, height_m=HEIGHT)
            except _ERRORS as exc:
                confidence = dict(valid=False, error=str(exc))
            row.update({k: v for k, v in selected['diagnostics'].items()
                        if v is None or np.isscalar(v)})
            # The confidence helper counts scalar observables (range+frequency),
            # whereas the track counts paired frames. Preserve both meanings,
            # as well as the original solver cost and public epoch status.
            for key, value in confidence.items():
                if value is None or np.isscalar(value):
                    name = ('confidence_'+key if key in
                            ('status', 'valid', 'cost', 'observation_count') else key)
                    row[name] = value
            row.update(longitude_deg=float(state[0]), latitude_deg=float(state[1]),
                clock_bias_m=float(state[2]), clock_drift_mps=float(state[3]),
                clock_bias_s=float(state[2]/C), clock_drift_s_per_s=float(state[3]/C),
                frequency_bias_hz=float(-FC/C*state[3]),
                latest_observation_elapsed_s=float(available[count-1]-reference_time))
            valid = bool(confidence.get('valid', False))
            radius = confidence.get('formal_horizontal_radius95_m')
            if valid and predictor is not None and radius is not None:
                separation = float(np.linalg.norm(point(*state[:2], HEIGHT)
                    -point(*predictor['state'][:2], HEIGHT)))
                limit = max(AMBIGUITY_DISTANCE_M, radius+predictor['radius'])
                # Matching the surviving branches prevents a new isolated basin
                # from inheriting validation from a different old candidate.
                matching = bool(set(selection['supporting_branch_ids'])
                                & set(predictor['supporting']))
                same_cluster = matching and separation <= limit
                prediction.update(position_separation_m=separation,
                                  cluster_distance_limit_m=float(limit),
                                  same_cluster=bool(same_cluster))
                row['same_prediction_cluster'] = bool(same_cluster)
            verified = (valid and bool(prediction.get('passed', False))
                        and row['same_prediction_cluster'] and count > prediction['new_start_index'])
            row['prediction_passed'] = bool(verified)
            effective = confidence.get('effective_radius95_m')
            for target in targets:
                row['model_pass_'+target_suffix(target)] = bool(
                    verified and radius is not None and radius <= target)
                row['confirmed_'+target_suffix(target)] = bool(
                    verified and horizontal_bias_bound_m is not None
                    and effective is not None and effective <= target)
            confirmed = any(row['confirmed_'+target_suffix(t)] for t in targets)
            row.update(status='ok' if confirmed else 'provisional',
                       initialization_locked=confirmed,
                       selected_branch=selected['branch_id'])
            if valid and radius is not None and np.isfinite(radius):
                next_predictor = dict(state=state.copy(), count=count,
                    covariance=confidence['covariance_state'], radius=float(radius),
                    supporting=list(selection['supporting_branch_ids']))
        else:
            row['status'] = status
        row['_initialization_trace'] = dict(group=group, elapsed_s=second,
            observation_count=count, initial=initial, candidates=fits, solver='profiled',
            prediction=prediction, confidence=confidence,
            selection=dict(selection, status=row['status'],
                           prediction_passed=row['prediction_passed']))
        predictor = next_predictor
        rows.append(row)
    return rows
