"""Causal ground-track initialization and independent joint-WLS branches.

The first observed arc generates seeds once. Each branch fits the same growing
observation prefix. A residual gap is an engineering ambiguity gate, not a
confidence probability or a guarantee of geographic correctness.
"""
from time import perf_counter

import numpy as np

from common import C, FC, HEIGHT, point
from positioning_joint import solve_joint, predict_joint

INITIALIZATION_WINDOW_S = 10.0
CANDIDATE_COUNT = 6
AMBIGUITY_DISTANCE_M = 1000.0
AMBIGUITY_COST_GAP = 9.0
MINIMUM_VALID_FRAMES = 30
MINIMUM_AGREEING_CANDIDATES = 2
CONFIRMATION_EPOCHS = 3


def select_branch(fits, distance_m=AMBIGUITY_DISTANCE_M, cost_gap=AMBIGUITY_COST_GAP):
    """Select an interior, conditioned fit, or keep unresolved hypotheses.

Every item has branch_id, state (or None), and diagnostics. Failed fits remain
in the trace. A lower-cost rejected fit prevents locking to an inferior basin.
"""
    converged = [f for f in fits if f['state'] is not None and f['diagnostics'].get('status') == 'ok']
    eligible = [f for f in converged if not f['diagnostics'].get('boundary_hit', True)
                and not f['diagnostics'].get('ill_conditioned', True)]
    info = dict(eligible_candidate_count=len(eligible), converged_candidate_count=len(converged),
                ambiguous_branch_ids=[], supporting_branch_ids=[], selected_branch=None)
    if not eligible:
        return None, 'initialization_unresolved', info
    best = min(eligible, key=lambda f: (f['diagnostics']['cost'], f['branch_id']))
    best_cost = best['diagnostics']['cost']
    if min(f['diagnostics']['cost'] for f in converged) < best_cost-cost_gap:
        return None, 'initialization_unresolved', info
    position = point(*best['state'][:2], HEIGHT)
    ambiguous = [f['branch_id'] for f in converged if f['branch_id'] != best['branch_id']
                 and np.linalg.norm(point(*f['state'][:2], HEIGHT)-position) > distance_m
                 and f['diagnostics']['cost']-best_cost <= cost_gap]
    info['ambiguous_branch_ids'] = ambiguous
    if ambiguous:
        return None, 'initialization_ambiguous', info
    supporting = [f['branch_id'] for f in eligible
                  if np.linalg.norm(point(*f['state'][:2], HEIGHT)-position) <= distance_m
                  and f['diagnostics']['cost']-best_cost <= cost_gap]
    info['supporting_branch_ids'] = supporting
    if len(supporting) < MINIMUM_AGREEING_CANDIDATES:
        return None, 'initialization_unresolved', info
    info['selected_branch'] = best['branch_id']
    return best, 'ok', info


def solve_orbit_track(group, method, a, pr, pf, vf, schedule, reference_time,
                      *, initialization_window_s=INITIALIZATION_WINDOW_S,
                      candidate_count=CANDIDATE_COUNT,
                      joint_initialization_solver='profiled'):
    """Return epoch rows with private initialization traces for the runner.

No receiver truth, reference location, POD states, or future observation values
are passed to the initializer. The Doppler-only control is handled by the caller.
    """
    from orbit_initialization import generate_orbit_candidates
    if method != 'joint':
        raise ValueError('Orbit-delay initialization requires joint paired observations')
    if not np.isfinite(initialization_window_s) or initialization_window_s <= 0:
        raise ValueError('Initialization window must be positive')
    if not isinstance(candidate_count, int) or not 4 <= candidate_count <= 16:
        raise ValueError('Candidate count must be an integer from 4 to 16')
    if joint_initialization_solver not in ('profiled', '4d'):
        raise ValueError('Joint initialization solver must be profiled or 4d')
    if joint_initialization_solver == 'profiled':
        from positioning_profiled import solve_joint_profiled
        initialization_solver = solve_joint_profiled
    else:
        initialization_solver = solve_joint
    available = np.maximum(a['times'], a['range_times'])
    rows, branches, previous, selected_branch = [], None, None, None
    initial_count = None
    confirmation_count, confirmation_state, confirmation_observations = 0, None, 0
    for second in schedule:
        count = int(np.searchsorted(available, reference_time+second, side='right'))
        row = dict(group=group, method=method, elapsed_s=second, observation_count=count,
                   initialization_method='orbit_groundtrack', initialization_locked=previous is not None,
                   selected_branch=selected_branch,
                   joint_initialization_solver=joint_initialization_solver,
                   joint_tracking_solver='4d', epoch_solver_elapsed_s=0.)
        if count < MINIMUM_VALID_FRAMES:
            row['status'] = 'insufficient_observations'
            rows.append(row)
            continue
        if branches is None and available[count-1]-available[0] < initialization_window_s:
            row['status'] = 'waiting_initialization'
            rows.append(row)
            continue
        initial = None
        if branches is None:
            initial_count = max(MINIMUM_VALID_FRAMES, int(np.searchsorted(
                available[:count], available[0]+initialization_window_s, side='left'))+1)
            seeds, metadata = generate_orbit_candidates(
                a['pseudorange'][:initial_count], a['range_variance'][:initial_count],
                a['range_times'][:initial_count], pr[:initial_count],
                a['frequency'][:initial_count], a['frequency_variance'][:initial_count],
                pf[:initial_count], vf[:initial_count], reference_time,
                carrier_hz=FC, height_m=HEIGHT, candidate_count=candidate_count)
            branches = [np.asarray(seed, dtype=float) for seed in seeds]
            initial = dict(observation_count=initial_count, first_available_s=float(available[0]),
                           last_available_s=float(available[initial_count-1]),
                           seeds=[seed.tolist() for seed in branches], geometry=metadata)
        yr, vr, tr = a['pseudorange'][:count], a['range_variance'][:count], a['range_times'][:count]
        yf, variance = a['frequency'][:count], a['frequency_variance'][:count]

        active_solver = initialization_solver if previous is None else solve_joint
        solver_name = joint_initialization_solver if previous is None else '4d'
        row['solver'] = solver_name

        def fit(start, branch_id):
            started = perf_counter()
            try:
                state, diagnostics = active_solver(yr, vr, tr, pr[:count], yf, variance, pf[:count],
                    vf[:count], reference_time, start, regrid=False, carrier_hz=FC, height_m=HEIGHT)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                state, diagnostics = None, dict(status='solver_failed', message=str(exc))
            diagnostics = dict(diagnostics)
            diagnostics.update(solver=solver_name, solver_elapsed_s=perf_counter()-started)
            row['epoch_solver_elapsed_s'] += diagnostics['solver_elapsed_s']
            return dict(branch_id=branch_id, start=np.asarray(start).tolist(),
                        state=None if state is None else np.asarray(state).tolist(), diagnostics=diagnostics)

        if previous is None:
            fits = [fit(start, index) for index, start in enumerate(branches)]
            for item in fits:
                if item['state'] is not None:
                    branches[item['branch_id']] = np.asarray(item['state'])
            selected, status, selection = select_branch(fits)
            if selected is not None:
                proposed = np.asarray(selected['state'])
                stable = (confirmation_state is not None and
                    np.linalg.norm(point(*proposed[:2], HEIGHT)-point(*confirmation_state[:2], HEIGHT))
                    <= AMBIGUITY_DISTANCE_M)
                if count > confirmation_observations:
                    confirmation_count = confirmation_count+1 if stable else 1
                    confirmation_state, confirmation_observations = proposed, count
                if confirmation_count < CONFIRMATION_EPOCHS:
                    selection['provisional_branch'] = selected['branch_id']
                    selection['selected_branch'] = None
                    selected, status = None, 'initialization_confirming'
            else:
                confirmation_count, confirmation_state, confirmation_observations = 0, None, 0
            selection['confirmation_count'] = confirmation_count
            row.update(selection)
            row['_initialization_trace'] = dict(group=group, elapsed_s=second,
                observation_count=count, initial=initial, candidates=fits, solver=solver_name,
                selection=dict(status=status, **selection))
        else:
            selected = fit(previous, selected_branch)
            d = selected['diagnostics']
            status = 'ok' if (selected['state'] is not None and d.get('status') == 'ok'
                              and not d.get('boundary_hit', True)
                              and not d.get('ill_conditioned', True)) else 'solver_failed'
            if status != 'ok':
                row['_initialization_trace'] = dict(group=group, elapsed_s=second,
                    observation_count=count, initial=None, candidates=[selected], solver=solver_name,
                    selection=dict(status=status, selected_branch=selected_branch))
                selected = None
        row.update(status=status, initialization_observation_count=initial_count,
                   initialization_branch_count=len(branches))
        if selected is not None:
            state = np.asarray(selected['state'])
            previous, selected_branch = state, selected['branch_id']
            # Per-attempt states and other structured diagnostics stay in the
            # trace; the epoch CSV contains only compact scalar measurements.
            row.update({key: value for key, value in selected['diagnostics'].items()
                        if value is None or np.isscalar(value)})
            row.update(initialization_locked=True, selected_branch=selected_branch,
                longitude_deg=float(state[0]), latitude_deg=float(state[1]),
                clock_bias_m=float(state[2]), clock_drift_mps=float(state[3]),
                clock_bias_s=float(state[2]/C), clock_drift_s_per_s=float(state[3]/C),
                frequency_bias_hz=float(-FC/C*state[3]),
                latest_observation_elapsed_s=float(available[count-1]-reference_time))
            r, f, _, _ = predict_joint(state, tr, pr[:count], pf[:count], vf[:count], reference_time)
            row.update(range_rms_m=float(np.sqrt(np.mean((r-yr)**2))),
                       frequency_rms_hz=float(np.sqrt(np.mean((f-yf)**2))))
        rows.append(row)
        if second % 60 == 0 or second == schedule[-1]:
            print('ORBIT POSITION', group, second, status, selected_branch, flush=True)
    return rows
