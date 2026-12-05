"""Independent audit of causal orbit seeds and recorded multi-branch decisions.

The outer epoch verifier checks all positions, measurements and file hashes.
This audit additionally reconstructs the initialization prefix and branch state
chain, recalculates each fit's residual/geometry, and independently applies the
declared selection gate. It never uses receiver truth to select a branch.
"""
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from common import ROOT, FC, HEIGHT, digest, point
from positioning_joint import predict_joint, parameter_bounds, STATE_SCALE


def _arrays(observations, group):
    selected = sorted((r for r in observations if r['group'] == group
                       and r['status'] == 'ok' and r.get('timing_status') == 'ok'),
                      key=lambda row: float(row['time_s']))
    keys = dict(times='time_s', range_times='range_time_s', frequency='observed_hz',
                frequency_variance='variance_hz2', pseudorange='pseudorange_m',
                range_variance='variance_m2')
    a = {name: np.array([float(row[key]) for row in selected]) for name, key in keys.items()}
    a['available'] = np.maximum(a['times'], a['range_times'])
    return a


def _metrics(state, a, pr, pf, vel, reference, count):
    r, f, jr, jf = predict_joint(state, a['range_times'][:count], pr[:count],
                                pf[:count], vel[:count], reference)
    vr, vf = a['range_variance'][:count], a['frequency_variance'][:count]
    range_residual = (r-a['pseudorange'][:count])/np.sqrt(vr)
    frequency_residual = (f-a['frequency'][:count])/np.sqrt(vf)
    cost = float(np.dot(range_residual, range_residual)+np.dot(frequency_residual, frequency_residual))
    scaled_jacobian = np.vstack((jr/np.sqrt(vr)[:, None], jf/np.sqrt(vf)[:, None]))*STATE_SCALE
    singular = np.linalg.svd(scaled_jacobian, compute_uv=False)
    condition = min(float(singular[0])/max(float(singular[-1]), np.finfo(float).tiny),
                    np.finfo(float).max)
    low, high = parameter_bounds()
    margin = np.minimum(state-low, high-state)/(high-low)
    return dict(cost=cost, condition_number=condition, boundary_hit=bool(np.any(margin < 1e-6)),
                ill_conditioned=condition > 1e8)


def _selection(candidates, distance, gap, minimum_agreeing):
    converged = [item for item in candidates if item['state'] is not None]
    eligible = [item for item in converged
                if not item['metrics']['boundary_hit'] and not item['metrics']['ill_conditioned']]
    result = dict(eligible_candidate_count=len(eligible), converged_candidate_count=len(converged),
                  ambiguous_branch_ids=[], supporting_branch_ids=[], selected_branch=None)
    if not eligible:
        return None, dict(status='initialization_unresolved', **result)
    best = min(eligible, key=lambda item: (item['metrics']['cost'], item['branch_id']))
    best_cost = best['metrics']['cost']
    if min(item['metrics']['cost'] for item in converged) < best_cost-gap:
        return None, dict(status='initialization_unresolved', **result)
    xyz = point(*best['state'][:2], HEIGHT)
    result['ambiguous_branch_ids'] = [item['branch_id'] for item in converged
        if item['branch_id'] != best['branch_id']
        and np.linalg.norm(point(*item['state'][:2], HEIGHT)-xyz) > distance
        and item['metrics']['cost']-best_cost <= gap]
    if result['ambiguous_branch_ids']:
        return None, dict(status='initialization_ambiguous', **result)
    result['supporting_branch_ids'] = [item['branch_id'] for item in eligible
        if np.linalg.norm(point(*item['state'][:2], HEIGHT)-xyz) <= distance
        and item['metrics']['cost']-best_cost <= gap]
    if len(result['supporting_branch_ids']) < minimum_agreeing:
        return None, dict(status='initialization_unresolved', **result)
    result['selected_branch'] = best['branch_id']
    return best, dict(status='ok', **result)


def audit_initialization(input_dir, out, manifest, positions, observations, meta):
    """Return checks/warnings/group summaries; raise on any inconsistency."""
    from orbit_initialization import generate_orbit_candidates

    out = Path(out)
    trace_path = out/'initialization_diagnostics.json'
    recorded = json.loads(trace_path.read_text(encoding='utf-8'))
    params = recorded['parameters']
    window, number = float(params['window_s']), int(params['candidate_count'])
    distance, gap = float(params['ambiguity_distance_m']), float(params['ambiguity_cost_gap'])
    minimum_agreeing, confirmation_epochs = int(params['minimum_agreeing_candidates']), int(params['confirmation_epochs'])
    checks, warnings, groups = [], [], {}

    def check(label, condition):
        if not condition:
            raise AssertionError('Orbit initialization: '+label)
        checks.append('Orbit initialization: '+label)

    check('finite valid selection controls', np.isfinite([window, distance, gap]).all()
          and window > 0 and 4 <= number <= 16 and distance > 0 and gap >= 0
          and 2 <= minimum_agreeing <= number and confirmation_epochs >= 3)
    check('diagnostics checksum', manifest['outputs'].get(trace_path.name) == digest(trace_path))
    traces = recorded['traces']
    trace_keys = [(trace['group'], int(trace['elapsed_s'])) for trace in traces]
    check('unique trace identities', len(set(trace_keys)) == len(trace_keys))
    check('declared trace groups', all(g in manifest['groups'] for g, _ in trace_keys))
    reference = float(meta['start_s'])
    low, high = parameter_bounds()

    with np.load(ROOT/'data/tle_age_comparison/orbits.npz', allow_pickle=False) as archive:
        for group in manifest['groups']:
            a = _arrays(observations, group)
            available = a['available']
            spline = CubicHermiteSpline(archive[group+'_t'], archive[group+'_p'], archive[group+'_v'],
                                       extrapolate=False)
            pr, pf, vel = spline(a['range_times']), spline(a['times']), spline(a['times'], 1)
            rows = sorted((row for row in positions if row['group'] == group and row['method'] == 'joint'),
                          key=lambda row: int(row['elapsed_s']))
            by_time = {int(trace['elapsed_s']): trace for trace in traces if trace['group'] == group}
            check(group+' trace epochs are scheduled', set(by_time).issubset({int(row['elapsed_s']) for row in rows}))
            branches, locked_state, locked_branch, prefix_count = None, None, None, None
            used_traces, first_attempt, lock_epoch, ambiguous_epochs = set(), None, None, 0
            confirmation_count, confirmation_state, confirmation_observations = 0, None, 0
            for row in rows:
                second = int(row['elapsed_s'])
                count = int(np.searchsorted(available, reference+second, side='right'))
                label = f'{group}/{second}'
                check(label+' paired prefix count', int(row['observation_count']) == count)
                trace = by_time.get(second)
                if count < 30:
                    check(label+' minimum frame gate', row['status'] == 'insufficient_observations' and trace is None)
                    continue
                if branches is None and available[count-1]-available[0] < window:
                    check(label+' initial arc accumulation gate', row['status'] == 'waiting_initialization' and trace is None)
                    continue
                if locked_state is not None and row['status'] == 'ok':
                    check(label+' successful locked epoch needs no new seeds', trace is None)
                    check(label+' selected branch persists', int(row['selected_branch']) == locked_branch)
                    locked_state = np.array([float(row[key]) for key in
                        ('longitude_deg', 'latitude_deg', 'clock_bias_m', 'clock_drift_mps')])
                    continue
                check(label+' branch trace exists', trace is not None)
                used_traces.add(second)
                check(label+' trace prefix count', trace['observation_count'] == count)
                initial = trace['initial']
                if branches is None:
                    first_attempt = int(row['epoch_index'])
                    expected_prefix = max(30, int(np.searchsorted(available[:count], available[0]+window, side='left'))+1)
                    check(label+' initial prefix within cutoff', initial is not None
                          and initial['observation_count'] == expected_prefix <= count
                          and available[expected_prefix-1] <= reference+second
                          and available[expected_prefix-1]-available[0] >= window)
                    check(label+' initial prefix timestamps',
                          abs(initial['first_available_s']-available[0]) < 1e-8
                          and abs(initial['last_available_s']-available[expected_prefix-1]) < 1e-8)
                    prefix_count = expected_prefix
                    seeds = np.asarray(initial['seeds'], dtype=float)
                    check(label+' bounded finite seed states', seeds.shape == (number, 4)
                          and np.isfinite(seeds).all() and np.all(seeds >= low) and np.all(seeds <= high))
                    # Replay with the recorded causal prefix, never the entire observation series.
                    replay, _ = generate_orbit_candidates(a['pseudorange'][:prefix_count], a['range_variance'][:prefix_count],
                        a['range_times'][:prefix_count], pr[:prefix_count], a['frequency'][:prefix_count],
                        a['frequency_variance'][:prefix_count], pf[:prefix_count], vel[:prefix_count], reference,
                        carrier_hz=FC, height_m=HEIGHT, candidate_count=number)
                    check(label+' seed replay from initial measurements only',
                          np.allclose(seeds, replay, rtol=1e-10, atol=1e-5))
                    branches = [state.copy() for state in seeds]
                else:
                    check(label+' seeds generated only once', initial is None)
                check(label+' immutable initial prefix count', int(row['initialization_observation_count']) == prefix_count)
                fits = trace['candidates']
                expected_ids = list(range(number)) if locked_state is None else [locked_branch]
                check(label+' branch identities', [item['branch_id'] for item in fits] == expected_ids)
                audited = []
                for item in fits:
                    branch_id = item['branch_id']
                    start = np.asarray(item['start'], dtype=float)
                    expected_start = branches[branch_id] if locked_state is None else locked_state
                    check(label+f'/branch{branch_id} previous successful state',
                          np.allclose(start, expected_start, rtol=0, atol=1e-9))
                    state, diagnostics = item['state'], item['diagnostics']
                    if state is None:
                        check(label+f'/branch{branch_id} explicit fit failure', diagnostics.get('status') == 'solver_failed')
                        audited.append(dict(branch_id=branch_id, state=None, metrics=None))
                        continue
                    state = np.asarray(state, dtype=float)
                    check(label+f'/branch{branch_id} finite bounded converged fit', diagnostics.get('status') == 'ok'
                          and state.shape == (4,) and np.isfinite(state).all()
                          and np.all(state >= low) and np.all(state <= high))
                    metrics = _metrics(state, a, pr, pf, vel, reference, count)
                    check(label+f'/branch{branch_id} independently computed weighted cost',
                          np.isclose(metrics['cost'], diagnostics['cost'], rtol=1e-8, atol=1e-6))
                    check(label+f'/branch{branch_id} geometry diagnostics',
                          metrics['boundary_hit'] == diagnostics['boundary_hit']
                          and metrics['ill_conditioned'] == diagnostics['ill_conditioned']
                          and np.isclose(metrics['condition_number'], diagnostics['condition_number'], rtol=1e-5))
                    check(label+f'/branch{branch_id} one start without coarse regrid', diagnostics['candidate_count'] == 1)
                    # The independently verified cost may differ in its last bits
                    # across BLAS/SciPy versions. Preserve the logged tie ordering
                    # between fits reaching the same minimum.
                    metrics['cost'] = float(diagnostics['cost'])
                    audited.append(dict(branch_id=branch_id, state=state, metrics=metrics))
                    if locked_state is None:
                        branches[branch_id] = state.copy()
                if locked_state is not None:
                    item = audited[0]
                    check(label+' rejected warm start is retained', row['status'] == 'solver_failed'
                          and trace['selection']['status'] == 'solver_failed'
                          and (item['state'] is None or item['metrics']['boundary_hit'] or item['metrics']['ill_conditioned']))
                    continue
                selected, decision = _selection(audited, distance, gap, minimum_agreeing)
                if selected is None:
                    confirmation_count, confirmation_state, confirmation_observations = 0, None, 0
                else:
                    proposed = selected['state']
                    stable = (confirmation_state is not None and
                              np.linalg.norm(point(*proposed[:2], HEIGHT)-point(*confirmation_state[:2], HEIGHT)) <= distance)
                    if count > confirmation_observations:
                        confirmation_count = confirmation_count+1 if stable else 1
                        confirmation_state, confirmation_observations = proposed, count
                    if confirmation_count < confirmation_epochs:
                        decision['provisional_branch'] = selected['branch_id']
                        decision['selected_branch'] = None
                        decision['status'] = 'initialization_confirming'
                        selected = None
                decision['confirmation_count'] = confirmation_count
                check(label+' independent decision from observations', trace['selection'] == decision
                      and row['status'] == decision['status'])
                check(label+' consecutive new-observation confirmation count',
                      int(row['confirmation_count']) == confirmation_count)
                if decision['status'] == 'initialization_ambiguous':
                    ambiguous_epochs += 1
                if selected is not None:
                    locked_state, locked_branch = selected['state'].copy(), selected['branch_id']
                    lock_epoch = int(row['epoch_index'])
                    check(label+' published state equals selected candidate',
                          int(row['selected_branch']) == locked_branch and np.allclose(locked_state,
                            [float(row[key]) for key in ('longitude_deg', 'latitude_deg', 'clock_bias_m', 'clock_drift_mps')],
                            rtol=0, atol=1e-9))
            check(group+' all traces consumed exactly once', used_traces == set(by_time))
            groups[group] = dict(first_attempt_epoch=first_attempt, lock_epoch=lock_epoch,
                                 selected_branch=locked_branch, initialization_observation_count=prefix_count,
                                 ambiguous_epochs=ambiguous_epochs)
            if locked_branch is None:
                warnings.append(group+': no branch passed the initialization selection gate')
            if ambiguous_epochs:
                warnings.append(f'{group}: {ambiguous_epochs} ambiguous initialization epochs preserved')
    return dict(check_count=len(checks), checks=checks, warnings=warnings, groups=groups,
                trace_sha256=digest(trace_path),
                script_sha256=digest(Path(__file__)),
                selection_scope='Observation consistency and numerical diagnostics; no guarantee of truth position',
                warm_start_scope='Recorded pre-lock and failed locked fits audited; successful locked reuse covered by unit tests')
