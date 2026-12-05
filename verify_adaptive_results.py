"""Independent provenance, schedules, summary statistics, and causal-prefix checks."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import numpy as np
from common import ROOT, digest, dump

GROUPS = ('tle1', 'tle3', 'tle7', 'tle14')
TARGETS = (1000, 500, 100)

def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))

def flag(value):
    if value not in ('True', 'False', '', True, False, None):
        raise AssertionError('Invalid Boolean serialization: '+repr(value))
    return value is True or value == 'True'

def case_key(row):
    seed = None if row['seed'] in ('', None) else int(row['seed'])
    return row['kind'], seed, row['group'], row['variant']

def equivalent(actual, expected):
    if expected is None:
        return actual is None or actual == ''
    if isinstance(expected, bool):
        return actual in ((True, 'True') if expected else (False, 'False'))
    if isinstance(expected, (int, float)):
        try:
            value = float(actual)
        except (TypeError, ValueError):
            return False
        return math.isfinite(value) and math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-9)
    return actual == expected

def recompute_summary(rows, variant, target):
    """Audit CSV independently, without importing the experiment's summarizer."""
    valid = [row for row in rows if row.get('longitude_deg')]
    gates = [r for r in valid if (r['status'] == 'ok' if variant == 'legacy'
             else flag(r['model_pass_'+str(target)]))]
    confirmed = [r for r in valid if flag(r.get('confirmed_'+str(target)))]
    accurate = [r for r in valid if float(r['horizontal_error_m']) <= target]
    first = gates[0] if gates else None
    stable = None
    for row in reversed(rows):
        if not row.get('horizontal_error_m') or float(row['horizontal_error_m']) > target:
            break
        stable = int(row['epoch_index'])
    return dict(
        first_provisional_epoch=int(valid[0]['epoch_index']) if valid else None,
        first_gate_epoch=int(first['epoch_index']) if first else None,
        gate_label='legacy_stability_lock' if variant == 'legacy' else 'model_only',
        first_gate_error_m=float(first['horizontal_error_m']) if first else None,
        false_first_gate=float(first['horizontal_error_m']) > target if first else None,
        first_actual_accuracy_epoch=int(accurate[0]['epoch_index']) if accurate else None,
        sustained_actual_accuracy_epoch=stable,
        first_confirmed_epoch=int(confirmed[0]['epoch_index']) if confirmed else None,
        first_provisional_error_m=float(valid[0]['horizontal_error_m']) if valid else None,
        terminal_error_m=float(rows[-1]['horizontal_error_m']) if rows[-1].get('horizontal_error_m') else None,
        model_pass_count=len(gates), scheduled_count=len(rows))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--reference-epoch', type=Path,
                        help='Optional independently verified epoch run on these same observations')
    args = parser.parse_args()
    out = args.input
    m = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    checks = 0
    def require(value, message):
        nonlocal checks
        checks += 1
        if not value:
            raise AssertionError(message)
    require(m['status'] == 'complete', 'Run incomplete')
    for name, checksum in m['sources'].items():
        require(digest(ROOT/name) == checksum, 'Changed source '+name)
    for name, checksum in m['outputs'].items():
        require(digest(out/name) == checksum, 'Changed output '+name)
    rows = read_csv(out/'epochs.csv')
    variants = ['legacy']+[f'adaptive_{w:g}s' for w in m['windows_s']]
    configurations = [('real_dd', None)]+[('synthetic_gaussian', s) for s in m['noise_seeds']]
    expected_cases = {(kind, seed, group, variant) for kind, seed in configurations
                      for group in GROUPS for variant in variants}
    first_second = int(m['observation_window']['first_scheduled_elapsed_s'])
    last_second = int(m['observation_window']['last_scheduled_elapsed_s'])
    full_count = last_second-first_second+1
    lengths = {key: full_count if key[0] == 'real_dd'
               else min(full_count, m['noise_epochs']) for key in expected_cases}
    require(m['cases'] == len(expected_cases), 'Manifest case count mismatch')
    require(len(rows) == m['rows'] == sum(lengths.values()), 'Epoch row count mismatch')
    grouped, unique = defaultdict(list), set()
    for row in rows:
        key, index = case_key(row), int(row['epoch_index'])
        require(key in expected_cases, 'Unexpected case '+repr(key))
        identity = key+(index,)
        require(identity not in unique, 'Duplicate case/epoch '+repr(identity))
        unique.add(identity)
        grouped[key].append(row)
        require(float(row['elapsed_s']) == first_second+index-1, 'Epoch time/index mismatch')
        if row.get('longitude_deg'):
            require(bool(row.get('horizontal_error_m')), 'Position missing posthoc error')
            require(math.isfinite(float(row['horizontal_error_m'])) and float(row['horizontal_error_m']) >= 0,
                    'Invalid horizontal error')
        if row['variant'] == 'legacy':
            continue
        if row.get('confidence_observation_count'):
            require(int(row['confidence_observation_count']) == 2*int(row['observation_count']),
                    'Paired count overwritten by scalar observation count')
        for target in TARGETS:
            if m['horizontal_bias_bound_m'] is None:
                require(not flag(row['confirmed_'+str(target)]), 'Unknown systematic error cannot confirm')
            if flag(row['model_pass_'+str(target)]):
                require(float(row['formal_horizontal_radius95_m']) <= target, 'Radius gate mismatch')
                require(flag(row['prediction_passed']) and int(row['prediction_new_count']) > 0,
                        'No new-frame validation')
            if flag(row['confirmed_'+str(target)]):
                require(m['horizontal_bias_bound_m'] is not None, 'Missing systematic bound')
                require(float(row['effective_radius95_m']) <= target and flag(row['prediction_passed']),
                        'Confirmed precision gate mismatch')
    require(set(grouped) == expected_cases, 'Missing case')
    for key, batch in grouped.items():
        batch.sort(key=lambda r: int(r['epoch_index']))
        require([int(r['epoch_index']) for r in batch] == list(range(1, lengths[key]+1)),
                'Incomplete schedule '+repr(key))
        require(np.all(np.diff([int(r['observation_count']) for r in batch]) >= 0),
                'Observation prefix went backwards '+repr(key))
    summaries = json.loads((out/'summary.json').read_text(encoding='utf-8'))
    expected_summaries = {key+(target,) for key in expected_cases for target in TARGETS}
    summary_map = {}
    for summary in summaries:
        key, target = case_key(summary), int(summary['target_m'])
        identity = key+(target,)
        require(identity in expected_summaries and identity not in summary_map, 'Invalid/duplicate summary')
        summary_map[identity] = summary
        for field, value in recompute_summary(grouped[key], key[-1], target).items():
            require(equivalent(summary[field], value), f'Summary mismatch {identity}: {field}')
    require(set(summary_map) == expected_summaries, 'Missing summary')
    csv_keys = set()
    for summary in read_csv(out/'summary.csv'):
        identity = case_key(summary)+(int(summary['target_m']),)
        require(identity in summary_map and identity not in csv_keys, 'Invalid CSV summary')
        csv_keys.add(identity)
        for field, value in summary_map[identity].items():
            require(equivalent(summary.get(field), value), f'CSV/JSON summary mismatch {identity}: {field}')
    require(csv_keys == expected_summaries, 'Missing CSV summary')
    trace_epochs = 0
    for group in GROUPS:
        for variant in variants[1:]:
            path = out/f'trace_{group}_{variant}.json'
            require(path.name in m['outputs'], 'Missing trace '+path.name)
            traces = json.loads(path.read_text(encoding='utf-8'))
            batch = grouped[('real_dd', None, group, variant)]
            row_by_second = {float(r['elapsed_s']): r for r in batch}
            expected_seconds = {float(r['elapsed_s']) for r in batch if r.get('initialization_observation_count')}
            seen, prior, last = set(), None, -math.inf
            for t in traces:
                trace_epochs += 1
                second = t['elapsed_s']
                require(second > last and second not in seen, 'Unordered/duplicate trace')
                last = second
                seen.add(second)
                require(second in row_by_second, 'Trace outside schedule')
                row, count = row_by_second[second], t['observation_count']
                require(count == int(row['observation_count']), 'Trace/CSV paired count mismatch')
                require(len(t['candidates']) == 6, 'Missing independent branch')
                require({f['branch_id'] for f in t['candidates']} == set(range(6)), 'Duplicated branch')
                pred = t['prediction']
                require(pred['new_end_index'] == count, 'Prediction end prefix mismatch')
                if prior is None:
                    require(pred.get('new_start_index') is None, 'Unexpected prior predictor')
                    require(not pred.get('passed', False), 'Unfounded prediction pass')
                else:
                    old_count, old_state = prior
                    require(pred.get('new_start_index') == old_count and pred.get('previous_fit_count') == old_count,
                            'Prediction did not follow previous fitted prefix')
                    require(np.array_equal(np.asarray(pred.get('previous_state')), old_state),
                            'Predictor differs from previous selected fit')
                    require(count >= old_count and pred['count'] == count-old_count, 'New-frame count mismatch')
                    if count == old_count:
                        require(not pred.get('passed', False), 'Old frames reused for validation')
                if t['initial']:
                    require(t['initial']['last_available_s'] <= m['reference_time_s']+second, 'Future seed observation')
                prior = None
                confidence, selected_id = t.get('confidence'), t['selection'].get('selected_branch')
                if confidence and confidence.get('valid') and selected_id is not None:
                    radius = confidence.get('formal_horizontal_radius95_m')
                    if radius is not None and math.isfinite(radius):
                        fit = next(f for f in t['candidates'] if f['branch_id'] == selected_id)
                        require(fit['state'] is not None, 'Predictor has no state')
                        state = np.asarray(fit['state'])
                        require(state.shape == (4,) and np.isfinite(state).all(), 'Invalid predictor state')
                        prior = count, state
            require(seen == expected_seconds, 'Missing/unexpected fitted-epoch trace')
    previous = args.reference_epoch/'positions.csv' if args.reference_epoch else None
    max_difference = None
    if previous is not None:
        reference_manifest = json.loads((args.reference_epoch/'epoch_manifest.json').read_text(encoding='utf-8'))
        reference_verification = json.loads((args.reference_epoch/'epoch_verification.json').read_text(encoding='utf-8'))
        require(reference_manifest['status'] == 'complete', 'Reference incomplete')
        require(reference_manifest['sources']['observations']['sha256'] == m['input_observations_sha256'], 'Reference observations differ')
        require(reference_manifest['sources']['orbits']['sha256'] == m['input_orbits_sha256'], 'Reference orbits differ')
        require(reference_verification['status'] in ('passed','passed_with_diagnostics'), 'Reference not verified')
        require(reference_verification['epoch_manifest_sha256'] == digest(args.reference_epoch/'epoch_manifest.json'), 'Stale reference verification')
        require(reference_verification['positions_sha256'] == digest(previous), 'Reference positions changed')
        max_difference = 0.
        old = {(r['group'], int(r['epoch_index'])): r for r in read_csv(previous) if r['method'] == 'joint'}
        for row in rows:
            if row['kind'] != 'real_dd' or row['variant'] != 'legacy':
                continue
            ref = old[(row['group'], int(row['epoch_index']))]
            require(row['status'] == ref['status'], 'Legacy status changed')
            if row['longitude_deg']:
                delta = max(abs(float(row[k])-float(ref[k])) for k in ('longitude_deg', 'latitude_deg'))
                max_difference = max(delta, max_difference)
                require(delta < 1e-7, 'Legacy location changed')
    require(m['horizontal_bias_bound_m'] is not None or not any(
        r['status'] == 'ok' and r['variant'] != 'legacy' for r in rows), 'Unjustified confirmation')
    result = dict(status='passed', checks=checks, manifest_sha256=digest(out/'manifest.json'),
                  verifier_sha256=digest(Path(__file__)), cases_checked=len(grouped),
                  reference_epoch_directory=str(args.reference_epoch) if args.reference_epoch else None,
                  summaries_recomputed=len(summary_map), causal_trace_epochs_checked=trace_epochs,
                  maximum_legacy_coordinate_difference_deg=max_difference,
                  scope='Source/output hashes; unique complete schedules; independent summary recomputation; '
                        'previous fitted state/prefix crosschecks; precision labels; legacy reproduction. '
                        'Not statistical-coverage calibration or a replay of solver internals.')
    dump(out/'verification.json', result)
    print(json.dumps(result))

if __name__ == '__main__':
    main()

