"""Audit completed NTN observations and cumulative per-TLE position solutions."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import ROOT, C, FC, FS, HEIGHT, REF_LLH, point, geometry, digest
from ntn_channel import ChannelConfig
from positioning import predict as predict_frequency
from positioning_joint import predict_joint, solve_joint
from run_joint_simulation import GROUPS, DATA, PERIOD, atomic_json, load_age_orbits
from run_ntn_simulation import cached_frame_valid, signature
from solve_ntn_positions import joint_observations


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def audit(out):
    run = read_json(out/'run_manifest.json')
    manifest = read_json(out/'positioning_manifest.json')
    summary = read_json(out/'position_summary.json')
    meta = read_json(DATA/'pass.json')
    range_source = run.get('range_source', 'sync')
    expected_estimator = {'dd_pilot': 'dd_pilot_fractional_LS',
                          'sync': 'known_sync_fractional_complex_LS'}[range_source]
    checks, warnings, checkpoints = [], [], []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    check('Complete full eligible NTN run', run['experiment'] == 'ntn_receiver'
          and run['status'] == 'complete' and run['is_full_run'] and not run['smoke'])
    check('Current channel and receiver sources', run['signature'] == signature(
        ChannelConfig.from_dict(run['channel_config']), run['min_elevation_deg'], range_source))
    check('Completed own-TLE positioning', manifest['status'] == 'complete'
          and manifest['orbit_source'] == 'per_group_tle')
    check('Positioning uses declared measured pseudorange source', manifest['range_source'] == range_source)
    check('Preserved carrier, height and clock reference',
          manifest['parameters']['carrier_hz'] == FC
          and manifest['parameters']['receiver_height_m'] == HEIGHT
          and manifest['reference_time_s'] == meta['start_s'])
    for name, item in manifest['sources'].items():
        check('Source hash '+name, digest(ROOT/item['path']) == item['sha256'])
    for label, saved in (('receiver', run), ('positioning', manifest)):
        for name, checksum in saved['outputs'].items():
            check(label+' output hash '+name, digest(out/name) == checksum)
    observations = read_csv(out/'observations.csv')
    positions = read_csv(out/'positions.csv')
    indices = run['selected_indices']
    expected = {(i, g) for i in indices for g in GROUPS}
    by_frame = {(int(row['index']), row['group']): row for row in observations}
    check('Exactly one observation per selected frame/group',
          set(by_frame) == expected and len(observations) == len(expected))
    for index in indices:
        check(f'Frame {index} record and retained IQ integrity', cached_frame_valid(
            out, index, set(run['representative_indices']), run['channel_config'],
            run['signature_sha256'], GROUPS, range_source))
        record = read_json(out/'frames'/f'{index:05d}.json')
        check(f'Frame {index} public launch',
              abs(record['launch_s']-(meta['start_s']+index*PERIOD)) < 1e-8)
        for group in GROUPS:
            row, original = by_frame[index, group], record['observations'][group]
            check(f'Frame {index}/{group} CSV fidelity', all(
                row[key] == (json.dumps(value, sort_keys=True) if isinstance(value, (dict, list))
                             else '' if value is None else str(value))
                for key, value in original.items()))
            if row['status'] == 'ok' and row.get('timing_status') == 'ok':
                check(f'Frame {index}/{group} range source', row['range_estimator'] == expected_estimator)
                check(f'Frame {index}/{group} public range launch anchor',
                      float(row['range_launch_s']) == record['launch_s'])
                delay = ((float(row['range_time_s'])-float(row['range_launch_s']))
                         -float(row['range_transmit_offset_s']))
                check(f'Frame {index}/{group} measured range identity',
                      abs(delay-float(row['delay_s'])) < 1e-15
                      and abs(C*delay-float(row['pseudorange_m'])) < 1e-8)
                check(f'Frame {index}/{group} inverse timewarp variance', np.isclose(
                    float(row['variance_m2']), float(row['variance_samples2'])
                    *(C/(FS*float(row['range_time_scale'])))**2, rtol=1e-12, atol=1e-15))
    methods = ('joint', 'doppler_same_frames')
    schedule = sorted({int(row['elapsed_s']) for row in positions})
    check('Contiguous one-second position schedule',
          schedule == list(range(schedule[0], schedule[-1]+1)))
    check('Complete unique position grid', len(positions) == len(schedule)*len(GROUPS)*len(methods)
          and len({(r['group'], r['method'], r['elapsed_s']) for r in positions}) == len(positions))
    check('Thirty seconds of eligible observation before positioning',
          schedule[0] == int(np.ceil(indices[0]*PERIOD+30-1e-8)))
    check('End includes last selected launch without long extrapolation',
          indices[-1]*PERIOD <= schedule[-1] <= indices[-1]*PERIOD+1.1)
    orbits = load_age_orbits()
    replayed = []
    if range_source == 'dd_pilot':
        from waveform import frame
        from receiver_dd_joint import measure_joint
        public_waveform = frame(120)
        config, offsets = public_waveform['config'], public_waveform['meta']['offsets']
        expected_reference = (int(config['cp'])+(1-int(config['pilotL'])) % int(config['n'])
                              +(int(config['m'])-1)*(int(config['n'])+int(config['cp']))/2)
        for row in observations:
            if row['status'] != 'ok' or row.get('timing_status') != 'ok':
                continue
            label = f"Frame {row['index']}/{row['group']}"
            check(label+' public DD reference sample', float(row['pilot_reference_sample']) == expected_reference)
            check(label+' public DD transmit reference', float(row['range_transmit_offset_s'])
                  == (offsets['payload']+expected_reference)/FS)
            check(label+' DD fractional arrival anchor', np.isclose(
                float(row['range_fitted_pre_sample']), float(row['range_coarse_frame_pre_sample'])
                +offsets['payload']+expected_reference+float(row['range_fractional_pilot_samples']),
                rtol=0, atol=1e-9))
        for index in run['representative_indices']:
            record = read_json(out/'frames'/f'{index:05d}.json')
            with np.load(out/'iq'/f'frame_{index:05d}.npz', allow_pickle=False) as archive:
                iq, t0 = archive['iq'], float(archive['t0_s'])
            for group in GROUPS:
                saved = record['observations'][group]
                if saved['status'] != 'ok':
                    continue
                phase_reference = float(geometry(*orbits[group].state(meta['start_s']), point(*REF_LLH))[0])
                result = measure_joint(iq, t0, orbits[group], public_waveform, phase_reference, record['launch_s'])
                check(f'Replay {index}/{group} status', result['timing_status'] == saved['timing_status'])
                if result['timing_status'] == 'ok':
                    for field in ('pseudorange_m', 'range_time_s', 'variance_m2', 'observed_hz'):
                        check(f'Replay {index}/{group} '+field, result[field] == saved[field])
                replayed.append(dict(index=index, group=group, timing_status=result['timing_status']))
    truth = point(*meta['truth_llh'])
    lon, lat = np.deg2rad(meta['truth_llh'][:2])
    east = np.array([-np.sin(lon), np.cos(lon), 0.])
    north = np.array([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)])
    for group in GROUPS:
        data = joint_observations(observations, group)
        times, yf, vf = data['times'], data['frequency'], data['frequency_variance']
        tr, yr, vr = data['range_times'], data['pseudorange'], data['range_variance']
        check(group+' paired counts', len(times) == run['measurement_counts'][group]['paired_valid'])
        pr, _ = orbits[group].state(tr)
        pf, vel = orbits[group].state(times)
        for method in methods:
            rows = [r for r in positions if r['group'] == group and r['method'] == method]
            check(group+'/'+method+' schedule', [int(r['elapsed_s']) for r in rows] == schedule)
            good = [r for r in rows if r['status'] == 'ok']
            detail = summary[group][method]
            check(group+'/'+method+' summary counts', len(good) == detail['solution_count']
                  and len(rows)-len(good) == detail['failed_count'])
            for field in ('boundary', 'ill_conditioned'):
                key = 'boundary_hit' if field == 'boundary' else field
                count = sum(r.get(key) == 'True' for r in rows)
                check(group+'/'+method+' '+field+' count', count == detail[field+'_count'])
                if count:
                    warnings.append(f'{group}/{method}: {count} {field} solutions retained')
            for row in rows:
                second = int(row['elapsed_s'])
                count = int(np.searchsorted(np.maximum(times, tr), meta['start_s']+second, side='right'))
                label = f'{group}/{method}/{second}'
                check(label+' same causal paired frames', count == int(row['observation_count']))
                if row['status'] != 'ok':
                    continue
                check(label+' minimum observations', count >= 30)
                if range_source == 'dd_pilot':
                    # Measurement epochs describe aperture centres. For this
                    # 0.2 s frame grid and integer-second schedule, even a full
                    # frame after the last centre must precede the cutoff.
                    check(label+' complete DD aperture before solution cutoff',
                          max(times[count-1], tr[count-1])+len(public_waveform['txIQ'])/FS
                          <= meta['start_s']+second)
                xy = [float(row['longitude_deg']), float(row['latitude_deg'])]
                delta = point(*xy, HEIGHT)-truth
                check(label+' ENU evaluation',
                      abs(float(row['east_error_m'])-delta@east) < 1e-6
                      and abs(float(row['north_error_m'])-delta@north) < 1e-6
                      and abs(float(row['horizontal_error_km'])-np.hypot(delta@east, delta@north)/1000) < 1e-9)
                if method == 'doppler_same_frames':
                    model, _ = predict_frequency(xy+[float(row['frequency_bias_hz'])], pf[:count], vel[:count])
                    cost = np.sum((model-yf[:count])**2/vf[:count])
                else:
                    x = xy+[float(row['clock_bias_m']), float(row['clock_drift_mps'])]
                    rm, fm, _, _ = predict_joint(x, tr[:count], pr[:count], pf[:count], vel[:count], meta['start_s'])
                    re, fe = rm-yr[:count], fm-yf[:count]
                    rcost, fcost = np.sum(re**2/vr[:count]), np.sum(fe**2/vf[:count])
                    cost = rcost+fcost
                    check(label+' separated residual costs',
                          np.isclose(rcost, float(row['range_cost']), rtol=1e-8, atol=1e-6)
                          and np.isclose(fcost, float(row['frequency_cost']), rtol=1e-8, atol=1e-6))
                    check(label+' clock conversion',
                          abs(float(row['frequency_bias_hz'])+FC/C*x[3]) < 1e-8)
                    check(label+' raw residual RMS',
                          np.isclose(np.sqrt(np.mean(re**2)), float(row['range_rms_m']), rtol=1e-9, atol=1e-7)
                          and np.isclose(np.sqrt(np.mean(fe**2)), float(row['frequency_rms_hz']), rtol=1e-9, atol=1e-7))
                    if second == schedule[-1]:
                        _, cold = solve_joint(yr[:count], vr[:count], tr[:count], pr[:count],
                            yf[:count], vf[:count], pf[:count], vel[:count], meta['start_s'], regrid=True)
                        checkpoints.append(dict(group=group, elapsed_s=second, recorded_cost=float(cost), cold=cold))
                        if cold['status'] != 'ok' or cold['cost'] < cost-max(1e-4, 1e-5*cost):
                            warnings.append(label+' independent final grid differs; inspect checkpoints')
                check(label+' own TLE weighted residual',
                      np.isclose(cost, float(row['cost']), rtol=1e-8, atol=1e-6))
            check(group+'/'+method+' terminal uses all paired frames',
                  int(rows[-1]['observation_count']) == len(times))
    report = dict(status='passed_with_diagnostics' if warnings else 'passed',
        check_count=len(checks), frame_count=len(indices), position_rows=len(positions),
        elapsed_seconds_schedule=schedule, warnings=warnings, checkpoints=checkpoints,
        range_source=range_source, representative_replays=replayed,
        checks=checks, script_sha256=digest(Path(__file__)),
        positions_sha256=digest(out/'positions.csv'), observations_sha256=digest(out/'observations.csv'))
    atomic_json(out/'verification.json', report)
    print('NTN POSITION VERIFICATION', report['status'], len(checks), 'checks', flush=True)
    for warning in warnings:
        print('DIAGNOSTIC', warning, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    audit(parser.parse_args().out.resolve())
