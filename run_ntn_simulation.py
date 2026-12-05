"""Run the existing receiver against reproducible NTN channel scenarios.

Examples:
    python run_ntn_simulation.py --smoke
    python run_ntn_simulation.py --scenario all --stride 50 --workers 4
    python run_ntn_simulation.py --config channel.json --save-iq all

Outputs are independent of the frozen joint-localization experiment. POD truth
is used by the signal generator, elevation selection, and post-reception audit.
"""
import os

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import csv
import hashlib
import importlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np

from common import ROOT, C, FC, FS, REF_LLH, digest, geometry, point

SCENARIOS = ('baseline', 'open_los', 'los_multipath', 'nlos')
RANGE_ESTIMATORS = {'dd_pilot': 'dd_pilot_fractional_LS',
                    'sync': 'known_sync_fractional_complex_LS'}
STATE = None


def shared_pipeline():
    # Defer astronomy/data dependencies so --help and selection/cache tests work
    # before the full scientific environment has been installed.
    return importlib.import_module('run_joint_simulation')


def range_receiver(range_source):
    """Select one explicit ranging path; never fall back after a pilot failure."""
    if range_source not in RANGE_ESTIMATORS:
        raise ValueError(f'Unknown range source: {range_source}')
    if range_source == 'dd_pilot':
        return importlib.import_module('receiver_dd_joint').measure_joint
    return shared_pipeline().measure_joint


def json_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'),
                         allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def resolve_configs(scenario, config_path=None, snr_db=None, propagation_geometry=None, carrier_hz=None):
    from ntn_channel import ChannelConfig

    values = {}
    if config_path is not None:
        values = json.loads(Path(config_path).read_text(encoding='utf-8'))
        if not isinstance(values, dict):
            raise ValueError('Channel configuration must be a JSON object')
    profile = values.get('profile', values.get('scenario'))
    if 'profile' in values and 'scenario' in values and values['profile'] != values['scenario']:
        raise ValueError('Configuration profile and scenario aliases conflict')
    if snr_db is not None and values.get('noise_model') == 'link_budget':
        raise ValueError('--snr-db cannot override noise_model=link_budget; use physical link-budget parameters')
    if scenario == 'all' and profile is not None:
        raise ValueError('--scenario all requires a configuration without profile/scenario')
    if scenario not in (None, 'all') and profile is not None and scenario != profile:
        raise ValueError('--scenario conflicts with the configuration profile')
    if scenario == 'all':
        profiles = SCENARIOS
    else:
        selected = scenario if scenario is not None else values.get('profile', values.get('scenario', 'los_multipath'))
        profiles = (selected,)
    configs = []
    for selected in profiles:
        current = dict(values)
        current.pop('scenario', None)
        current['profile'] = selected
        if snr_db is not None:
            current['reference_snr_db'] = snr_db
        if propagation_geometry is not None:
            current['propagation_geometry'] = propagation_geometry
        if carrier_hz is not None:
            current['carrier_hz'] = carrier_hz
        try:
            config = ChannelConfig.from_dict(current)
            config.validate()
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid channel configuration: {exc}') from exc
        configs.append(config)
    return configs


def select_frame_indices(eligible, frame_text=None, stride=1, smoke=False):
    eligible = list(eligible)
    if not eligible:
        raise ValueError('No frames meet the selected elevation mask')
    if stride < 1:
        raise ValueError('--stride must be a positive integer')
    if frame_text is not None:
        try:
            indices = [int(item.strip()) for item in frame_text.split(',')]
        except ValueError as exc:
            raise ValueError('--frame-indices must contain comma-separated integers') from exc
        if len(indices) != len(set(indices)):
            raise ValueError('--frame-indices contains duplicate indices')
        rejected = sorted(set(indices)-set(eligible))
        if rejected:
            raise ValueError(f'Frame indices outside the pass/elevation mask: {rejected}')
        return sorted(indices)
    if smoke:
        return sorted({eligible[0], eligible[len(eligible)//2], eligible[-1]})
    return eligible[::stride]


def eligible_frames(meta, pod, minimum_elevation_deg, shared):
    indices = shared.frame_indices(meta)
    launch_times = meta['start_s'] + np.asarray(indices)*shared.PERIOD
    satellite_positions, _ = pod.state(launch_times)
    longitude, latitude = np.deg2rad(meta['truth_llh'][:2])
    up = np.array([np.cos(latitude)*np.cos(longitude),
                   np.cos(latitude)*np.sin(longitude), np.sin(latitude)])
    displacement = satellite_positions-point(*meta['truth_llh'])
    elevation = np.rad2deg(np.arcsin(np.clip(
        displacement@up/np.linalg.norm(displacement, axis=1), -1., 1.)))
    selected = [index for index, angle in zip(indices, elevation)
                if angle >= minimum_elevation_deg]
    return selected, len(indices)


def signature(config, minimum_elevation_deg, range_source='dd_pilot'):
    if range_source not in RANGE_ESTIMATORS:
        raise ValueError(f'Unknown range source: {range_source}')
    shared = shared_pipeline()
    names = ('common.py', 'orbits.py', 'waveform.py', 'interpolation.py',
             'simulation.py', 'receiver.py', 'receiver_joint.py',
             'receiver_dd_joint.py', 'dd_pilot_ranging.py',
             'run_joint_simulation.py', 'ntn_channel.py', 'run_ntn_simulation.py')
    inputs = [ROOT/name for name in names]
    if config.propagation_geometry == 'light_time':
        inputs.append(ROOT/'light_time_geometry.py')
    inputs += [ROOT/'data'/f'protocol_{case}s.mat' for case in (60, 120)]
    inputs += sorted(path for path in shared.DATA.rglob('*') if path.is_file())
    for required in ('pass.json', 'orbits.npz'):
        if not (shared.DATA/required).is_file():
            raise FileNotFoundError(f'Missing required input: {shared.DATA/required}')
    packages = {}
    for name in ('numpy', 'scipy', 'astropy', 'sgp4', 'numba'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(schema_version=2, channel_config=config.to_dict(), range_source=range_source,
                range_estimator=RANGE_ESTIMATORS[range_source],
                files={str(path.relative_to(ROOT)).replace('\\', '/'): digest(path)
                       for path in sorted(set(inputs))},
                groups=list(shared.GROUPS), frame_period_s=shared.PERIOD,
                carrier_hz=config.carrier_hz, sample_rate_hz=FS, waveform_case=120,
                reference_llh=list(REF_LLH), min_elevation_deg=minimum_elevation_deg,
                packages=packages)


@contextmanager
def output_lock(out):
    """OS-backed lock is released automatically if an interrupted process exits."""
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.run.lock').open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'Another run is writing to {out}') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def check_output(out, current_signature, indices, smoke):
    manifest_path = out/'run_manifest.json'
    if not manifest_path.exists():
        if any(path.name != '.run.lock' for path in out.iterdir()):
            raise ValueError(f'Output has files without an NTN manifest: {out}')
        return {}
    previous = json.loads(manifest_path.read_text(encoding='utf-8'))
    if previous.get('experiment') != 'ntn_receiver' or previous.get('signature') != current_signature:
        raise ValueError('Output signature differs from source/data/configuration; choose a new --out')
    if previous.get('is_full_run', False) and smoke:
        raise ValueError('A full run cannot be replaced by a smoke run; choose a new --out')
    if not set(previous.get('selected_indices', [])).issubset(indices):
        raise ValueError('The new selection must include all previously requested frames; choose a new --out')
    return previous


def cached_frame_valid(out, index, retained, config_values, signature_sha256, groups,
                       range_source='dd_pilot'):
    """Validate metadata and the bytes of every retained IQ archive."""
    try:
        record = json.loads((out/'frames'/f'{index:05d}.json').read_text(encoding='utf-8'))
        checksum = record.pop('record_sha256')
        if checksum != json_hash(record):
            return False
        if (record['index'] != index or record['signature_sha256'] != signature_sha256
                or record['channel_config'] != config_values
                or record.get('range_source') != range_source
                or record['generation_status'] != 'ok'
                or set(record['observations']) != set(groups)):
            return False
        iq_hash = record['input_iq_sha256']
        if any(row['input_iq_sha256'] != iq_hash for row in record['observations'].values()):
            return False
        if any(row.get('timing_status') == 'ok'
               and row.get('range_estimator') != RANGE_ESTIMATORS[range_source]
               for row in record['observations'].values()):
            return False
        failed = any(row['status'] != 'ok' or row.get('timing_status') != 'ok'
                     for row in record['observations'].values())
        if (index in retained or failed) and not record['iq_saved']:
            return False
        if record['iq_saved']:
            with np.load(out/'iq'/f'frame_{index:05d}.npz', allow_pickle=False) as saved:
                iq = saved['iq']
                if (iq.ndim != 1 or len(iq) != record['sample_count']
                        or str(saved['signature_sha256'].item()) != signature_sha256
                        or str(saved['input_iq_sha256'].item()) != iq_hash
                        or float(saved['t0_s']) != record['t0_s']
                        or float(saved['launch_s']) != record['launch_s']
                        or hashlib.sha256(iq.tobytes()).hexdigest() != iq_hash):
                    return False
        return True
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
        return False


def pod_range_rate(pod, times, truth, propagation_geometry):
    if propagation_geometry == 'light_time':
        from light_time_geometry import light_time_geometry
        _, ranges, rates = light_time_geometry(pod, times, truth)
        return ranges, rates
    return geometry(*pod.state(times), truth)


def initialize(out, config_values, signature_sha256, retained, range_source='dd_pilot', groups=None):
    from ntn_channel import ChannelConfig

    global STATE
    shared = shared_pipeline()
    meta = json.loads((shared.DATA/'pass.json').read_text(encoding='utf-8'))
    orbits = shared.load_age_orbits()
    config = ChannelConfig.from_dict(config_values)
    template = shared.frame(120)
    if template['config']['fs'] != FS:
        raise ValueError('Waveform sampling rate differs from the receiver')
    # RF tuning changes the carrier metadata, not the cached complex baseband samples.
    waveform = dict(template, config=dict(template['config'], fc=config.carrier_hz))
    truth, reference = point(*meta['truth_llh']), point(*REF_LLH)
    groups = tuple(groups or shared.GROUPS)
    phase_reference = {key: float(geometry(*orbits[key].state(meta['start_s']), reference)[0])
                       for key in groups}
    phase_reference['pod'] = float(pod_range_rate(
        orbits['pod'], meta['start_s'], truth, config.propagation_geometry)[0])
    STATE = dict(meta=meta, orbits=orbits, waveform=waveform, truth=truth,
                 reference=phase_reference, out=Path(out),
                 config=config, groups=groups,
                 range_source=range_source, measure_joint=range_receiver(range_source),
                 signature_sha256=signature_sha256, retained=set(retained))


def work(index):
    from ntn_channel import generate_ntn

    state, shared = STATE, shared_pipeline()
    launch = state['meta']['start_s'] + index*shared.PERIOD
    config = state['config']
    record = dict(index=index, launch_s=launch, signature_sha256=state['signature_sha256'],
                  channel_config=config.to_dict(), range_source=state['range_source'],
                  observations={}, iq_saved=False)
    try:
        iq, t0, diagnostics = generate_ntn(
            index, launch, state['waveform'], state['orbits']['pod'], state['truth'],
            [state['orbits'][key] for key in shared.GROUPS], state['reference']['pod'],
            config, state['meta']['start_s'])
        if iq.ndim != 1 or not np.isfinite(iq).all() or not np.isfinite(t0):
            raise ValueError('Channel generated nonfinite or malformed IQ')
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        record.update(generation_status='channel_failed', channel_diagnostics={'error': str(exc)},
                      input_iq_sha256=None, sample_count=0, t0_s=None)
        record['observations'] = {
            key: dict(status='channel_failed', message=str(exc), input_iq_sha256=None)
            for key in state['groups']}
    else:
        checksum = hashlib.sha256(iq.tobytes()).hexdigest()
        record.update(generation_status='ok', channel_diagnostics=diagnostics,
                      input_iq_sha256=checksum, sample_count=len(iq), t0_s=float(t0))
        # All selected receivers consume this same immutable array.
        iq.flags.writeable = False
        for key in state['groups']:
            try:
                observation = state['measure_joint'](iq, t0, state['orbits'][key],
                    state['waveform'], state['reference'][key], launch)
            except (ValueError, AssertionError, RuntimeError, FloatingPointError,
                    np.linalg.LinAlgError) as exc:
                observation = dict(status='receiver_failed', message=str(exc),
                                   input_iq_sha256=checksum)
            if (hashlib.sha256(iq.tobytes()).hexdigest() != checksum
                    or observation['input_iq_sha256'] != checksum):
                raise RuntimeError('Receiver input IQ integrity check failed')
            if (observation.get('timing_status') == 'ok'
                    and observation.get('range_estimator') != RANGE_ESTIMATORS[state['range_source']]):
                raise RuntimeError('Receiver returned an unexpected pseudorange source')
            record['observations'][key] = observation
        failed = any(row['status'] != 'ok' or row.get('timing_status') != 'ok'
                     for row in record['observations'].values())
        if index in state['retained'] or failed:
            destination = state['out']/'iq'/f'frame_{index:05d}.npz'
            temporary = destination.with_suffix('.npz.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, iq=iq, t0_s=t0, launch_s=launch,
                                    input_iq_sha256=checksum,
                                    signature_sha256=state['signature_sha256'])
            temporary.replace(destination)
            record['iq_saved'] = True
    record['record_sha256'] = json_hash(record)
    shared.atomic_json(state['out']/'frames'/f'{index:05d}.json', record)
    return index, {key: row['status'] for key, row in record['observations'].items()}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list))
                          else value for key, value in row.items()} for row in rows)
    temporary.replace(path)


def residual_statistics(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(count=0, bias=None, rmse=None, median_abs=None, max_abs=None)
    return dict(count=len(values), bias=float(values.mean()),
                rmse=float(np.sqrt(np.mean(values**2))),
                median_abs=float(np.median(abs(values))), max_abs=float(np.max(abs(values))))


def measurement_summary(rows, pod, truth_position, groups, propagation_geometry='simultaneous', carrier_hz=FC):
    """Post-reception comparison against direct-path geometric POD observables."""
    summary = dict(orbit_source='pod_evaluation_only', carrier_hz=carrier_hz,
                   reference='direct_path_geometric_range_and_doppler', propagation_geometry=propagation_geometry,
                   interpretation='Multipath excess delay and fading-induced frequency error are included in residuals.',
                   groups={})
    for group in groups:
        selected = [row for row in rows if row['group'] == group]
        frequency_rows = [row for row in selected if row['status'] == 'ok']
        range_rows = [row for row in frequency_rows if row.get('timing_status') == 'ok']
        frequency_error, range_error = [], []
        if frequency_rows:
            times = np.array([row['time_s'] for row in frequency_rows])
            predicted = -carrier_hz/C*pod_range_rate(pod, times, truth_position, propagation_geometry)[1]
            frequency_error = np.array([row['observed_hz'] for row in frequency_rows])-predicted
        if range_rows:
            times = np.array([row['range_time_s'] for row in range_rows])
            predicted = pod_range_rate(pod, times, truth_position, propagation_geometry)[0]
            range_error = np.array([row['pseudorange_m'] for row in range_rows])-predicted
        summary['groups'][group] = dict(
            requested_frames=len(selected), frequency_valid=len(frequency_rows),
            paired_valid=len(range_rows), receiver_failed=sum(row['status'] == 'receiver_failed' for row in selected),
            channel_failed=sum(row['status'] == 'channel_failed' for row in selected),
            timing_failed=len(frequency_rows)-len(range_rows),
            range_error_m=residual_statistics(range_error),
            frequency_error_hz=residual_statistics(frequency_error))
    return summary


def run_scenario(config, out, args):
    shared = shared_pipeline()
    groups = (args.receiver_group,) if args.receiver_group else shared.GROUPS
    meta = json.loads((shared.DATA/'pass.json').read_text(encoding='utf-8'))
    orbits = shared.load_age_orbits()
    eligible, total_frames = eligible_frames(meta, orbits['pod'], args.min_elevation_deg, shared)
    indices = select_frame_indices(eligible, args.frame_indices, args.stride, args.smoke)
    retained = set(indices if args.save_iq == 'all' else
                   (indices[0], indices[len(indices)//2], indices[-1]))
    current_signature = signature(config, args.min_elevation_deg, args.range_source)
    if args.receiver_group:
        current_signature['groups'] = list(groups)
    signature_sha256 = json_hash(current_signature)
    with output_lock(out):
        previous = check_output(out, current_signature, indices, args.smoke)
        for name in ('frames', 'iq'):
            (out/name).mkdir(exist_ok=True)
        pending = [index for index in indices if not cached_frame_valid(
            out, index, retained, config.to_dict(), signature_sha256, groups, args.range_source)]
        manifest = dict(experiment='ntn_receiver', status='running', signature=current_signature,
                        signature_sha256=signature_sha256, channel_config=config.to_dict(),
                        range_source=args.range_source, range_estimator=RANGE_ESTIMATORS[args.range_source],
                        scenario=config.profile, groups=list(groups), shared_iq=True,
                        smoke=args.smoke, selected_indices=indices, expected_frames=len(indices),
                        is_full_run=not args.smoke and len(indices) == len(eligible),
                        full_pass_frames=total_frames, eligible_frames=len(eligible),
                        excluded_by_elevation=total_frames-len(eligible),
                        min_elevation_deg=args.min_elevation_deg,
                        elevation_selection='POD generation geometry at frame launch; unavailable to receiver',
                        stride=args.stride, save_iq=args.save_iq, representative_indices=sorted(retained),
                        cached_frames=len(indices)-len(pending),
                        timing_observable=('DD-pilot fractional TOA with coarse acquisition and public UTC transmit schedule'
                            if args.range_source == 'dd_pilot' else
                            'Known-sync fractional TOA and public UTC transmit schedule'))
        manifest_path = out/'run_manifest.json'
        shared.atomic_json(manifest_path, manifest)
        started = time.monotonic()
        print(config.profile, 'FRAMES', len(indices), 'PENDING', len(pending), flush=True)
        try:
            arguments = (str(out), config.to_dict(), signature_sha256, sorted(retained), args.range_source, groups)
            if pending and args.workers == 1:
                initialize(*arguments)
                for index in pending:
                    completed_index, statuses = work(index)
                    print('FRAME', completed_index, statuses, flush=True)
            elif pending:
                with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                         initargs=arguments) as pool:
                    futures = {pool.submit(work, index): index for index in pending}
                    for completed, future in enumerate(as_completed(futures), 1):
                        index, statuses = future.result()
                        if completed % 25 == 0 or completed == len(pending) or any(
                                value != 'ok' for value in statuses.values()):
                            print('PROGRESS', completed, '/', len(pending), 'FRAME', index,
                                  statuses, flush=True)
            rows, metrics = [], []
            for index in indices:
                record = json.loads((out/'frames'/f'{index:05d}.json').read_text(encoding='utf-8'))
                for group in groups:
                    rows.append(dict(index=index, group=group, launch_s=record['launch_s'],
                                     **record['observations'][group]))
                metrics.append(dict(index=index, launch_s=record['launch_s'],
                                    generation_status=record['generation_status'],
                                    **record['channel_diagnostics']))
            write_csv(out/'observations.csv', rows)
            write_csv(out/'channel_metrics.csv', metrics)
            summary = measurement_summary(rows, orbits['pod'], point(*meta['truth_llh']), groups,
                                          config.propagation_geometry, config.carrier_hz)
            shared.atomic_json(out/'measurement_summary.json', summary)
            elapsed = time.monotonic()-started
            manifest.update(status='complete', measurement_counts=summary['groups'],
                            wall_seconds=elapsed,
                            accumulated_wall_seconds=elapsed+previous.get('accumulated_wall_seconds', 0),
                            outputs={name: digest(out/name) for name in (
                                'observations.csv', 'channel_metrics.csv', 'measurement_summary.json')})
            shared.atomic_json(manifest_path, manifest)
        except BaseException as exc:
            manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}',
                            wall_seconds=time.monotonic()-started)
            shared.atomic_json(manifest_path, manifest)
            raise
        print('COMPLETE', config.profile, out, flush=True)
    return manifest


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scenario', choices=(*SCENARIOS, 'all'),
                        help='Channel profile, default from JSON or los_multipath')
    parser.add_argument('--config', type=Path, help='JSON ChannelConfig values')
    parser.add_argument('--snr-db', type=float, help='Override reference_snr_db')
    parser.add_argument('--propagation-geometry', choices=('simultaneous', 'light_time'),
                        help='Override the IQ propagation geometry, leaving TLE precompensation unchanged')
    parser.add_argument('--receiver-group', choices=('tle1', 'tle3', 'tle7', 'tle14'),
                        help='Run only one TLE receiver, retaining the common four-TLE capture window')
    parser.add_argument('--range-source', choices=tuple(RANGE_ESTIMATORS), default='dd_pilot',
                        help='Pseudorange source: DD payload pilot (default) or known sync reference')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--carrier-hz', type=float, help='RF carrier in Hz (default 2 GHz)')
    parser.add_argument('--out', type=Path,
                        help='Scenario output directory; with all, a root containing scenario subdirectories')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--smoke', action='store_true', help='First, middle, last eligible frames')
    selection.add_argument('--frame-indices', help='Comma-separated original pass frame indices')
    selection.add_argument('--stride', type=int, default=1, help='Take every Nth eligible frame')
    parser.add_argument('--min-elevation-deg', type=float, default=10.,
                        help='Generation-side elevation mask, default 10 degrees; 0 includes low-elevation extrapolation')
    parser.add_argument('--save-iq', choices=('representative', 'all'), default='representative',
                        help='Save representative and failed frames, or every requested frame')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 1 or args.stride < 1:
        parser.error('--workers and --stride must be positive integers')
    if not np.isfinite(args.min_elevation_deg) or not 0 <= args.min_elevation_deg <= 90:
        parser.error('--min-elevation-deg must be finite and between 0 and 90')
    try:
        configs = resolve_configs(args.scenario, args.config, args.snr_db, args.propagation_geometry,
                                  args.carrier_hz)
        for config in configs:
            root = args.out or ROOT/'results_ntn'
            out = root/config.profile if args.scenario == 'all' or args.out is None else root
            run_scenario(config, out.resolve(), args)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
