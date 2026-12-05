"""Waveform-derived delay and Doppler on the frozen four-age paired IQ experiment."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import numpy as np

from common import ROOT, SEED, SNR_DB, FC, FS, REF_LLH, point, geometry, dump, digest
from orbits import Orbit
from waveform import frame
from simulation import generate
from receiver_joint import measure_joint

GROUPS = ('tle1', 'tle3', 'tle7', 'tle14', 'cpf')
DATA = ROOT / 'data/tle_age_comparison'
PERIOD = .2
STATE = None
BASELINE = ROOT / 'results_tle_ages'


def load_age_orbits():
    with np.load(DATA / 'orbits.npz') as archive:
        return {key: Orbit(archive[key+'_t'], archive[key+'_p'], archive[key+'_v'])
                for key in ('pod',) + GROUPS}


def frame_indices(meta):
    return list(range(len(np.arange(0, meta['duration_s']-.02, PERIOD))))


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    dump(temporary, data)
    temporary.replace(path)


def signature():
    names = ('common.py', 'orbits.py', 'waveform.py', 'interpolation.py',
             'simulation.py', 'receiver.py', 'receiver_joint.py', 'run_joint_simulation.py')
    inputs = [ROOT / name for name in names] + list((ROOT / 'data').glob('*.mat'))
    inputs += [DATA / 'pass.json', DATA / 'orbits.npz', BASELINE / 'run_manifest.json', BASELINE / 'observations.csv']
    inputs += sorted(DATA.rglob('*.tle'))
    return dict(files={str(path.relative_to(ROOT)): digest(path) for path in sorted(set(inputs))},
                groups=list(GROUPS), seed=SEED, snr_db=SNR_DB, frame_period_s=PERIOD,
                fc=FC, fs=FS, waveform_case=120, otfs_shape=[1024, 128],
                reference_llh=list(REF_LLH), modulation='16-QAM', coding='LDPC',
                packages={name: version(name) for name in ('numpy', 'scipy', 'astropy', 'sgp4', 'numba')})


def initialize(out):
    global STATE
    meta = json.loads((DATA / 'pass.json').read_text())
    orbits = load_age_orbits()
    waveform = frame(120)
    assert waveform['config']['fs'] == FS and waveform['config']['fc'] == FC
    assert (waveform['config']['n'], waveform['config']['m']) == (1024, 128)
    truth, reference = point(*meta['truth_llh']), point(*REF_LLH)
    phase_reference = {key: float(geometry(*orbit.state(meta['start_s']),
                       truth if key == 'pod' else reference)[0]) for key, orbit in orbits.items()}
    STATE = meta, orbits, waveform, truth, phase_reference, Path(out)


def work(index):
    meta, orbits, waveform, truth, reference, out = STATE
    launch = meta['start_s'] + index * PERIOD
    iq, t0 = generate(index, launch, waveform, orbits['pod'], truth,
                      [orbits[key] for key in GROUPS], reference['pod'])
    checksum = hashlib.sha256(iq.tobytes()).hexdigest()
    baseline = json.loads((BASELINE / 'frames' / f'{index:05d}.json').read_text())
    assert checksum == baseline['input_iq_sha256'], 'Regenerated IQ differs from frozen Doppler experiment'
    assert t0 == baseline['t0_s'] and len(iq) == baseline['sample_count']
    record = dict(index=index, launch_s=launch, input_iq_sha256=checksum,
                  sample_count=len(iq), t0_s=t0, seed=SEED+index, observations={})
    for key in GROUPS:
        # Every receiver sees precisely the same noisy channel realization.
        try:
            observation = measure_joint(iq, t0, orbits[key], waveform, reference[key], launch)
        except (ValueError, AssertionError, RuntimeError, FloatingPointError) as exc:
            observation = dict(status='receiver_failed', message=str(exc), input_iq_sha256=checksum)
        assert hashlib.sha256(iq.tobytes()).hexdigest() == checksum, 'Receiver modified common IQ'
        assert observation['input_iq_sha256'] == checksum, 'Receiver input hash mismatch'
        old = baseline['observations'][key]
        assert observation['status'] == old['status'], (index, key, 'Doppler status changed')
        if old['status'] == 'ok':
            for field in ('time_s', 'residual_hz', 'predicted_hz', 'time_scale', 'observed_hz', 'variance_hz2'):
                assert np.isclose(observation[field], old[field], rtol=0, atol=1e-9), (index, key, field)
        record['observations'][key] = observation
    count = len(frame_indices(meta))
    if index in (0, count//2, count-1) or any(row['status'] != 'ok' or row.get('timing_status') != 'ok' for row in record['observations'].values()):
        target = out / 'iq' / f'frame_{index:05d}.npz'
        temporary = target.with_suffix('.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, iq=iq, t0_s=t0, launch_s=launch, input_iq_sha256=checksum)
        temporary.replace(target)
    atomic_json(out / 'frames' / f'{index:05d}.json', record)
    return index, {key: row['status'] for key, row in record['observations'].items()}


def cached_frame_valid(out, index, retained):
    try:
        record = json.loads((out / 'frames' / f'{index:05d}.json').read_text())
        valid = record['index'] == index and set(record['observations']) == set(GROUPS)
        valid &= all(row['input_iq_sha256'] == record['input_iq_sha256']
                     for row in record['observations'].values())
        failed = any(row['status'] != 'ok' or row.get('timing_status') != 'ok' for row in record['observations'].values())
        return valid and (not (index in retained or failed) or (out / 'iq' / f'frame_{index:05d}.npz').exists())
    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=ROOT / 'results_joint')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    assert args.workers >= 1
    out = args.out.resolve()
    for sub in ('frames', 'iq'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    current_signature, manifest_path = signature(), out / 'run_manifest.json'
    previous_manifest = {}
    if manifest_path.exists():
        previous_manifest = json.loads(manifest_path.read_text())
        assert previous_manifest['signature'] == current_signature, 'Inputs/source changed; select a new output directory'
        assert previous_manifest['smoke'] or not args.smoke, 'Do not replace a full-run manifest with smoke results'
    else:
        assert not list((out / 'frames').glob('*.json')), 'Unmanifested cached frames cannot be reused safely'
    meta = json.loads((DATA / 'pass.json').read_text())
    indices = frame_indices(meta)
    retained = {indices[0], indices[len(indices)//2], indices[-1]}
    if args.smoke:
        indices = sorted(retained)
    pending = [index for index in indices if not cached_frame_valid(out, index, retained)]
    manifest = dict(status='running', signature=current_signature, expected_frames=len(indices),
                    smoke=args.smoke, groups=list(GROUPS), full_pass_frames=len(frame_indices(meta)),
                    shared_iq=True, identical_baseline_iq=True,
                    timing_observable='Known-sync fractional TOA and public UTC transmit schedule',
                    baseline_observations=str(BASELINE.relative_to(ROOT) / 'observations.csv'),
                    cached_frames=len(indices)-len(pending))
    atomic_json(manifest_path, manifest)
    started = time.monotonic()
    print('FRAMES', len(indices), 'PENDING', len(pending), flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(str(out),)) as pool:
            futures = {pool.submit(work, index): index for index in pending}
            for completed, future in enumerate(as_completed(futures), 1):
                index, statuses = future.result()
                if completed % 25 == 0 or completed == len(pending) or any(value != 'ok' for value in statuses.values()):
                    print('PROGRESS', completed, '/', len(pending), 'frame', index, statuses,
                          'seconds', round(time.monotonic()-started, 1), flush=True)
    rows = []
    for index in indices:
        record = json.loads((out / 'frames' / f'{index:05d}.json').read_text())
        for key in GROUPS:
            rows.append(dict(index=index, group=key, launch_s=record['launch_s'], **record['observations'][key]))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = out / 'observations.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(out / 'observations.csv')
    counts = {key: {status: sum(row['group'] == key and row['status'] == status for row in rows)
                    for status in ('ok', 'receiver_failed')} for key in GROUPS}
    elapsed = time.monotonic() - started
    joint_counts = {key: sum(row['group'] == key and row['status'] == 'ok' and row.get('timing_status') == 'ok' for row in rows) for key in GROUPS}
    manifest.update(status='complete', receiver_counts=counts, joint_valid_counts=joint_counts, wall_seconds=elapsed,
                    elapsed_seconds=elapsed, accumulated_wall_seconds=elapsed+previous_manifest.get('accumulated_wall_seconds', 0),
                    observations_sha256=digest(out / 'observations.csv'))
    atomic_json(manifest_path, manifest)
    print('COMPLETE', counts, 'JOINT_VALID', joint_counts, flush=True)


if __name__ == '__main__':
    main()
