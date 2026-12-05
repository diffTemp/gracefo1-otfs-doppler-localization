"""Prepare 1/3/7/14-day TLEs for the previously selected SWARM-C pass.

The original POD, pass selection and historical IERS table are reused unchanged.
Every invocation downloads and verifies the pinned public TLE mirror again.
"""
import hashlib
import json
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np
from sgp4.io import verify_checksum

from common import ROOT, digest, dump
from orbits import EPOCH, propagate
from prepare_orbits import TLE_HASH, TLE_URL


AGES_DAYS = (1, 3, 7, 14)
DATA_DIR = ROOT / 'data/tle_age_comparison'
MIRROR_COMMIT = TLE_URL.split('/')[5]


def parse_history(content):
    """Parse the fixed two-line archive without reordering or repairing records."""
    lines = content.decode('ascii').splitlines()
    if len(lines) % 2:
        raise ValueError('Historical TLE archive has an incomplete pair')
    records = []
    for line1, line2 in zip(lines[::2], lines[1::2]):
        if not (line1.startswith('1 39453') and line2.startswith('2 39453')):
            raise ValueError('Historical archive contains an unexpected satellite')
        year = int(line1[18:20])
        year += 2000 if year < 57 else 1900
        epoch = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
            days=float(line1[20:32]) - 1)
        records.append((epoch, line1, line2))
    if not records:
        raise ValueError('Historical TLE archive is empty')
    return records


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pass_path = ROOT / 'data/pass.json'
    orbit_path = ROOT / 'data/orbits.npz'
    eop_path = ROOT / 'data/raw/eopc04.1962-now'
    original_pass = json.loads(pass_path.read_text(encoding='utf-8'))
    start, end = original_pass['start_s'], original_pass['end_s']
    pass_start = EPOCH + timedelta(seconds=start)
    fine = np.arange(np.floor(start) - 2, np.ceil(end) + 3, .5)

    with np.load(orbit_path, allow_pickle=False) as original_orbits:
        arrays = {key: original_orbits[key].copy()
                  for key in ('pod_t', 'pod_p', 'pod_v')}
    if not (arrays['pod_t'][0] <= fine[0] < fine[-1] <= arrays['pod_t'][-1]):
        raise ValueError('Existing POD does not cover the full pass and interpolation margin')
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError('Existing POD contains nonfinite values')

    with urllib.request.urlopen(TLE_URL, timeout=90) as response:
        content = response.read()
    retrieved_utc = datetime.now(timezone.utc).isoformat()
    history_hash = hashlib.sha256(content).hexdigest()
    if history_hash != TLE_HASH:
        raise ValueError(f'Pinned TLE hash mismatch: {history_hash}')
    history_path = DATA_DIR / 'Swarm-C_full_history.tle'
    history_path.write_bytes(content)
    records = parse_history(content)

    selected = {}
    selected_checks = {}
    for days in AGES_DAYS:
        cutoff = pass_start - timedelta(days=days)
        eligible = [record for record in records if record[0] <= cutoff]
        if not eligible:
            raise ValueError(f'No TLE at or before {cutoff.isoformat()}')
        epoch, line1, line2 = max(eligible, key=lambda record: record[0])
        if (line1[2:7] != '39453' or line2[2:7] != '39453'
                or line1[9:17].strip() != '13067C'):
            raise ValueError(f'Wrong SWARM-C identity for the {days}-day TLE')
        if any(len(line) != 69 or not line[68].isdigit() for line in (line1, line2)):
            raise ValueError(f'Missing or malformed {days}-day TLE checksum')
        verify_checksum(line1, line2)
        age_days = (pass_start - epoch).total_seconds() / 86400
        if age_days < days or any(epoch < record[0] <= cutoff for record in records):
            raise ValueError(f'TLE selection is not the nearest preceding {days}-day epoch')
        key = f'tle{days}'
        selected_text = 'SWARM C\n' + line1 + '\n' + line2 + '\n'
        matches_original = None
        if days in (7, 14):
            old_path = ROOT / original_pass['selected_tles'][key]['file']
            matches_original = old_path.read_text(encoding='ascii').splitlines() == selected_text.splitlines()
            if not matches_original:
                raise ValueError(f'{days}-day TLE differs from the original paired experiment')
        tle_path = DATA_DIR / f'SWARMC_{days}day.tle'
        tle_path.write_bytes(selected_text.encode('ascii'))

        # propagate enforces zero SGP4 status and validates TEME/ITRS round trip.
        pos, vel = propagate((line1, line2), fine, eop_path)
        if pos.shape != (len(fine), 3) or vel.shape != pos.shape:
            raise ValueError(f'Unexpected propagated shape for {key}')
        if not np.isfinite(pos).all() or not np.isfinite(vel).all():
            raise ValueError(f'Nonfinite propagated state for {key}')
        arrays.update({key + '_t': fine, key + '_p': pos, key + '_v': vel})
        selected[key] = dict(
            epoch_utc=epoch.isoformat(), age_days=age_days,
            cutoff_utc=cutoff.isoformat(), file=tle_path.relative_to(ROOT).as_posix())
        selected_checks[key] = dict(
            **selected[key], requested_age_days=days, sha256=digest(tle_path),
            satellite_number=39453, international_designator='13067C',
            checksum_valid=True, nearest_before_cutoff=True,
            matches_original_7_or_14_day_tle=matches_original,
            sgp4_all_status_zero=True)
        print(f'{key}: epoch={epoch.isoformat()} age={age_days:.9f} days', flush=True)

    output_orbits = DATA_DIR / 'orbits.npz'
    np.savez_compressed(output_orbits, **arrays)
    output_pass = dict(original_pass)
    output_pass.update(
        selected_tles=selected, tle_ages_days=list(AGES_DAYS),
        tle_source='Pinned SOrbitBench public mirror attributed to Space-Track; not authenticated directly',
        tle_history_url=TLE_URL, tle_history_sha256=history_hash,
        original_pass_file=pass_path.relative_to(ROOT).as_posix(),
        original_pass_sha256=digest(pass_path),
        selection_rule='Latest TLE epoch at or before original pass start minus each requested age; no result-based selection')
    dump(DATA_DIR / 'pass.json', output_pass)

    original_manifest = ROOT / 'data/download_manifest.json'
    manifest = dict(
        completed_utc=datetime.now(timezone.utc).isoformat(),
        tle_download=dict(
            file=history_path.relative_to(ROOT).as_posix(), url=TLE_URL,
            mirror_commit=MIRROR_COMMIT, sha256=history_hash,
            expected_sha256=TLE_HASH, retrieved_utc=retrieved_utc, bytes=len(content),
            source='SOrbitBench public mirror, not a direct authenticated Space-Track download'),
        reused_inputs=dict(
            pass_file=pass_path.relative_to(ROOT).as_posix(), pass_sha256=digest(pass_path),
            pod_orbit_file=orbit_path.relative_to(ROOT).as_posix(), pod_orbit_sha256=digest(orbit_path),
            pod_sp3_files=[dict(file=path.relative_to(ROOT).as_posix(), sha256=digest(path))
                           for path in sorted((ROOT / 'data/raw').glob('*.sp3'))],
            iers_file=eop_path.relative_to(ROOT).as_posix(), iers_sha256=digest(eop_path),
            original_download_manifest_file=original_manifest.relative_to(ROOT).as_posix(),
            original_download_manifest_sha256=digest(original_manifest)),
        selected_tles=selected_checks,
        propagation=dict(
            model='SGP4', gravity_constants='WGS72',
            transformation='Astropy TEME to ITRS with the original historical IERS_B table',
            output_position_unit='m', output_velocity_unit='m/s',
            time_axis='UTC seconds since 2024-01-01T00:00:00+00:00',
            fine_start_s=float(fine[0]), fine_end_s=float(fine[-1]), step_s=.5,
            no_pod_extrapolation=True,
            implementation_file='orbits.py', implementation_sha256=digest(ROOT / 'orbits.py')),
        outputs=dict(orbits_sha256=digest(output_orbits),
                     pass_sha256=digest(DATA_DIR / 'pass.json')))
    dump(DATA_DIR / 'download_manifest.json', manifest)
    print(f'Prepared {len(AGES_DAYS)} TLE ages in {DATA_DIR}', flush=True)


if __name__ == '__main__':
    main()
