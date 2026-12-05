"""Rebuild a station's complete pass from verified cached orbit source products.

This offline preparation does not use old station observations or old pass times.
POD is used only for signal-generation geometry and selecting the visible pass;
the four estimator ephemerides are independently propagated age-selected TLEs.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from common import ROOT, HEIGHT, REF_LLH, LON_BOUNDS, LAT_BOUNDS, point, digest, dump

DEFAULT_TRUTH = (114.3055, 30.5928, 50.)
AGES = (1, 3, 7, 14)


def validate_station(truth):
    truth = np.asarray(truth, dtype=float)
    if truth.shape != (3,) or not np.isfinite(truth).all():
        raise ValueError('Station must have finite longitude, latitude and ellipsoid height')
    if not (-180 <= truth[0] <= 180 and -90 < truth[1] < 90):
        raise ValueError('Invalid geodetic coordinates')
    if truth[2] != HEIGHT:
        raise ValueError('Station height must match the fixed-height positioning model in common.py')
    if not (LON_BOUNDS[0] < truth[0] < LON_BOUNDS[1] and LAT_BOUNDS[0] < truth[1] < LAT_BOUNDS[1]):
        raise ValueError('Station is outside the declared public positioning bounds; configure common.py first')
    return truth


def select_visible_pass(orbit, truth):
    """Select the maximum-elevation pass in the covered 2024-01-01 UTC day."""
    receiver = point(*truth)
    lon, lat = np.deg2rad(truth[:2])
    up = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    def elevation(t):
        delta = orbit.state(t)[0]-receiver
        return np.rad2deg(np.arcsin(np.clip((delta@up)/np.linalg.norm(delta, axis=-1), -1, 1)))
    lower, upper = max(0., float(orbit.t[0])+1.), min(86400., float(orbit.t[-1])-1.)
    samples = np.arange(lower, upper, 1.)
    if len(samples) < 5:
        raise ValueError('Insufficient cached POD coverage in the target day')
    values = elevation(samples)
    peak0 = float(samples[np.argmax(values)])
    result = minimize_scalar(lambda t: -float(elevation(t)),
        bounds=(max(lower, peak0-2), min(upper, peak0+2)), method='bounded')
    if not result.success or elevation(result.x) <= 0:
        raise ValueError('No visible pass in the cached POD day')
    peak = float(result.x)
    left = np.arange(peak, max(float(orbit.t[0])+1., peak-2500.), -1.)
    right = np.arange(peak, min(float(orbit.t[-1])-1., peak+2500.), 1.)
    li, ri = np.flatnonzero(elevation(left) <= 0), np.flatnonzero(elevation(right) <= 0)
    if not len(li) or not len(ri):
        raise ValueError('Highest pass lacks a full horizon crossing in cached POD; add verified neighboring POD products')
    i, j = int(li[0]), int(ri[0])
    start = float(brentq(elevation, left[i], left[i-1], xtol=1e-8))
    end = float(brentq(elevation, right[j-1], right[j], xtol=1e-8))
    fine = np.arange(np.floor(start)-2, np.ceil(end)+3, .5)
    if not (orbit.t[0] <= fine[0] < fine[-1] <= orbit.t[-1]):
        raise ValueError('Full pass plus interpolation margin exceeds cached POD support')
    return dict(start_s=start, end_s=end, duration_s=end-start, peak_s=peak,
                peak_elevation_deg=float(elevation(peak))), fine


def validate_cached_products(root):
    """Verify cached downloads and reconcile archived SP3 with the source POD."""
    from orbits import load_sp3
    from prepare_orbits import TLE_HASH
    raw = root/'data/raw'
    manifest_path = root/'data/download_manifest.json'
    records = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not isinstance(records, list):
        raise ValueError('Expected original list of cached download records')
    by_name = {record['file']: record for record in records}
    for name in ('Swarm-C_full_history.tle', 'eopc04.1962-now'):
        if name not in by_name or digest(raw/name) != by_name[name]['sha256']:
            raise ValueError('Cached download hash mismatch: '+name)
    if digest(raw/'Swarm-C_full_history.tle') != TLE_HASH:
        raise ValueError('Pinned TLE history hash mismatch')
    sp3_arrays, sp3_records = [], []
    for record in records:
        if not record['file'].endswith('.ZIP'):
            continue
        path = raw/record['file']
        if digest(path) != record['sha256']:
            raise ValueError('Cached POD ZIP hash mismatch: '+record['file'])
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                if member.lower().endswith('.sp3'):
                    sp3 = raw/Path(member).name
                    content = archive.read(member)
                    if not sp3.is_file() or sp3.read_bytes() != content:
                        raise ValueError('Cached SP3 differs from verified ZIP: '+str(sp3))
                    sp3_arrays.append(load_sp3(sp3))
                    sp3_records.append(dict(file=sp3.relative_to(root).as_posix(), sha256=digest(sp3),
                                            source_zip=record['file'], source_zip_sha256=record['sha256']))
    if not sp3_arrays:
        raise ValueError('No verified cached SP3 source')
    sp3_arrays.sort(key=lambda item: item[0][0])
    t = np.concatenate([item[0] for item in sp3_arrays])
    p = np.concatenate([item[1] for item in sp3_arrays])
    v = np.concatenate([item[2] for item in sp3_arrays])
    _, unique = np.unique(t, return_index=True)
    t, p, v = t[unique], p[unique], v[unique]
    source_path = root/'data/orbits.npz'
    with np.load(source_path, allow_pickle=False) as source:
        pod = {key: source[key].copy() for key in ('pod_t', 'pod_p', 'pod_v')}
    if not all(np.array_equal(pod[key], expected) for key, expected in zip(pod, (t, p, v))):
        raise ValueError('Source POD arrays differ from the verified archived SP3 products')
    source = dict(download_manifest_file=manifest_path.relative_to(root).as_posix(),
        download_manifest_sha256=digest(manifest_path),
        consumed_orbit_archive_file=source_path.relative_to(root).as_posix(),
        consumed_orbit_archive_sha256=digest(source_path),
        pod_sp3_files=sp3_records, iers_file='data/raw/eopc04.1962-now',
        iers_sha256=digest(raw/'eopc04.1962-now'),
        tle_history_sha256=TLE_HASH, cached_download_records=records,
        pod_arrays_sha256={key: hashlib.sha256(value.tobytes()).hexdigest() for key,value in pod.items()},
        verified_pod_matches_archived_sp3=True)
    return pod, source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth-lon', type=float, default=DEFAULT_TRUTH[0])
    parser.add_argument('--truth-lat', type=float, default=DEFAULT_TRUTH[1])
    parser.add_argument('--truth-height', type=float, default=DEFAULT_TRUTH[2])
    args = parser.parse_args(argv)
    truth = validate_station([args.truth_lon, args.truth_lat, args.truth_height])
    from orbits import EPOCH, Orbit, propagate, stamp
    from prepare_orbits import TLE_HASH, TLE_URL
    from prepare_tle_ages import parse_history
    from sgp4.io import verify_checksum
    pod, source = validate_cached_products(ROOT)
    selection, fine = select_visible_pass(Orbit(pod['pod_t'], pod['pod_p'], pod['pod_v']), truth)
    start = selection['start_s']
    pass_start = EPOCH+timedelta(seconds=start)
    history = (ROOT/'data/raw/Swarm-C_full_history.tle').read_bytes()
    records = parse_history(history)
    arrays, selected, texts = dict(pod), {}, {}
    for age in AGES:
        cutoff = pass_start-timedelta(days=age)
        eligible = [record for record in records if record[0] <= cutoff]
        if not eligible:
            raise ValueError('No preceding TLE for age '+str(age))
        epoch, line1, line2 = max(eligible, key=lambda item: item[0])
        if line1[9:17].strip() != '13067C' or any(len(line) != 69 for line in (line1,line2)):
            raise ValueError('Unexpected satellite identity or malformed TLE')
        verify_checksum(line1, line2)
        if cutoff-epoch > timedelta(days=2):
            raise ValueError('Requested TLE age has no nearby preceding archived record')
        positions, velocities = propagate((line1,line2), fine, ROOT/'data/raw/eopc04.1962-now')
        if positions.shape != (len(fine),3) or velocities.shape != positions.shape or not all(
                np.isfinite(a).all() for a in (positions,velocities)):
            raise ValueError('Nonfinite or malformed propagated ephemeris')
        key = f'tle{age}'
        arrays.update({key+'_t':fine, key+'_p':positions, key+'_v':velocities})
        texts[age] = ('SWARM C\n'+line1+'\n'+line2+'\n').encode('ascii')
        selected[key] = dict(epoch_utc=epoch.isoformat(), age_days=(pass_start-epoch).total_seconds()/86400,
            cutoff_utc=cutoff.isoformat(), file=f'data/tle_age_comparison/SWARMC_{age}day.tle',
            requested_age_days=age, sha256=hashlib.sha256(texts[age]).hexdigest(),
            satellite_number=39453, international_designator='13067C',
            checksum_valid=True, nearest_before_cutoff=True, sgp4_all_status_zero=True)
    metadata = dict(**selection, start_utc=stamp(start), end_utc=stamp(selection['end_s']),
        truth_llh=truth.tolist(), reference_llh=list(REF_LLH),
        longitude_bounds=list(LON_BOUNDS), latitude_bounds=list(LAT_BOUNDS), mask_deg=0,
        selection='Highest-elevation pass on 2024-01-01 UTC, geometric horizon to horizon, recomputed for station',
        frame_note='POD IGS20 vs ITRS, no additional realization Helmert transform',
        time_note='GPS minus UTC = 18 seconds',
        tle_source='Pinned SOrbitBench public mirror attributed to Space-Track; verified offline cache',
        tle_history_url=TLE_URL, tle_history_sha256=TLE_HASH,
        selection_rule='Latest TLE epoch at or before new station pass start minus each requested age; no result-based selection')
    # Stage every product before changing any canonical input. Parent workflow
    # backs up the previous scene; this script never removes results or raw data.
    with tempfile.TemporaryDirectory(prefix='.station_scene_', dir=ROOT/'data') as temporary:
        stage = Path(temporary)
        def staged(relative):
            path = stage/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            return path
        base_selected = {}
        for age in AGES:
            staged(f'data/tle_age_comparison/SWARMC_{age}day.tle').write_bytes(texts[age])
            if age in (7,14):
                relative = f'data/raw/SWARMC_{age}day.tle'
                staged(relative).write_bytes(texts[age])
                base_selected[f'tle{age}'] = dict(selected[f'tle{age}'], file=relative)
        staged('data/tle_age_comparison/Swarm-C_full_history.tle').write_bytes(history)
        np.savez_compressed(staged('data/orbits.npz'), **{k:v for k,v in arrays.items() if k.startswith(('pod_','tle7_','tle14_'))})
        dump(staged('data/pass.json'), dict(metadata, selected_tles=base_selected))
        np.savez_compressed(staged('data/tle_age_comparison/orbits.npz'), **arrays)
        dump(staged('data/tle_age_comparison/pass.json'), dict(metadata, selected_tles=selected,
            tle_ages_days=list(AGES), original_pass_file='data/pass.json',
            original_pass_sha256=digest(staged('data/pass.json'))))
        manifest = dict(completed_utc=datetime.now(timezone.utc).isoformat(), offline=True,
            reused_inputs=source, station_truth_llh=truth.tolist(), reference_llh=list(REF_LLH),
            selected_tles=selected, source_files={name:digest(ROOT/name) for name in
                ('prepare_station_scene.py','prepare_orbits.py','prepare_tle_ages.py','orbits.py','common.py')},
            propagation=dict(model='SGP4', gravity_constants='WGS72',
                transformation='Astropy TEME to ITRS using cached historical IERS_B table',
                fine_start_s=float(fine[0]), fine_end_s=float(fine[-1]), step_s=.5,
                output_position_unit='m', output_velocity_unit='m/s',
                time_axis='UTC seconds since 2024-01-01T00:00:00+00:00', no_pod_extrapolation=True),
            outputs={path.relative_to(stage).as_posix():digest(path) for path in stage.rglob('*') if path.is_file()})
        dump(staged('data/tle_age_comparison/download_manifest.json'), manifest)
        for path in sorted(stage.rglob('*')):
            if path.is_file():
                target = ROOT/path.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
    print(json.dumps(dict(status='complete', truth_llh=truth.tolist(), reference_llh=list(REF_LLH),
                          **selection), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
