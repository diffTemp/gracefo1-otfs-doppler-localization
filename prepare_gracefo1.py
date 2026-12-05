"""Pinned GRACE-FO-1 scene for the isolated Wuhan v2 pipeline copy."""
from datetime import datetime, timedelta, timezone
import numpy as np
from scipy.interpolate import make_interp_spline
from sgp4.io import verify_checksum
from common import ROOT, REF_LLH, LON_BOUNDS, LAT_BOUNDS, digest, dump
from orbits import EPOCH, Orbit, propagate, stamp
from prepare_station_scene import DEFAULT_TRUTH, AGES, select_visible_pass


def main():
    raw = ROOT/'data/raw'
    target = ROOT/'data/tle_age_comparison'
    gnv = raw/'GNV1B_2024-01-01_C_04.txt'
    history = raw/'gracefo1.tle'
    cpf = raw/'gracefo1_cpf_231231_36501.gfz'
    hashes = ['0d9008b2564d09714b8ea7216fd51c7fc338a1313c8b804ebed6518559fb7732',
              '0f59e7225bf8490e5af3cb51bccdefc963a6b98ebb18da989036794a26c4fb51',
              'cecf2fdbcbc4b7e9552a0ed49d8caac16526252c0b9ff2a5d1bf87ef9a4922d9']
    if [digest(path) for path in (gnv, history, cpf)] != hashes:
        raise ValueError('Unexpected source product')
    rows = [line.split() for line in gnv.read_text().split('# End of YAML header\n')[1].splitlines()]
    if any(row[1:3] != ['C', 'E'] or row[-1] != '00000000' for row in rows):
        raise ValueError('Unexpected GNV satellite, frame or quality flag')
    origin = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
    times = np.array([int(row[0]) for row in rows]) - (EPOCH-origin).total_seconds() - 18
    if not np.all(np.diff(times) == 1):
        raise ValueError('GNV gap')
    pos = np.array([row[3:6] for row in rows], float)
    vel = np.array([row[9:12] for row in rows], float)
    scene, fine = select_visible_pass(Orbit(times, pos, vel), DEFAULT_TRUTH)
    arrays = dict(pod_t=times, pod_p=pos, pod_v=vel)
    start = EPOCH + timedelta(seconds=scene['start_s'])
    lines = history.read_text().splitlines()
    candidates = []
    if len(lines) % 2:
        raise ValueError('Incomplete TLE pair')
    for first, second in zip(lines[::2], lines[1::2]):
        if not first.startswith('1 43476U 18047A') or not second.startswith('2 43476'):
            raise ValueError('Unexpected TLE identity')
        epoch = datetime(2000+int(first[18:20]), 1, 1, tzinfo=timezone.utc)+timedelta(days=float(first[20:32])-1)
        candidates.append((epoch, first, second))
    selected = {}
    for age in AGES:
        cutoff = start-timedelta(days=age)
        epoch, first, second = max(item for item in candidates if item[0] <= cutoff)
        verify_checksum(first, second)
        if cutoff-epoch > timedelta(days=2):
            raise ValueError('TLE too old for group')
        key = f'tle{age}'
        arrays[key+'_p'], arrays[key+'_v'] = propagate((first, second), fine, raw/'eopc04.1962-now')
        arrays[key+'_t'] = fine
        selected[key] = dict(epoch_utc=epoch.isoformat(), age_days=(start-epoch).total_seconds()/86400, lines=[first, second])
    lines = cpf.read_text().splitlines()
    header = lines[0].split()
    issued = datetime(*map(int, header[4:8]), tzinfo=timezone.utc)
    if header[-1] != 'gracefo1' or lines[1].split()[3] != '43476' or issued+timedelta(hours=1) > start:
        raise ValueError('Invalid CPF satellite or issue hour')
    points = np.array([line.split()[2:8] for line in lines if line.startswith('10 0 ')], float)
    cpf_times = (points[:,0]-60310)*86400+points[:,1]
    if not (cpf_times[4] < fine[0] < fine[-1] < cpf_times[-5]) or not np.all(np.diff(cpf_times)==120):
        raise ValueError('CPF lacks contiguous padded support')
    spline = make_interp_spline(cpf_times, points[:,3:6], k=7)
    arrays.update(cpf_t=fine, cpf_p=spline(fine), cpf_v=spline(fine, 1))
    target.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target/'orbits.npz', **arrays)
    dump(target/'pass.json', dict(**scene, satellite='GRACE-FO-1', norad=43476, truth_llh=DEFAULT_TRUTH,
        reference_llh=REF_LLH, longitude_bounds=LON_BOUNDS, latitude_bounds=LAT_BOUNDS,
        start_utc=stamp(scene['start_s']), end_utc=stamp(scene['end_s']), selected_tles=selected,
        cpf_issue_hour_utc=issued.isoformat(), truth_source=gnv.name, cpf_source=cpf.name,
        cpf_age_days_from_issue_hour=(start-issued).total_seconds()/86400,
        cpf_archive_last_modified_utc='2023-12-31T04:21:54+00:00',
        cpf_archive_url=f'https://edc.dgfi.tum.de/pub/slr/cpf_predicts_v2/2023/gracefo1/{cpf.name}',
        source_sha256={path.name:digest(path) for path in (gnv, history, cpf, raw/'eopc04.1962-now')},
        tle_note='Epoch cutoff; publication timestamps unavailable in mirror'))


if __name__ == '__main__':
    main()
