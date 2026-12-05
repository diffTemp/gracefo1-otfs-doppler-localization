"""Propagate raw TLEs with SGP4 WGS72 and compare with raw POD SP3 states."""
import argparse
import csv
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from astropy.utils import iers
from sgp4.io import verify_checksum

from common import ROOT, digest, dump
from orbits import Orbit, load_sp3, propagate, stamp


def norm_statistics(vectors):
    values = np.linalg.norm(vectors, axis=1)
    assert np.isfinite(values).all()
    return dict(mean=float(values.mean()), rms=float(np.sqrt(np.mean(values**2))),
                min=float(values.min()), max=float(values.max()))


def difference_statistics(position_difference, velocity_difference):
    return dict(position_norm_m=norm_statistics(position_difference),
                velocity_norm_m_s=norm_statistics(velocity_difference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results_sgp4_pod')
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    raw = ROOT / 'data/raw'
    paths = {
        'pass_metadata': ROOT / 'data/pass.json',
        'historical_cache': ROOT / 'data/orbits.npz',
        'earth_orientation': raw / 'eopc04.1962-now',
        'propagation_module': ROOT / 'orbits.py',
        'comparison_script': Path(__file__).resolve(),
    }
    meta = json.loads(paths['pass_metadata'].read_text())
    sp3_paths = sorted(raw.glob('SW_OPER_SP3CCOM_2__*.sp3'))
    if not sp3_paths:
        raise FileNotFoundError('No raw SWARM-C POD SP3 product was found')
    for index, path in enumerate(sp3_paths):
        paths[f'pod_sp3_{index}'] = path
    for key in ('tle7', 'tle14'):
        paths[key] = ROOT / meta['selected_tles'][key]['file']
    sources = {name: dict(path=str(path.relative_to(ROOT)), sha256=digest(path))
               for name, path in paths.items()}

    raw_states = [load_sp3(path) for path in sp3_paths]
    pod_t, pod_p, pod_v = [np.concatenate([states[index] for states in raw_states])
                           for index in range(3)]
    order = np.argsort(pod_t)
    pod_t, pod_p, pod_v = pod_t[order], pod_p[order], pod_v[order]
    assert np.all(np.diff(pod_t) > 0), 'Overlapping or duplicate raw POD epochs'
    pod = Orbit(pod_t, pod_p, pod_v)
    elapsed = np.r_[np.arange(0., meta['duration_s'], .2), meta['duration_s']]
    times = meta['start_s'] + elapsed
    assert times[0] == meta['start_s'] and times[-1] == meta['end_s']
    pod_positions, pod_velocities = pod.state(times)
    arrays = dict(pod_t=pod_t, pod_p=pod_p, pod_v=pod_v)
    iers.conf.auto_download = False
    iers.conf.iers_degraded_accuracy = 'error'
    groups = {}
    csv_path = out / 'direct_states.csv'
    with np.load(paths['historical_cache']) as cache, csv_path.open('w', newline='') as stream:
        np.testing.assert_array_equal(pod_t, cache['pod_t'])
        np.testing.assert_array_equal(pod_p, cache['pod_p'])
        np.testing.assert_array_equal(pod_v, cache['pod_v'])
        writer = csv.writer(stream)
        headers = ['group', 'utc', 'utc_seconds_of_day', 'elapsed_s']
        for prefix in ('pod', 'sgp4', 'pod_minus_sgp4'):
            headers += [f'{prefix}_{axis}_m' for axis in 'xyz']
            headers += [f'{prefix}_v{axis}_m_s' for axis in 'xyz']
        writer.writerow(headers)
        for key in ('tle7', 'tle14'):
            lines = [line for line in paths[key].read_text(encoding='ascii').splitlines()
                     if line.startswith(('1 ', '2 '))]
            assert len(lines) == 2 and lines[0].startswith('1 39453') and lines[1].startswith('2 39453')
            verify_checksum(*lines)
            # propagate instantiates Satrec with WGS72 and calls sgp4_array directly
            # at every requested epoch, checking every SGP4 status code.
            positions, velocities = propagate(lines, times, paths['earth_orientation'])
            arrays.update({key+'_t': times, key+'_p': positions, key+'_v': velocities})
            delta_p, delta_v = pod_positions - positions, pod_velocities - velocities

            cached = Orbit(cache[key+'_t'], cache[key+'_p'], cache[key+'_v'])
            cached_p, cached_v = cached.state(times)
            node_p, node_v = propagate(lines, cache[key+'_t'], paths['earth_orientation'])
            node_delta_p = node_p - cache[key+'_p']
            node_delta_v = node_v - cache[key+'_v']
            np.testing.assert_allclose(node_p, cache[key+'_p'], atol=1e-6, rtol=0)
            np.testing.assert_allclose(node_v, cache[key+'_v'], atol=1e-6, rtol=0)
            groups[key] = {
                'satellite_number': 39453,
                'tle_epoch_utc': meta['selected_tles'][key]['epoch_utc'],
                'age_days_at_pass_start': meta['selected_tles'][key]['age_days'],
                'sgp4_status': 'all zero; asserted in orbits.propagate',
                'checksum_valid': True,
                'pod_minus_sgp4': difference_statistics(delta_p, delta_v),
                'direct_minus_cached_interpolation': difference_statistics(
                    positions-cached_p, velocities-cached_v),
                'direct_minus_cached_nodes': difference_statistics(node_delta_p, node_delta_v),
                'cached_node_count': len(cache[key+'_t']),
            }
            states = np.column_stack([times, elapsed, pod_positions, pod_velocities,
                                      positions, velocities, delta_p, delta_v])
            assert np.isfinite(states).all()
            for state in states:
                writer.writerow([key, stamp(state[0]), *state])
    archive_path = out / 'orbits_direct.npz'
    np.savez_compressed(archive_path, **arrays)
    for name, path in paths.items():
        assert digest(path) == sources[name]['sha256'], f'Input changed during comparison: {name}'
    result = {
        'status': 'complete',
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'model': 'SGP4',
        'gravity_constants': 'WGS72',
        'sgp4_version': version('sgp4'),
        'astropy_version': version('astropy'),
        'propagation': 'Raw two-line elements -> Satrec.twoline2rv(WGS72) -> sgp4_array(jd1, jd2)',
        'frame_handling': 'SGP4 TEME km and km/s -> ITRS m and m/s using saved historical IERS-B',
        'comparison_frame': 'ITRS',
        'difference_sign': 'POD minus SGP4-propagated TLE',
        'time_handling': 'Propagation uses UTC. Raw SP3 GPS epochs converted to UTC with GPS-UTC = 18 s.',
        'pod_units': 'SP3 positions km -> m; velocities dm/s -> m/s',
        'pod_interpolation': 'Cubic Hermite interpolation with supplied SP3 velocities, no extrapolation',
        'input_realization': meta.get('frame_note'),
        'sampling': dict(start_utc=meta['start_utc'], end_utc=meta['end_utc'],
                         duration_s=meta['duration_s'], nominal_step_s=.2,
                         samples_per_group=len(times), exact_endpoint_included=True),
        'sources': sources,
        'verification': dict(raw_pod_matches_historical_cache=True,
                             historical_node_reproduction_position_tolerance_m=1e-6,
                             historical_node_reproduction_velocity_tolerance_m_s=1e-6,
                             iers_auto_download=False, orbit_extrapolation=False),
        'outputs': {path.name: digest(path) for path in (csv_path, archive_path)},
        'groups': groups,
    }
    dump(out / 'direct_comparison.json', result)
    print(json.dumps(groups, indent=2), flush=True)
    print('DIRECT SGP4 COMPARISON PASSED', flush=True)


if __name__ == '__main__':
    main()
