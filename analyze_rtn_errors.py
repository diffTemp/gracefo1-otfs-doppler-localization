"""Compare POD minus TLE states in the RTN frame defined by the POD GCRS orbit."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import CartesianDifferential, CartesianRepresentation, GCRS, ITRS
from astropy.time import Time
from astropy.utils import iers

from common import ROOT, digest, dump
from orbits import load_orbits


def statistics(values):
    values = np.asarray(values)
    assert np.isfinite(values).all()
    return dict(mean=float(np.mean(values)), rms=float(np.sqrt(np.mean(values**2))),
                min=float(np.min(values)), max=float(np.max(values)))


def cartesian_state(frame):
    return (frame.cartesian.xyz.to_value(u.m).T,
            frame.cartesian.differentials['s'].d_xyz.to_value(u.m / u.s).T)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results_pod')
    parser.add_argument('--orbit-file', type=Path, default=ROOT / 'data/orbits.npz')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source_paths = {
        'orbits': args.orbit_file.resolve(),
        'pass_metadata': ROOT / 'data/pass.json',
        'historical_iers_b': ROOT / 'data/raw/eopc04.1962-now',
        'analysis_script': Path(__file__).resolve(),
        'orbit_interpolator': ROOT / 'orbits.py',
        'common': ROOT / 'common.py',
    }
    sources = {name: dict(path=str(path.relative_to(ROOT)), sha256=digest(path))
               for name, path in source_paths.items()}
    meta = json.loads(source_paths['pass_metadata'].read_text())
    elapsed = np.r_[np.arange(0., meta['duration_s'], .2), meta['duration_s']]
    seconds = meta['start_s'] + elapsed
    assert seconds[0] == meta['start_s'] and seconds[-1] == meta['end_s']
    assert np.all(np.diff(seconds) > 0)
    times = Time('2024-01-01T00:00:00', scale='utc') + seconds * u.s

    iers.conf.auto_download = False
    iers.conf.iers_degraded_accuracy = 'error'
    earth_orientation = iers.IERS_B.open(str(source_paths['historical_iers_b']))
    # Astropy obtains coordinate velocities with short finite differences in time.
    # Require EOP coverage for that neighbourhood as well as all sample epochs.
    covered_times = Time('2024-01-01T00:00:00', scale='utc') + np.r_[seconds[0]-1, seconds, seconds[-1]+1] * u.s
    _, ut1_status = earth_orientation.ut1_utc(covered_times, return_status=True)
    _, _, polar_status = earth_orientation.pm_xy(covered_times, return_status=True)
    assert np.all(ut1_status >= 0) and np.all(polar_status >= 0)
    orbits = load_orbits(source_paths['orbits'])
    gcrs_states, itrs_states, roundtrip = {}, {}, {}
    with iers.earth_orientation_table.set(earth_orientation):
        for key in ('pod', 'tle7', 'tle14'):
            positions, velocities = orbits[key].state(seconds)
            assert np.isfinite(positions).all() and np.isfinite(velocities).all()
            terrestrial = ITRS(CartesianRepresentation(
                positions.T * u.m,
                differentials=CartesianDifferential(velocities.T * u.m / u.s)), obstime=times)
            celestial = terrestrial.transform_to(GCRS(obstime=times))
            restored_p, restored_v = cartesian_state(celestial.transform_to(ITRS(obstime=times)))
            position_error = np.linalg.norm(restored_p - positions, axis=1)
            velocity_error = np.linalg.norm(restored_v - velocities, axis=1)
            assert position_error.max() < 1e-4
            assert velocity_error.max() < 1e-3
            roundtrip[key] = dict(max_position_error_m=float(position_error.max()),
                                  max_velocity_error_m_s=float(velocity_error.max()))
            itrs_states[key] = positions, velocities
            gcrs_states[key] = cartesian_state(celestial)

    pod_p, pod_v = gcrs_states['pod']
    radial = pod_p / np.linalg.norm(pod_p, axis=1)[:, None]
    angular_momentum = np.cross(pod_p, pod_v)
    normal = angular_momentum / np.linalg.norm(angular_momentum, axis=1)[:, None]
    along_track = np.cross(normal, radial)
    basis = np.stack([radial, along_track, normal], axis=1)
    orthogonality_error = float(np.max(abs(basis @ basis.swapaxes(1, 2) - np.eye(3))))
    determinant_error = float(np.max(abs(np.linalg.det(basis) - 1)))
    assert orthogonality_error < 1e-12 and determinant_error < 1e-12
    along_track_speed = np.sum(pod_v * along_track, axis=1)
    assert np.all(along_track_speed > 0)

    groups, preservation_checks = {}, {}
    csv_path = out / 'rtn_errors.csv'
    with csv_path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['group', 'elapsed_s', 'utc_seconds_of_day', 'dr_R_m', 'dr_T_m', 'dr_N_m',
                         'dr_norm_m', 'dv_R_m_s', 'dv_T_m_s', 'dv_N_m_s', 'dv_norm_m_s',
                         'equivalent_along_track_time_s'])
        for key in ('tle7', 'tle14'):
            tle_p, tle_v = gcrs_states[key]
            delta_p, delta_v = pod_p - tle_p, pod_v - tle_v
            projected_p = np.einsum('nij,nj->ni', basis, delta_p)
            projected_v = np.einsum('nij,nj->ni', basis, delta_v)
            norm_p = np.linalg.norm(delta_p, axis=1)
            norm_v = np.linalg.norm(delta_v, axis=1)
            itrs_norm_p = np.linalg.norm(itrs_states['pod'][0] - itrs_states[key][0], axis=1)
            position_frame_error = float(np.max(abs(norm_p - itrs_norm_p)))
            position_projection_error = float(np.max(abs(norm_p - np.linalg.norm(projected_p, axis=1))))
            velocity_projection_error = float(np.max(abs(norm_v - np.linalg.norm(projected_v, axis=1))))
            assert position_frame_error < 1e-5
            assert position_projection_error < 1e-7 and velocity_projection_error < 1e-9
            equivalent_time = projected_p[:, 1] / along_track_speed
            data = np.column_stack([elapsed, seconds, projected_p, norm_p, projected_v, norm_v,
                                    equivalent_time])
            assert np.isfinite(data).all()
            for row in data:
                writer.writerow([key, *row])
            group = dict(tle_age_days=meta['selected_tles'][key]['age_days'],
                         position_norm_m=statistics(norm_p), velocity_norm_m_s=statistics(norm_v),
                         along_track_position_energy_fraction=float(np.sum(projected_p[:, 1]**2) / np.sum(norm_p**2)),
                         equivalent_along_track_time_s=statistics(equivalent_time))
            for index, axis in enumerate(('R', 'T', 'N')):
                group[f'position_{axis}_m'] = statistics(projected_p[:, index])
                group[f'velocity_{axis}_m_s'] = statistics(projected_v[:, index])
            groups[key] = group
            preservation_checks[key] = dict(position_norm_itrs_gcrs_max_difference_m=position_frame_error,
                                            position_projection_norm_max_difference_m=position_projection_error,
                                            velocity_projection_norm_max_difference_m_s=velocity_projection_error)

    for name, path in source_paths.items():
        assert digest(path) == sources[name]['sha256'], f'Source changed during analysis: {name}'
    report = dict(
        status='complete', generated_utc=datetime.now(timezone.utc).isoformat(),
        definitions={
            'difference_sign': 'POD minus TLE',
            'reference_orbit': 'POD', 'inertial_frame': 'GCRS', 'input_frame': 'ITRS',
            'R': 'POD position unit vector, outward radial',
            'N': 'Unit vector of POD position cross GCRS velocity, positive orbital normal',
            'T': 'N cross R, prograde transverse direction',
            'position_error': 'POD minus TLE position projected onto the POD RTN basis',
            'velocity_error': 'POD minus TLE GCRS velocity projected onto the POD RTN basis. Derivatives of RTN position components also contain the RTN basis rotation.',
            'equivalent_along_track_time_s': 'dr_T / POD transverse speed. First-order along-orbit phase diagnostic. Positive indicates the TLE is behind POD along T. Interpreting it as a timestamp error requires separate evidence.',
            'statistics': 'Arithmetic statistics over the shared 0.2-second sample grid and exact final endpoint',
            'input_realization': meta.get('frame_note'),
        },
        sampling=dict(start_utc=meta['start_utc'], end_utc=meta['end_utc'], duration_s=meta['duration_s'],
                      nominal_step_s=.2, samples_per_group=len(seconds), exact_endpoint_included=True),
        sources=sources,
        verification=dict(status='passed', orbit_extrapolation=False, iers_auto_download=False,
                          iers_coverage_with_one_second_margin=True,
                          iers_ut1_statuses=np.unique(ut1_status).tolist(),
                          iers_polar_motion_statuses=np.unique(polar_status).tolist(),
                          basis_max_orthogonality_error=orthogonality_error,
                          basis_max_determinant_error=determinant_error,
                          itrs_gcrs_roundtrip=roundtrip, norm_preservation=preservation_checks),
        csv_sha256=digest(csv_path), groups=groups)
    dump(out / 'rtn_errors_summary.json', report)
    print(json.dumps(groups, indent=2), flush=True)
    print('RTN CHECKS PASSED', flush=True)


if __name__ == '__main__':
    main()
