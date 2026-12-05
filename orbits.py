"""Orbit handling only: no ground truth is available to receiver/solver modules."""
from datetime import datetime, timedelta, timezone
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from astropy import units as u
from astropy.coordinates import TEME, ITRS, CartesianRepresentation, CartesianDifferential
from astropy.time import Time
from astropy.utils import iers
from sgp4.api import Satrec, WGS72

EPOCH = datetime(2024, 1, 1, tzinfo=timezone.utc)

def stamp(seconds):
    return (EPOCH+timedelta(seconds=float(seconds))).isoformat()

def load_sp3(path, expected_mission=None, sat_id='L49'):
    """Legacy SP3 orbit reader retained from Swarm-C v2; unused by GRACE-FO GNV1B/CPF pipeline."""
    lines = path.read_text(encoding='ascii').splitlines()
    if expected_mission is not None:
        assert expected_mission in '\n'.join(lines[:25])
    assert lines[0][46:51] == 'IGS20' and lines[12][9:12] == 'GPS'
    ts, ps, vs = [], [], []
    p_prefix, v_prefix = f'P{sat_id}', f'V{sat_id}'
    for line in lines:
        if line.startswith('*'):
            a = line[1:].split()
            # GPS is ahead of UTC by 18 seconds throughout this experiment.
            dt = datetime(*map(int, a[:5]), tzinfo=timezone.utc)+timedelta(seconds=float(a[5])-18)
        elif line.startswith(p_prefix):
            ts.append((dt-EPOCH).total_seconds())
            ps.append([float(line[4+14*j:18+14*j])*1000 for j in range(3)])
        elif line.startswith(v_prefix):
            vs.append([float(line[4+14*j:18+14*j])*.1 for j in range(3)])
    t,p,v = np.array(ts),np.array(ps),np.array(vs)
    assert len(t)==len(p)==len(v) and len(t)>8000
    assert np.all(np.diff(t)==10) and np.isfinite(p).all() and np.isfinite(v).all()
    assert np.all((np.linalg.norm(p,axis=1)>6.7e6)&(np.linalg.norm(p,axis=1)<7.1e6))
    return t,p,v

class Orbit:
    def __init__(self, t, p, v):
        self.t = np.asarray(t)
        self.spline = CubicHermiteSpline(t, p, v, extrapolate=False)
    def state(self, t):
        t = np.asarray(t)
        if np.any(t<self.t[0]) or np.any(t>self.t[-1]):
            raise ValueError('Orbit extrapolation prohibited')
        return self.spline(t), self.spline(t, 1)

def propagate(lines, t, eop_path):
    sat = Satrec.twoline2rv(*lines, WGS72)
    times = Time(EPOCH)+np.asarray(t)*u.s
    errors,p,v = sat.sgp4_array(times.jd1, times.jd2)
    assert not np.any(errors), np.unique(errors)
    teme = TEME(CartesianRepresentation(p.T*u.km, differentials=CartesianDifferential(v.T*u.km/u.s)), obstime=times)
    iers.conf.auto_download = False
    with iers.earth_orientation_table.set(iers.IERS_B.open(str(eop_path))):
        itrs = teme.transform_to(ITRS(obstime=times))
        back = itrs.transform_to(TEME(obstime=times))
    assert np.max(np.linalg.norm(back.cartesian.xyz.to_value(u.m).T-p*1000,axis=1))<1e-3
    return itrs.cartesian.xyz.to_value(u.m).T, itrs.cartesian.differentials['s'].d_xyz.to_value(u.m/u.s).T

def load_orbits(path):
    z = np.load(path)
    return {key:Orbit(z[key+'_t'],z[key+'_p'],z[key+'_v']) for key in ('pod','tle7','tle14')}
