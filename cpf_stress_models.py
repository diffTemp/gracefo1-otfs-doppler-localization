"""Propagation, independent oscillator histories and five-state single-pass positioning."""
from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares

from common import C, FC, REF_LLH, geometry, point


def axes(lon, lat):
    l,p = np.deg2rad([lon,lat])
    return np.array([[-np.sin(l),np.cos(l),0],
                     [-np.sin(p)*np.cos(l),-np.sin(p)*np.sin(l),np.cos(p)],
                     [np.cos(p)*np.cos(l),np.cos(p)*np.sin(l),np.sin(p)]])


def look(p, station, basis):
    d = p-station
    enu = d @ basis.T
    return np.rad2deg(np.arctan2(enu[...,2],np.hypot(enu[...,0],enu[...,1]))), np.rad2deg(np.arctan2(enu[...,0],enu[...,1]))%360


def atmosphere(t,p,station,basis,lon,lat):
    """Synthetic Klobuchar coefficients (GPS L1 scaled to carrier) and Saastamoinen neutral delay."""
    el,az = look(p,station,basis)
    e = np.maximum(2.,el)/180
    a = np.deg2rad(az)
    psi = .0137/(e+.11)-.022
    phi = np.clip(lat/180+psi*np.cos(a),-.416,.416)
    lam = lon/180+psi*np.sin(a)/np.cos(np.pi*phi)
    mag = phi+.064*np.cos(np.pi*(lam-1.617))
    local = (np.asarray(t)+18+43200*lam)%86400
    amplitude = np.maximum(0,2.5e-8+1.5e-8*mag)
    period = np.maximum(72000,95000-30000*mag)
    x = 2*np.pi*(local-50400)/period
    delay = 5e-9+np.where(abs(x)<1.57,amplitude*(1-x*x/2+x**4/24),0.)
    ion = C*(1575.42e6/FC)**2*(1+16*(.53-e)**3)*delay
    # A prescribed time-varying TEC perturbation, common to scenario and nominal climatology.
    ion *= 1+.06*np.sin(2*np.pi*np.asarray(t)/210)
    pressure,temp,water = 1007.,293.15,12.
    zhd = .0022768*pressure/(1-.00266*np.cos(2*np.deg2rad(lat))-.00028*.05)
    zwd = .002277*(1255/temp+.05)*water
    neutral = (zhd+zwd)/np.sin(np.pi*e)
    return ion,neutral


class Clock:
    def __init__(self, start, stop, bias_m, fractional_rate, adev, rng):
        dt = .25
        t = np.arange(start,stop+dt*2,dt)
        y = fractional_rate+np.r_[0,np.cumsum(rng.normal(0,np.sqrt(3*dt)*adev,len(t)-1))]
        bias = bias_m/C+np.r_[0,np.cumsum((y[:-1]+y[1:])*dt/2)]
        self.spline = CubicHermiteSpline(t,bias,y,extrapolate=False)


REF = point(*REF_LLH)
BASIS = axes(*REF_LLH[:2])
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def ecef_to_height_and_normal(pos):
    """Exact WGS84 ellipsoidal height (m) and outward unit normal at ECEF pos."""
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    p = float(np.hypot(x, y))
    lon = float(np.arctan2(y, x))
    lat = float(np.arctan2(z, p * (1.0 - WGS84_E2)))
    for _ in range(4):
        sin_lat = np.sin(lat)
        n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        lat = float(np.arctan2(z + WGS84_E2 * n * sin_lat, p))
    sin_lat, cos_lat = float(np.sin(lat)), float(np.cos(lat))
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    h = (p / cos_lat - n) if abs(cos_lat) > 1e-6 else (abs(z) / abs(sin_lat) - n * (1.0 - WGS84_E2))
    normal = np.array([cos_lat * np.cos(lon), cos_lat * np.sin(lon), sin_lat], dtype=float)
    return float(h), normal


ATM_CORRECTION = .77
# Public nominal oscillator, propagation-residual, and acquisition-gate priors (no truth inputs).
NOMINAL_CLOCK_ADEV = 1.5e-10
NOMINAL_ATM_RESIDUAL_SIGMA = 0.25
MULTIPATH_DOPPLER_FLOOR_HZ = 8.0
DOPPLER_HUBER_Z = 2.5
RANGE_HUBER_Z = 3.0
RANGE_SIGMA_FLOOR_M = 1.0
# Matches the 100 km coarse site uncertainty in cpf_stress_iq.receive(); ±25 km vertical sanity gate
# avoids artificially rejecting valid mid-pass vertical excursions while blocking underground divergences.
HORIZ_GATE_M = 1.0e5
VERT_GATE_M = 2.5e4
LATERAL_SEED_OFFSET_M = 5.0e4
# Public design-matrix conditioning gate: rejects short-arc near-degenerate early fixes (cond ~1e5-1e8).
MAX_CONDITION = 5.0e4


@dataclass(frozen=True)
class SolverConfig:
    """Configurable public priors and solver gates (no truth inputs)."""
    atm_correction: float = ATM_CORRECTION
    nominal_clock_adev: float = NOMINAL_CLOCK_ADEV
    nominal_atm_residual_sigma: float = NOMINAL_ATM_RESIDUAL_SIGMA
    multipath_doppler_floor_hz: float = MULTIPATH_DOPPLER_FLOOR_HZ
    doppler_huber_z: float = DOPPLER_HUBER_Z
    range_huber_z: float = RANGE_HUBER_Z
    range_sigma_floor_m: float = RANGE_SIGMA_FLOOR_M
    horiz_gate_m: float = HORIZ_GATE_M
    vert_gate_m: float = VERT_GATE_M
    lateral_seed_offset_m: float = LATERAL_SEED_OFFSET_M
    max_condition: float = MAX_CONDITION
    use_range_quality_weight: bool = True
    # Optional public DEM Gaussian prior on WGS84 ellipsoidal height: h ~ N(dem_height_m, dem_sigma_m^2).
    # None disables the altitude prior (free-altitude mode).
    dem_height_m: float = REF_LLH[2]
    dem_sigma_m: Optional[float] = None
    # Public multi-start GLRT ambiguity gate: reject when a distinct basin (>10 km away) has dCost < 1.5.
    ambiguity_sep_m: float = 1.0e4
    ambiguity_min_dcost: float = 1.5
    # Sparse Factor Graph Optimization (FGO) parameters
    solver_mode: str = "gls"  # "gls" | "fgo" | "fgo_sliding"
    robust_kernel: str = "cauchy"  # "cauchy" | "huber" | "none"
    use_cross_cov: bool = True
    fgo_window_size: int = 30
    max_horiz_sigma_m: Optional[float] = None


DEFAULT_SOLVER_CONFIG = SolverConfig()


def precompute_observations(obs, cpf):
    """Precompute per-frame CPF states and public coarse-location atmospheric terms once per pass."""
    pilots = [r for r in obs if r.get("pilot", True)]
    if not pilots:
        return {}
    t = np.array([r["time_s"] for r in pilots], dtype=float)
    pf, vf = cpf.state(t)
    ip, np_ = atmosphere(t + .25, cpf.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
    im, nm = atmosphere(t - .25, cpf.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
    atm_f_unit = (FC / C) * ((np_ - ip) - (nm - im)) / .5

    joint_idx = [k for k, r in enumerate(pilots) if r["joint"]]
    pr_map = {}
    atm_r_map = {}
    if joint_idx:
        tr = np.array([pilots[k]["range_time_s"] for k in joint_idx], dtype=float)
        pr = cpf.state(tr)[0]
        i, n = atmosphere(tr, pr, REF, BASIS, *REF_LLH[:2])
        atm_r = i + n
        for m, k in enumerate(joint_idx):
            pr_map[k] = pr[m]
            atm_r_map[k] = float(atm_r[m])

    def _obs_key(r):
        return (float(r["time_s"]), float(r["range_time_s"]) if r.get("joint") else None)

    cache = {}
    for k, r in enumerate(pilots):
        entry = dict(pf=pf[k], vf=vf[k], atm_f_unit=float(atm_f_unit[k]))
        if k in pr_map:
            entry["pr"] = pr_map[k]
            entry["atm_r_unit"] = atm_r_map[k]
        cache[_obs_key(r)] = entry
    return cache


def _clock_ibm_covariance(tr, t, adev):
    """Exact Integrated Brownian Motion covariance for frequency random-walk differential clock."""
    t0 = min(float(t.min()), float(tr.min()))
    sr = tr - t0
    sf = t - t0
    q = 3.0 * (C * adev) ** 2
    scale_f = -FC / C

    m_rr = np.minimum(sr[:, None], sr[None, :])
    c_rr = q * (m_rr ** 3 / 3.0 + 0.5 * np.abs(sr[:, None] - sr[None, :]) * m_rr ** 2)

    m_ff = np.minimum(sf[:, None], sf[None, :])
    c_ff = (scale_f ** 2) * q * m_ff

    m_rf = np.minimum(sr[:, None], sf[None, :])
    c_rf = scale_f * q * (sr[:, None] * m_rf - 0.5 * m_rf ** 2)
    return c_rr, c_rf, c_ff


def _cholesky_lower(mat):
    try:
        return cholesky(mat, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        jitter = 1e-9 * max(float(np.mean(np.diag(mat))), 1.0)
        return cholesky(mat + jitter * np.eye(mat.shape[0]), lower=True, check_finite=False)


def solve_five(obs, cpf, epoch, previous=None, precomputed=None, config=None):
    """Fit local Cartesian ENU position (free up), differential bias in m and rate in m/s."""
    cfg = DEFAULT_SOLVER_CONFIG if config is None else config
    ranges = [r for r in obs if r["joint"]]
    counts = dict(observations=len(obs), range_observations=len(ranges))
    if len(obs) < 8 or not ranges:
        return dict(status="insufficient", **counts), previous

    t = np.array([r["time_s"] for r in obs], dtype=float)
    tr = np.array([r["range_time_s"] for r in ranges], dtype=float)
    yf = np.array([r["observed_hz"] for r in obs], dtype=float)
    yr = np.array([r["pseudorange_m"] for r in ranges], dtype=float)
    vf_var = np.maximum(1., np.array([r["variance_hz2"] for r in obs], dtype=float))
    vr_var = np.maximum(cfg.range_sigma_floor_m ** 2, np.array([r["variance_m2"] for r in ranges], dtype=float))
    if cfg.use_range_quality_weight:
        qual = np.array([float(r["range_quality"]) if r.get("range_quality") not in (None, "") else 1.0 for r in ranges], dtype=float)
        q_scale = np.where(qual < 0.85, (0.85 / np.maximum(qual, 0.50)) ** 2, 1.0)
        vr_var = vr_var * q_scale

    def _obs_key(r):
        return (float(r["time_s"]), float(r["range_time_s"]) if r.get("joint") else None)

    if precomputed is not None and all(_obs_key(r) in precomputed for r in obs):
        pf = np.array([precomputed[_obs_key(r)]["pf"] for r in obs])
        vf = np.array([precomputed[_obs_key(r)]["vf"] for r in obs])
        atm_f_unit = np.array([precomputed[_obs_key(r)]["atm_f_unit"] for r in obs])
        pr = np.array([precomputed[_obs_key(r)]["pr"] for r in ranges])
        atm_r_unit = np.array([precomputed[_obs_key(r)]["atm_r_unit"] for r in ranges])
    else:
        pr = cpf.state(tr)[0]
        pf, vf = cpf.state(t)
        # Receiver regional atmospheric correction uses the public coarse location and CPF geometry.
        # This leaves 23% at identical geometry, with additional mapping differences from the prior.
        i, n = atmosphere(tr, pr, REF, BASIS, *REF_LLH[:2])
        ip, np_ = atmosphere(t + .25, cpf.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
        im, nm = atmosphere(t - .25, cpf.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
        atm_r_unit = i + n
        atm_f_unit = (FC / C) * ((np_ - ip) - (nm - im)) / .5

    yr = yr - cfg.atm_correction * atm_r_unit
    yf = yf + cfg.atm_correction * atm_f_unit
    center = float(np.mean(tr))
    dt = tr - center
    nr, nf = len(tr), len(t)

    # GLS covariance: measurement noise + IBM random-walk clock + rank-1 correlated residual atmosphere.
    c_rr, c_rf, c_ff = _clock_ibm_covariance(tr, t, cfg.nominal_clock_adev)
    atm_vec = np.r_[-atm_r_unit, atm_f_unit]
    s_atm = (cfg.nominal_atm_residual_sigma ** 2) * np.outer(atm_vec, atm_vec)
    base_dopp_var = vf_var + cfg.multipath_doppler_floor_hz ** 2
    s_base = np.block([
        [c_rr + np.diag(vr_var), c_rf],
        [c_rf.T, c_ff + np.diag(base_dopp_var)],
    ]) + s_atm

    use_dem = cfg.dem_sigma_m is not None and cfg.dem_sigma_m > 0
    dem_sigma = float(cfg.dem_sigma_m) if use_dem else None
    dem_height = float(cfg.dem_height_m)

    def build_problem(range_diag_extra=None, dopp_diag_extra=None):
        if range_diag_extra is None and dopp_diag_extra is None:
            l_mat = _cholesky_lower(s_base)
        else:
            s_cur = s_base.copy()
            if range_diag_extra is not None:
                s_cur[:nr, :nr] += np.diag(range_diag_extra)
            if dopp_diag_extra is not None:
                s_cur[nr:, nr:] += np.diag(dopp_diag_extra)
            l_mat = _cholesky_lower(s_cur)

        def residual(x):
            st = REF + x[:3] @ BASIS
            ran = np.linalg.norm(pr - st, axis=1)
            _, rate = geometry(pf, vf, st)
            raw = np.r_[ran + x[3] + dt * x[4] - yr, -FC / C * (rate + x[4]) - yf]
            w_res = solve_triangular(l_mat, raw, lower=True, check_finite=False)
            if not use_dem:
                return w_res
            h_cur, _ = ecef_to_height_and_normal(st)
            return np.r_[w_res, (h_cur - dem_height) / dem_sigma]

        def jac(x):
            st = REF + x[:3] @ BASIS
            dr = pr - st
            df = pf - st
            ur = dr / np.linalg.norm(dr, axis=1)[:, None]
            rf = np.linalg.norm(df, axis=1)
            uf = df / rf[:, None]
            rate = np.sum(uf * vf, axis=1)
            jrate = (-vf + uf * rate[:, None]) / rf[:, None]
            j_raw = np.vstack([
                np.column_stack([-ur @ BASIS.T, np.ones(nr), dt]),
                (-FC / C) * np.column_stack([jrate @ BASIS.T, np.zeros(nf), np.ones(nf)]),
            ])
            w_jac = solve_triangular(l_mat, j_raw, lower=True, check_finite=False)
            if not use_dem:
                return w_jac
            _, normal = ecef_to_height_and_normal(st)
            j_dem = np.r_[(normal @ BASIS.T) / dem_sigma, 0.0, 0.0]
            return np.vstack([w_jac, j_dem])

        return residual, jac

    residual, jac = build_problem()
    lo = np.array([-cfg.horiz_gate_m, -cfg.horiz_gate_m, -cfg.vert_gate_m, -np.inf, -np.inf])
    hi = np.array([cfg.horiz_gate_m, cfg.horiz_gate_m, cfg.vert_gate_m, np.inf, np.inf])

    def _in_gate(vec):
        return (
            abs(vec[0]) < cfg.horiz_gate_m * 0.995
            and abs(vec[1]) < cfg.horiz_gate_m * 0.995
            and abs(vec[2]) < cfg.vert_gate_m * 0.995
        )

    # Multi-start over REF and ±50 km E/N lateral offsets to escape overhead cross-track mirror basins.
    seeds = [
        np.zeros(5),
        np.array([cfg.lateral_seed_offset_m, 0.0, 0.0, 0.0, 0.0]),
        np.array([-cfg.lateral_seed_offset_m, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.0, cfg.lateral_seed_offset_m, 0.0, 0.0, 0.0]),
        np.array([0.0, -cfg.lateral_seed_offset_m, 0.0, 0.0, 0.0]),
    ]
    if previous is not None:
        last, tc = previous
        warm = last.copy()
        warm[3] += (center - tc) * warm[4]
        warm[:3] = np.clip(warm[:3], lo[:3] * 0.99, hi[:3] * 0.99)
        seeds.insert(0, warm)

    fits = []
    for seed in seeds:
        cand = least_squares(residual, seed, jac=jac, bounds=(lo, hi), x_scale="jac", max_nfev=200)
        if cand.success and np.isfinite(cand.x).all():
            fits.append(cand)
    interior = [cand for cand in fits if _in_gate(cand.x)]
    if not interior:
        return dict(status="unconverged", **counts), previous
    fit = min(interior, key=lambda v: v.cost)
    if cfg.ambiguity_min_dcost and cfg.ambiguity_min_dcost > 0:
        rivals = [
            cand for cand in interior
            if np.hypot(cand.x[0] - fit.x[0], cand.x[1] - fit.x[1]) > cfg.ambiguity_sep_m
        ]
        if rivals and (min(rivals, key=lambda v: v.cost).cost - fit.cost) < cfg.ambiguity_min_dcost:
            return dict(status="ambiguous", **counts), previous

    # Pre-whitening Doppler + pseudorange IRLS Huber step; preserve fit1 if refit fails or hits gate.
    st0 = REF + fit.x[:3] @ BASIS
    _, rate0 = geometry(pf, vf, st0)
    rf_raw = -FC / C * (rate0 + fit.x[4]) - yf
    sig0 = np.sqrt(base_dopp_var)
    z = np.abs(rf_raw) / sig0
    inflate = np.where(z > cfg.doppler_huber_z, z / cfg.doppler_huber_z, 1.0)
    extra_dopp = base_dopp_var * (inflate ** 2 - 1.0) if np.any(inflate > 1.0) else None

    extra_range = None
    if nr >= 4:
        rr_raw = np.linalg.norm(pr - st0, axis=1) + fit.x[3] + dt * fit.x[4] - yr
        sig_r0 = np.sqrt(np.maximum(np.diag(s_base[:nr, :nr]), 1.0))
        zr = np.abs(rr_raw) / sig_r0
        inflate_r = np.where(zr > cfg.range_huber_z, zr / cfg.range_huber_z, 1.0)
        if np.any(inflate_r > 1.0):
            extra_range = (sig_r0 ** 2) * (inflate_r ** 2 - 1.0)

    if extra_dopp is not None or extra_range is not None:
        res2, jac2 = build_problem(extra_range, extra_dopp)
        fit2 = least_squares(res2, fit.x, jac=jac2, bounds=(lo, hi), x_scale="jac", max_nfev=100)
        if fit2.success and np.isfinite(fit2.x).all() and _in_gate(fit2.x):
            fit = fit2

    x = fit.x

    design = fit.jac / np.maximum(np.linalg.norm(fit.jac, axis=0), 1e-30)
    cond = float(np.linalg.cond(design))
    if np.linalg.matrix_rank(design) < 5:
        return dict(status="rank_deficient", normalized_condition=cond, **counts), previous
    if cfg.max_condition is not None and (not np.isfinite(cond) or cond > cfg.max_condition):
        return dict(status="ill_conditioned", normalized_condition=cond, **counts), previous
    pos = REF + x[:3] @ BASIS
    return dict(status="ok", **counts, x_m=pos[0], y_m=pos[1], z_m=pos[2],
                relative_bias_m=x[3] + (epoch - center) * x[4], relative_drift_mps=x[4],
                normalized_condition=cond), (x, center)
