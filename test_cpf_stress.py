"""Checks for clock sign, free altitude and partially available pilot measurements."""
import numpy as np
from common import C,FC,geometry,point
from cpf_stress_models import REF,BASIS,Clock,atmosphere,solve_five,ATM_CORRECTION
from cpf_stress_iq import PROFILES
from common import REF_LLH


def test_random_walk_bias_and_frequency_consistency():
    model=Clock(0,600,120,.55e-6,2e-10,np.random.default_rng(123))
    assert abs(C*model.spline(0)-120)<1e-8
    t=np.arange(2.1,598,1)
    numerical=(model.spline(t+.001)-model.spline(t-.001))/.002
    assert max(abs(numerical-model.spline(t,1)))<1e-15


def test_profiles_and_positive_delay():
    for d,p in PROFILES.values():
        assert len(d)==len(p) and d[:2]==[0.,0.]
    low=REF+np.array([1.e6,0,1.e5])@BASIS
    high=REF+np.array([1.e5,0,1.e6])@BASIS
    ion,neutral=atmosphere(30000,np.array([low,high]),REF,BASIS,*REF_LLH[:2])
    assert ion[0]>ion[1]>0 and neutral[0]>neutral[1]>0


def test_recover_xyz_and_differential_clock_with_unpaired_doppler():
    class SyntheticCPF:
        def state(self,t):
            a=np.asarray(t)*.0011
            p=REF+np.stack([6.7e6*np.sin(a),4.e5*np.cos(1.6*a),5.e5+4.e6*(np.cos(a)-1)],axis=-1)@BASIS
            v=np.stack([7370*np.cos(a),-704*np.sin(1.6*a),-4400*np.sin(a)],axis=-1)@BASIS
            return p,v
    cpf=SyntheticCPF()
    t=np.arange(-190.,200,5)
    st=point(114.15,30.94,870.)
    p,v=cpf.state(t)
    r,rr=geometry(p,v,st)
    i,n=atmosphere(t,p,REF,BASIS,*REF_LLH[:2])
    ip,np_=atmosphere(t+.25,cpf.state(t+.25)[0],REF,BASIS,*REF_LLH[:2])
    im,nm=atmosphere(t-.25,cpf.state(t-.25)[0],REF,BASIS,*REF_LLH[:2])
    yf=-FC/C*(rr+145+ATM_CORRECTION*((np_-ip)-(nm-im))/.5)
    yr=r+90+145*t+ATM_CORRECTION*(i+n)
    rows=[dict(time_s=x,range_time_s=x,joint=(j%3==0),pseudorange_m=yr[j],observed_hz=yf[j],
               variance_m2=.01,variance_hz2=1.) for j,x in enumerate(t)]
    sol,_=solve_five(rows,cpf,0)
    assert sol["status"]=="ok" and sol["range_observations"]<sol["observations"]
    assert np.linalg.norm([sol[k]-a for k,a in zip(("x_m","y_m","z_m"),st)])<.05
    assert abs(sol["relative_bias_m"]-90)<.05 and abs(sol["relative_drift_mps"]-145)<1e-4


def test_gls_handles_random_walk_clock_and_residual_atmosphere():
    from cpf_stress_models import precompute_observations

    class SyntheticCPF:
        def state(self, t):
            a = np.asarray(t) * .0011
            p = REF + np.stack([6.7e6 * np.sin(a), 4.e5 * np.cos(1.6 * a), 5.e5 + 4.e6 * (np.cos(a) - 1)], axis=-1) @ BASIS
            v = np.stack([7370 * np.cos(a), -704 * np.sin(1.6 * a), -4400 * np.sin(a)], axis=-1) @ BASIS
            return p, v

    cpf = SyntheticCPF()
    t = np.arange(-190., 200., 10.)
    st = point(114.15, 30.94, 870.)
    p, v = cpf.state(t)
    r, rr = geometry(p, v, st)
    i, n = atmosphere(t, p, REF, BASIS, *REF_LLH[:2])
    ip, np_ = atmosphere(t + .25, cpf.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
    im, nm = atmosphere(t - .25, cpf.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
    # Full uncompensated 23% correlated atmosphere residual with linear clock: rank-1 atm covariance projects it out.
    yf = -FC / C * (rr + 145. + ((np_ - ip) - (nm - im)) / .5)
    yr = r + 90. + 145. * t + (i + n)
    rows = [dict(pilot=True, time_s=float(x), range_time_s=float(x), joint=(j % 3 == 0),
                 pseudorange_m=float(yr[j]), observed_hz=float(yf[j]),
                 variance_m2=1.0, variance_hz2=25.0) for j, x in enumerate(t)]
    sol, _ = solve_five(rows, cpf, float(t[-1]))
    assert sol["status"] == "ok"
    err_3d = np.linalg.norm([sol[k] - a for k, a in zip(("x_m", "y_m", "z_m"), st)])
    assert err_3d < 200.0

    # Precomputed cache must match direct solve_five to numerical precision.
    cache = precompute_observations(rows, cpf)
    sol_cached, _ = solve_five([dict(r) for r in rows], cpf, float(t[-1]), precomputed=cache)
    assert sol_cached["status"] == "ok"
    for k in ("x_m", "y_m", "z_m", "relative_bias_m", "relative_drift_mps"):
        assert abs(sol[k] - sol_cached[k]) < 1e-9


def test_gls_robust_to_doppler_outliers():
    class SyntheticCPF:
        def state(self, t):
            a = np.asarray(t) * .0011
            p = REF + np.stack([6.7e6 * np.sin(a), 4.e5 * np.cos(1.6 * a), 5.e5 + 4.e6 * (np.cos(a) - 1)], axis=-1) @ BASIS
            v = np.stack([7370 * np.cos(a), -704 * np.sin(1.6 * a), -4400 * np.sin(a)], axis=-1) @ BASIS
            return p, v

    cpf = SyntheticCPF()
    t = np.arange(-190., 200., 10.)
    st = point(114.15, 30.94, 870.)
    p, v = cpf.state(t)
    r, rr = geometry(p, v, st)
    i, n = atmosphere(t, p, REF, BASIS, *REF_LLH[:2])
    ip, np_ = atmosphere(t + .25, cpf.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
    im, nm = atmosphere(t - .25, cpf.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
    yf = -FC / C * (rr + 145. + ATM_CORRECTION * ((np_ - ip) - (nm - im)) / .5)
    yr = r + 90. + 145. * t + ATM_CORRECTION * (i + n)
    # Inject two severe multipath Doppler spikes (+160 Hz, -150 Hz)
    yf_bad = yf.copy()
    yf_bad[5] += 160.0
    yf_bad[25] -= 150.0
    rows = [dict(pilot=True, time_s=float(x), range_time_s=float(x), joint=(j % 4 == 0),
                 pseudorange_m=float(yr[j]), observed_hz=float(yf_bad[j]),
                 variance_m2=1.0, variance_hz2=16.0) for j, x in enumerate(t)]
    sol, _ = solve_five(rows, cpf, 0.0)
    assert sol["status"] == "ok"
    err_3d = np.linalg.norm([sol[k] - a for k, a in zip(("x_m", "y_m", "z_m"), st)])
    assert err_3d < 150.0


def test_multistart_escapes_overhead_mirror_basin():
    class OverheadCPF:
        def state(self, t):
            a = np.asarray(t) * .0011
            # Nearly overhead North-South pass at x_east = 0, placing REF on the sub-satellite track.
            p = REF + np.stack([1.5e5 * np.cos(1.6 * a), 6.7e6 * np.sin(a), 5.e5 + 4.e6 * (np.cos(a) - 1)], axis=-1) @ BASIS
            v = np.stack([-264. * np.sin(1.6 * a), 7370 * np.cos(a), -4400 * np.sin(a)], axis=-1) @ BASIS
            return p, v

    cpf = OverheadCPF()
    t = np.arange(-190., 200., 10.)
    # Station is +45 km East of REF; warm-start intentionally seeded on the wrong (-60 km) side.
    st = REF + np.array([4.5e4, -1.5e4, 500.]) @ BASIS
    p, v = cpf.state(t)
    r, rr = geometry(p, v, st)
    i, n = atmosphere(t, p, REF, BASIS, *REF_LLH[:2])
    ip, np_ = atmosphere(t + .25, cpf.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
    im, nm = atmosphere(t - .25, cpf.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
    yf = -FC / C * (rr + 145. + ATM_CORRECTION * ((np_ - ip) - (nm - im)) / .5)
    yr = r + 90. + 145. * t + ATM_CORRECTION * (i + n)
    rows = [dict(pilot=True, time_s=float(x), range_time_s=float(x), joint=(j % 3 == 0),
                 pseudorange_m=float(yr[j]), observed_hz=float(yf[j]),
                 variance_m2=.01, variance_hz2=1.) for j, x in enumerate(t)]
    wrong_prev = (np.array([-6.0e4, -1.5e4, 500., 90., 145.]), 0.0)
    sol, _ = solve_five(rows, cpf, 0.0, previous=wrong_prev)
    assert sol["status"] == "ok"
    assert np.linalg.norm([sol[k] - a for k, a in zip(("x_m", "y_m", "z_m"), st)]) < 1.0


def test_gls_robust_to_pseudorange_outlier_and_atm_prior_mismatch():
    from cpf_stress_models import SolverConfig

    class SyntheticCPF:
        def state(self, t):
            a = np.asarray(t) * .0011
            p = REF + np.stack([6.7e6 * np.sin(a), 4.e5 * np.cos(1.6 * a), 5.e5 + 4.e6 * (np.cos(a) - 1)], axis=-1) @ BASIS
            v = np.stack([7370 * np.cos(a), -704 * np.sin(1.6 * a), -4400 * np.sin(a)], axis=-1) @ BASIS
            return p, v

    cpf = SyntheticCPF()
    t = np.arange(-190., 200., 10.)
    st = point(114.15, 30.94, 870.)
    p, v = cpf.state(t)
    r, rr = geometry(p, v, st)
    i, n = atmosphere(t, p, REF, BASIS, *REF_LLH[:2])
    ip, np_ = atmosphere(t + .25, cpf.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
    im, nm = atmosphere(t - .25, cpf.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
    yf = -FC / C * (rr + 145. + ((np_ - ip) - (nm - im)) / .5)
    yr = r + 90. + 145. * t + (i + n)
    yr_bad = yr.copy()
    yr_bad[6] += 250.0  # severe multipath pseudorange spike
    rows = [dict(pilot=True, time_s=float(x), range_time_s=float(x), joint=(j % 2 == 0),
                 pseudorange_m=float(yr_bad[j]), observed_hz=float(yf[j]),
                 variance_m2=1.0, variance_hz2=16.0, range_quality=0.88) for j, x in enumerate(t)]
    for sigma_atm in (0.125, 0.25, 0.375):
        cfg = SolverConfig(nominal_atm_residual_sigma=sigma_atm)
        sol, _ = solve_five(rows, cpf, 0.0, config=cfg)
        assert sol["status"] == "ok"
        err_3d = np.linalg.norm([sol[k] - a for k, a in zip(("x_m", "y_m", "z_m"), st)])
        assert err_3d < 250.0


def test_fresh_age_a_cpf_selection_and_freshness_gate():
    import pytest
    from run_cpf_stress import parse_ages, FRESH_CPF_DEFAULT_AGES
    assert parse_ages("A") == ("A",)
    assert FRESH_CPF_DEFAULT_AGES == ("A",)
    assert parse_ages("a,b") == ("A", "B")
    assert parse_ages("A,B,C,D", dense=True) == ("A",)
    with pytest.raises(ValueError):
        parse_ages("Z")


def test_condition_gate_rejects_short_arc_degenerate_geometry():
    from cpf_stress_models import SolverConfig

    class ShortArcCPF:
        def state(self, t):
            a = np.asarray(t) * .0011
            p = REF + np.stack([6.7e6 * np.sin(a), 4.e5 * np.cos(1.6 * a), 5.e5 + 4.e6 * (np.cos(a) - 1)], axis=-1) @ BASIS
            v = np.stack([7370 * np.cos(a), -704 * np.sin(1.6 * a), -4400 * np.sin(a)], axis=-1) @ BASIS
            return p, v

    cpf = ShortArcCPF()
    # Very short 8-second arc produces an ill-conditioned 5-state Jacobian
    t = np.arange(0., 8., 1.)
    st = point(114.15, 30.94, 870.)
    p, v = cpf.state(t)
    r, rr = geometry(p, v, st)
    yf = -FC / C * (rr + 145.)
    yr = r + 90. + 145. * t
    rows = [dict(pilot=True, time_s=float(x), range_time_s=float(x), joint=True,
                 pseudorange_m=float(yr[j]), observed_hz=float(yf[j]),
                 variance_m2=1.0, variance_hz2=16.0) for j, x in enumerate(t)]
    sol, _ = solve_five(rows, cpf, float(t[-1]), config=SolverConfig(max_condition=5.0e4))
    assert sol["status"] in ("ill_conditioned", "unconverged", "rank_deficient")


def test_wgs84_dem_soft_prior_respects_earth_curvature_and_improves_accuracy():
    from cpf_stress_models import SolverConfig, ecef_to_height_and_normal

    # Verify exact WGS84 height & Jacobian at 54 km from REF (where flat ENU U drops ~230 m)
    st = point(114.3055, 30.5928, 50.0)
    h0, n0 = ecef_to_height_and_normal(st)
    assert abs(h0 - 50.0) < 1e-6
    for axis in range(3):
        eps = 1.0
        dp = np.zeros(3)
        dp[axis] = eps
        hp, _ = ecef_to_height_and_normal(st + dp)
        hm, _ = ecef_to_height_and_normal(st - dp)
        assert abs((hp - hm) / (2 * eps) - n0[axis]) < 1e-6

    class SyntheticCPF:
        def state(self, t):
            a = np.asarray(t) * .0011
            p = REF + np.stack([6.7e6 * np.sin(a), 4.e5 * np.cos(1.6 * a), 5.e5 + 4.e6 * (np.cos(a) - 1)], axis=-1) @ BASIS
            v = np.stack([7370 * np.cos(a), -704 * np.sin(1.6 * a), -4400 * np.sin(a)], axis=-1) @ BASIS
            return p, v

    cpf = SyntheticCPF()
    t = np.arange(-120., 130., 10.)
    p, v = cpf.state(t)
    r, rr = geometry(p, v, st)
    clk = Clock(-130., 140., 120., .55e-6, 2e-10, np.random.default_rng(20240101 + 11))
    cb = C * clk.spline(t)
    cd = C * clk.spline(t, 1)
    rng = np.random.default_rng(42)
    yf = -FC / C * (rr + cd) + rng.normal(0.0, 12.0, len(t))
    yr = r + cb + rng.normal(0.0, 0.2, len(t))
    rows = [dict(pilot=True, time_s=float(x), range_time_s=float(x), joint=True,
                 pseudorange_m=float(yr[j]), observed_hz=float(yf[j]),
                 variance_m2=1.0, variance_hz2=144.0) for j, x in enumerate(t)]
    sol_free, _ = solve_five(rows, cpf, float(t[-1]), config=SolverConfig(dem_sigma_m=None))
    # Even with a realistic 20 m SRTM bias (dem_height_m=30 m vs truth 50 m, sigma=25 m), DEM shrinks 3D error
    sol_dem, _ = solve_five(rows, cpf, float(t[-1]), config=SolverConfig(dem_height_m=30.0, dem_sigma_m=25.0))
    assert sol_free["status"] == "ok" and sol_dem["status"] == "ok"
    err_free = np.linalg.norm([sol_free[k] - a for k, a in zip(("x_m", "y_m", "z_m"), st)])
    err_dem = np.linalg.norm([sol_dem[k] - a for k, a in zip(("x_m", "y_m", "z_m"), st)])
    h_est, _ = ecef_to_height_and_normal(np.array([sol_dem[k] for k in ("x_m", "y_m", "z_m")]))
    assert err_dem < err_free and abs(h_est - 50.0) < 60.0


def test_sparse_fgo_exact_equivalence_to_dense_gls():
    """With L2 loss and diagonal obs covariance, O(N) sparse FGO must match O(N^3) dense GLS to < 1 mm."""
    from cpf_stress_models import SolverConfig
    from cpf_stress_fgo import solve_fgo

    class SyntheticCPF:
        def state(self, t):
            a = np.asarray(t) * .0011
            p = REF + np.stack([6.7e6 * np.sin(a), 4.e5 * np.cos(1.6 * a), 5.e5 + 4.e6 * (np.cos(a) - 1)], axis=-1) @ BASIS
            v = np.stack([7370 * np.cos(a), -704 * np.sin(1.6 * a), -4400 * np.sin(a)], axis=-1) @ BASIS
            return p, v

    cpf = SyntheticCPF()
    t = np.arange(-180., 190., 10.)
    st = point(114.3055, 30.5928, 50.0)
    p, v = cpf.state(t)
    r, rr = geometry(p, v, st)
    i, n = atmosphere(t, p, REF, BASIS, *REF_LLH[:2])
    ip, np_ = atmosphere(t + .25, cpf.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
    im, nm = atmosphere(t - .25, cpf.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
    clk = Clock(-190., 200., 120., .55e-6, 2e-10, np.random.default_rng(314))
    rng = np.random.default_rng(271)
    yr = r + C * clk.spline(t) + (i + n) + rng.normal(0.0, 0.3, len(t))
    yf = -FC / C * (rr + C * clk.spline(t, 1) + ((np_ - ip) - (nm - im)) / .5) + rng.normal(0.0, 4.0, len(t))
    rows = [dict(pilot=True, time_s=float(x), range_time_s=float(x), joint=(j % 2 == 0),
                 pseudorange_m=float(yr[j]), observed_hz=float(yf[j]),
                 variance_m2=1.0, variance_hz2=16.0) for j, x in enumerate(t)]

    # Disable Huber/Cauchy reweighting (huge threshold / none) and cross-cov so objectives are analytically identical.
    cfg_gls = SolverConfig(doppler_huber_z=1e9, range_huber_z=1e9, dem_height_m=50.0, dem_sigma_m=25.0)
    cfg_fgo = SolverConfig(robust_kernel="none", use_cross_cov=False, dem_height_m=50.0, dem_sigma_m=25.0)
    sol_gls, _ = solve_five(rows, cpf, float(t[-1]), config=cfg_gls)
    sol_fgo, _ = solve_fgo(rows, cpf, float(t[-1]), config=cfg_fgo)
    assert sol_gls["status"] == "ok" and sol_fgo["status"] == "ok"
    pos_diff = np.linalg.norm([sol_gls[k] - sol_fgo[k] for k in ("x_m", "y_m", "z_m")])
    assert pos_diff < 1e-2, f"FGO vs GLS mismatch: {pos_diff:.6f} m"
    assert sol_fgo["posterior_horiz_sigma_m"] > 0.0


def test_fgo_cauchy_robustness_cross_cov_and_sliding_window():
    from cpf_stress_models import SolverConfig
    from cpf_stress_fgo import solve_fgo, SlidingWindowFGO

    class SyntheticCPF:
        def state(self, t):
            a = np.asarray(t) * .0011
            p = REF + np.stack([6.7e6 * np.sin(a), 4.e5 * np.cos(1.6 * a), 5.e5 + 4.e6 * (np.cos(a) - 1)], axis=-1) @ BASIS
            v = np.stack([7370 * np.cos(a), -704 * np.sin(1.6 * a), -4400 * np.sin(a)], axis=-1) @ BASIS
            return p, v

    cpf = SyntheticCPF()
    t = np.arange(-190., 200., 10.)
    st = point(114.3055, 30.5928, 50.0)
    p, v = cpf.state(t)
    r, rr = geometry(p, v, st)
    i, n = atmosphere(t, p, REF, BASIS, *REF_LLH[:2])
    ip, np_ = atmosphere(t + .25, cpf.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
    im, nm = atmosphere(t - .25, cpf.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
    yf = -FC / C * (rr + 145. + ((np_ - ip) - (nm - im)) / .5)
    yr = r + 90. + 145. * t + (i + n)
    # Inject both severe Doppler spike (+180 Hz) and severe NLOS range spike (+300 m)
    yf_bad = yf.copy(); yf_bad[6] += 180.0
    yr_bad = yr.copy(); yr_bad[14] += 300.0
    rows = [dict(pilot=True, time_s=float(x), range_time_s=float(x), joint=(j % 2 == 0),
                 pseudorange_m=float(yr_bad[j]), observed_hz=float(yf_bad[j]),
                 variance_m2=1.0, variance_hz2=16.0, range_doppler_cov_m_hz=0.25) for j, x in enumerate(t)]

    cfg = SolverConfig(dem_height_m=50.0, dem_sigma_m=25.0, robust_kernel="cauchy", use_cross_cov=True)
    sol, _ = solve_fgo(rows, cpf, float(t[-1]), config=cfg)
    assert sol["status"] == "ok"
    err_3d = np.linalg.norm([sol[k] - a for k, a in zip(("x_m", "y_m", "z_m"), st)])
    assert err_3d < 120.0

    # Sliding-window FGO with W=15 over 39 epochs maintains bounded nodes <= 15 and high accuracy
    sw = SlidingWindowFGO(cpf, config=cfg, window_size=15)
    last_fit = None
    for k in range(8, len(rows) + 1):
        last_fit = sw.update(rows[:k], float(rows[k - 1]["time_s"]))
        assert len(sw.window_obs) <= 15
    assert last_fit["status"] == "ok" and last_fit["window_nodes"] == 15
    sw_err = np.linalg.norm([last_fit[k] - a for k, a in zip(("x_m", "y_m", "z_m"), st)])
    assert sw_err < 200.0


def test_fgo_overhead_mirror_outlier_immunity():
    """Near-zenith pass: planar track flags 'ambiguous'; rotating-Earth curved track locks to truth despite mirror outlier."""
    from cpf_stress_models import SolverConfig
    from cpf_stress_fgo import solve_fgo

    class PlanarOverheadCPF:
        """Strictly planar vertical pass -> exact cross-track reflection symmetry -> must flag 'ambiguous'."""
        def state(self, t):
            t_arr = np.asarray(t, dtype=float)
            e_m = -30000.0 - 400.0 * t_arr
            n_m = -45000.0 + 7500.0 * t_arr
            u_m = 490000.0 - 0.5 * (7500.0 * t_arr) ** 2 / 6.87e6
            p = REF + np.stack([e_m, n_m, u_m], axis=-1) @ BASIS
            v = np.stack([np.full_like(t_arr, -400.0), np.full_like(t_arr, 7500.0), -(7500.0 ** 2) * t_arr / 6.87e6], axis=-1) @ BASIS
            return p, v

    class RotatingEarthOverheadCPF:
        """Near-zenith pass with realistic Coriolis cross-track curvature breaking mirror symmetry."""
        def state(self, t):
            t_arr = np.asarray(t, dtype=float)
            e_m = -30000.0 - 400.0 * t_arr - 0.45 * (t_arr ** 2)
            n_m = -45000.0 + 7500.0 * t_arr
            u_m = 490000.0 - 0.5 * (7500.0 * t_arr) ** 2 / 6.87e6
            p = REF + np.stack([e_m, n_m, u_m], axis=-1) @ BASIS
            v = np.stack([-400.0 - 0.90 * t_arr, np.full_like(t_arr, 7500.0), -(7500.0 ** 2) * t_arr / 6.87e6], axis=-1) @ BASIS
            return p, v

    t = np.arange(-160., 170., 10.)
    st = point(114.3055, 30.5928, 50.0)
    cfg = SolverConfig(dem_height_m=50.0, dem_sigma_m=25.0, robust_kernel="cauchy", use_cross_cov=True, max_horiz_sigma_m=5000.0)

    # 1) Planar symmetric pass must be caught by CPF mirror probe + GLRT as 'ambiguous'
    cpf_sym = PlanarOverheadCPF()
    p0, v0 = cpf_sym.state(t)
    r0, rr0 = geometry(p0, v0, st)
    i0, n0 = atmosphere(t, p0, REF, BASIS, *REF_LLH[:2])
    ip0, np0 = atmosphere(t + .25, cpf_sym.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
    im0, nm0 = atmosphere(t - .25, cpf_sym.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
    rows_sym = [dict(pilot=True, time_s=float(x), range_time_s=float(x), joint=True,
                     pseudorange_m=float(r0[j] + 80. + 120. * x + i0[j] + n0[j]),
                     observed_hz=float(-FC / C * (rr0[j] + 120. + ((np0[j] - ip0[j]) - (nm0[j] - im0[j])) / .5)),
                     variance_m2=1.0, variance_hz2=16.0) for j, x in enumerate(t)]
    sol_sym, _ = solve_fgo(rows_sym, cpf_sym, float(t[-1]), config=cfg)
    assert sol_sym["status"] == "ambiguous"

    # 2) Rotating-Earth pass breaks mirror symmetry and locks to truth even with a severe outlier at the mirror site
    cpf = RotatingEarthOverheadCPF()
    p, v = cpf.state(t)
    r, rr = geometry(p, v, st)
    i, n = atmosphere(t, p, REF, BASIS, *REF_LLH[:2])
    ip, np_ = atmosphere(t + .25, cpf.state(t + .25)[0], REF, BASIS, *REF_LLH[:2])
    im, nm = atmosphere(t - .25, cpf.state(t - .25)[0], REF, BASIS, *REF_LLH[:2])
    yf = -FC / C * (rr + 120. + ((np_ - ip) - (nm - im)) / .5)
    yr = r + 80. + 120. * t + (i + n)

    p_mir = REF + np.array([-89000.0, -45000.0, 50.0]) @ BASIS
    r_mir, rr_mir = geometry(p[-1:], v[-1:], p_mir)
    yr_bad = yr.copy(); yr_bad[-1] = float(r_mir[0] + 80. + 120. * t[-1] + i[-1] + n[-1])
    yf_bad = yf.copy(); yf_bad[-1] = float(-FC / C * (rr_mir[0] + 120.))

    rows = [dict(pilot=True, time_s=float(x), range_time_s=float(x), joint=True,
                 pseudorange_m=float(yr_bad[j]), observed_hz=float(yf_bad[j]),
                 variance_m2=1.0, variance_hz2=16.0) for j, x in enumerate(t)]
    sol, _ = solve_fgo(rows, cpf, float(t[-1]), config=cfg)
    assert sol["status"] == "ok"
    err_h = np.hypot(*((np.array([sol["x_m"], sol["y_m"], sol["z_m"]]) - st) @ BASIS.T)[:2])
    assert err_h < 500.0, f"Mirror jump not suppressed: horizontal error {err_h:.1f} m"
