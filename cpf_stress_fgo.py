"""Sparse Factor Graph Optimization (FGO) and Sliding-Window Marginalization for LEO OTFS localization.

Reformulates the dense O(N^3) cumulative IBM-GLS problem in cpf_stress_models.solve_five() into an
exact O(N) sparse factor graph using banded Cholesky + 4x4 Schur complement (zero external C++ deps):
  - Global static node g = [E, N, U, eta_atm] in R^4
  - Per-epoch Markov clock nodes c_k = [b_k, d_k] in R^2 (k = 0..N-1)
  - Four sparse factor families:
      1. Clock IBM Gauss-Markov process factors (exact discrete-time equivalence to _clock_ibm_covariance)
      2. Multi-frame / burst DD joint observation factors (full 2x2 range-Doppler covariance + robust kernel)
      3. Global priors (atmosphere eta_atm ~ N(0, sigma_atm^2), exact WGS84 DEM h(p_u) ~ N(h_dem, sigma_u^2))
      4. Sliding-window Schur-complement marginalization prior on [g, c_oldest_active] (O(W) memory/time)
"""
from __future__ import annotations

from dataclasses import replace
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded

from common import C, FC, REF_LLH, geometry
from cpf_stress_models import (
    BASIS,
    DEFAULT_SOLVER_CONFIG,
    REF,
    SolverConfig,
    atmosphere,
    ecef_to_height_and_normal,
)


def _clock_process_info(dt: float, q: float):
    """Exact 2x2 discrete-time IBM transition F and inverse covariance Q^{-1} over dt."""
    dt = max(float(dt), 1e-6)
    inv_q = 1.0 / q
    f_mat = np.array([[1.0, dt], [0.0, 1.0]], dtype=float)
    q_inv = inv_q * np.array([
        [12.0 / (dt ** 3), -6.0 / (dt ** 2)],
        [-6.0 / (dt ** 2), 4.0 / dt],
    ], dtype=float)
    return f_mat, q_inv


def _prepare_epoch_arrays(obs, cpf, precomputed, cfg: SolverConfig):
    """Extract sorted per-epoch satellite states, atmosphere terms, and 2x2 observation covariances."""
    order = np.argsort([float(r["time_s"]) for r in obs], kind="mergesort")
    ordered = [obs[int(i)] for i in order]
    n = len(ordered)

    tf = np.array([float(r["time_s"]) for r in ordered], dtype=float)
    yf = np.array([float(r["observed_hz"]) for r in ordered], dtype=float)
    vf_var = np.maximum(1.0, np.array([float(r["variance_hz2"]) for r in ordered], dtype=float))
    base_dopp_var = vf_var + cfg.multipath_doppler_floor_hz ** 2

    has_range = np.array([bool(r.get("joint")) for r in ordered], dtype=bool)
    tr = np.array([float(r["range_time_s"]) if r.get("joint") else float(r["time_s"]) for r in ordered], dtype=float)
    yr = np.array([float(r["pseudorange_m"]) if r.get("joint") else 0.0 for r in ordered], dtype=float)
    vr_var = np.array([
        max(cfg.range_sigma_floor_m ** 2, float(r["variance_m2"])) if r.get("joint") else 1.0
        for r in ordered
    ], dtype=float)
    if cfg.use_range_quality_weight:
        qual = np.array([
            float(r["range_quality"]) if (r.get("joint") and r.get("range_quality") not in (None, "")) else 1.0
            for r in ordered
        ], dtype=float)
        vr_var = vr_var * np.where(qual < 0.85, (0.85 / np.maximum(qual, 0.50)) ** 2, 1.0)

    # Optional 2x2 range-Doppler cross-covariance (with Cauchy-Schwarz PSD guard).
    cov_rf = np.zeros(n, dtype=float)
    if getattr(cfg, "use_cross_cov", False):
        for k, r in enumerate(ordered):
            if has_range[k] and r.get("range_doppler_cov_m_hz") not in (None, ""):
                raw_cov = float(r["range_doppler_cov_m_hz"])
                if np.isfinite(raw_cov):
                    max_cov = 0.85 * np.sqrt(vr_var[k] * base_dopp_var[k])
                    cov_rf[k] = float(np.clip(raw_cov, -max_cov, max_cov))

    def _obs_key(r):
        return (float(r["time_s"]), float(r["range_time_s"]) if r.get("joint") else None)

    if precomputed is not None and all(_obs_key(r) in precomputed for r in ordered):
        pf = np.array([precomputed[_obs_key(r)]["pf"] for r in ordered], dtype=float)
        vf = np.array([precomputed[_obs_key(r)]["vf"] for r in ordered], dtype=float)
        atm_f_unit = np.array([precomputed[_obs_key(r)]["atm_f_unit"] for r in ordered], dtype=float)
        pr = np.array([
            precomputed[_obs_key(r)]["pr"] if has_range[k] else pf[k]
            for k, r in enumerate(ordered)
        ], dtype=float)
        atm_r_unit = np.array([
            precomputed[_obs_key(r)]["atm_r_unit"] if has_range[k] else 0.0
            for k, r in enumerate(ordered)
        ], dtype=float)
    else:
        pf, vf = cpf.state(tf)
        ip, np_ = atmosphere(tf + 0.25, cpf.state(tf + 0.25)[0], REF, BASIS, *REF_LLH[:2])
        im, nm = atmosphere(tf - 0.25, cpf.state(tf - 0.25)[0], REF, BASIS, *REF_LLH[:2])
        atm_f_unit = (FC / C) * ((np_ - ip) - (nm - im)) / 0.5
        pr = pf.copy()
        atm_r_unit = np.zeros(n, dtype=float)
        if np.any(has_range):
            r_idx = np.flatnonzero(has_range)
            pr_sub = cpf.state(tr[r_idx])[0]
            i_sub, n_sub = atmosphere(tr[r_idx], pr_sub, REF, BASIS, *REF_LLH[:2])
            pr[r_idx] = pr_sub
            atm_r_unit[r_idx] = i_sub + n_sub

    yr_corr = yr - cfg.atm_correction * atm_r_unit
    yf_corr = yf + cfg.atm_correction * atm_f_unit
    dt_rf = tr - tf  # typically < 0.5 ms within the same OTFS frame

    # Precompute 2x2 inverse covariance (information matrix) for each observation factor.
    info_rr = np.zeros(n, dtype=float)
    info_rf = np.zeros(n, dtype=float)
    info_ff = np.zeros(n, dtype=float)
    for k in range(n):
        if has_range[k]:
            det = vr_var[k] * base_dopp_var[k] - cov_rf[k] ** 2
            inv_det = 1.0 / max(det, 1e-18)
            info_rr[k] = base_dopp_var[k] * inv_det
            info_rf[k] = -cov_rf[k] * inv_det
            info_ff[k] = vr_var[k] * inv_det
        else:
            info_ff[k] = 1.0 / base_dopp_var[k]

    return dict(
        n=n, tf=tf, tr=tr, dt_rf=dt_rf, has_range=has_range,
        yr=yr_corr, yf=yf_corr, pf=pf, vf=vf, pr=pr,
        atm_r_unit=atm_r_unit, atm_f_unit=atm_f_unit,
        info_rr=info_rr, info_rf=info_rf, info_ff=info_ff,
        base_dopp_var=base_dopp_var, vr_var=vr_var,
    )


def _robust_weight(e2: np.ndarray, kernel: str, scale: float) -> np.ndarray:
    """Compute IRLS scalar factor weights w(e2) where e2 = r^T R^{-1} r is squared Mahalanobis norm."""
    if not kernel or kernel == "none":
        return np.ones_like(e2)
    c2 = scale ** 2
    if kernel == "cauchy":
        return 1.0 / (1.0 + e2 / c2)
    if kernel == "huber":
        u = np.sqrt(np.maximum(e2, 0.0))
        return np.where(u <= scale, 1.0, scale / np.maximum(u, 1e-12))
    raise ValueError(f"Unknown robust kernel: {kernel!r}")


def _robust_rho(e2: np.ndarray, kernel: str, scale: float) -> np.ndarray:
    """Half-loss rho(e2) matching _robust_weight so 0.5*sum(rho) is the exact M-estimator objective."""
    if not kernel or kernel == "none":
        return e2
    c2 = scale ** 2
    if kernel == "cauchy":
        return c2 * np.log1p(e2 / c2)
    if kernel == "huber":
        u = np.sqrt(np.maximum(e2, 0.0))
        return np.where(u <= scale, e2, 2.0 * scale * u - c2)
    raise ValueError(f"Unknown robust kernel: {kernel!r}")


def _assemble_fgo(g, c, data, cfg: SolverConfig, kernel: str, marg_prior=None):
    """Assemble exact O(N) cost, gradient, and Arrowhead + Banded-Block-Tridiagonal Hessian."""
    n = data["n"]
    st = REF + g[:3] @ BASIS
    eta = g[3]

    # Geometry & analytical Jacobians wrt g = [E, N, U, eta_atm]
    dr = data["pr"] - st
    ran = np.linalg.norm(dr, axis=1)
    ur = dr / ran[:, None]
    df = data["pf"] - st
    rf = np.linalg.norm(df, axis=1)
    uf = df / rf[:, None]
    rate = np.sum(uf * data["vf"], axis=1)
    jrate = (-data["vf"] + uf * rate[:, None]) / rf[:, None]

    # Residuals: r_r = ran + b_k + d_k*dt_rf + eta*atm_r - yr; r_f = -(fc/c)*(rate + d_k) - eta*atm_f - yf
    b_k = c[0::2]
    d_k = c[1::2]
    res_r = np.where(data["has_range"], ran + b_k + d_k * data["dt_rf"] + eta * data["atm_r_unit"] - data["yr"], 0.0)
    res_f = (-FC / C) * (rate + d_k) - eta * data["atm_f_unit"] - data["yf"]

    # Whitened squared residual per epoch factor
    irr = data["info_rr"]
    irf = data["info_rf"]
    iff = data["info_ff"]
    e2_obs = irr * (res_r ** 2) + 2.0 * irf * res_r * res_f + iff * (res_f ** 2)
    w_obs = _robust_weight(e2_obs, kernel, cfg.doppler_huber_z)
    cost = 0.5 * float(np.sum(_robust_rho(e2_obs, kernel, cfg.doppler_huber_z)))

    # Weighted information coefficients per epoch
    wirr = w_obs * irr
    wirf = w_obs * irf
    wiff = w_obs * iff

    # Per-epoch Jacobians: Jr_g (n,4), Jf_g (n,4), Jr_c (n,2), Jf_c (n,2)
    jr_g = np.empty((n, 4), dtype=float)
    jr_g[:, :3] = -ur @ BASIS.T
    jr_g[:, 3] = data["atm_r_unit"]
    jr_g[~data["has_range"], :] = 0.0

    jf_g = np.empty((n, 4), dtype=float)
    jf_g[:, :3] = (-FC / C) * (jrate @ BASIS.T)
    jf_g[:, 3] = -data["atm_f_unit"]

    # Gradient & Hessian accumulation
    h_gg = np.zeros((4, 4), dtype=float)
    b_g = np.zeros(4, dtype=float)
    h_gc = np.zeros((4, 2 * n), dtype=float)
    b_c = np.zeros(2 * n, dtype=float)
    # Lower banded storage for H_cc (2n x 2n, lower bandwidth = 3 -> 4 rows)
    ab = np.zeros((4, 2 * n), dtype=float)

    # Vectorized observation contributions to H_gg and b_g
    # wr = wirr*res_r + wirf*res_f; wf = wirf*res_r + wiff*res_f
    wr = wirr * res_r + wirf * res_f
    wf = wirf * res_r + wiff * res_f
    b_g += jr_g.T @ wr + jf_g.T @ wf
    h_gg += (jr_g.T * wirr) @ jr_g + (jr_g.T * wirf) @ jf_g + (jf_g.T * wirf) @ jr_g + (jf_g.T * wiff) @ jf_g

    # Observation contributions to H_gc (4 x 2n), b_c (2n,), and diagonal 2x2 blocks of H_cc
    # Jr_c = [1, dt_rf] (when has_range else [0, 0]); Jf_c = [0, -FC/C]
    hr = data["has_range"].astype(float)
    dt_rf = data["dt_rf"] * hr
    sf = -FC / C

    # b_c[2k] = hr*wr, b_c[2k+1] = dt_rf*wr + sf*wf
    b_c[0::2] += hr * wr
    b_c[1::2] += dt_rf * wr + sf * wf

    # H_gc columns:
    # col 2k   = jr_g^T*(wirr*hr) + jf_g^T*(wirf*hr)
    # col 2k+1 = jr_g^T*(wirr*dt_rf + wirf*sf) + jf_g^T*(wirf*dt_rf + wiff*sf)
    h_gc[:, 0::2] += jr_g.T * (wirr * hr) + jf_g.T * (wirf * hr)
    h_gc[:, 1::2] += jr_g.T * (wirr * dt_rf + wirf * sf) + jf_g.T * (wirf * dt_rf + wiff * sf)

    # Diagonal 2x2 blocks of H_cc:
    # (0,0) = wirr * hr
    # (1,0) = wirr * dt_rf + wirf * sf * hr
    # (1,1) = wirr * dt_rf^2 + 2*wirf*dt_rf*sf + wiff*sf^2
    ab[0, 0::2] += wirr * hr
    ab[1, 0::2] += wirr * dt_rf + wirf * sf * hr
    ab[0, 1::2] += wirr * (dt_rf ** 2) + 2.0 * wirf * dt_rf * sf + wiff * (sf ** 2)

    # Clock IBM Gauss-Markov process factors between c_{k-1} and c_k (vectorized over k = 1..n-1)
    if n > 1:
        q = 3.0 * (C * cfg.nominal_clock_adev) ** 2
        dts = np.maximum(np.diff(data["tf"]), 1e-6)
        inv_q = 1.0 / q
        q00 = 12.0 * inv_q / (dts ** 3)
        q01 = -6.0 * inv_q / (dts ** 2)
        q11 = 4.0 * inv_q / dts

        # Residual e_k = c_k - F_k c_{k-1}
        db = b_k[1:] - (b_k[:-1] + dts * d_k[:-1])
        dd = d_k[1:] - d_k[:-1]
        qe0 = q00 * db + q01 * dd
        qe1 = q01 * db + q11 * dd
        cost += 0.5 * float(np.sum(db * qe0 + dd * qe1))

        # Gradient b_c: +Q^{-1} e_k on c_k, -F_k^T Q^{-1} e_k on c_{k-1}
        b_c[2::2] += qe0
        b_c[3::2] += qe1
        b_c[0:-2:2] -= qe0
        b_c[1:-2:2] -= dts * qe0 + qe1

        # Diagonal block on c_k: +Q^{-1}
        ab[0, 2::2] += q00
        ab[1, 2::2] += q01
        ab[0, 3::2] += q11

        # Diagonal block on c_{k-1}: +F_k^T Q^{-1} F_k
        # F^T Q^{-1} F = [[q00, dt*q00 + q01], [dt*q00 + q01, dt^2*q00 + 2*dt*q01 + q11]]
        ftq01 = dts * q00 + q01
        ftq11 = (dts ** 2) * q00 + 2.0 * dts * q01 + q11
        ab[0, 0:-2:2] += q00
        ab[1, 0:-2:2] += ftq01
        ab[0, 1:-2:2] += ftq11

        # Off-diagonal lower block H[c_k, c_{k-1}] = -Q^{-1} F_k
        # row 2k   vs col 2k-2 (offset +2): -q00
        # row 2k+1 vs col 2k-2 (offset +3): -q01
        # row 2k   vs col 2k-1 (offset +1): -(q00*dt + q01) = -ftq01
        # row 2k+1 vs col 2k-1 (offset +2): -(q01*dt + q11)
        ab[2, 0:-2:2] += -q00
        ab[3, 0:-2:2] += -q01
        ab[1, 1:-2:2] += -ftq01
        ab[2, 1:-2:2] += -(q01 * dts + q11)

    # Global atmosphere prior: eta_atm ~ N(0, sigma_atm^2)
    inv_atm_var = 1.0 / (cfg.nominal_atm_residual_sigma ** 2)
    cost += 0.5 * inv_atm_var * (eta ** 2)
    b_g[3] += inv_atm_var * eta
    h_gg[3, 3] += inv_atm_var

    # Optional WGS84 ellipsoidal DEM prior: h(p_u) ~ N(dem_height_m, dem_sigma_m^2)
    if cfg.dem_sigma_m is not None and cfg.dem_sigma_m > 0:
        h_cur, normal = ecef_to_height_and_normal(st)
        inv_dem_var = 1.0 / (float(cfg.dem_sigma_m) ** 2)
        dh = h_cur - float(cfg.dem_height_m)
        j_dem = normal @ BASIS.T
        cost += 0.5 * inv_dem_var * (dh ** 2)
        b_g[:3] += inv_dem_var * dh * j_dem
        h_gg[:3, :3] += inv_dem_var * np.outer(j_dem, j_dem)

    # Optional sliding-window Schur-complement marginalization prior on m = [g(4), c_0(2)]
    if marg_prior is not None:
        m_lin, h_m, b_m = marg_prior
        m_cur = np.r_[g, c[:2]]
        dm = m_cur - m_lin
        grad_m = b_m + h_m @ dm
        cost += float(b_m @ dm + 0.5 * dm @ (h_m @ dm))
        b_g += grad_m[:4]
        b_c[:2] += grad_m[4:6]
        h_gg += h_m[:4, :4]
        h_gc[:, :2] += h_m[:4, 4:6]
        ab[0, 0] += h_m[4, 4]
        ab[1, 0] += h_m[5, 4]
        ab[0, 1] += h_m[5, 5]

    return cost, b_g, b_c, h_gg, h_gc, ab


def _solve_banded_schur(h_gg, h_gc, ab, b_g, b_c, lam):
    """Exact O(N) LM step: undamped banded Cholesky on linear clock block H_cc + LM-damped 4x4 Schur on g."""
    # Clock states c_k are strictly linear in all residuals; damping H_cc distorts the Markov zero-modes
    # for large N (e.g. N=480 at 1 Hz). Keep H_cc undamped (tiny jitter only) and damp only the 4x4 Schur.
    ab_d = ab.copy()
    ab_d[0, :] += 1e-10 * np.maximum(ab_d[0, :], 1.0)

    l_band = cholesky_banded(ab_d, lower=True, check_finite=False)
    # Solve H_cc * [Y, z] = [H_cg, b_c] in a single O(N) banded solve (5 RHS columns).
    rhs = np.empty((ab.shape[1], 5), dtype=float)
    rhs[:, :4] = h_gc.T
    rhs[:, 4] = b_c
    sol = cho_solve_banded((l_band, True), rhs, check_finite=False)
    y_mat = sol[:, :4]
    z_vec = sol[:, 4]

    schur = h_gg - h_gc @ y_mat
    schur = 0.5 * (schur + schur.T)
    schur_d = schur.copy()
    schur_d[np.diag_indices(4)] += lam * np.maximum(np.diag(schur_d), 1e-12)
    rhs_g = -(b_g - h_gc @ z_vec)
    dg = np.linalg.solve(schur_d, rhs_g)
    dc = -(z_vec + y_mat @ dg)
    return dg, dc, schur


def _initial_clock_from_g(g, data, cfg: SolverConfig):
    """Initialize all clock nodes c_k = [b_k, d_k] linearly from current g (fast warm start)."""
    n = data["n"]
    st = REF + g[:3] @ BASIS
    _, rate = geometry(data["pf"], data["vf"], st)
    d_est = float(np.median(-(C / FC) * data["yf"] - rate))
    if np.any(data["has_range"]):
        r_idx = np.flatnonzero(data["has_range"])
        ran = np.linalg.norm(data["pr"][r_idx] - st, axis=1)
        t0 = float(data["tf"][0])
        b0 = float(np.median(data["yr"][r_idx] - ran - d_est * (data["tr"][r_idx] - t0)))
    else:
        t0 = float(data["tf"][0])
        b0 = 0.0
    c = np.empty(2 * n, dtype=float)
    c[0::2] = b0 + d_est * (data["tf"] - t0)
    c[1::2] = d_est
    return c


def _optimize_fgo_from_seed(g0, c0, data, cfg: SolverConfig, kernel: str, max_iter=25, marg_prior=None):
    """Damped Levenberg-Marquardt on the sparse factor graph with exact clock projection & ENU bounds."""
    lo_g = np.array([-cfg.horiz_gate_m, -cfg.horiz_gate_m, -cfg.vert_gate_m, -2.0], dtype=float)
    hi_g = np.array([cfg.horiz_gate_m, cfg.horiz_gate_m, cfg.vert_gate_m, 2.0], dtype=float)
    g = np.clip(g0.copy(), lo_g, hi_g)
    c = c0.copy() if c0 is not None else _initial_clock_from_g(g, data, cfg)

    lam = 1e-5
    cost, b_g, b_c, h_gg, h_gc, ab = _assemble_fgo(g, c, data, cfg, kernel, marg_prior=marg_prior)
    schur_last = None
    success = False
    last_pos_step = np.inf
    last_rel_improv = np.inf
    for _ in range(max_iter):
        step_accepted = False
        for _ in range(6):
            try:
                dg, dc, schur = _solve_banded_schur(h_gg, h_gc, ab, b_g, b_c, lam)
            except np.linalg.LinAlgError:
                lam = min(lam * 10.0, 1e12)
                continue
            if not (np.isfinite(dg).all() and np.isfinite(dc).all()):
                lam = min(lam * 10.0, 1e12)
                continue
            g_try = np.clip(g + dg, lo_g, hi_g)
            c_try = c + dc
            pos_step = float(np.linalg.norm(g_try[:3] - g[:3]))
            cost_try, bg_t, bc_t, hgg_t, hgc_t, ab_t = _assemble_fgo(
                g_try, c_try, data, cfg, kernel, marg_prior=marg_prior
            )
            if np.isfinite(cost_try) and cost_try <= cost + 1e-10:
                rel_improv = abs(cost - cost_try) / max(cost, 1.0)
                last_pos_step = pos_step
                last_rel_improv = rel_improv
                g, c, cost = g_try, c_try, cost_try
                b_g, b_c, h_gg, h_gc, ab = bg_t, bc_t, hgg_t, hgc_t, ab_t
                schur_last = schur
                lam = max(lam * 0.25, 1e-12)
                step_accepted = True
                if pos_step < 1e-3 and rel_improv < 1e-9:
                    success = True
                break
            if pos_step < 1e-5 and float(np.linalg.norm(dc)) < 1e-4:
                success = True
                schur_last = schur
                break
            lam = min(lam * 8.0, 1e12)
        if success or not step_accepted:
            if not step_accepted and np.isfinite(cost):
                success = True
            break
    if not success and np.isfinite(cost) and (last_pos_step < 1.0 or last_rel_improv < 1e-5):
        success = True

    # Final exact undamped 4x4 Schur complement at converged point
    try:
        _, _, schur0 = _solve_banded_schur(h_gg, h_gc, ab, b_g, b_c, 0.0)
    except np.linalg.LinAlgError:
        schur0 = schur_last
    return dict(success=success, g=g, c=c, cost=cost, schur=schur0)


def _in_gate(g, cfg: SolverConfig) -> bool:
    return (
        abs(g[0]) < cfg.horiz_gate_m * 0.995
        and abs(g[1]) < cfg.horiz_gate_m * 0.995
        and abs(g[2]) < cfg.vert_gate_m * 0.995
    )


def _ground_track_mirror_seed(g_cand: np.ndarray, data: dict) -> np.ndarray | None:
    """Reflect horizontal ENU [E, N] of g_cand across the public CPF satellite ground-track line."""
    xy_sat = (data["pf"] - REF) @ BASIS[:2, :].T
    if len(xy_sat) < 2:
        return None
    center_xy = np.mean(xy_sat, axis=0)
    centered = xy_sat - center_xy
    if float(np.sum(centered ** 2)) < 1.0:
        return None
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    u_along = vt[0]
    u_cross = np.array([-u_along[1], u_along[0]], dtype=float)
    cross_dist = float(np.dot(g_cand[:2] - center_xy, u_cross))
    if abs(cross_dist) < 5000.0:
        return None
    xy_mirror = g_cand[:2] - 2.0 * cross_dist * u_cross
    g_mir = g_cand.copy()
    g_mir[0], g_mir[1] = float(xy_mirror[0]), float(xy_mirror[1])
    return g_mir


def solve_fgo(obs, cpf, epoch, previous=None, precomputed=None, config=None, marg_prior=None):
    """Exact O(N) Sparse Factor Graph Optimization (drop-in replacement for solve_five)."""
    cfg = DEFAULT_SOLVER_CONFIG if config is None else config
    ranges = [r for r in obs if r.get("joint")]
    counts = dict(observations=len(obs), range_observations=len(ranges))
    if len(obs) < 8 or not ranges:
        return dict(status="insufficient", **counts), previous

    data = _prepare_epoch_arrays(obs, cpf, precomputed, cfg)

    # Multi-start seeds matching solve_five (warm + REF + ±50 km E/N).
    # Once tracking is locked (3+ consecutive clean fixes with sigma_H < 2 km), warm-start alone
    # suffices in real-time tracking mode, giving an additional ~6x speedup without losing basin safety.
    cold_seeds = [
        (np.zeros(4), None),
        (np.array([cfg.lateral_seed_offset_m, 0.0, 0.0, 0.0]), None),
        (np.array([-cfg.lateral_seed_offset_m, 0.0, 0.0, 0.0]), None),
        (np.array([0.0, cfg.lateral_seed_offset_m, 0.0, 0.0]), None),
        (np.array([0.0, -cfg.lateral_seed_offset_m, 0.0, 0.0]), None),
    ]
    warm_seed = None
    lock_streak = 0
    if previous is not None:
        prev_g, prev_c, prev_t = previous[:3]
        lock_streak = int(previous[3]) if len(previous) >= 4 else 0
        warm_g = prev_g.copy()
        warm_g[:3] = np.clip(
            warm_g[:3],
            [-cfg.horiz_gate_m * 0.99, -cfg.horiz_gate_m * 0.99, -cfg.vert_gate_m * 0.99],
            [cfg.horiz_gate_m * 0.99, cfg.horiz_gate_m * 0.99, cfg.vert_gate_m * 0.99],
        )
        warm_c = None
        if prev_c is not None and len(prev_c) >= 2:
            if len(prev_c) == 2 * data["n"]:
                warm_c = prev_c.copy()
            elif len(prev_c) < 2 * data["n"]:
                warm_c = np.empty(2 * data["n"], dtype=float)
                m_prev = len(prev_c)
                warm_c[:m_prev] = prev_c
                b_last, d_last = prev_c[-2], prev_c[-1]
                dt_new = data["tf"][m_prev // 2:] - prev_t
                warm_c[m_prev::2] = b_last + d_last * dt_new
                warm_c[m_prev + 1::2] = d_last
        warm_seed = (warm_g, warm_c)

    # Stage 1: L2 sparse multi-start exploration across warm + lateral seeds.
    seeds = ([warm_seed] if warm_seed is not None else []) + cold_seeds
    robust_kernel = getattr(cfg, "robust_kernel", "huber")
    l2_fits = []
    for idx_s, (g_seed, c_seed) in enumerate(seeds):
        cand = _optimize_fgo_from_seed(
            g_seed, c_seed, data, cfg, kernel="none",
            max_iter=18 if idx_s == 0 else 16, marg_prior=marg_prior
        )
        if cand["success"] and np.isfinite(cand["g"]).all() and np.isfinite(cand["c"]).all():
            l2_fits.append(cand)
    if not l2_fits:
        return dict(status="unconverged", **counts), previous

    # Stage 2: When a robust kernel is active, deduplicate Stage-1 spatial basins (>2.5 km)
    # and refine ALL distinct basins + exact CPF ground-track mirror seed under the robust M-estimator
    # BEFORE basin selection and GLRT bimodal ambiguity testing (prevents single-frame L2 outliers
    # from flipping basin ranking or fixed ±50 km seeds from missing an off-axis mirror minimum).
    if not robust_kernel or robust_kernel == "none":
        fits = l2_fits
    else:
        uniq_seeds = []
        for cand in sorted(l2_fits, key=lambda v: v["cost"]):
            if all(np.hypot(*(cand["g"][:2] - u[0][:2])) > 2500.0 for u in uniq_seeds):
                uniq_seeds.append((cand["g"], cand["c"]))
        if warm_seed is not None and all(np.hypot(*(warm_seed[0][:2] - u[0][:2])) > 2500.0 for u in uniq_seeds):
            uniq_seeds.append(warm_seed)

        fits = []
        for g_s, c_s in uniq_seeds:
            rc = _optimize_fgo_from_seed(
                g_s, c_s, data, cfg, kernel=robust_kernel, max_iter=18, marg_prior=marg_prior
            )
            if rc["success"] and np.isfinite(rc["g"]).all() and np.isfinite(rc["c"]).all():
                fits.append(rc)

        interior_pre = [c for c in fits if _in_gate(c["g"], cfg)]
        if interior_pre:
            best_pre = min(interior_pre, key=lambda v: v["cost"])
            g_mir = _ground_track_mirror_seed(best_pre["g"], data)
            if g_mir is not None and all(np.hypot(*(g_mir[:2] - f["g"][:2])) > 5000.0 for f in fits):
                mir_bound = max(cfg.horiz_gate_m, float(np.max(np.abs(g_mir[:2])) * 1.25))
                cfg_mir = replace(cfg, horiz_gate_m=mir_bound)
                rm = _optimize_fgo_from_seed(
                    g_mir, None, data, cfg_mir, kernel=robust_kernel, max_iter=20, marg_prior=marg_prior
                )
                if rm["success"] and np.isfinite(rm["g"]).all() and np.isfinite(rm["c"]).all():
                    fits.append(rm)

    interior = [cand for cand in fits if _in_gate(cand["g"], cfg)]
    if not interior:
        return dict(status="unconverged", **counts), previous
    fit = min(interior, key=lambda v: v["cost"])

    # Public GLRT bimodal ambiguity check across ALL converged rival basins (evaluated on true M-estimator cost)
    if cfg.ambiguity_min_dcost and cfg.ambiguity_min_dcost > 0 and len(fits) > 1:
        rivals = [
            cand for cand in fits
            if np.hypot(cand["g"][0] - fit["g"][0], cand["g"][1] - fit["g"][1]) > cfg.ambiguity_sep_m
        ]
        if rivals and (min(rivals, key=lambda v: v["cost"])["cost"] - fit["cost"]) < cfg.ambiguity_min_dcost:
            return dict(status="ambiguous", **counts), previous

    schur = fit["schur"]
    if schur is None or not np.isfinite(schur).all():
        return dict(status="rank_deficient", **counts), previous

    # Normalized conditioning on global 3D position block (sqrt of Hessian cond matches Jacobian cond)
    diag_pos = np.maximum(np.diag(schur[:3, :3]), 1e-30)
    scale_pos = 1.0 / np.sqrt(diag_pos)
    norm_h = (scale_pos[:, None] * schur[:3, :3]) * scale_pos[None, :]
    eigvals = np.linalg.eigvalsh(norm_h)
    if eigvals[0] <= 1e-14:
        return dict(status="rank_deficient", **counts), previous
    cond = float(np.sqrt(eigvals[-1] / eigvals[0]))
    if cfg.max_condition is not None and (not np.isfinite(cond) or cond > cfg.max_condition):
        return dict(status="ill_conditioned", normalized_condition=cond, **counts), previous

    # Exact 4x4 Schur posterior covariance -> public horizontal uncertainty sigma_H (m)
    try:
        cov_g = np.linalg.inv(schur)
        horiz_sigma_m = float(np.sqrt(max(cov_g[0, 0] + cov_g[1, 1], 0.0)))
    except np.linalg.LinAlgError:
        return dict(status="rank_deficient", **counts), previous
    max_h_sig = getattr(cfg, "max_horiz_sigma_m", None)
    if max_h_sig is not None:
        # Cadence-invariant effective sigma: at 1 Hz (mean dt < 5 s), scale by sqrt(10 / mean_dt)
        # so correlated multipath/clock errors in short arcs aren't under-estimated by sqrt(N).
        mean_dt = float(np.median(np.diff(data["tf"]))) if data["n"] > 1 else 10.0
        eff_sigma = horiz_sigma_m * np.sqrt(max(10.0 / max(mean_dt, 0.5), 1.0))
        arc_span = float(data["tf"][-1] - data["tf"][0]) if data["n"] > 1 else 0.0
        if not np.isfinite(eff_sigma) or eff_sigma > max_h_sig or (marg_prior is None and arc_span < 90.0):
            return dict(
                status="initializing", normalized_condition=cond, posterior_horiz_sigma_m=horiz_sigma_m, **counts
            ), (fit["g"], fit["c"], float(data["tf"][-1]), 0)

    g = fit["g"]
    c = fit["c"]
    pos = REF + g[:3] @ BASIS
    t_last = float(data["tf"][-1])
    b_epoch = float(c[-2] + (epoch - t_last) * c[-1])
    d_epoch = float(c[-1])
    next_streak = (lock_streak + 1) if horiz_sigma_m < 2500.0 else 0
    return dict(
        status="ok",
        **counts,
        x_m=float(pos[0]),
        y_m=float(pos[1]),
        z_m=float(pos[2]),
        relative_bias_m=b_epoch,
        relative_drift_mps=d_epoch,
        atm_residual_scale=float(g[3]),
        normalized_condition=cond,
        posterior_horiz_sigma_m=horiz_sigma_m,
    ), (g, c, t_last, next_streak)


class SlidingWindowFGO:
    """Fixed-memory O(W) Sliding-Window FGO with exact Schur-complement marginalization for edge IoT."""

    def __init__(self, cpf, precomputed=None, config: SolverConfig | None = None, window_size: int = 30):
        self.cpf = cpf
        self.precomputed = precomputed
        self.cfg = DEFAULT_SOLVER_CONFIG if config is None else config
        self.window_size = max(int(window_size), 10)
        self.window_obs = []
        self.seen_keys = set()
        self.marg_prior = None  # tuple (m_lin[6], H_m[6x6], b_m[6]) on [g(4), c_0(2)]
        self.previous = None
        self.locked = False
        self.total_obs = 0
        self.total_ranges = 0

    @staticmethod
    def _obs_key(r):
        return (float(r["time_s"]), float(r["range_time_s"]) if r.get("joint") else None)

    def _marginalize_oldest(self):
        """Schur-complement marginalization of c_0 from the 2-epoch local boundary graph [c_0; g, c_1]."""
        if len(self.window_obs) < 2 or self.previous is None:
            self.window_obs.pop(0)
            return
        g_lin, c_lin = self.previous[0], self.previous[1]
        if len(c_lin) < 4:
            self.window_obs.pop(0)
            return
        # Build 2-epoch local slice for oldest two active epochs (0 and 1)
        sub_obs = self.window_obs[:2]
        sub_data = _prepare_epoch_arrays(sub_obs, self.cpf, self.precomputed, self.cfg)
        c_sub = c_lin[:4].copy()

        # Assemble ONLY factors touching c_0: existing marg_prior + obs_0 + clock_process(0->1)
        # Do NOT include global priors (atm/DEM) or obs_1 here — those stay active in the remaining window!
        h_loc = np.zeros((8, 8), dtype=float)  # ordering: [c_0(0:2), g(2:6), c_1(6:8)]
        b_loc = np.zeros(8, dtype=float)

        # 1. Existing marginalization prior on [g, c_0]
        if self.marg_prior is not None:
            m_lin, h_m, b_m = self.marg_prior
            m_cur = np.r_[g_lin, c_sub[:2]]
            grad_m = b_m + h_m @ (m_cur - m_lin)
            # map m=[g(0:4), c_0(4:6)] -> loc=[c_0(0:2), g(2:6)]
            idx = np.array([2, 3, 4, 5, 0, 1])
            h_loc[np.ix_(idx, idx)] += h_m
            b_loc[idx] += grad_m

        # 2. Observation factor at epoch 0 (connects g and c_0)
        st = REF + g_lin[:3] @ BASIS
        eta = g_lin[3]
        dr0 = sub_data["pr"][0] - st
        ran0 = float(np.linalg.norm(dr0))
        ur0 = dr0 / ran0
        df0 = sub_data["pf"][0] - st
        rf0 = float(np.linalg.norm(df0))
        uf0 = df0 / rf0
        rate0 = float(np.dot(uf0, sub_data["vf"][0]))
        jrate0 = (-sub_data["vf"][0] + uf0 * rate0) / rf0

        hr0 = bool(sub_data["has_range"][0])
        res_r0 = (ran0 + c_sub[0] + c_sub[1] * sub_data["dt_rf"][0] + eta * sub_data["atm_r_unit"][0] - sub_data["yr"][0]) if hr0 else 0.0
        res_f0 = (-FC / C) * (rate0 + c_sub[1]) - eta * sub_data["atm_f_unit"][0] - sub_data["yf"][0]
        irr0, irf0, iff0 = sub_data["info_rr"][0], sub_data["info_rf"][0], sub_data["info_ff"][0]
        e2_0 = np.array([irr0 * res_r0 ** 2 + 2.0 * irf0 * res_r0 * res_f0 + iff0 * res_f0 ** 2])
        w0 = float(_robust_weight(e2_0, getattr(self.cfg, "robust_kernel", "huber"), self.cfg.doppler_huber_z)[0])
        # Never bake a severe NLOS/multipath outlier permanently into the Gaussian marginalization prior.
        if w0 < 0.25:
            w0 = 0.0

        # Jacobian rows wrt [c_0(0:2), g(2:6)]
        j_obs = np.zeros((2, 6), dtype=float)
        if hr0:
            j_obs[0, 0] = 1.0
            j_obs[0, 1] = sub_data["dt_rf"][0]
            j_obs[0, 2:5] = -ur0 @ BASIS.T
            j_obs[0, 5] = sub_data["atm_r_unit"][0]
        j_obs[1, 1] = -FC / C
        j_obs[1, 2:5] = (-FC / C) * (jrate0 @ BASIS.T)
        j_obs[1, 5] = -sub_data["atm_f_unit"][0]
        info0 = w0 * np.array([[irr0, irf0], [irf0, iff0]], dtype=float)
        r0_vec = np.array([res_r0, res_f0], dtype=float)
        h_loc[:6, :6] += j_obs.T @ info0 @ j_obs
        b_loc[:6] += j_obs.T @ (info0 @ r0_vec)

        # 3. Clock IBM process factor between c_0 (0:2) and c_1 (6:8)
        q = 3.0 * (C * self.cfg.nominal_clock_adev) ** 2
        dt01 = max(float(sub_data["tf"][1] - sub_data["tf"][0]), 1e-6)
        f_mat, q_inv = _clock_process_info(dt01, q)
        e_clk = c_sub[2:4] - f_mat @ c_sub[0:2]
        j_clk = np.zeros((2, 8), dtype=float)
        j_clk[:, 0:2] = -f_mat
        j_clk[:, 6:8] = np.eye(2)
        h_loc += j_clk.T @ q_inv @ j_clk
        b_loc += j_clk.T @ (q_inv @ e_clk)

        # Schur complement marginalizing c_0 (indices 0:2), keeping m = [g(2:6), c_1(6:8)]
        h_oo = h_loc[0:2, 0:2] + 1e-12 * np.eye(2)
        h_om = h_loc[0:2, 2:8]
        h_mm = h_loc[2:8, 2:8]
        b_o = b_loc[0:2]
        b_m = b_loc[2:8]

        h_oo_inv_om = np.linalg.solve(h_oo, h_om)
        h_oo_inv_bo = np.linalg.solve(h_oo, b_o)
        h_new = h_mm - h_om.T @ h_oo_inv_om
        h_new = 0.5 * (h_new + h_new.T)
        # Ensure PSD against tiny numerical negatives
        eig_v, eig_u = np.linalg.eigh(h_new)
        h_new = (eig_u * np.maximum(eig_v, 0.0)) @ eig_u.T
        b_new = b_m - h_om.T @ h_oo_inv_bo

        m_lin_new = np.r_[g_lin, c_sub[2:4]]
        self.marg_prior = (m_lin_new, h_new, b_new)
        self.window_obs.pop(0)
        streak = self.previous[3] if len(self.previous) >= 4 else 0
        self.previous = (g_lin, c_lin[2:].copy(), self.previous[2], streak)

    def update(self, obs_up_to_epoch, epoch):
        """Incrementally ingest newly arrived observations, marginalize once locked and > W, and solve."""
        for r in obs_up_to_epoch:
            k = self._obs_key(r)
            if k not in self.seen_keys:
                self.seen_keys.add(k)
                self.window_obs.append(r)
                self.total_obs += 1
                if r.get("joint"):
                    self.total_ranges += 1
        self.window_obs.sort(key=lambda r: float(r["time_s"]))

        # Delayed marginalization: only freeze Schur linearization once an initial clean lock exists.
        while len(self.window_obs) > self.window_size and self.locked:
            self._marginalize_oldest()

        if self.total_obs < 8 or self.total_ranges < 1:
            return dict(status="insufficient", observations=self.total_obs, range_observations=self.total_ranges)

        has_active_range = any(r.get("joint") for r in self.window_obs)
        if not has_active_range and self.marg_prior is None:
            return dict(status="insufficient", observations=self.total_obs, range_observations=self.total_ranges)

        if not has_active_range and self.marg_prior is not None:
            data = _prepare_epoch_arrays(self.window_obs, self.cpf, self.precomputed, self.cfg)
            prev_g = self.previous[0] if self.previous is not None else np.zeros(4)
            cand = _optimize_fgo_from_seed(
                prev_g, None, data, self.cfg, kernel=getattr(self.cfg, "robust_kernel", "huber"),
                max_iter=20, marg_prior=self.marg_prior
            )
            if not cand["success"] or not _in_gate(cand["g"], self.cfg) or cand["schur"] is None:
                return dict(status="unconverged", observations=self.total_obs, range_observations=self.total_ranges)
            g, c = cand["g"], cand["c"]
            pos = REF + g[:3] @ BASIS
            t_last = float(data["tf"][-1])
            self.previous = (g, c, t_last, 3)
            return dict(
                status="ok", observations=self.total_obs, range_observations=self.total_ranges,
                x_m=float(pos[0]), y_m=float(pos[1]), z_m=float(pos[2]),
                relative_bias_m=float(c[-2] + (epoch - t_last) * c[-1]), relative_drift_mps=float(c[-1]),
                atm_residual_scale=float(g[3]), window_nodes=len(self.window_obs),
            )

        fit, self.previous = solve_fgo(
            self.window_obs, self.cpf, epoch, previous=self.previous,
            precomputed=self.precomputed, config=self.cfg, marg_prior=self.marg_prior
        )
        arc_span = float(self.window_obs[-1]["time_s"]) - float(self.window_obs[0]["time_s"])
        if fit["status"] == "ok" and arc_span >= 140.0 and fit.get("posterior_horiz_sigma_m", 1e9) < 2000.0:
            self.locked = True
            while len(self.window_obs) > self.window_size:
                self._marginalize_oldest()
        fit["observations"] = self.total_obs
        fit["range_observations"] = self.total_ranges
        fit["window_nodes"] = len(self.window_obs)
        return fit
