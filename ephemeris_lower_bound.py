"""CPF vs. POD ephemeris error analysis and positioning lower-bound library.

Standalone, zero-intrusion module quantifying how broadcast/forecast CPF orbit
errors relative to true GRACE-FO-1 POD (GNV1B) orbits map into physical-layer
OTFS observations and end-to-end FGO localization lower bounds.
"""
from __future__ import annotations

from datetime import datetime
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.signal import fftconvolve
from astropy.time import Time

import run_cpf_stress as rcs
from common import C, FC, FS, geometry, point
from cpf_stress_iq import render_burst, paths
from cpf_stress_models import (
    BASIS,
    REF,
    Clock,
    SolverConfig,
    atmosphere,
    axes,
    look,
    precompute_observations,
)
from cpf_stress_fgo import _assemble_fgo, _prepare_epoch_arrays, solve_fgo
from demo_ephemeris_errors import read_gnv
from k_selection_ablation import _finish_burst_demod, _sync_search_power
from orbits import Orbit
from prepare_station_scene import DEFAULT_TRUTH


DEFAULT_FGO_CFG = SolverConfig(
    dem_sigma_m=25.0,
    solver_mode="fgo",
    robust_kernel="cauchy",
    use_cross_cov=True,
    max_horiz_sigma_m=5000.0,
)

DEFAULT_NOATM_FGO_CFG = SolverConfig(
    atm_correction=0.0,
    dem_sigma_m=25.0,
    solver_mode="fgo",
    robust_kernel="cauchy",
    use_cross_cov=True,
    max_horiz_sigma_m=5000.0,
)

LINEAR_CLOCK_BIAS0_M = 150.0  # user (+120 m) - sat (-30 m)
LINEAR_CLOCK_DRIFT_MPS = (0.55e-6 - 0.03e-6) * C  # user (+0.55 ppm) - sat (+0.03 ppm)


def load_pass_with_all_cpfs(start_iso, files, gnv, step_s=5):
    """Load one GRACE-FO-1 Wuhan pass with POD truth and all 4 CPF age tiers (A/B/C/D)."""
    day = datetime.fromisoformat(start_iso).replace(hour=0, minute=0, second=0, microsecond=0)
    date = start_iso[:10]
    start = (datetime.fromisoformat(start_iso) - day).total_seconds()
    sec, p, v = read_gnv(gnv, Time(day), start - 5, start + 1000)
    pod = Orbit(sec, p, v)
    cpfs, ages_h, selected_files = rcs.select_fresh_cpfs(
        files, start_iso, day, start, ("A", "B", "C", "D"), max_age_h=None
    )
    st = point(*DEFAULT_TRUTH)
    basis = axes(*DEFAULT_TRUTH[:2])
    seed = int(date.replace("-", ""))
    user = Clock(start, start + 950, 120, 0.55e-6, 2e-10, np.random.default_rng(seed + 11))
    sat = Clock(start, start + 950, -30, 0.03e-6, 2e-11, np.random.default_rng(seed + 93))
    truth = dict(
        pod=pod,
        station=st,
        basis=basis,
        ll=DEFAULT_TRUTH,
        start=start,
        user=user,
        sat=sat,
        phase_ref=geometry(*pod.state(start), st)[0],
    )
    grid_1s = np.arange(850, dtype=float)
    peak = float(np.max(look(pod.state(start + grid_1s)[0], st, basis)[0]))
    grid = np.arange(0, 850, step_s)
    elev = look(pod.state(start + grid)[0], st, basis)[0]
    times = [int(t) for t in grid[elev >= 7.5]]
    return dict(
        date=date,
        start_iso=start_iso,
        start=start,
        pod=pod,
        cpfs=cpfs,
        ages_h={k: float(v) for k, v in ages_h.items()},
        cpf_files={k: p.name for k, p in selected_files.items()},
        st=st,
        basis=basis,
        seed=seed,
        user=user,
        sat=sat,
        truth=truth,
        peak_deg=peak,
        times=times,
    )


def make_clock_truth(ctx, user_adev=2e-10, sat_adev=2e-11):
    """Build a truth dict with custom oscillator ADEV while preserving exact pass seeds."""
    start = ctx["start"]
    seed = ctx["seed"]
    user = Clock(start, start + 950, 120, 0.55e-6, float(user_adev), np.random.default_rng(seed + 11))
    sat = Clock(start, start + 950, -30, 0.03e-6, float(sat_adev), np.random.default_rng(seed + 93))
    truth = dict(ctx["truth"], user=user, sat=sat)
    return truth, user, sat


def compute_rtn_basis(p_pod, v_pod):
    """Return unit ECEF RTN basis vectors (R, T, N) each of shape (..., 3)."""
    p_pod = np.asarray(p_pod, dtype=float)
    v_pod = np.asarray(v_pod, dtype=float)
    r_hat = p_pod / np.linalg.norm(p_pod, axis=-1, keepdims=True)
    h_vec = np.cross(p_pod, v_pod)
    n_hat = h_vec / np.linalg.norm(h_vec, axis=-1, keepdims=True)
    t_hat = np.cross(n_hat, r_hat)
    return r_hat, t_hat, n_hat


def compute_orbit_rtn_errors(pod, cpf, epochs_s, station):
    """Compute CPF minus POD orbit errors in RTN frame and station line-of-sight."""
    epochs_s = np.asarray(epochs_s, dtype=float)
    p_pod, v_pod = pod.state(epochs_s)
    p_cpf, v_cpf = cpf.state(epochs_s)
    dp = p_cpf - p_pod
    dv = v_cpf - v_pod

    r_hat, t_hat, n_hat = compute_rtn_basis(p_pod, v_pod)
    d_r = np.sum(dp * r_hat, axis=1)
    d_t = np.sum(dp * t_hat, axis=1)
    d_n = np.sum(dp * n_hat, axis=1)
    dp_norm = np.linalg.norm(dp, axis=1)

    dv_r = np.sum(dv * r_hat, axis=1)
    dv_t = np.sum(dv * t_hat, axis=1)
    dv_n = np.sum(dv * n_hat, axis=1)
    dv_norm = np.linalg.norm(dv, axis=1)

    v_along = np.sum(v_pod * t_hat, axis=1)
    equiv_dt_s = d_t / np.maximum(np.abs(v_along), 1.0)

    r_pod, rr_pod = geometry(p_pod, v_pod, station)
    r_cpf, rr_cpf = geometry(p_cpf, v_cpf, station)
    dr_los = r_cpf - r_pod
    df_los = -(FC / C) * (rr_cpf - rr_pod)

    denom_e = float(np.sum(dp_norm ** 2))
    along_frac = float(np.sum(d_t ** 2) / denom_e) if denom_e > 0.0 else 0.0

    def _stats(arr):
        a = np.asarray(arr, dtype=float)
        abs_a = np.abs(a)
        return dict(
            median_abs=float(np.median(abs_a)),
            rmse=float(np.sqrt(np.mean(a ** 2))),
            p90_abs=float(np.percentile(abs_a, 90)),
            max_abs=float(np.max(abs_a)),
            signed_median=float(np.median(a)),
        )

    return dict(
        n_epochs=int(len(epochs_s)),
        along_track_energy_fraction=along_frac,
        pos_3d_m=_stats(dp_norm),
        pos_R_m=_stats(d_r),
        pos_T_m=_stats(d_t),
        pos_N_m=_stats(d_n),
        vel_3d_mps=_stats(dv_norm),
        vel_R_mps=_stats(dv_r),
        vel_T_mps=_stats(dv_t),
        vel_N_mps=_stats(dv_n),
        equiv_along_track_ms=_stats(equiv_dt_s * 1e3),
        los_range_m=_stats(dr_los),
        los_doppler_hz=_stats(df_los),
    )


def make_perturbed_orbit(pod, axis, offset_m, t_start=None, t_stop=None, dt=0.5):
    """Create a kinematically consistent Orbit shifted by offset_m along R, T, or N."""
    axis = axis.upper()
    if axis not in ("R", "T", "N"):
        raise ValueError(f"Unsupported RTN axis: {axis!r}")
    t0 = float(pod.t[0]) if t_start is None else max(float(pod.t[0]), float(t_start))
    t1 = float(pod.t[-1]) if t_stop is None else min(float(pod.t[-1]), float(t_stop))
    grid = np.arange(t0, t1 + 0.5 * dt, dt)
    grid = grid[(grid >= pod.t[0]) & (grid <= pod.t[-1])]
    p_pod, v_pod = pod.state(grid)
    r_hat, t_hat, n_hat = compute_rtn_basis(p_pod, v_pod)
    e_vec = {"R": r_hat, "T": t_hat, "N": n_hat}[axis]
    p_pert = p_pod + float(offset_m) * e_vec
    # Exact spline time-derivative of shifted trajectory ensures kinematic consistency.
    v_pert = CubicSpline(grid, p_pert, axis=0).derivative(1)(grid)
    return Orbit(grid, p_pert, v_pert)


def make_scaled_cpf_orbit(pod, cpf, alpha):
    """Create Orbit = POD + alpha * (CPF - POD) on overlapping time grid."""
    t_lo = max(float(pod.t[0]), float(cpf.t[0]))
    t_hi = min(float(pod.t[-1]), float(cpf.t[-1]))
    grid = cpf.t[(cpf.t >= t_lo) & (cpf.t <= t_hi)]
    p_pod, v_pod = pod.state(grid)
    p_cpf, v_cpf = cpf.state(grid)
    a = float(alpha)
    return Orbit(grid, p_pod + a * (p_cpf - p_pod), v_pod + a * (v_cpf - v_pod))


def generate_noiseless_observations(
    ctx,
    step_s=5,
    use_atm=True,
    use_clk_rw=True,
    user_adev=2e-10,
    sat_adev=2e-11,
):
    """Generate exact noiseless pseudorange + Doppler observations from POD truth."""
    pod = ctx["pod"]
    st = ctx["st"]
    basis = ctx["basis"]
    start = ctx["start"]
    ll = ctx["truth"]["ll"]

    grid = np.arange(0, 850, step_s)
    elev = look(pod.state(start + grid)[0], st, basis)[0]
    times = [int(t) for t in grid[elev >= 7.5]]

    if use_clk_rw:
        _, user_clk, sat_clk = make_clock_truth(ctx, user_adev=user_adev, sat_adev=sat_adev)
    else:
        user_clk = sat_clk = None

    obs = []
    for t_el in times:
        t = start + float(t_el)
        p, v = pod.state(t)
        el, az = look(p, st, basis)
        skyline = 15.0 if (60.0 <= az <= 135.0 or 235.0 <= az <= 305.0) else 7.5
        if el < skyline:
            continue
        r, rr = geometry(p, v, st)

        # Clamped central difference avoids extrapolating past [start, start+950] at t_el=0.
        tm = max(start, t - 0.25)
        tp = min(start + 950.0, t + 0.25)
        dt_fd = tp - tm

        if use_atm:
            i, n = atmosphere(t, p, st, basis, *ll[:2])
            ip, np_ = atmosphere(tp, pod.state(tp)[0], st, basis, *ll[:2])
            im, nm = atmosphere(tm, pod.state(tm)[0], st, basis, *ll[:2])
            atm_r = float(i + n)
            atm_rr = float(((np_ - ip) - (nm - im)) / dt_fd)
        else:
            atm_r, atm_rr = 0.0, 0.0

        if use_clk_rw:
            b = float(C * (user_clk.spline(t) - sat_clk.spline(t)))
            bp = float(C * (user_clk.spline(tp) - sat_clk.spline(tp)))
            bm = float(C * (user_clk.spline(tm) - sat_clk.spline(tm)))
            bd = float((bp - bm) / dt_fd)
        else:
            b = LINEAR_CLOCK_BIAS0_M + LINEAR_CLOCK_DRIFT_MPS * float(t_el)
            bd = LINEAR_CLOCK_DRIFT_MPS

        obs.append(
            dict(
                time_s=float(t),
                range_time_s=float(t),
                joint=True,
                pilot=True,
                pseudorange_m=float(r + b + atm_r),
                observed_hz=float(-(FC / C) * (rr + bd + atm_rr)),
                variance_m2=1.0,
                variance_hz2=1.0,
                range_quality=1.0,
            )
        )
    return obs, times


def solve_fgo_trajectory(
    obs,
    orb,
    times,
    start,
    st,
    basis,
    solver_cfg,
    final_only=False,
    frame_dur=166896.0 / FS,
    burst_k=8,
):
    """Run cumulative (or final-only) FGO on a pass and return error statistics."""
    precomp = precompute_observations(obs, orb)
    eval_times = [times[-1]] if final_only else times[7:]
    previous = None
    h_list, v_list, p3_list = [], [], []
    last_ok = None
    n_sched = len(eval_times)

    for t_el in eval_times:
        epoch = start + float(t_el) + 0.012 + max(0, int(burst_k) - 1) * frame_dur
        sub = [
            r
            for r in obs
            if r.get("pilot", True) and max(r.get("range_time_s") or 0.0, r["time_s"]) <= epoch
        ]
        fit, previous = solve_fgo(sub, orb, epoch, previous, precomputed=precomp, config=solver_cfg)
        if fit["status"] == "ok":
            enu = basis @ (np.array([fit["x_m"], fit["y_m"], fit["z_m"]], dtype=float) - st)
            h_err = float(np.hypot(enu[0], enu[1]))
            v_err = float(enu[2])
            p3_err = float(np.linalg.norm(enu))
            h_list.append(h_err)
            v_list.append(v_err)
            p3_list.append(p3_err)
            last_ok = dict(
                east_m=float(enu[0]),
                north_m=float(enu[1]),
                up_m=v_err,
                horizontal_m=h_err,
                position_3d_m=p3_err,
            )

    h_arr = np.array(h_list, dtype=float)
    v_arr = np.array(v_list, dtype=float)
    p3_arr = np.array(p3_list, dtype=float)
    return dict(
        scheduled_fixes=int(n_sched),
        valid_fixes=int(len(h_arr)),
        fix_availability=float(len(h_arr) / max(n_sched, 1)),
        horizontal_errors_m=h_list,
        horizontal_median_m=float(np.median(h_arr)) if len(h_arr) else None,
        horizontal_p90_m=float(np.percentile(h_arr, 90)) if len(h_arr) else None,
        horizontal_rmse_m=float(np.sqrt(np.mean(h_arr ** 2))) if len(h_arr) else None,
        vertical_rmse_m=float(np.sqrt(np.mean(v_arr ** 2))) if len(v_arr) else None,
        position_3d_rmse_m=float(np.sqrt(np.mean(p3_arr ** 2))) if len(p3_arr) else None,
        final_horizontal_m=last_ok["horizontal_m"] if last_ok else None,
        final_3d_m=last_ok["position_3d_m"] if last_ok else None,
        final_east_m=last_ok["east_m"] if last_ok else None,
        final_north_m=last_ok["north_m"] if last_ok else None,
        final_up_m=last_ok["up_m"] if last_ok else None,
    )


def analytical_ephemeris_perturbation_bound(obs, orb_err, start, st, basis, cfg: SolverConfig):
    """Exact linearized FGO Gauss-Markov perturbation bound via 1-step Schur complement at truth.

    Reuses _prepare_epoch_arrays and _assemble_fgo(..., kernel='none') from cpf_stress_fgo
    evaluated at true station position and true linear clock so Jacobians, IBM clock process
    factors, atmospheric prior, and DEM prior match solve_fgo identically.
    """
    data = _prepare_epoch_arrays(obs, orb_err, None, cfg)
    n = data["n"]
    # True global state g_true in REF-BASIS frame: st = REF + g[:3] @ BASIS => g[:3] = BASIS @ (st - REF)
    g_true = np.zeros(4, dtype=float)
    g_true[:3] = BASIS @ (st - REF)
    g_true[3] = 0.0

    c_true = np.zeros(2 * n, dtype=float)
    dt_from_start = data["tf"] - float(start)
    c_true[0::2] = LINEAR_CLOCK_BIAS0_M + LINEAR_CLOCK_DRIFT_MPS * dt_from_start
    c_true[1::2] = LINEAR_CLOCK_DRIFT_MPS

    _, b_g, b_c, h_gg, h_gc, ab = _assemble_fgo(g_true, c_true, data, cfg, kernel="none", marg_prior=None)
    ab_reg = ab.copy()
    ab_reg[0, :] += 1e-12
    l_cc = cholesky_banded(ab_reg, lower=True, check_finite=False)
    h_cc_inv_h_cg = cho_solve_banded((l_cc, True), h_gc.T, check_finite=False)
    h_cc_inv_bc = cho_solve_banded((l_cc, True), b_c, check_finite=False)

    schur = h_gg - h_gc @ h_cc_inv_h_cg
    schur = 0.5 * (schur + schur.T)
    rhs = b_g - h_gc @ h_cc_inv_bc
    delta_g = -np.linalg.solve(schur + 1e-12 * np.eye(4), rhs)

    # Convert REF-BASIS ENU shift to true station local ENU frame (basis)
    delta_ecef = delta_g[:3] @ BASIS
    delta_enu = basis @ delta_ecef

    cov_g = np.linalg.inv(schur + 1e-12 * np.eye(4))
    rot = basis @ BASIS.T
    cov_enu = rot @ cov_g[:3, :3] @ rot.T
    horiz_sigma_m = float(np.sqrt(max(cov_enu[0, 0] + cov_enu[1, 1], 0.0)))

    return dict(
        east_m=float(delta_enu[0]),
        north_m=float(delta_enu[1]),
        up_m=float(delta_enu[2]),
        horizontal_m=float(np.hypot(delta_enu[0], delta_enu[1])),
        position_3d_m=float(np.linalg.norm(delta_enu)),
        horiz_sigma_m=horiz_sigma_m,
    )


def simulate_iq_epoch_multi_orbit(
    elapsed,
    profile,
    snrs,
    ctx,
    truth,
    orbits_dict,
    wave,
    pub,
    bin_hz,
    k_frames=8,
):
    """Render K-frame OTFS burst once (POD truth) and run K-frame receiver across multiple orbits.

    Precomputes linear sync FFT correlation once per orbit (for noise + signal) to give
    ~8x speedup over naive per-SNR fftconvolve while remaining bit-identical to receive_burst.
    """
    start = ctx["start"]
    launch = start + float(elapsed)
    st = truth["station"]
    basis = truth["basis"]
    el, az = look(truth["pod"].state(launch)[0], st, basis)
    skyline = 15.0 if (60.0 <= az <= 135.0 or 235.0 <= az <= 305.0) else 7.5
    blocked = bool(el < skyline)

    frame_len = int(wave["meta"]["numSamples"])
    sync = pub["sync"]
    sync_rev = np.conj(sync[::-1])
    off = int(pub["meta"]["offsets"]["sync"])

    first = 0
    sig = None
    gain = None
    if not blocked:
        first, sig, gain, _ = render_burst(launch, wave, truth, profile, ctx["seed"], k_frames=k_frames)

    count = int(np.ceil(0.011 * FS)) + k_frames * frame_len + 1024
    seed_el = int(elapsed) if float(elapsed).is_integer() else int(round(float(elapsed) * 1000))
    rng = np.random.default_rng(np.random.SeedSequence([ctx["seed"], seed_el, 471]))
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))

    # Precompute per-orbit sync correlation bank once for all SNRs
    orbit_banks = {}
    half_s = (100000.0 + C * 1.0e-6 * float(elapsed)) / C
    for orb_name, orb in orbits_dict.items():
        ref_range, ref_rate = geometry(*orb.state(launch), REF)
        step_rx_max = frame_len * (1.0 + max(ref_rate / C + 1.2e-6, 0.0))
        burst_len = int(np.ceil((k_frames - 1) * max(step_rx_max, frame_len) + frame_len)) + 64
        lo = max(0, int((ref_range / C - half_s) * FS))
        hi = min(count, int((ref_range / C + half_s) * FS) + burst_len)
        if hi - lo < burst_len:
            orbit_banks[orb_name] = None
            continue
        ts = np.arange(hi - lo, dtype=np.float64) / FS
        exp_bb = np.exp(2j * np.pi * FC / C * ref_rate * ts)
        c_noise = fftconvolve(base_noise[lo:hi].astype(np.complex128) * exp_bb, sync_rev, mode="valid").astype(
            np.complex64
        )
        c_sig = None
        if not blocked and sig is not None:
            sig_seg = np.zeros(hi - lo, dtype=np.complex128)
            ov_lo = max(lo, first)
            ov_hi = min(hi, first + len(sig))
            if ov_hi > ov_lo:
                sig_seg[ov_lo - lo : ov_hi - lo] = sig[ov_lo - first : ov_hi - first]
            c_sig = fftconvolve(sig_seg * exp_bb, sync_rev, mode="valid").astype(np.complex64)
        orbit_banks[orb_name] = dict(
            lo=lo, hi=hi, ref_rate=ref_rate, c_noise=c_noise, c_sig=c_sig
        )

    rows = []
    for snr in snrs:
        scale = float(10.0 ** (-float(snr) / 20.0))
        iq = base_noise * np.float32(scale)
        if not blocked and sig is not None:
            iq[first : first + len(sig)] += sig

        for orb_name, orb in orbits_dict.items():
            row = dict(
                date=ctx["date"],
                orbit=orb_name,
                tdl=profile,
                snr_db=int(snr),
                elapsed_s=float(elapsed),
                burst_k=int(k_frames),
                elevation_deg=float(el),
                azimuth_deg=float(az),
                blocked=blocked,
                received_payload_snr_db=None if blocked else float(snr + gain),
                pilot=False,
                joint=False,
                correct_pilot=False,
                reason="",
            )
            bank = orbit_banks[orb_name]
            if bank is None:
                row["reason"] = "CPF burst acquisition window too short"
                rows.append(row)
                continue
            try:
                corr = bank["c_noise"] * np.float32(scale)
                if bank["c_sig"] is not None:
                    corr = corr + bank["c_sig"]
                power_f32 = (corr.real ** 2) + (corr.imag ** 2)
                best, best_dh, n_hyps = _sync_search_power(
                    power_f32, bank["hi"] - bank["lo"], frame_len, off, bank["ref_rate"], k_frames, False
                )
                obs = _finish_burst_demod(
                    iq[bank["lo"] : bank["hi"]],
                    launch + bank["lo"] / FS,
                    launch,
                    orb,
                    pub,
                    k_frames,
                    best,
                    best_dh,
                    n_hyps,
                    False,
                )
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                row["reason"] = str(exc)
            else:
                row.update(obs)
                if not blocked:
                    tf = obs["time_s"]
                    ftrue = -FC / C * (paths(tf + 0.1, truth)[1] - paths(tf - 0.1, truth)[1]) / 0.2
                    row["doppler_error_hz"] = float(obs["observed_hz"] - ftrue)
                    sync_t = obs["sync_time_s"]
                    sync_err = (
                        (sync_t - launch) - wave["meta"]["offsets"]["sync"] / FS - paths(sync_t, truth)[0] / C
                    ) * FS
                    row["sync_error_samples"] = float(sync_err)
                    row["correct_pilot"] = bool(
                        abs(sync_err) <= 2.0 and abs(row["doppler_error_hz"]) <= bin_hz / 2.0
                    )
                    if obs["joint"]:
                        row["range_error_m"] = float(obs["pseudorange_m"] - paths(obs["range_time_s"], truth)[0])
            rows.append(row)
    return rows

