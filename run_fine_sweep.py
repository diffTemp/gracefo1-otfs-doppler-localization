"""Fine-grained (1 dB SNR step, 5 s pass step, 2 s dense convergence, 31-pt real complexity) simulation runner."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import gzip
import json
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from astropy.time import Time
from scipy.optimize import least_squares

import run_cpf_stress as rcs
from common import C, FC, FS, ROOT, REF_LLH, point, geometry, dump
from cpf_stress_iq import render, receive, render_burst, receive_burst, paths
from cpf_stress_models import (
    ATM_CORRECTION, BASIS, REF, Clock, axes, atmosphere, look,
    solve_five, precompute_observations, SolverConfig,
)
from cpf_stress_fgo import (
    solve_fgo, SlidingWindowFGO, _prepare_epoch_arrays, _optimize_fgo_from_seed, _in_gate,
)
from demo_ephemeris_errors import read_gnv
from orbits import Orbit
from prepare_station_scene import DEFAULT_TRUTH
from waveform import frame, protocol

OUT_ROOT = ROOT / "results_ntn/fine_sweep_1db_5s"
SNR_FINE = tuple(range(-6, 16, 1))  # 22 points: -6 to +15 dB, 1 dB step
WORKERS = 16  # 16 physical Zen 4 cores on Ryzen 9 7950X

STATE = {}


def solve_five_baseline_wls(obs, cpf, epoch, previous=None, precomputed=None):
    """Original diagonal WLS baseline solver (from docs/make_report.py) on precomputed CPF states."""
    ranges = [r for r in obs if r["joint"]]
    counts = dict(observations=len(obs), range_observations=len(ranges))
    if len(obs) < 8 or not ranges:
        return dict(status="insufficient", **counts), previous

    def _obs_key(r):
        return (float(r["time_s"]), float(r["range_time_s"]) if r.get("joint") else None)

    t = np.array([float(r["time_s"]) for r in obs])
    tr = np.array([float(r["range_time_s"]) for r in ranges])
    yf = np.array([float(r["observed_hz"]) for r in obs])
    yr = np.array([float(r["pseudorange_m"]) for r in ranges])
    sf = np.sqrt(np.maximum(1.0, [float(r["variance_hz2"]) for r in obs]))
    sr = np.sqrt(np.maximum(1.0, [float(r["variance_m2"]) for r in ranges]))

    if precomputed is not None and all(_obs_key(r) in precomputed for r in obs):
        pf = np.array([precomputed[_obs_key(r)]["pf"] for r in obs])
        vf = np.array([precomputed[_obs_key(r)]["vf"] for r in obs])
        atm_f_unit = np.array([precomputed[_obs_key(r)]["atm_f_unit"] for r in obs])
        pr = np.array([precomputed[_obs_key(r)]["pr"] for r in ranges])
        atm_r_unit = np.array([precomputed[_obs_key(r)]["atm_r_unit"] for r in ranges])
    else:
        pr = cpf.state(tr)[0]
        pf, vf = cpf.state(t)
        i, n = atmosphere(tr, pr, REF, BASIS, *REF_LLH[:2])
        ip, np_ = atmosphere(t + 0.25, cpf.state(t + 0.25)[0], REF, BASIS, *REF_LLH[:2])
        im, nm = atmosphere(t - 0.25, cpf.state(t - 0.25)[0], REF, BASIS, *REF_LLH[:2])
        atm_r_unit = i + n
        atm_f_unit = (FC / C) * ((np_ - ip) - (nm - im)) / 0.5

    yr = yr - ATM_CORRECTION * atm_r_unit
    yf = yf + ATM_CORRECTION * atm_f_unit
    center = float(np.mean(tr))
    dt = tr - center

    def residual(x):
        st = REF + x[:3] @ BASIS
        _, rate = geometry(pf, vf, st)
        return np.r_[
            (np.linalg.norm(pr - st, axis=1) + x[3] + dt * x[4] - yr) / sr,
            (-FC / C * (rate + x[4]) - yf) / sf,
        ]

    def jac(x):
        st = REF + x[:3] @ BASIS
        dr = pr - st
        df = pf - st
        ur = dr / np.linalg.norm(dr, axis=1)[:, None]
        rf = np.linalg.norm(df, axis=1)
        uf = df / rf[:, None]
        rate = np.sum(uf * vf, axis=1)
        jrate = (-vf + uf * rate[:, None]) / rf[:, None]
        return np.vstack([
            np.column_stack([-ur @ BASIS.T, np.ones(len(dt)), dt]) / sr[:, None],
            (-FC / C) * np.column_stack([jrate @ BASIS.T, np.zeros(len(t)), np.ones(len(t))]) / sf[:, None],
        ])

    seeds = [np.zeros(5)]
    if previous is not None:
        last, tc = previous
        w = last.copy()
        w[3] += (center - tc) * w[4]
        seeds.insert(0, w)
    fits = [
        v for v in (least_squares(residual, s, jac=jac, x_scale="jac", max_nfev=100) for s in seeds)
        if v.success and np.isfinite(v.x).all()
    ]
    if not fits:
        return dict(status="unconverged", **counts), previous
    fit = min(fits, key=lambda v: v.cost)
    design = fit.jac / np.maximum(np.linalg.norm(fit.jac, axis=0), 1e-30)
    if np.linalg.matrix_rank(design) < 5:
        return dict(status="rank_deficient", **counts), previous
    pos = REF + fit.x[:3] @ BASIS
    return dict(
        status="ok", **counts,
        x_m=float(pos[0]), y_m=float(pos[1]), z_m=float(pos[2]),
        relative_bias_m=float(fit.x[3] + (epoch - center) * fit.x[4]),
        relative_drift_mps=float(fit.x[4]),
    ), (fit.x, center)


def _solve_fgo_legacy_l2_select(obs, cpf, epoch, previous=None, precomputed=None, config=None):
    """Pre-fix FGO behavior (L2 Stage-1 selection without CPF mirror probe) retained ONLY for before/after comparison plot."""
    cfg = config
    ranges = [r for r in obs if r.get("joint")]
    counts = dict(observations=len(obs), range_observations=len(ranges))
    if len(obs) < 8 or not ranges:
        return dict(status="insufficient", **counts), previous
    data = _prepare_epoch_arrays(obs, cpf, precomputed, cfg)
    cold_seeds = [
        (np.zeros(4), None),
        (np.array([cfg.lateral_seed_offset_m, 0.0, 0.0, 0.0]), None),
        (np.array([-cfg.lateral_seed_offset_m, 0.0, 0.0, 0.0]), None),
        (np.array([0.0, cfg.lateral_seed_offset_m, 0.0, 0.0]), None),
        (np.array([0.0, -cfg.lateral_seed_offset_m, 0.0, 0.0]), None),
    ]
    warm_seed = None
    if previous is not None:
        prev_g, prev_c, prev_t = previous[:3]
        warm_g = np.clip(prev_g.copy(), [-cfg.horiz_gate_m * 0.99, -cfg.horiz_gate_m * 0.99, -cfg.vert_gate_m * 0.99, -2.0],
                         [cfg.horiz_gate_m * 0.99, cfg.horiz_gate_m * 0.99, cfg.vert_gate_m * 0.99, 2.0])
        warm_c = None
        if prev_c is not None and 2 <= len(prev_c) <= 2 * data["n"]:
            if len(prev_c) == 2 * data["n"]:
                warm_c = prev_c.copy()
            else:
                warm_c = np.empty(2 * data["n"], dtype=float)
                m_prev = len(prev_c)
                warm_c[:m_prev] = prev_c
                dt_new = data["tf"][m_prev // 2:] - prev_t
                warm_c[m_prev::2] = prev_c[-2] + prev_c[-1] * dt_new
                warm_c[m_prev + 1::2] = prev_c[-1]
        warm_seed = (warm_g, warm_c)
    seeds = ([warm_seed] if warm_seed is not None else []) + cold_seeds
    fits = []
    for idx_s, (g_s, c_s) in enumerate(seeds):
        cand = _optimize_fgo_from_seed(g_s, c_s, data, cfg, kernel="none", max_iter=18 if idx_s == 0 else 16)
        if cand["success"] and np.isfinite(cand["g"]).all() and np.isfinite(cand["c"]).all():
            fits.append(cand)
    interior = [c for c in fits if _in_gate(c["g"], cfg)]
    if not interior:
        return dict(status="unconverged", **counts), previous
    fit = min(interior, key=lambda v: v["cost"])
    rivals = [c for c in fits if np.hypot(c["g"][0] - fit["g"][0], c["g"][1] - fit["g"][1]) > cfg.ambiguity_sep_m]
    if rivals and (min(rivals, key=lambda v: v["cost"])["cost"] - fit["cost"]) < cfg.ambiguity_min_dcost:
        return dict(status="ambiguous", **counts), previous
    fit2 = _optimize_fgo_from_seed(fit["g"], fit["c"], data, cfg, kernel=cfg.robust_kernel, max_iter=18)
    if fit2["success"] and np.isfinite(fit2["g"]).all() and _in_gate(fit2["g"], cfg):
        fit = fit2
    schur = fit["schur"]
    cov_g = np.linalg.inv(schur)
    horiz_sigma_m = float(np.sqrt(max(cov_g[0, 0] + cov_g[1, 1], 0.0)))
    mean_dt = float(np.median(np.diff(data["tf"]))) if data["n"] > 1 else 10.0
    eff_sigma = horiz_sigma_m * np.sqrt(max(10.0 / max(mean_dt, 0.5), 1.0))
    arc_span = float(data["tf"][-1] - data["tf"][0]) if data["n"] > 1 else 0.0
    if eff_sigma > cfg.max_horiz_sigma_m or arc_span < 90.0:
        return dict(status="initializing", **counts), (fit["g"], fit["c"], float(data["tf"][-1]), 0)
    pos = REF + fit["g"][:3] @ BASIS
    t_last = float(data["tf"][-1])
    b_ep = float(fit["c"][-2] + (epoch - t_last) * fit["c"][-1])
    return dict(status="ok", x_m=float(pos[0]), y_m=float(pos[1]), z_m=float(pos[2]), relative_bias_m=b_ep, **counts), (fit["g"], fit["c"], t_last, 1)


def _capture_fine(task):
    elapsed, profile = task
    s = STATE
    truth = s["truth"]
    k_frames = int(s["burst_k"])
    snrs = s["snrs"]
    launch = s["start"] + float(elapsed)
    st = truth["station"]
    el, az = look(truth["pod"].state(launch)[0], st, truth["basis"])
    skyline = 15.0 if (60.0 <= az <= 135.0 or 235.0 <= az <= 305.0) else 7.5
    blocked = bool(el < skyline)
    if not blocked:
        if k_frames > 1:
            first, sig, gain, _ = render_burst(launch, s["wave"], truth, profile, s["seed"], k_frames=k_frames)
        else:
            first, sig, gain, _ = render(launch, s["wave"], truth, profile, s["seed"])
    count = int(np.ceil(0.011 * FS)) + k_frames * len(s["wave"]["txIQ"]) + 1024
    seed_el = int(elapsed) if float(elapsed).is_integer() else int(round(float(elapsed) * 1000))
    rng = np.random.default_rng(np.random.SeedSequence([s["seed"], seed_el, 471]))
    noise = (
        rng.standard_normal(count, dtype=np.float32)
        + 1j * rng.standard_normal(count, dtype=np.float32)
    )
    noise *= s["wave"]["config"]["payloadRms"] / np.sqrt(2.0)
    cpf = s["cpf"]
    rows = []
    for snr in snrs:
        iq = noise * (10.0 ** (-snr / 20.0))
        if not blocked:
            iq[first : first + len(sig)] += sig
        row = dict(
            date=s["date"],
            age="A",
            tdl=profile,
            snr_db=snr,
            elapsed_s=float(elapsed),
            burst_k=k_frames,
            elevation_deg=float(el),
            azimuth_deg=float(az),
            blocked=blocked,
            received_payload_snr_db=None if blocked else float(snr + gain),
            pilot=False,
            joint=False,
            correct_pilot=False,
            reason="",
        )
        try:
            if k_frames > 1:
                obs = receive_burst(iq, launch, launch, cpf, s["public"], float(elapsed), k_frames=k_frames)
            else:
                obs = receive(iq, launch, launch, cpf, s["public"], float(elapsed))
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            row["reason"] = str(exc)
        else:
            row.update(obs)
            if not blocked:
                tf = obs["time_s"]
                ftrue = -FC / C * (paths(tf + 0.1, truth)[1] - paths(tf - 0.1, truth)[1]) / 0.2
                row["doppler_error_hz"] = float(obs["observed_hz"] - ftrue)
                sync = obs["sync_time_s"]
                sync_err = ((sync - launch) - s["wave"]["meta"]["offsets"]["sync"] / FS - paths(sync, truth)[0] / C) * FS
                row["sync_error_samples"] = float(sync_err)
                row["correct_pilot"] = bool(abs(sync_err) <= 2.0 and abs(row["doppler_error_hz"]) <= s["bin_hz"] / 2.0)
                if obs["joint"]:
                    row["range_error_m"] = float(obs["pseudorange_m"] - paths(obs["range_time_s"], truth)[0])
        rows.append(row)
    return rows


def _solve_group_task(args):
    profile, snr, group, times, start, cpf_grid, cpf_p, cpf_v, st, basis, user_t, user_b, user_y, sat_t, sat_b, sat_y, burst_k, frame_dur, solver_cfg = args
    from scipy.interpolate import CubicHermiteSpline

    cpf = Orbit(cpf_grid, cpf_p, cpf_v)
    user_sp = CubicHermiteSpline(user_t, user_b, user_y, extrapolate=False)
    sat_sp = CubicHermiteSpline(sat_t, sat_b, sat_y, extrapolate=False)

    precomp = precompute_observations(group, cpf)
    previous = None
    positions = []
    for t in times[7:]:
        epoch = start + t + 0.012 + max(0, burst_k - 1) * frame_dur
        obs = [r for r in group if r["pilot"] and max(r.get("range_time_s") or 0.0, r["time_s"]) <= epoch]
        if solver_cfg == "baseline_wls":
            fit, previous = solve_five_baseline_wls(obs, cpf, epoch, previous, precomputed=precomp)
        elif solver_cfg == "fgo_legacy":
            cfg_leg = SolverConfig(dem_sigma_m=25.0, solver_mode="fgo", robust_kernel="cauchy", use_cross_cov=True, max_horiz_sigma_m=5000.0)
            fit, previous = _solve_fgo_legacy_l2_select(obs, cpf, epoch, previous, precomputed=precomp, config=cfg_leg)
        elif solver_cfg.solver_mode == "fgo":
            fit, previous = solve_fgo(obs, cpf, epoch, previous, precomputed=precomp, config=solver_cfg)
        else:
            fit, previous = solve_five(obs, cpf, epoch, previous, precomputed=precomp, config=solver_cfg)
        row = dict(tdl=profile, snr_db=snr, elapsed_s=t, **fit)
        if fit["status"] == "ok":
            enu = basis @ (np.array([fit[k] for k in ("x_m", "y_m", "z_m")]) - st)
            row.update(
                horizontal_m=float(np.hypot(*enu[:2])),
                vertical_m=float(enu[2]),
                position_3d_m=float(np.linalg.norm(enu)),
                clock_bias_error_m=float(fit["relative_bias_m"] - C * (user_sp(epoch) - sat_sp(epoch))),
            )
        positions.append(row)
    return positions


def _build_pass_context(start_iso, files, gnv):
    day = datetime.fromisoformat(start_iso).replace(hour=0, minute=0, second=0, microsecond=0)
    date = start_iso[:10]
    start = (datetime.fromisoformat(start_iso) - day).total_seconds()
    sec, p, v = read_gnv(gnv, Time(day), start - 5, start + 1000)
    pod = Orbit(sec, p, v)
    cpfs, ages, _ = rcs.select_fresh_cpfs(files, start_iso, day, start, ("A",), max_age_h=6.0)
    cpf = cpfs["A"]
    st = point(*DEFAULT_TRUTH)
    basis = axes(*DEFAULT_TRUTH[:2])
    seed = int(date.replace("-", ""))
    user = Clock(start, start + 950, 120, 0.55e-6, 2e-10, np.random.default_rng(seed + 11))
    sat = Clock(start, start + 950, -30, 0.03e-6, 2e-11, np.random.default_rng(seed + 93))
    truth = dict(
        pod=pod, station=st, basis=basis, ll=DEFAULT_TRUTH, start=start, user=user, sat=sat,
        phase_ref=geometry(*pod.state(start), st)[0],
    )
    peak = float(max(look(pod.state(start + np.arange(850))[0], st, basis)[0]))
    return dict(
        date=date, start=start, pod=pod, cpf=cpf, age_h=float(ages["A"]),
        st=st, basis=basis, seed=seed, user=user, sat=sat, truth=truth, peak=peak,
    )


def summarize_records(frames_all, pos_all, snrs, profiles=("C", "D")):
    rows = []
    for tdl in profiles:
        for snr in snrs:
            ff = [r for r in frames_all if r["tdl"] == tdl and int(r["snr_db"]) == snr]
            pp = [r for r in pos_all if r["tdl"] == tdl and int(r["snr_db"]) == snr]
            unblocked = [r for r in ff if not r["blocked"]]
            blocked = [r for r in ff if r["blocked"]]
            blocked_decl = sum(1 for r in blocked if r["pilot"])
            correct_pilots = [r for r in unblocked if r["correct_pilot"]]
            joint = [r for r in correct_pilots if r["joint"]]
            ok = [r for r in pp if r["status"] == "ok"]
            dop_err = np.array([r["doppler_error_hz"] for r in correct_pilots], dtype=float)
            rng_err = np.array([r["range_error_m"] for r in joint], dtype=float)
            h_err = np.array([r["horizontal_m"] for r in ok], dtype=float)
            v_err = np.array([r["vertical_m"] for r in ok], dtype=float)
            p3_err = np.array([r["position_3d_m"] for r in ok], dtype=float)
            b_err = np.array([r["clock_bias_error_m"] for r in ok], dtype=float)
            rows.append(dict(
                tdl=tdl,
                snr_db=snr,
                total_frames=len(ff),
                unblocked=len(unblocked),
                blocked_windows=len(blocked),
                blocked_declarations=blocked_decl,
                detection_probability=len(correct_pilots) / max(len(unblocked), 1),
                joint_frames=len(joint),
                joint_availability=len(joint) / max(len(unblocked), 1),
                doppler_rmse_hz=float(np.sqrt(np.mean(dop_err ** 2))) if len(dop_err) else None,
                range_rmse_m=float(np.sqrt(np.mean(rng_err ** 2))) if len(rng_err) else None,
                delay_rmse_ns=float(np.sqrt(np.mean(rng_err ** 2)) / C * 1e9) if len(rng_err) else None,
                scheduled_fixes=len(pp),
                valid_fixes=len(ok),
                fix_availability=len(ok) / max(len(pp), 1),
                horizontal_median_m=float(np.median(h_err)) if len(h_err) else None,
                horizontal_p90_m=float(np.percentile(h_err, 90)) if len(h_err) else None,
                horizontal_max_m=float(np.max(h_err)) if len(h_err) else None,
                horizontal_rmse_m=float(np.sqrt(np.mean(h_err ** 2))) if len(h_err) else None,
                vertical_rmse_m=float(np.sqrt(np.mean(v_err ** 2))) if len(v_err) else None,
                position_3d_rmse_m=float(np.sqrt(np.mean(p3_err ** 2))) if len(p3_err) else None,
                bias_rmse_m=float(np.sqrt(np.mean(b_err ** 2))) if len(b_err) else None,
            ))
    return rows


def run_snr_sweep(burst_k, step_s, snrs, wave, out_dir, replay_configs=None):
    t_all = time.perf_counter()
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames_cache"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pub = protocol(wave)
    c = wave["config"]
    bin_hz = FS / (c["m"] * (c["n"] + c["cp"]))
    frame_dur = len(wave["txIQ"]) / FS

    fgo_cfg = SolverConfig(
        dem_sigma_m=25.0,
        solver_mode="fgo",
        robust_kernel="cauchy",
        use_cross_cov=True,
        max_horiz_sigma_m=5000.0,
    )

    all_frames = []
    all_pos = {"fgo": []}
    if replay_configs:
        for name in replay_configs:
            all_pos[name] = []
    per_pass_stats = []

    for start_iso, files, gnv in rcs.inputs():
        t_p = time.perf_counter()
        ctx = _build_pass_context(start_iso, files, gnv)
        grid = np.arange(0, 850, step_s)
        elev = look(ctx["pod"].state(ctx["start"] + grid)[0], ctx["st"], ctx["basis"])[0]
        times = [int(t) for t in grid[elev >= 7.5]]

        cache_file = frames_dir / f"{ctx['date']}.json.gz"
        if cache_file.exists():
            with gzip.open(cache_file, "rt", encoding="utf-8") as gf:
                frames = json.load(gf)
        else:
            STATE.clear()
            STATE.update(
                start=ctx["start"], date=ctx["date"], wave=wave, public=pub,
                seed=ctx["seed"], truth=ctx["truth"], cpf=ctx["cpf"],
                burst_k=burst_k, bin_hz=bin_hz, snrs=snrs,
            )
            tasks = [(t, q) for t in times for q in ("C", "D")]
            with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
                frames = [r for batch in pool.map(_capture_fine, tasks, chunksize=1) for r in batch]
            with gzip.open(cache_file, "wt", encoding="utf-8") as gf:
                json.dump(frames, gf)
        all_frames.extend(frames)

        solve_sets = [("fgo", fgo_cfg)]
        if replay_configs:
            solve_sets.extend(replay_configs.items())

        cpf_grid = ctx["cpf"].t
        cpf_p, cpf_v = ctx["cpf"].state(cpf_grid)
        u_t = ctx["user"].spline.x
        u_b = ctx["user"].spline(u_t)
        u_y = ctx["user"].spline(u_t, 1)
        s_t = ctx["sat"].spline.x
        s_b = ctx["sat"].spline(s_t)
        s_y = ctx["sat"].spline(s_t, 1)

        for cfg_name, scfg in solve_sets:
            s_tasks = []
            for prof in ("C", "D"):
                for snr in snrs:
                    grp = [r for r in frames if r["tdl"] == prof and int(r["snr_db"]) == snr]
                    s_tasks.append((
                        prof, snr, grp, times, ctx["start"],
                        cpf_grid, cpf_p, cpf_v, ctx["st"], ctx["basis"],
                        u_t, u_b, u_y, s_t, s_b, s_y,
                        burst_k, frame_dur, scfg,
                    ))
            with ProcessPoolExecutor(min(WORKERS, len(s_tasks)), mp_context=get_context("fork")) as pool:
                pos_rows = [r for batch in pool.map(_solve_group_task, s_tasks, chunksize=1) for r in batch]
            for r in pos_rows:
                r["date"] = ctx["date"]
                r["peak_deg"] = ctx["peak"]
            all_pos[cfg_name].extend(pos_rows)
            if cfg_name == "fgo":
                for snr_pick in (0, 10, 15):
                    for prof in ("C", "D"):
                        ok = [r["horizontal_m"] for r in pos_rows if r["tdl"] == prof and int(r["snr_db"]) == snr_pick and r["status"] == "ok"]
                        if ok:
                            per_pass_stats.append(dict(
                                date=ctx["date"], peak_deg=ctx["peak"], tdl=prof, snr_db=snr_pick,
                                median_m=float(np.median(ok)), p90_m=float(np.percentile(ok, 90)),
                                max_m=float(np.max(ok)), final_m=float(ok[-1]), n_ok=len(ok),
                            ))

        print(f"[K={burst_k} step={step_s}s] {ctx['date']} ({ctx['peak']:.1f}deg, {len(times)} frames) done in {time.perf_counter()-t_p:.1f}s", flush=True)

    for cfg_name, pos_rows in all_pos.items():
        summary = summarize_records(all_frames, pos_rows, snrs)
        dump(out_dir / f"summary_{cfg_name}.json", summary)
    dump(out_dir / "per_pass_fgo.json", per_pass_stats)
    print(f"=== Finished K={burst_k} step={step_s}s in {time.perf_counter()-t_all:.1f}s ===", flush=True)


def run_dense_convergence(wave, out_dir, step_s=2):
    """Run 2 s fine-step convergence on 2025-04-20 (21.4 deg) & 2024-09-24 (82.1 deg) including before/after mirror fix."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    cache_dir = out_dir / "dense_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pub = protocol(wave)
    c = wave["config"]
    bin_hz = FS / (c["m"] * (c["n"] + c["cp"]))
    frame_dur = len(wave["txIQ"]) / FS
    snrs = (0, 15)
    fgo_cfg = SolverConfig(dem_sigma_m=25.0, solver_mode="fgo", robust_kernel="cauchy", use_cross_cov=True, max_horiz_sigma_m=5000.0)
    gls_free_cfg = SolverConfig(dem_sigma_m=None, solver_mode="gls")

    tracks = {}
    for start_iso, files, gnv in rcs.inputs():
        date = start_iso[:10]
        if date not in ("2025-04-20", "2024-09-24"):
            continue
        ctx = _build_pass_context(start_iso, files, gnv)
        grid = np.arange(0, 850, step_s)
        elev = look(ctx["pod"].state(ctx["start"] + grid)[0], ctx["st"], ctx["basis"])[0]
        times = [int(t) for t in grid[elev >= 7.5]]

        cpf_grid = ctx["cpf"].t
        cpf_p, cpf_v = ctx["cpf"].state(cpf_grid)
        u_t = ctx["user"].spline.x
        u_b = ctx["user"].spline(u_t)
        u_y = ctx["user"].spline(u_t, 1)
        s_t = ctx["sat"].spline.x
        s_b = ctx["sat"].spline(s_t)
        s_y = ctx["sat"].spline(s_t, 1)

        for k_frames in (1, 8):
            cfile = cache_dir / f"{date}_k{k_frames}_{step_s}s.json.gz"
            if cfile.exists():
                with gzip.open(cfile, "rt", encoding="utf-8") as gf:
                    frames = json.load(gf)
            else:
                STATE.clear()
                STATE.update(
                    start=ctx["start"], date=date, wave=wave, public=pub,
                    seed=ctx["seed"], truth=ctx["truth"], cpf=ctx["cpf"],
                    burst_k=k_frames, bin_hz=bin_hz, snrs=snrs,
                )
                tasks = [(t, "C") for t in times]
                with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
                    frames = [r for batch in pool.map(_capture_fine, tasks, chunksize=1) for r in batch]
                with gzip.open(cfile, "wt", encoding="utf-8") as gf:
                    json.dump(frames, gf)

            cfgs = [("fgo", fgo_cfg)] + ([("gls_free", gls_free_cfg)] if k_frames == 1 else [])
            if date == "2024-09-24" and k_frames == 8:
                cfgs.append(("fgo_legacy", "fgo_legacy"))

            for cname, scfg in cfgs:
                for snr in snrs:
                    if cname == "gls_free" and snr != 15:
                        continue
                    if cname == "fgo_legacy" and snr != 0:
                        continue
                    grp = [r for r in frames if int(r["snr_db"]) == snr]
                    pos_rows = _solve_group_task((
                        "C", snr, grp, times, ctx["start"],
                        cpf_grid, cpf_p, cpf_v, ctx["st"], ctx["basis"],
                        u_t, u_b, u_y, s_t, s_b, s_y,
                        k_frames, frame_dur, scfg,
                    ))
                    ok = [r for r in pos_rows if r["status"] == "ok"]
                    key = f"{date}_k{k_frames}_{cname}_snr{snr}"
                    tracks[key] = dict(
                        date=date, peak_deg=ctx["peak"], k=k_frames, solver=cname, snr_db=snr,
                        scheduled=len(pos_rows), valid=len(ok),
                        max_h=float(max(r["horizontal_m"] for r in ok)) if ok else None,
                        median_h=float(np.median([r["horizontal_m"] for r in ok])) if ok else None,
                        final_h=float(ok[-1]["horizontal_m"]) if ok else None,
                        t=[r["elapsed_s"] for r in ok],
                        h=[r["horizontal_m"] for r in ok],
                    )
            print(f"[Dense {step_s}s] {date} K={k_frames} done", flush=True)
    dump(out_dir / "dense_tracks.json", tracks)
    print(f"=== Finished dense {step_s}s convergence in {time.perf_counter()-t0:.1f}s ===", flush=True)


def run_complexity_benchmark(wave, out_dir):
    """Real 31-point (N=30..480, step 15) benchmark: tracemalloc + theoretical memory + full SlidingWindowFGO.update()."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    cache_dir = out_dir / "dense_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    pub = protocol(wave)
    c = wave["config"]
    bin_hz = FS / (c["m"] * (c["n"] + c["cp"]))

    # Capture 2024-09-24 at 0.85 s step (15 dB, TDL-C) -> ~530 real detected pilot frames for N up to 480
    ctx = None
    for start_iso, files, gnv in rcs.inputs():
        if start_iso.startswith("2024-09-24"):
            ctx = _build_pass_context(start_iso, files, gnv)
            break
    cfile = cache_dir / "2024-09-24_sub1s_480.json.gz"
    if cfile.exists():
        with gzip.open(cfile, "rt", encoding="utf-8") as gf:
            raw_frames = json.load(gf)
    else:
        grid = np.round(np.arange(0.0, 850.0, 0.85), 3)
        elev = look(ctx["pod"].state(ctx["start"] + grid)[0], ctx["st"], ctx["basis"])[0]
        times = [float(t) for t in grid[elev >= 7.5]]
        STATE.clear()
        STATE.update(
            start=ctx["start"], date="2024-09-24", wave=wave, public=pub,
            seed=ctx["seed"], truth=ctx["truth"], cpf=ctx["cpf"],
            burst_k=1, bin_hz=bin_hz, snrs=(15,),
        )
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
            raw_frames = [r for batch in pool.map(_capture_fine, [(t, "C") for t in times], chunksize=2) for r in batch]
        with gzip.open(cfile, "wt", encoding="utf-8") as gf:
            json.dump(raw_frames, gf)

    pilots = sorted([r for r in raw_frames if r["pilot"]], key=lambda r: float(r["time_s"]))
    assert len(pilots) >= 480, f"Expected >= 480 detected pilot frames, got {len(pilots)}"
    cpf = ctx["cpf"]
    precomp = precompute_observations(pilots, cpf)

    gls_cfg = SolverConfig(dem_sigma_m=25.0, solver_mode="gls")
    fgo_cfg = SolverConfig(dem_sigma_m=25.0, solver_mode="fgo", robust_kernel="cauchy", use_cross_cov=True, max_horiz_sigma_m=5000.0)
    sw_cfg = SolverConfig(dem_sigma_m=25.0, solver_mode="fgo_sliding", robust_kernel="cauchy", use_cross_cov=True, fgo_window_size=30, max_horiz_sigma_m=5000.0)

    ns_full = list(range(30, 481, 15))  # 31 real measured points!
    records = []

    for n in ns_full:
        idx = np.linspace(0, len(pilots) - 1, n, dtype=int)
        sub = [pilots[int(i)] for i in idx]
        epoch = float(sub[-1]["time_s"]) + 0.01

        # Theoretical core solver matrix memory (KiB)
        theo_gls_kb = (2.0 * (2 * n) ** 2 * 8.0) / 1024.0
        theo_fgo_kb = (16.0 * (2 * n) * 8.0) / 1024.0
        theo_sw_kb = (16.0 * (2 * min(n, 30)) * 8.0) / 1024.0

        # Warmup + tracemalloc peak memory measurement (KiB) for single solve
        tracemalloc.start()
        tracemalloc.reset_peak()
        solve_five(sub, cpf, epoch, previous=None, precomputed=precomp, config=gls_cfg)
        _, peak_gls_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        tracemalloc.reset_peak()
        _, prev_warm = solve_fgo(sub[:-1], cpf, float(sub[-2]["time_s"]) + 0.01, previous=None, precomputed=precomp, config=fgo_cfg)
        tracemalloc.reset_peak()
        solve_fgo(sub, cpf, epoch, previous=prev_warm, precomputed=precomp, config=fgo_cfg)
        _, peak_fgo_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Pre-advance SlidingWindowFGO(W=30) through first n-1 epochs so marginalization is active when n > 30
        def _build_warm_sw():
            sw = SlidingWindowFGO(cpf, precomputed=precomp, config=sw_cfg, window_size=30)
            # Feed prefix epochs incrementally to establish lock and active marginalization prior
            step_feed = max(1, (n - 1) // 35)
            for k_end in range(8, n - 1, step_feed):
                sw.update(sub[:k_end], float(sub[k_end - 1]["time_s"]) + 0.01)
            sw.update(sub[: n - 1], float(sub[n - 2]["time_s"]) + 0.01)
            if n > 30 and not sw.locked:
                sw.locked = True
                while len(sw.window_obs) > 30:
                    sw._marginalize_oldest()
            return sw

        sw_mem = _build_warm_sw()
        tracemalloc.start()
        tracemalloc.reset_peak()
        fit_sw_chk = sw_mem.update([sub[-1]], epoch)
        _, peak_sw_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert sw_mem.total_obs == n and fit_sw_chk["window_nodes"] == min(n, 30)

        # Runtime median of 5 runs: Dense GLS, Full Sparse FGO (cold), Full Sparse FGO (warm), Full SW-FGO update()
        t_gls = []
        for _ in range(3):
            ta = time.perf_counter()
            solve_five(sub, cpf, epoch, previous=None, precomputed=precomp, config=gls_cfg)
            t_gls.append((time.perf_counter() - ta) * 1e3)

        t_fgo_cold = []
        for _ in range(3):
            tb = time.perf_counter()
            solve_fgo(sub, cpf, epoch, previous=None, precomputed=precomp, config=fgo_cfg)
            t_fgo_cold.append((time.perf_counter() - tb) * 1e3)

        # Warm single-basin tracking refinement vs full warm solve_fgo
        data_n = _prepare_epoch_arrays(sub, cpf, precomp, fgo_cfg)
        seed_g = prev_warm[0] if prev_warm is not None else np.zeros(4)
        seed_c = None
        res_warm0 = _optimize_fgo_from_seed(seed_g, seed_c, data_n, fgo_cfg, kernel="cauchy", max_iter=15)
        t_fgo_track = []
        for _ in range(5):
            tc = time.perf_counter()
            _optimize_fgo_from_seed(res_warm0["g"], res_warm0["c"], data_n, fgo_cfg, kernel="cauchy", max_iter=6)
            t_fgo_track.append((time.perf_counter() - tc) * 1e3)

        t_sw_full = []
        for _ in range(5):
            sw_run = _build_warm_sw()
            td = time.perf_counter()
            sw_run.update([sub[-1]], epoch)  # Streaming 1 new obs + _marginalize_oldest() + full multi-start solve_fgo(W=30)!
            t_sw_full.append((time.perf_counter() - td) * 1e3)

        records.append(dict(
            n=n,
            theo_gls_kb=theo_gls_kb,
            theo_fgo_kb=theo_fgo_kb,
            theo_sw_kb=theo_sw_kb,
            traced_gls_kb=peak_gls_b / 1024.0,
            traced_fgo_kb=peak_fgo_b / 1024.0,
            traced_sw_kb=peak_sw_b / 1024.0,
            t_gls_ms=float(np.median(t_gls)),
            t_fgo_cold_ms=float(np.median(t_fgo_cold)),
            t_fgo_track_ms=float(np.median(t_fgo_track)),
            t_sw_full_update_ms=float(np.median(t_sw_full)),
        ))
    dump(out_dir / "complexity_dense.json", records)
    print(f"=== Finished 31-pt real complexity & SW-FGO benchmark in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    w = frame(120)
    wave = dict(w, config=dict(w["config"], fc=FC))

    # 1. Real 31-point (N=30..480) complexity & memory benchmark (skip if already computed)
    if not (OUT_ROOT / "complexity_dense.json").exists():
        run_complexity_benchmark(wave, OUT_ROOT)

    # 2. Dense 2 s convergence curves (with before/after mirror fix on 2024-09-24 0 dB)
    run_dense_convergence(wave, OUT_ROOT, step_s=2)

    # 3. 1 dB SNR sweep (-6..15 dB, 22 points), 5 s pass step across all 8 passes (all 6 schemes unified on 5 s!)
    replay_cfgs = {
        "v0_wls": "baseline_wls",
        "v1_gls": SolverConfig(dem_sigma_m=None, solver_mode="gls", use_range_quality_weight=False, range_huber_z=1e9, max_condition=1e12),
        "v2_opt": SolverConfig(dem_sigma_m=None, solver_mode="gls"),
        "v3_dem": SolverConfig(dem_sigma_m=25.0, solver_mode="gls"),
    }
    run_snr_sweep(burst_k=1, step_s=5, snrs=SNR_FINE, wave=wave, out_dir=OUT_ROOT / "k1_5s", replay_configs=replay_cfgs)
    run_snr_sweep(burst_k=4, step_s=5, snrs=SNR_FINE, wave=wave, out_dir=OUT_ROOT / "k4_5s")
    run_snr_sweep(burst_k=8, step_s=5, snrs=SNR_FINE, wave=wave, out_dir=OUT_ROOT / "k8_5s")
    print("ALL REVISED SIMULATIONS COMPLETED!", flush=True)
