"""Run the 4-part CPF vs. POD ephemeris error and positioning lower-bound suite (WORKERS=24)."""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from common import C, FC, FS, ROOT, dump
from cpf_stress_models import SolverConfig
from ephemeris_lower_bound import (
    DEFAULT_FGO_CFG,
    DEFAULT_NOATM_FGO_CFG,
    analytical_ephemeris_perturbation_bound,
    compute_orbit_rtn_errors,
    generate_noiseless_observations,
    load_pass_with_all_cpfs,
    make_clock_truth,
    make_perturbed_orbit,
    make_scaled_cpf_orbit,
    simulate_iq_epoch_multi_orbit,
    solve_fgo_trajectory,
)
from run_cpf_stress import inputs
from waveform import frame, protocol

OUT_DIR = ROOT / "results_ntn/ephemeris_lower_bound"
WORKERS = 24
STEP_S = 5
SNR_GRID = (-6, -3, 0, 3, 6, 9, 12, 15)

# Global fork-shared state for ProcessPoolExecutor
G_PASSES = []
G_WAVE = None
G_PUB = None
G_BIN_HZ = None
G_FRAME_DUR = None
G_IQ_ORBIT_NAMES = ()
G_IQ_CLOCK_SPEC = None  # (user_adev, sat_adev)


def _log(msg, log_path):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _get_orbit(ctx, orb_name):
    if orb_name == "POD":
        return ctx["pod"]
    tier = orb_name.split("_")[1]
    return ctx["cpfs"][tier]


def _make_cfg(use_atm=True, dem_sigma_m=25.0, nominal_clock_adev=1.5e-10):
    return SolverConfig(
        atm_correction=0.77 if use_atm else 0.0,
        nominal_clock_adev=float(nominal_clock_adev),
        dem_sigma_m=dem_sigma_m,
        solver_mode="fgo",
        robust_kernel="cauchy",
        use_cross_cov=True,
        max_horiz_sigma_m=5000.0,
    )


# ---------------------------------------------------------------------------
# Worker functions (fork-safe)
# ---------------------------------------------------------------------------
def _worker_e2_traj(task):
    pass_idx, name, orb_name, use_atm, use_clk_rw, user_adev, sat_adev, solver_adev, dem_sigma = task
    ctx = G_PASSES[pass_idx]
    obs, times = generate_noiseless_observations(
        ctx, step_s=STEP_S, use_atm=use_atm, use_clk_rw=use_clk_rw,
        user_adev=user_adev, sat_adev=sat_adev,
    )
    orb = _get_orbit(ctx, orb_name)
    cfg = _make_cfg(use_atm=use_atm, dem_sigma_m=dem_sigma, nominal_clock_adev=solver_adev)
    res = solve_fgo_trajectory(
        obs, orb, times, ctx["start"], ctx["st"], ctx["basis"], cfg,
        final_only=False, frame_dur=G_FRAME_DUR, burst_k=8,
    )
    return (pass_idx, name, res)


def _worker_e3_rtn(task):
    pass_idx, axis, delta_m, dem_sigma = task
    ctx = G_PASSES[pass_idx]
    obs, times = generate_noiseless_observations(ctx, step_s=STEP_S, use_atm=False, use_clk_rw=False)
    cfg = _make_cfg(use_atm=False, dem_sigma_m=dem_sigma, nominal_clock_adev=1.5e-10)
    emp_h, emp_3d, ana_h, ana_3d = [], [], [], []
    for sign in (+1.0, -1.0):
        orb_p = make_perturbed_orbit(ctx["pod"], axis, sign * float(delta_m))
        res = solve_fgo_trajectory(
            obs, orb_p, times, ctx["start"], ctx["st"], ctx["basis"], cfg,
            final_only=True, frame_dur=G_FRAME_DUR, burst_k=8,
        )
        ana = analytical_ephemeris_perturbation_bound(obs, orb_p, ctx["start"], ctx["st"], ctx["basis"], cfg)
        if res["final_horizontal_m"] is not None:
            emp_h.append(res["final_horizontal_m"])
            emp_3d.append(res["final_3d_m"])
        ana_h.append(ana["horizontal_m"])
        ana_3d.append(ana["position_3d_m"])
    return (
        pass_idx, axis, float(delta_m), dem_sigma,
        float(np.mean(emp_h)) if emp_h else None,
        float(np.mean(emp_3d)) if emp_3d else None,
        float(np.mean(ana_h)),
        float(np.mean(ana_3d)),
    )


def _worker_e3_scale(task):
    pass_idx, tier, alpha, mode = task
    ctx = G_PASSES[pass_idx]
    orb_s = make_scaled_cpf_orbit(ctx["pod"], ctx["cpfs"][tier], alpha)
    if mode == "clean":
        obs, times = generate_noiseless_observations(ctx, step_s=STEP_S, use_atm=False, use_clk_rw=False)
        cfg = DEFAULT_NOATM_FGO_CFG
        ana = analytical_ephemeris_perturbation_bound(obs, orb_s, ctx["start"], ctx["st"], ctx["basis"], cfg)
        ana_h = ana["horizontal_m"]
    else:
        obs, times = generate_noiseless_observations(
            ctx, step_s=STEP_S, use_atm=True, use_clk_rw=True, user_adev=2e-10, sat_adev=2e-11
        )
        cfg = DEFAULT_FGO_CFG
        ana_h = None
    res = solve_fgo_trajectory(
        obs, orb_s, times, ctx["start"], ctx["st"], ctx["basis"], cfg,
        final_only=True, frame_dur=G_FRAME_DUR, burst_k=8,
    )
    return (pass_idx, tier, float(alpha), mode, res["final_horizontal_m"], ana_h)


def _worker_e3_perpass(task):
    pass_idx, tier = task
    ctx = G_PASSES[pass_idx]
    obs, times = generate_noiseless_observations(ctx, step_s=STEP_S, use_atm=False, use_clk_rw=False)
    orb = ctx["cpfs"][tier]
    res = solve_fgo_trajectory(
        obs, orb, times, ctx["start"], ctx["st"], ctx["basis"], DEFAULT_NOATM_FGO_CFG,
        final_only=True, frame_dur=G_FRAME_DUR, burst_k=8,
    )
    ana = analytical_ephemeris_perturbation_bound(
        obs, orb, ctx["start"], ctx["st"], ctx["basis"], DEFAULT_NOATM_FGO_CFG
    )
    return (pass_idx, tier, res["final_horizontal_m"], res["final_3d_m"], ana["horizontal_m"], ana["position_3d_m"])


def _worker_e4_iq(task):
    pass_idx, elapsed, profile = task
    ctx = G_PASSES[pass_idx]
    user_adev, sat_adev = G_IQ_CLOCK_SPEC
    truth, _, _ = make_clock_truth(ctx, user_adev=user_adev, sat_adev=sat_adev)
    orbits_dict = {name: _get_orbit(ctx, name) for name in G_IQ_ORBIT_NAMES}
    return simulate_iq_epoch_multi_orbit(
        elapsed, profile, SNR_GRID, ctx, truth, orbits_dict, G_WAVE, G_PUB, G_BIN_HZ, k_frames=8
    )


def _worker_e4_fgo(task):
    pass_idx, orb_name, profile, snr, group, solver_adev = task
    ctx = G_PASSES[pass_idx]
    orb = _get_orbit(ctx, orb_name)
    cfg = _make_cfg(use_atm=True, dem_sigma_m=25.0, nominal_clock_adev=solver_adev)
    res = solve_fgo_trajectory(
        group, orb, ctx["times"], ctx["start"], ctx["st"], ctx["basis"], cfg,
        final_only=False, frame_dur=G_FRAME_DUR, burst_k=8,
    )
    return (pass_idx, orb_name, profile, int(snr), res)


def _aggregate_traj_results(per_pass_res):
    all_h = []
    fin_h = []
    fin_3d = []
    n_sched = 0
    n_ok = 0
    per_pass_summary = {}
    for date, res in per_pass_res.items():
        n_sched += res["scheduled_fixes"]
        n_ok += res["valid_fixes"]
        all_h.extend(res["horizontal_errors_m"])
        if res["final_horizontal_m"] is not None:
            fin_h.append(res["final_horizontal_m"])
        if res["final_3d_m"] is not None:
            fin_3d.append(res["final_3d_m"])
        per_pass_summary[date] = dict(
            all_epoch_median_m=res["horizontal_median_m"],
            final_horizontal_m=res["final_horizontal_m"],
            final_3d_m=res["final_3d_m"],
            fix_availability=res["fix_availability"],
        )
    a_h = np.array(all_h, dtype=float)
    f_h = np.array(fin_h, dtype=float)
    f_3 = np.array(fin_3d, dtype=float)
    return dict(
        scheduled_fixes=int(n_sched),
        valid_fixes=int(n_ok),
        fix_availability=float(n_ok / max(n_sched, 1)),
        all_epoch_median_m=float(np.median(a_h)) if len(a_h) else None,
        all_epoch_p90_m=float(np.percentile(a_h, 90)) if len(a_h) else None,
        all_epoch_rmse_m=float(np.sqrt(np.mean(a_h ** 2))) if len(a_h) else None,
        final_epoch_median_m=float(np.median(f_h)) if len(f_h) else None,
        final_epoch_min_m=float(np.min(f_h)) if len(f_h) else None,
        final_epoch_max_m=float(np.max(f_h)) if len(f_h) else None,
        final_3d_median_m=float(np.median(f_3)) if len(f_3) else None,
        per_pass=per_pass_summary,
    )


def _summarize_e4(frames_all, fgo_results, orbit_names, profiles):
    out = []
    for orb_name in orbit_names:
        for profile in profiles:
            for snr in SNR_GRID:
                ff = [r for r in frames_all if r["orbit"] == orb_name and r["tdl"] == profile and int(r["snr_db"]) == snr]
                unblocked = [r for r in ff if not r["blocked"]]
                blocked = [r for r in ff if r["blocked"]]
                blocked_decl = sum(1 for r in blocked if r["pilot"])
                correct_pilots = [r for r in unblocked if r["correct_pilot"]]
                joint = [r for r in correct_pilots if r["joint"]]
                dop_err = np.array([r["doppler_error_hz"] for r in correct_pilots], dtype=float)
                rng_err = np.array([r["range_error_m"] for r in joint], dtype=float)

                per_pass = {
                    G_PASSES[p_idx]["date"]: res
                    for (p_idx, o_n, pr, s_v), res in fgo_results.items()
                    if o_n == orb_name and pr == profile and s_v == snr
                }
                agg = _aggregate_traj_results(per_pass)
                out.append(
                    dict(
                        orbit=orb_name,
                        tdl=profile,
                        snr_db=int(snr),
                        unblocked=int(len(unblocked)),
                        blocked_windows=int(len(blocked)),
                        blocked_declarations=int(blocked_decl),
                        detection_probability=float(len(correct_pilots) / max(len(unblocked), 1)),
                        joint_availability=float(len(joint) / max(len(unblocked), 1)),
                        doppler_rmse_hz=float(np.sqrt(np.mean(dop_err ** 2))) if len(dop_err) else None,
                        range_rmse_m=float(np.sqrt(np.mean(rng_err ** 2))) if len(rng_err) else None,
                        fix_availability=agg["fix_availability"],
                        horizontal_median_m=agg["all_epoch_median_m"],
                        horizontal_p90_m=agg["all_epoch_p90_m"],
                        horizontal_rmse_m=agg["all_epoch_rmse_m"],
                        final_horizontal_median_m=agg["final_epoch_median_m"],
                        final_horizontal_min_m=agg["final_epoch_min_m"],
                        final_horizontal_max_m=agg["final_epoch_max_m"],
                    )
                )
    return out


def main():
    global G_PASSES, G_WAVE, G_PUB, G_BIN_HZ, G_FRAME_DUR, G_IQ_ORBIT_NAMES, G_IQ_CLOCK_SPEC
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "run.log"
    if log_path.exists():
        log_path.unlink()

    t_start_all = time.perf_counter()
    _log(f"Starting 4-part ephemeris_lower_bound suite (WORKERS={WORKERS}, STEP_S={STEP_S}s)", log_path)

    # Load all 8 passes & waveform
    w = frame(120)
    G_WAVE = dict(w, config=dict(w["config"], fc=FC))
    G_PUB = protocol(G_WAVE)
    c = G_WAVE["config"]
    G_BIN_HZ = FS / (c["m"] * (c["n"] + c["cp"]))
    G_FRAME_DUR = len(G_WAVE["txIQ"]) / FS
    G_PASSES = [load_pass_with_all_cpfs(s, f, g, step_s=STEP_S) for s, f, g in inputs()]
    _log(f"Loaded {len(G_PASSES)} passes: {[p['date'] for p in G_PASSES]}", log_path)

    # -----------------------------------------------------------------------
    # E1: Real GRACE-FO-1 CPF vs POD Orbit Error Audit
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    e1_per_pass = []
    for ctx in G_PASSES:
        epochs = ctx["start"] + np.array(ctx["times"], dtype=float)
        tiers_out = {}
        for tier in ("A", "B", "C", "D"):
            stats = compute_orbit_rtn_errors(ctx["pod"], ctx["cpfs"][tier], epochs, ctx["st"])
            stats["age_h"] = ctx["ages_h"][tier]
            stats["cpf_file"] = ctx["cpf_files"][tier]
            tiers_out[tier] = stats
        e1_per_pass.append(dict(date=ctx["date"], peak_deg=ctx["peak_deg"], n_epochs=len(epochs), tiers=tiers_out))

    e1_by_tier = {}
    for tier in ("A", "B", "C", "D"):
        rows_t = [p["tiers"][tier] for p in e1_per_pass]
        e1_by_tier[tier] = dict(
            age_h_median=float(np.median([r["age_h"] for r in rows_t])),
            age_h_min=float(np.min([r["age_h"] for r in rows_t])),
            age_h_max=float(np.max([r["age_h"] for r in rows_t])),
            pos_3d_median_m=float(np.median([r["pos_3d_m"]["median_abs"] for r in rows_t])),
            pos_3d_min_m=float(np.min([r["pos_3d_m"]["median_abs"] for r in rows_t])),
            pos_3d_max_m=float(np.max([r["pos_3d_m"]["median_abs"] for r in rows_t])),
            pos_R_median_m=float(np.median([r["pos_R_m"]["median_abs"] for r in rows_t])),
            pos_T_median_m=float(np.median([r["pos_T_m"]["median_abs"] for r in rows_t])),
            pos_N_median_m=float(np.median([r["pos_N_m"]["median_abs"] for r in rows_t])),
            vel_3d_median_mps=float(np.median([r["vel_3d_mps"]["median_abs"] for r in rows_t])),
            along_track_energy_fraction_median=float(np.median([r["along_track_energy_fraction"] for r in rows_t])),
            los_range_median_m=float(np.median([r["los_range_m"]["median_abs"] for r in rows_t])),
            los_doppler_median_hz=float(np.median([r["los_doppler_hz"]["median_abs"] for r in rows_t])),
        )
    _log(f"E1 complete in {time.perf_counter() - t0:.2f}s", log_path)

    # -----------------------------------------------------------------------
    # E2A: Deterministic Error-Budget Waterfall (20 configs x 8 passes)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    e2a_specs = [
        # (name, orb, use_atm, use_clk_rw, user_adev, sat_adev, solver_adev, dem_sigma)
        ("POD_clean",             "POD",   False, False, 0.0,   0.0,   1.5e-10, 25.0),
        ("POD_atm",               "POD",   True,  False, 0.0,   0.0,   1.5e-10, 25.0),
        ("CPF_A_clean",           "CPF_A", False, False, 0.0,   0.0,   1.5e-10, 25.0),
        ("CPF_A_atm",             "CPF_A", True,  False, 0.0,   0.0,   1.5e-10, 25.0),
        ("CPF_B_clean",           "CPF_B", False, False, 0.0,   0.0,   1.5e-10, 25.0),
        ("CPF_B_atm",             "CPF_B", True,  False, 0.0,   0.0,   1.5e-10, 25.0),
        ("CPF_C_clean",           "CPF_C", False, False, 0.0,   0.0,   1.5e-10, 25.0),
        ("CPF_D_clean",           "CPF_D", False, False, 0.0,   0.0,   1.5e-10, 25.0),
        ("POD_clk_tcxo",          "POD",   False, True,  2e-10, 2e-11, 1.5e-10, 25.0),
        ("POD_atm+clk_tcxo",      "POD",   True,  True,  2e-10, 2e-11, 1.5e-10, 25.0),
        ("CPF_A_atm+clk_tcxo",    "CPF_A", True,  True,  2e-10, 2e-11, 1.5e-10, 25.0),
        ("CPF_B_atm+clk_tcxo",    "CPF_B", True,  True,  2e-10, 2e-11, 1.5e-10, 25.0),
        ("CPF_C_atm+clk_tcxo",    "CPF_C", True,  True,  2e-10, 2e-11, 1.5e-10, 25.0),
        ("CPF_D_atm+clk_tcxo",    "CPF_D", True,  True,  2e-10, 2e-11, 1.5e-10, 25.0),
        ("POD_atm+clk_ocxo",      "POD",   True,  True,  2e-11, 2e-12, 2.0e-11, 25.0),
        ("CPF_A_atm+clk_ocxo",    "CPF_A", True,  True,  2e-11, 2e-12, 2.0e-11, 25.0),
        ("CPF_B_atm+clk_ocxo",    "CPF_B", True,  True,  2e-11, 2e-12, 2.0e-11, 25.0),
        ("POD_clean_noDEM",       "POD",   False, False, 0.0,   0.0,   1.5e-10, None),
        ("CPF_A_clean_noDEM",     "CPF_A", False, False, 0.0,   0.0,   1.5e-10, None),
        ("CPF_A_atm+clk_noDEM",   "CPF_A", True,  True,  2e-10, 2e-11, 1.5e-10, None),
    ]
    e2a_tasks = [(i, *spec) for i in range(len(G_PASSES)) for spec in e2a_specs]

    # -----------------------------------------------------------------------
    # E2B: 2D Phase Map (7 Clock Grades x 5 Orbits x 8 Passes)
    # -----------------------------------------------------------------------
    clock_grades = [
        # (label, use_clk_rw, user_adev, sat_adev, solver_adev)
        ("ideal",       False, 0.0,   0.0,   1.0e-12),
        ("rb_2e-12",    True,  2e-12, 2e-12, 3.0e-12),
        ("ocxo_1e-11",  True,  1e-11, 2e-12, 1.0e-11),
        ("ocxo_2e-11",  True,  2e-11, 2e-12, 2.0e-11),
        ("htcxo_5e-11", True,  5e-11, 1e-11, 5.0e-11),
        ("tcxo_1e-10",  True,  1e-10, 2e-11, 1.0e-10),
        ("tcxo_2e-10",  True,  2e-10, 2e-11, 1.5e-10),
    ]
    phase_orbits = ("POD", "CPF_A", "CPF_B", "CPF_C", "CPF_D")
    e2b_tasks = [
        (i, f"{cg[0]}__{orb}", orb, True, cg[1], cg[2], cg[3], cg[4], 25.0)
        for i in range(len(G_PASSES))
        for cg in clock_grades
        for orb in phase_orbits
    ]

    with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
        e2a_raw = list(pool.map(_worker_e2_traj, e2a_tasks, chunksize=2))
        e2b_raw = list(pool.map(_worker_e2_traj, e2b_tasks, chunksize=2))

    e2a_grouped = {}
    for p_idx, name, res in e2a_raw:
        e2a_grouped.setdefault(name, {})[G_PASSES[p_idx]["date"]] = res
    e2a_summary = {spec[0]: _aggregate_traj_results(e2a_grouped[spec[0]]) for spec in e2a_specs}

    e2b_grouped = {}
    for p_idx, name, res in e2b_raw:
        e2b_grouped.setdefault(name, {})[G_PASSES[p_idx]["date"]] = res
    e2b_summary = []
    for cg in clock_grades:
        for orb in phase_orbits:
            key = f"{cg[0]}__{orb}"
            agg = _aggregate_traj_results(e2b_grouped[key])
            e2b_summary.append(
                dict(
                    clock_grade=cg[0],
                    user_adev=cg[2],
                    sat_adev=cg[3],
                    solver_adev=cg[4],
                    orbit=orb,
                    all_epoch_median_m=agg["all_epoch_median_m"],
                    final_epoch_median_m=agg["final_epoch_median_m"],
                    final_epoch_min_m=agg["final_epoch_min_m"],
                    final_epoch_max_m=agg["final_epoch_max_m"],
                    fix_availability=agg["fix_availability"],
                )
            )
    _log(f"E2A + E2B complete in {time.perf_counter() - t0:.2f}s", log_path)

    # -----------------------------------------------------------------------
    # E3: Directional RTN Sensitivity, Real CPF Scaling & Analytical Validation
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    deltas = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
    e3_rtn_tasks = [
        (i, ax, d, dem)
        for i in range(len(G_PASSES))
        for ax in ("R", "T", "N")
        for d in deltas
        for dem in (25.0, None)
    ]
    alphas = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0)
    e3_scale_tasks = [
        (i, tier, a, mode)
        for i in range(len(G_PASSES))
        for tier in ("A", "B")
        for a in alphas
        for mode in ("clean", "tcxo")
    ]
    e3_pp_tasks = [(i, tier) for i in range(len(G_PASSES)) for tier in ("A", "B", "C", "D")]

    with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
        e3_rtn_raw = list(pool.map(_worker_e3_rtn, e3_rtn_tasks, chunksize=4))
        e3_scale_raw = list(pool.map(_worker_e3_scale, e3_scale_tasks, chunksize=4))
        e3_pp_raw = list(pool.map(_worker_e3_perpass, e3_pp_tasks, chunksize=2))

    e3_rtn_summary = []
    for dem in (25.0, None):
        for ax in ("R", "T", "N"):
            for d in deltas:
                sub = [r for r in e3_rtn_raw if r[1] == ax and r[2] == d and r[3] == dem]
                emp_h = [r[4] for r in sub if r[4] is not None]
                emp_3 = [r[5] for r in sub if r[5] is not None]
                ana_h = [r[6] for r in sub]
                ana_3 = [r[7] for r in sub]
                med_eh = float(np.median(emp_h)) if emp_h else None
                med_ah = float(np.median(ana_h))
                e3_rtn_summary.append(
                    dict(
                        dem_mode="DEM_25m" if dem is not None else "Free_Alt",
                        axis=ax,
                        offset_m=float(d),
                        emp_horiz_median_m=med_eh,
                        emp_3d_median_m=float(np.median(emp_3)) if emp_3 else None,
                        ana_horiz_median_m=med_ah,
                        ana_3d_median_m=float(np.median(ana_3)),
                        emp_eaf=float(med_eh / d) if med_eh is not None else None,
                        ana_eaf=float(med_ah / d),
                        rel_diff_pct=float(abs(med_ah - med_eh) / max(med_eh, 1e-9) * 100.0) if med_eh else None,
                    )
                )

    e3_scale_summary = []
    for mode in ("clean", "tcxo"):
        for tier in ("A", "B"):
            for a in alphas:
                sub = [r for r in e3_scale_raw if r[1] == tier and r[2] == a and r[3] == mode]
                eh = [r[4] for r in sub if r[4] is not None]
                ah = [r[5] for r in sub if r[5] is not None]
                e3_scale_summary.append(
                    dict(
                        mode=mode,
                        tier=tier,
                        alpha=float(a),
                        emp_horiz_median_m=float(np.median(eh)) if eh else None,
                        ana_horiz_median_m=float(np.median(ah)) if ah else None,
                    )
                )

    e3_perpass_validation = []
    for p_idx, tier, eh, e3, ah, a3 in e3_pp_raw:
        date = G_PASSES[p_idx]["date"]
        orb_3d = e1_per_pass[p_idx]["tiers"][tier]["pos_3d_m"]["median_abs"]
        orb_t = e1_per_pass[p_idx]["tiers"][tier]["pos_T_m"]["median_abs"]
        rel_pct = float(abs(ah - eh) / max(eh, 1e-9) * 100.0) if eh else None
        e3_perpass_validation.append(
            dict(
                date=date,
                tier=tier,
                age_h=G_PASSES[p_idx]["ages_h"][tier],
                orbit_3d_median_m=orb_3d,
                orbit_T_median_m=orb_t,
                emp_horiz_m=eh,
                emp_3d_m=e3,
                ana_horiz_m=ah,
                ana_3d_m=a3,
                eaf_horiz_vs_3d=float(eh / orb_3d) if (eh and orb_3d > 0) else None,
                rel_diff_pct=rel_pct,
            )
        )
    _log(f"E3 complete in {time.perf_counter() - t0:.2f}s", log_path)

    # -----------------------------------------------------------------------
    # E4-TCXO: End-to-End IQ + FGO (TDL-C & TDL-D, 5 orbits, baseline 2e-10)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    tcxo_orbits = ("POD", "CPF_A", "CPF_B", "CPF_C", "CPF_D")
    G_IQ_ORBIT_NAMES = tcxo_orbits
    G_IQ_CLOCK_SPEC = (2e-10, 2e-11)
    iq_tasks_tcxo = [
        (i, t_el, prof)
        for i, ctx in enumerate(G_PASSES)
        for t_el in ctx["times"]
        for prof in ("C", "D")
    ]
    _log(f"E4-TCXO IQ starting: {len(iq_tasks_tcxo)} epoch-profile tasks x {len(SNR_GRID)} SNRs x {len(tcxo_orbits)} orbits", log_path)
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
        tcxo_batches = list(pool.map(_worker_e4_iq, iq_tasks_tcxo, chunksize=4))
    tcxo_frames = [r for b in tcxo_batches for r in b]
    _log(f"E4-TCXO IQ complete in {time.perf_counter() - t0:.2f}s ({len(tcxo_frames)} obs rows)", log_path)

    t1 = time.perf_counter()
    # Group frames for FGO
    tcxo_groups = {}
    date_to_idx = {ctx["date"]: i for i, ctx in enumerate(G_PASSES)}
    for r in tcxo_frames:
        key = (date_to_idx[r["date"]], r["orbit"], r["tdl"], int(r["snr_db"]))
        tcxo_groups.setdefault(key, []).append(r)
    fgo_tasks_tcxo = [(*k, grp, 1.5e-10) for k, grp in tcxo_groups.items()]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
        fgo_raw_tcxo = list(pool.map(_worker_e4_fgo, fgo_tasks_tcxo, chunksize=4))
    tcxo_fgo_map = {(p, o, pr, s): res for p, o, pr, s, res in fgo_raw_tcxo}
    e4_tcxo_summary = _summarize_e4(tcxo_frames, tcxo_fgo_map, tcxo_orbits, ("C", "D"))
    _log(f"E4-TCXO FGO complete in {time.perf_counter() - t1:.2f}s ({len(fgo_tasks_tcxo)} trajectories)", log_path)

    # -----------------------------------------------------------------------
    # E4-OCXO: End-to-End IQ + FGO (TDL-C, 4 orbits, high-stability 2e-11)
    # -----------------------------------------------------------------------
    t0 = time.perf_counter()
    ocxo_orbits = ("POD", "CPF_A", "CPF_B", "CPF_C")
    G_IQ_ORBIT_NAMES = ocxo_orbits
    G_IQ_CLOCK_SPEC = (2e-11, 2e-12)
    iq_tasks_ocxo = [
        (i, t_el, "C")
        for i, ctx in enumerate(G_PASSES)
        for t_el in ctx["times"]
    ]
    _log(f"E4-OCXO IQ starting: {len(iq_tasks_ocxo)} epoch tasks x {len(SNR_GRID)} SNRs x {len(ocxo_orbits)} orbits", log_path)
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
        ocxo_batches = list(pool.map(_worker_e4_iq, iq_tasks_ocxo, chunksize=4))
    ocxo_frames = [r for b in ocxo_batches for r in b]
    _log(f"E4-OCXO IQ complete in {time.perf_counter() - t0:.2f}s ({len(ocxo_frames)} obs rows)", log_path)

    t1 = time.perf_counter()
    ocxo_groups = {}
    for r in ocxo_frames:
        key = (date_to_idx[r["date"]], r["orbit"], r["tdl"], int(r["snr_db"]))
        ocxo_groups.setdefault(key, []).append(r)
    fgo_tasks_ocxo = [(*k, grp, 2.0e-11) for k, grp in ocxo_groups.items()]
    with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
        fgo_raw_ocxo = list(pool.map(_worker_e4_fgo, fgo_tasks_ocxo, chunksize=4))
    ocxo_fgo_map = {(p, o, pr, s): res for p, o, pr, s, res in fgo_raw_ocxo}
    e4_ocxo_summary = _summarize_e4(ocxo_frames, ocxo_fgo_map, ocxo_orbits, ("C",))
    _log(f"E4-OCXO FGO complete in {time.perf_counter() - t1:.2f}s ({len(fgo_tasks_ocxo)} trajectories)", log_path)

    total_wall_s = time.perf_counter() - t_start_all
    summary = dict(
        meta=dict(
            experiment="ephemeris_lower_bound",
            n_passes=len(G_PASSES),
            passes=[p["date"] for p in G_PASSES],
            waveform="frame(120)",
            burst_k=8,
            step_s=STEP_S,
            snr_grid=list(SNR_GRID),
            workers=WORKERS,
            total_wall_s=round(total_wall_s, 2),
        ),
        e1_orbit_errors=dict(by_tier=e1_by_tier, per_pass=e1_per_pass),
        e2a_waterfall=e2a_summary,
        e2b_phase_map=e2b_summary,
        e3_sensitivity=dict(
            rtn_axis=e3_rtn_summary,
            cpf_scaling=e3_scale_summary,
            per_pass_validation=e3_perpass_validation,
        ),
        e4_e2e_iq=dict(
            tcxo=e4_tcxo_summary,
            ocxo=e4_ocxo_summary,
        ),
    )
    dump(OUT_DIR / "summary.json", summary)
    _log(f"ALL DONE in {total_wall_s:.2f}s -> {OUT_DIR / 'summary.json'}", log_path)


if __name__ == "__main__":
    main()

