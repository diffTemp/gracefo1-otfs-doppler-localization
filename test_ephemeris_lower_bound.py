"""Unit tests for ephemeris_lower_bound.py."""
import numpy as np
import pytest

from common import FC, FS
from cpf_stress_models import SolverConfig
from ephemeris_lower_bound import (
    DEFAULT_NOATM_FGO_CFG,
    analytical_ephemeris_perturbation_bound,
    compute_orbit_rtn_errors,
    compute_rtn_basis,
    generate_noiseless_observations,
    load_pass_with_all_cpfs,
    make_perturbed_orbit,
    make_scaled_cpf_orbit,
    simulate_iq_epoch_multi_orbit,
    solve_fgo_trajectory,
)
from run_cpf_stress import inputs
from waveform import frame, protocol


@pytest.fixture(scope="module")
def passes_by_date():
    out = {}
    for start_iso, files, gnv in inputs():
        date = start_iso[:10]
        if date in ("2024-01-01", "2024-06-08", "2024-11-20"):
            out[date] = load_pass_with_all_cpfs(start_iso, files, gnv, step_s=5)
    return out


def test_orbit_rtn_orthogonality_and_energy(passes_by_date):
    ctx = passes_by_date["2024-11-20"]
    epochs = ctx["start"] + np.array(ctx["times"], dtype=float)
    p_pod, v_pod = ctx["pod"].state(epochs)
    r_hat, t_hat, n_hat = compute_rtn_basis(p_pod, v_pod)
    # Orthonormality check
    assert np.max(np.abs(np.sum(r_hat * t_hat, axis=1))) < 1e-12
    assert np.max(np.abs(np.sum(r_hat * n_hat, axis=1))) < 1e-12
    assert np.max(np.abs(np.sum(t_hat * n_hat, axis=1))) < 1e-12
    assert np.max(np.abs(np.linalg.norm(r_hat, axis=1) - 1.0)) < 1e-12
    assert np.max(np.abs(np.linalg.norm(t_hat, axis=1) - 1.0)) < 1e-12
    assert np.max(np.abs(np.linalg.norm(n_hat, axis=1) - 1.0)) < 1e-12

    # Norm preservation & along-track energy dominance for CPF-C/D
    for tier in ("C", "D"):
        stats = compute_orbit_rtn_errors(ctx["pod"], ctx["cpfs"][tier], epochs, ctx["st"])
        assert stats["along_track_energy_fraction"] > 0.95
        p_cpf, _ = ctx["cpfs"][tier].state(epochs)
        dp = p_cpf - p_pod
        d_r = np.sum(dp * r_hat, axis=1)
        d_t = np.sum(dp * t_hat, axis=1)
        d_n = np.sum(dp * n_hat, axis=1)
        assert np.max(np.abs(np.linalg.norm(dp, axis=1) - np.sqrt(d_r ** 2 + d_t ** 2 + d_n ** 2))) < 1e-9


def test_noiseless_pod_clean_zero_floor(passes_by_date):
    ctx = passes_by_date["2024-01-01"]
    obs, times = generate_noiseless_observations(ctx, step_s=5, use_atm=False, use_clk_rw=False)
    res = solve_fgo_trajectory(
        obs, ctx["pod"], times, ctx["start"], ctx["st"], ctx["basis"],
        DEFAULT_NOATM_FGO_CFG, final_only=False
    )
    assert res["fix_availability"] > 0.80
    assert res["horizontal_median_m"] < 1e-3
    assert res["final_horizontal_m"] < 1e-3
    assert res["final_3d_m"] < 1e-3


def test_scaled_cpf_identity_and_monotonicity(passes_by_date):
    ctx = passes_by_date["2024-11-20"]
    obs, times = generate_noiseless_observations(ctx, step_s=5, use_atm=False, use_clk_rw=False)
    orb0 = make_scaled_cpf_orbit(ctx["pod"], ctx["cpfs"]["A"], 0.0)
    orb1 = make_scaled_cpf_orbit(ctx["pod"], ctx["cpfs"]["A"], 1.0)
    t_test = ctx["start"] + np.array(times, dtype=float)
    assert np.max(np.abs(orb0.state(t_test)[0] - ctx["pod"].state(t_test)[0])) < 1e-6
    assert np.max(np.abs(orb1.state(t_test)[0] - ctx["cpfs"]["A"].state(t_test)[0])) < 1e-6

    errs = []
    for alpha in (0.0, 0.5, 1.0, 2.0):
        orb_a = make_scaled_cpf_orbit(ctx["pod"], ctx["cpfs"]["A"], alpha)
        res = solve_fgo_trajectory(
            obs, orb_a, times, ctx["start"], ctx["st"], ctx["basis"],
            DEFAULT_NOATM_FGO_CFG, final_only=True
        )
        errs.append(res["final_horizontal_m"])
    assert errs[0] < 1e-3
    assert errs[0] < errs[1] < errs[2] < errs[3]


def test_analytical_vs_empirical_ephemeris_bound(passes_by_date):
    # Verify linearized Gauss-Markov perturbation bound matches empirical noiseless solve_fgo within < 5%
    cfg_l2 = SolverConfig(
        atm_correction=0.0,
        dem_sigma_m=25.0,
        solver_mode="fgo",
        robust_kernel="cauchy",
        use_cross_cov=True,
        max_horiz_sigma_m=5000.0,
    )
    for date, tier in (("2024-11-20", "A"), ("2024-06-08", "B")):
        ctx = passes_by_date[date]
        obs, times = generate_noiseless_observations(ctx, step_s=5, use_atm=False, use_clk_rw=False)
        orb = ctx["cpfs"][tier]
        emp = solve_fgo_trajectory(
            obs, orb, times, ctx["start"], ctx["st"], ctx["basis"], cfg_l2, final_only=True
        )
        ana = analytical_ephemeris_perturbation_bound(obs, orb, ctx["start"], ctx["st"], ctx["basis"], cfg_l2)
        rel_err = abs(ana["horizontal_m"] - emp["final_horizontal_m"]) / max(emp["final_horizontal_m"], 1.0)
        assert rel_err < 0.05, f"{date} tier {tier}: ana={ana['horizontal_m']:.3f}m vs emp={emp['final_horizontal_m']:.3f}m (rel={rel_err:.4f})"

    # Also test single-axis perturbed orbit (T +100 m)
    ctx = passes_by_date["2024-01-01"]
    obs, times = generate_noiseless_observations(ctx, step_s=5, use_atm=False, use_clk_rw=False)
    orb_t = make_perturbed_orbit(ctx["pod"], "T", 100.0)
    emp_t = solve_fgo_trajectory(obs, orb_t, times, ctx["start"], ctx["st"], ctx["basis"], cfg_l2, final_only=True)
    ana_t = analytical_ephemeris_perturbation_bound(obs, orb_t, ctx["start"], ctx["st"], ctx["basis"], cfg_l2)
    rel_t = abs(ana_t["horizontal_m"] - emp_t["final_horizontal_m"]) / max(emp_t["final_horizontal_m"], 1.0)
    assert rel_t < 0.05, f"T+100m: ana={ana_t['horizontal_m']:.3f}m vs emp={emp_t['final_horizontal_m']:.3f}m"


def test_iq_receiver_pod_vs_cpf_tiers_smoke(passes_by_date):
    ctx = passes_by_date["2024-11-20"]
    w = frame(120)
    wave = dict(w, config=dict(w["config"], fc=FC))
    pub = protocol(wave)
    c = wave["config"]
    bin_hz = FS / (c["m"] * (c["n"] + c["cp"]))

    mid_el = ctx["times"][len(ctx["times"]) // 2]
    orbits = dict(
        POD=ctx["pod"],
        CPF_A=ctx["cpfs"]["A"],
        CPF_B=ctx["cpfs"]["B"],
        CPF_C=ctx["cpfs"]["C"],
        CPF_D=ctx["cpfs"]["D"],
    )
    rows = simulate_iq_epoch_multi_orbit(
        mid_el, "C", (15,), ctx, ctx["truth"], orbits, wave, pub, bin_hz, k_frames=8
    )
    by_orb = {r["orbit"]: r for r in rows}
    # On 2024-11-20 mid-pass, POD/CPF_A/CPF_B/CPF_C stay within the DD Doppler guard band;
    # CPF_D (~7.2 km error, -466 Hz shift) can push past the guard band on high-elevation passes.
    for name in ("POD", "CPF_A", "CPF_B", "CPF_C"):
        assert by_orb[name]["pilot"], f"{name} failed pilot: {by_orb[name].get('reason')}"
        assert by_orb[name]["joint"], f"{name} failed joint: {by_orb[name].get('reason')}"
        assert by_orb[name]["correct_pilot"], f"{name} failed correct_pilot"

    # Receiver-side measurement invariance within guard band
    r_pod = by_orb["POD"]["range_error_m"]
    f_pod = by_orb["POD"]["doppler_error_hz"]
    assert abs(by_orb["CPF_A"]["range_error_m"] - r_pod) < 0.05
    assert abs(by_orb["CPF_A"]["doppler_error_hz"] - f_pod) < 0.2
    assert abs(by_orb["CPF_C"]["range_error_m"] - r_pod) < 0.25
    assert abs(by_orb["CPF_C"]["doppler_error_hz"] - f_pod) < 1.5

    # On 2024-01-01 mid-pass (lower peak elevation), all 5 orbits including CPF_D acquire cleanly
    ctx0 = passes_by_date["2024-01-01"]
    mid0 = ctx0["times"][len(ctx0["times"]) // 2]
    orbits0 = dict(POD=ctx0["pod"], CPF_D=ctx0["cpfs"]["D"])
    rows0 = simulate_iq_epoch_multi_orbit(
        mid0, "C", (15,), ctx0, ctx0["truth"], orbits0, wave, pub, bin_hz, k_frames=8
    )
    by0 = {r["orbit"]: r for r in rows0}
    assert by0["POD"]["joint"] and by0["CPF_D"]["joint"]
    assert abs(by0["CPF_D"]["range_error_m"] - by0["POD"]["range_error_m"]) < 0.25
    assert abs(by0["CPF_D"]["doppler_error_hz"] - by0["POD"]["doppler_error_hz"]) < 1.5

