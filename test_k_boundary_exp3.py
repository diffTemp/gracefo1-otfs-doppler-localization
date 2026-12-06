"""Unit tests for Experiment 3 boundary helpers (baseline scaling, 90 km RCMC, local_doppler_hz=100 Hz)."""
import numpy as np

import run_cpf_stress as rcs
from common import C, FC, FS
from cpf_stress_iq import paths
from cpf_stress_models import REF
from k_selection_ablation import (
    precompute_noise_corr,
    precompute_slot_corrs,
    receive_k_fast,
    render_slot_bank_ext,
)
from run_fine_sweep import _build_pass_context
from run_k_boundary_exp3 import build_scaled_truth
from waveform import frame, protocol


def _get_pass(date_prefix):
    for s, f, g in rcs.inputs():
        if s.startswith(date_prefix):
            return _build_pass_context(s, f, g)
    raise RuntimeError(date_prefix)


def test_build_scaled_truth_distances():
    ctx = _get_pass("2024-09-24")
    for b_km in (10.0, 53.8, 90.0):
        t_sc = build_scaled_truth(ctx, b_km)
        d_km = float(np.linalg.norm(t_sc["station"] - REF) / 1.0e3)
        assert abs(d_km - b_km) < 0.05, f"Expected {b_km} km, got {d_km:.3f} km"


def test_rcmc_90km_baseline_zero_bias():
    w = frame(120)
    wave = dict(w, config=dict(w["config"], fc=FC))
    pub = protocol(wave)
    frame_len = int(wave["meta"]["numSamples"])
    ctx = _get_pass("2024-09-24")
    truth_90 = build_scaled_truth(ctx, 90.0)
    elapsed = 300.0
    launch = ctx["start"] + elapsed

    bank = render_slot_bank_ext(launch, wave, truth_90, "AWGN", ctx["seed"], total_slots=32, local_doppler_hz=0.0)
    count = int(np.ceil(0.012 * FS)) + 32 * frame_len + 4096
    rng = np.random.default_rng(4242)
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    nc = precompute_noise_corr(base_noise, launch, ctx["cpf"], pub, elapsed, total_slots=32)
    cb = precompute_slot_corrs(bank, nc, pub)
    scale = float(10.0 ** (-15.0 / 20.0))

    for k_val in (16, 32):
        iq = base_noise * np.float32(scale)
        slots = tuple(range(k_val))
        for idx in slots:
            lo_j, sig_j = bank["slots"][idx]
            iq[bank["first"] + lo_j : bank["first"] + lo_j + len(sig_j)] += sig_j
        obs = receive_k_fast(
            iq, launch, launch, ctx["cpf"], pub, elapsed, cb, scale, slots,
            k_frames=k_val, adapt=True, max_ppm=3.6e-6,
        )
        assert obs["pilot"] and obs["joint"], f"90km K={k_val} failed joint: {obs}"
        tf = float(obs["time_s"])
        ftrue = float(-FC / C * (paths(tf + 0.1, truth_90)[1] - paths(tf - 0.1, truth_90)[1]) / 0.2)
        dop_err = abs(obs["observed_hz"] - ftrue)
        rng_err = abs(obs["pseudorange_m"] - paths(float(obs["range_time_s"]), truth_90)[0])
        assert dop_err < 0.5, f"90km K={k_val} dop_err={dop_err:.4f} Hz"
        assert rng_err < 0.05, f"90km K={k_val} rng_err={rng_err:.4f} m"


def test_local_doppler_100hz_differs_from_static():
    w = frame(120)
    wave = dict(w, config=dict(w["config"], fc=FC))
    ctx = _get_pass("2024-09-24")
    launch = ctx["start"] + 300.0
    b0 = render_slot_bank_ext(launch, wave, ctx["truth"], "C", ctx["seed"], total_slots=32, local_doppler_hz=0.0)
    b100 = render_slot_bank_ext(launch, wave, ctx["truth"], "C", ctx["seed"], total_slots=32, local_doppler_hz=100.0)
    _, s0 = b0["slots"][31]
    _, s100 = b100["slots"][31]
    n = min(len(s0), len(s100))
    rel = float(np.linalg.norm(s0[:n] - s100[:n]) / max(np.linalg.norm(s0[:n]), 1e-30))
    assert rel > 0.05, f"Expected significant fading difference at slot 31, got rel={rel:.4f}"

