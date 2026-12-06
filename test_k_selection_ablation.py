"""Unit tests for k_selection_ablation.py (K in {1, 4, 8, 16, 32} + RCMC adaptation)."""
import numpy as np
import pytest

import run_cpf_stress as rcs
from burst_ablation import (
    assemble_slots,
    compute_nominal_center_time,
    fuse_split_observations,
    precompute_sync_corr_bank,
    receive_fast,
)
from common import C, FC, FS
from cpf_stress_iq import paths, render_burst
from k_selection_ablation import (
    benchmark_receiver_cost,
    make_drift_hyps,
    precompute_noise_corr,
    precompute_slot_corrs,
    receive_k_fast,
    receive_k_full_standalone,
    render_slot_bank_ext,
)
from run_fine_sweep import _build_pass_context
from waveform import frame, protocol


def _get_pass_ctx(date_prefix):
    for start_iso, files, gnv in rcs.inputs():
        if start_iso.startswith(date_prefix):
            return _build_pass_context(start_iso, files, gnv)
    raise RuntimeError(f"Pass {date_prefix} not found")


def _wave_pub():
    w = frame(120)
    wave = dict(w, config=dict(w["config"], fc=FC))
    pub = protocol(wave)
    return wave, pub


def _true_doppler_hz(t_s, truth):
    return float(-FC / C * (paths(t_s + 0.1, truth)[1] - paths(t_s - 0.1, truth)[1]) / 0.2)


def test_slot_bank_32_passes_receding_and_awgn():
    wave, _ = _wave_pub()
    for date_prefix, elapsed in (("2024-09-24", 350.0), ("2024-11-20", 300.0)):
        ctx = _get_pass_ctx(date_prefix)
        launch = ctx["start"] + elapsed
        for prof in ("AWGN", "C", "D"):
            bank = render_slot_bank_ext(launch, wave, ctx["truth"], prof, ctx["seed"], total_slots=32)
            assert bank["total_slots"] == 32
            assert len(bank["slots"]) == 32
            assert np.isfinite(bank["snr_gain"])
            if date_prefix == "2024-09-24" and prof == "C":
                # Check K=8 linear sum vs render_burst
                f_ref, sig_ref, _, _ = render_burst(launch, wave, ctx["truth"], "C", ctx["seed"], k_frames=8)
                f_sb, sig_sb = assemble_slots(bank, tuple(range(8)))
                # Align starting index (first differs by -250 vs -200 padding)
                shift = f_ref - f_sb
                assert shift >= 0
                common_len = min(len(sig_ref), len(sig_sb) - shift)
                # Compare inner K=8 waveform energy (excluding edge interpolation pads)
                s1 = sig_ref[200 : common_len - 200]
                s2 = sig_sb[shift + 200 : shift + common_len - 200]
                rel = float(np.linalg.norm(s1 - s2) / max(np.linalg.norm(s1), 1e-30))
                assert rel < 5e-3, f"Slot bank mismatch vs render_burst: rel={rel}"


def test_rcmc_adapt_zero_bias_all_k():
    wave, pub = _wave_pub()
    frame_len = int(wave["meta"]["numSamples"])
    # Test on 2024-11-20 t=350s (max|f_res|=4506 Hz -> 11.7 samples RCM at K=32!) and 2024-09-24 (82.1 deg)
    for date_prefix, elapsed in (("2024-11-20", 350.0), ("2024-09-24", 300.0)):
        ctx = _get_pass_ctx(date_prefix)
        launch = ctx["start"] + elapsed
        bank = render_slot_bank_ext(launch, wave, ctx["truth"], "AWGN", ctx["seed"], total_slots=32)
        count = int(np.ceil(0.012 * FS)) + 32 * frame_len + 4096
        rng = np.random.default_rng(12345)
        base_noise = (
            rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
        ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
        nc = precompute_noise_corr(base_noise, launch, ctx["cpf"], pub, elapsed, total_slots=32)
        cb = precompute_slot_corrs(bank, nc, pub)
        scale = float(10.0 ** (-15.0 / 20.0))

        dop_tol = {1: 35.0, 4: 5.0, 8: 2.0, 16: 0.5, 32: 0.5}
        rng_tol = {1: 0.25, 4: 0.10, 8: 0.05, 16: 0.05, 32: 0.05}
        for k_val in (1, 4, 8, 16, 32):
            iq = base_noise * np.float32(scale)
            slots = tuple(range(k_val))
            for idx in slots:
                lo_j, sig_j = bank["slots"][idx]
                iq[bank["first"] + lo_j : bank["first"] + lo_j + len(sig_j)] += sig_j
            obs = receive_k_fast(
                iq, launch, launch, ctx["cpf"], pub, elapsed, cb, scale, slots,
                k_frames=k_val, adapt=(k_val >= 16),
            )
            assert obs["pilot"] and obs["joint"], f"{date_prefix} K={k_val} failed joint: {obs}"
            dop_err = abs(obs["observed_hz"] - _true_doppler_hz(obs["time_s"], ctx["truth"]))
            rng_err = abs(obs["pseudorange_m"] - paths(obs["range_time_s"], ctx["truth"])[0])
            assert dop_err < dop_tol[k_val], f"{date_prefix} K={k_val} dop_err={dop_err:.4f} Hz"
            assert rng_err < rng_tol[k_val], f"{date_prefix} K={k_val} rng_err={rng_err:.4f} m"

            if date_prefix == "2024-09-24" and k_val in (8, 16, 32):
                obs_full = receive_k_full_standalone(
                    iq, launch, launch, ctx["cpf"], pub, elapsed,
                    k_frames=k_val, adapt=(k_val >= 16),
                )
                assert abs(obs["observed_hz"] - obs_full["observed_hz"]) < 1e-3
                assert abs(obs["pseudorange_m"] - obs_full["pseudorange_m"]) < 1e-4


def test_std_equivalence_with_burst_ablation():
    wave, pub = _wave_pub()
    frame_len = int(wave["meta"]["numSamples"])
    ctx = _get_pass_ctx("2024-09-24")
    elapsed = 300.0
    launch = ctx["start"] + elapsed
    bank = render_slot_bank_ext(launch, wave, ctx["truth"], "C", ctx["seed"], total_slots=8)
    count = int(np.ceil(0.012 * FS)) + 8 * frame_len + 4096
    rng = np.random.default_rng(777)
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    cb_old = precompute_sync_corr_bank(base_noise, bank, launch, ctx["cpf"], pub, elapsed, total_slots=8)
    nc = precompute_noise_corr(base_noise, launch, ctx["cpf"], pub, elapsed, total_slots=8)
    cb_new = precompute_slot_corrs(bank, nc, pub)
    scale = float(10.0 ** (-12.0 / 20.0))

    for k_val in (1, 4, 8):
        iq = base_noise * np.float32(scale)
        slots = tuple(range(k_val))
        for idx in slots:
            lo_j, sig_j = bank["slots"][idx]
            iq[bank["first"] + lo_j : bank["first"] + lo_j + len(sig_j)] += sig_j
        o1 = receive_fast(iq, launch, launch, ctx["cpf"], pub, elapsed, cb_old, scale, slots, k_frames=k_val)
        o2 = receive_k_fast(iq, launch, launch, ctx["cpf"], pub, elapsed, cb_new, scale, slots, k_frames=k_val, adapt=False)
        assert abs(o1["observed_hz"] - o2["observed_hz"]) < 1e-4
        assert abs(o1["pseudorange_m"] - o2["pseudorange_m"]) < 1e-5


def test_cfar_pure_noise_rejection_all_k():
    wave, pub = _wave_pub()
    frame_len = int(wave["meta"]["numSamples"])
    ctx = _get_pass_ctx("2024-09-24")
    elapsed = 300.0
    launch = ctx["start"] + elapsed
    count = int(np.ceil(0.012 * FS)) + 32 * frame_len + 4096
    rng = np.random.default_rng(2026)
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    nc = precompute_noise_corr(base_noise, launch, ctx["cpf"], pub, elapsed, total_slots=32)
    cb = precompute_slot_corrs(None, nc, pub)

    for k_val, adapt_flag in ((1, False), (4, False), (8, False), (16, False), (16, True), (32, False), (32, True)):
        with pytest.raises(ValueError):
            receive_k_fast(
                base_noise, launch, launch, ctx["cpf"], pub, elapsed, cb, 1.0, (),
                k_frames=k_val, adapt=adapt_flag,
            )


def test_equal_duration_32_split_fusion():
    wave, pub = _wave_pub()
    frame_len = int(wave["meta"]["numSamples"])
    ctx = _get_pass_ctx("2024-09-24")
    elapsed = 300.0
    launch = ctx["start"] + elapsed
    bank = render_slot_bank_ext(launch, wave, ctx["truth"], "AWGN", ctx["seed"], total_slots=32)
    count = int(np.ceil(0.012 * FS)) + 32 * frame_len + 4096
    rng = np.random.default_rng(54321)
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    nc = precompute_noise_corr(base_noise, launch, ctx["cpf"], pub, elapsed, total_slots=32)
    cb = precompute_slot_corrs(bank, nc, pub)
    scale = float(10.0 ** (-15.0 / 20.0))
    t_mid = compute_nominal_center_time(launch, pub, ctx["cpf"], total_slots=32)

    for sub_k, adapt_flag in ((8, False), (16, True)):
        sub_obs = []
        for s0 in range(0, 32, sub_k):
            grp = tuple(range(s0, s0 + sub_k))
            launch_s = launch + s0 * frame_len / FS
            iq = base_noise * np.float32(scale)
            for idx in grp:
                lo_j, sig_j = bank["slots"][idx]
                iq[bank["first"] + lo_j : bank["first"] + lo_j + len(sig_j)] += sig_j
            obs = receive_k_fast(
                iq, launch, launch_s, ctx["cpf"], pub, elapsed, cb, scale, grp,
                k_frames=sub_k, adapt=adapt_flag,
            )
            sub_obs.append(obs)
        fused = fuse_split_observations(sub_obs, t_mid, ctx["cpf"])
        assert fused["pilot"] and fused["joint"]
        assert fused["n_sub_joint"] == 32 // sub_k
        dop_err = abs(fused["observed_hz"] - _true_doppler_hz(t_mid, ctx["truth"]))
        rng_err = abs(fused["pseudorange_m"] - paths(t_mid, ctx["truth"])[0])
        assert dop_err < 1.0, f"split sub_k={sub_k} dop_err={dop_err:.4f} Hz"
        assert rng_err < 0.05, f"split sub_k={sub_k} rng_err={rng_err:.4f} m"



