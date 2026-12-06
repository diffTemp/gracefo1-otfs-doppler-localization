"""Unit tests for physical-layer equal-energy and equal-duration burst ablation helpers."""
import numpy as np
import pytest

import run_cpf_stress as rcs
from burst_ablation import (
    render_slot_bank,
    add_slots_to_iq,
    assemble_slots,
    receive_burst_sparse,
    align_obs_to_center_cpf,
    fuse_split_observations,
    receive_k8_sync_noncoh_pilot,
    compute_nominal_center_time,
)
from common import C, FC, FS
from cpf_stress_iq import render_burst, receive, receive_burst, paths
from run_fine_sweep import _build_pass_context
from waveform import frame, protocol


@pytest.fixture(scope="module")
def scene():
    w = frame(60)
    wave = dict(w, config=dict(w["config"], fc=FC))
    pub = protocol(wave)
    start_iso, files, gnv = next(iter(rcs.inputs()))
    ctx = _build_pass_context(start_iso, files, gnv)
    elapsed = 300.0
    launch = ctx["start"] + elapsed
    return dict(wave=wave, pub=pub, ctx=ctx, elapsed=elapsed, launch=launch)


def test_slot_bank_linearity_matches_render_burst(scene):
    wave, ctx, launch = scene["wave"], scene["ctx"], scene["launch"]
    f_ref, sig_ref, gain_ref, _ = render_burst(launch, wave, ctx["truth"], "C", ctx["seed"], k_frames=8)
    bank = render_slot_bank(launch, wave, ctx["truth"], "C", ctx["seed"], total_slots=8)
    f_asm, sig_asm = assemble_slots(bank, tuple(range(8)))
    assert f_asm == f_ref
    assert abs(bank["snr_gain"] - gain_ref) < 1e-4
    rel_err = float(np.linalg.norm(sig_asm - sig_ref) / np.linalg.norm(sig_ref))
    assert rel_err < 1e-4, f"Slot bank linearity mismatch: {rel_err}"


def test_equal_energy_snr_scaling_exact():
    for snr_tot in (0.0, 6.0, 12.0):
        energies = []
        for k in (1, 4, 8):
            snr_frame = snr_tot - 10.0 * np.log10(k)
            e_tot_db = snr_frame + 10.0 * np.log10(k)
            energies.append(e_tot_db)
        assert max(energies) - min(energies) < 1e-12


def test_cpf_center_alignment_accuracy_zero_truth_leakage(scene):
    ctx, launch = scene["ctx"], scene["launch"]
    cpf, truth = ctx["cpf"], ctx["truth"]
    t_mid = launch + 0.010
    t_j = t_mid - 0.0048
    f_true_j = -FC / C * (paths(t_j + 0.1, truth)[1] - paths(t_j - 0.1, truth)[1]) / 0.2
    f_true_mid = -FC / C * (paths(t_mid + 0.1, truth)[1] - paths(t_mid - 0.1, truth)[1]) / 0.2
    r_true_j = paths(t_j, truth)[0]
    r_true_mid = paths(t_mid, truth)[0]

    obs_j = dict(
        pilot=True, joint=True,
        time_s=t_j, observed_hz=f_true_j, variance_hz2=1.0,
        range_time_s=t_j, pseudorange_m=r_true_j, variance_m2=0.01,
    )
    aligned = align_obs_to_center_cpf(obs_j, t_mid, cpf)
    assert abs(aligned["observed_hz"] - f_true_mid) < 0.1
    assert abs(aligned["pseudorange_m"] - r_true_mid) < 1e-3


def test_high_snr_all_modes_and_sparse_accuracy(scene):
    wave, pub, ctx, launch, elapsed = scene["wave"], scene["pub"], scene["ctx"], scene["launch"], scene["elapsed"]
    truth, cpf = ctx["truth"], ctx["cpf"]
    bank = render_slot_bank(launch, wave, truth, "C", ctx["seed"], total_slots=8)
    frame_len = bank["frame_len"]

    count = int(np.ceil(0.011 * FS)) + 8 * frame_len + 1024
    rng = np.random.default_rng(12345)
    noise = (rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32))
    noise *= wave["config"]["payloadRms"] / np.sqrt(2.0) * (10.0 ** (-15.0 / 20.0))

    iq_8 = add_slots_to_iq(noise, bank, tuple(range(8)))
    obs_k8 = receive_burst(iq_8, launch, launch, cpf, pub, elapsed, k_frames=8)
    assert obs_k8["pilot"] and obs_k8["joint"]
    ftrue_k8 = -FC / C * (paths(obs_k8["time_s"] + 0.1, truth)[1] - paths(obs_k8["time_s"] - 0.1, truth)[1]) / 0.2
    assert abs(obs_k8["observed_hz"] - ftrue_k8) < 15.0
    assert abs(obs_k8["pseudorange_m"] - paths(obs_k8["range_time_s"], truth)[0]) < 0.25

    obs_nc = receive_k8_sync_noncoh_pilot(iq_8, launch, launch, cpf, pub, elapsed, k_frames=8)
    assert obs_nc["pilot"] and obs_nc["joint"] and obs_nc["n_sub_pilot"] >= 4
    ftrue_nc = -FC / C * (paths(obs_nc["time_s"] + 0.1, truth)[1] - paths(obs_nc["time_s"] - 0.1, truth)[1]) / 0.2
    assert abs(obs_nc["observed_hz"] - ftrue_nc) < 15.0
    assert abs(obs_nc["pseudorange_m"] - paths(obs_nc["range_time_s"], truth)[0]) < 0.25

    t_mid = compute_nominal_center_time(launch, pub, cpf, total_slots=8)
    subs_k4 = []
    for s in (0, 4):
        iq_sub = add_slots_to_iq(noise, bank, tuple(range(s, s + 4)))
        launch_s = launch + s * frame_len / FS
        subs_k4.append(receive_burst(iq_sub, launch, launch_s, cpf, pub, elapsed, k_frames=4))
    fused_k4 = fuse_split_observations(subs_k4, t_mid, cpf)
    assert fused_k4["pilot"] and fused_k4["joint"] and fused_k4["n_sub_pilot"] == 2
    ftrue_mid = -FC / C * (paths(t_mid + 0.1, truth)[1] - paths(t_mid - 0.1, truth)[1]) / 0.2
    assert abs(fused_k4["observed_hz"] - ftrue_mid) < 15.0
    assert abs(fused_k4["pseudorange_m"] - paths(t_mid, truth)[0]) < 0.25

    subs_k1 = []
    for s in range(8):
        iq_sub = add_slots_to_iq(noise, bank, (s,))
        launch_s = launch + s * frame_len / FS
        subs_k1.append(receive(iq_sub, launch, launch_s, cpf, pub, elapsed))
    fused_k1 = fuse_split_observations(subs_k1, t_mid, cpf)
    assert fused_k1["pilot"] and fused_k1["joint"] and fused_k1["n_sub_pilot"] == 8
    assert abs(fused_k1["observed_hz"] - ftrue_mid) < 15.0
    assert abs(fused_k1["pseudorange_m"] - paths(t_mid, truth)[0]) < 0.25

    iq_sp = add_slots_to_iq(noise, bank, (0, 2, 4, 6))
    obs_sp = receive_burst_sparse(iq_sp, launch, launch, cpf, pub, elapsed, k_frames=4, stride=2)
    assert obs_sp["pilot"] and obs_sp["joint"]
    ftrue_sp = -FC / C * (paths(obs_sp["time_s"] + 0.1, truth)[1] - paths(obs_sp["time_s"] - 0.1, truth)[1]) / 0.2
    assert abs(obs_sp["observed_hz"] - ftrue_sp) < 15.0
    assert abs(obs_sp["pseudorange_m"] - paths(obs_sp["range_time_s"], truth)[0]) < 0.25


def test_pure_noise_rejected_by_cfar(scene):
    wave, pub, ctx, launch, elapsed = scene["wave"], scene["pub"], scene["ctx"], scene["launch"], scene["elapsed"]
    frame_len = int(wave["meta"]["numSamples"])
    count = int(np.ceil(0.011 * FS)) + 8 * frame_len + 1024
    rng = np.random.default_rng(999)
    noise = (rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32))
    noise *= wave["config"]["payloadRms"] / np.sqrt(2.0)

    with pytest.raises(ValueError):
        receive_burst_sparse(noise, launch, launch, ctx["cpf"], pub, elapsed, k_frames=4, stride=2)
    with pytest.raises(ValueError):
        receive_k8_sync_noncoh_pilot(noise, launch, launch, ctx["cpf"], pub, elapsed, k_frames=8)


def test_equal_energy_k8_doppler_variance_smaller_than_k1(scene):
    wave, pub, ctx, launch, elapsed = scene["wave"], scene["pub"], scene["ctx"], scene["launch"], scene["elapsed"]
    bank = render_slot_bank(launch, wave, ctx["truth"], "C", ctx["seed"], total_slots=8)
    frame_len = bank["frame_len"]
    count = int(np.ceil(0.011 * FS)) + 8 * frame_len + 1024
    rng = np.random.default_rng(777)
    base_noise = (rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32))
    base_noise *= wave["config"]["payloadRms"] / np.sqrt(2.0)

    snr_tot = 18.0
    iq_k1 = add_slots_to_iq(base_noise * (10.0 ** (-snr_tot / 20.0)), bank, (0,))
    obs_k1 = receive(iq_k1, launch, launch, ctx["cpf"], pub, elapsed)

    snr_f8 = snr_tot - 10.0 * np.log10(8.0)
    iq_k8 = add_slots_to_iq(base_noise * (10.0 ** (-snr_f8 / 20.0)), bank, tuple(range(8)))
    obs_k8 = receive_burst(iq_k8, launch, launch, ctx["cpf"], pub, elapsed, k_frames=8)

    assert obs_k8["variance_hz2"] < obs_k1["variance_hz2"] * 0.25



def test_receive_fast_matches_exact_receivers(scene):
    from burst_ablation import precompute_sync_corr_bank, receive_fast

    wave, pub, ctx, launch, elapsed = scene["wave"], scene["pub"], scene["ctx"], scene["launch"], scene["elapsed"]
    cpf = ctx["cpf"]
    bank = render_slot_bank(launch, wave, ctx["truth"], "C", ctx["seed"], total_slots=8)
    frame_len = bank["frame_len"]
    count = int(np.ceil(0.011 * FS)) + 8 * frame_len + 1024
    rng = np.random.default_rng(2026)
    base_noise = (rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32))
    base_noise *= np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    corr_bank = precompute_sync_corr_bank(base_noise, bank, launch, cpf, pub, elapsed, total_slots=8)

    scale = 10.0 ** (-12.0 / 20.0)
    noise_s = base_noise * np.float32(scale)

    cases = [
        ("K1", launch, (0,), 1, 1, False, lambda iq, ls: receive(iq, launch, ls, cpf, pub, elapsed)),
        ("K4", launch, (0, 1, 2, 3), 4, 1, False, lambda iq, ls: receive_burst(iq, launch, ls, cpf, pub, elapsed, k_frames=4)),
        ("K4_hi", launch + 4 * frame_len / FS, (4, 5, 6, 7), 4, 1, False, lambda iq, ls: receive_burst(iq, launch, ls, cpf, pub, elapsed, k_frames=4)),
        ("K4_sparse", launch, (0, 2, 4, 6), 4, 2, False, lambda iq, ls: receive_burst_sparse(iq, launch, ls, cpf, pub, elapsed, k_frames=4, stride=2)),
        ("K8", launch, tuple(range(8)), 8, 1, False, lambda iq, ls: receive_burst(iq, launch, ls, cpf, pub, elapsed, k_frames=8)),
        ("K8_nc", launch, tuple(range(8)), 8, 1, True, lambda iq, ls: receive_k8_sync_noncoh_pilot(iq, launch, ls, cpf, pub, elapsed, k_frames=8)),
    ]
    for name, launch_sub, slots, kv, sv, nc, ref_fn in cases:
        iq = add_slots_to_iq(noise_s, bank, slots)
        ref = ref_fn(iq, launch_sub)
        fast = receive_fast(
            iq, launch, launch_sub, cpf, pub, elapsed,
            corr_bank, scale, slots, k_frames=kv, stride=sv, noncoh_pilot=nc,
        )
        assert abs(fast["sync_time_s"] - ref["sync_time_s"]) < 1e-8, f"{name} sync mismatch"
        assert abs(fast["observed_hz"] - ref["observed_hz"]) < 1e-3, f"{name} doppler mismatch"
        assert fast["joint"] == ref["joint"]
        if ref["joint"]:
            assert abs(fast["pseudorange_m"] - ref["pseudorange_m"]) < 1e-5, f"{name} range mismatch"


def test_receive_fast_pure_noise_rejected(scene):
    from burst_ablation import precompute_sync_corr_bank, receive_fast

    wave, pub, ctx, launch, elapsed = scene["wave"], scene["pub"], scene["ctx"], scene["launch"], scene["elapsed"]
    frame_len = int(wave["meta"]["numSamples"])
    count = int(np.ceil(0.011 * FS)) + 8 * frame_len + 1024
    rng = np.random.default_rng(999)
    base_noise = (rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32))
    base_noise *= np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    corr_bank = precompute_sync_corr_bank(base_noise, None, launch, ctx["cpf"], pub, elapsed, total_slots=8)
    for kv, sv in ((1, 1), (4, 1), (4, 2), (8, 1)):
        with pytest.raises(ValueError):
            receive_fast(
                base_noise, launch, launch, ctx["cpf"], pub, elapsed,
                corr_bank, 1.0, (), k_frames=kv, stride=sv,
            )

