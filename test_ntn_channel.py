"""Propagation, statistics, reproducibility and fixed-noise regression checks."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import ntn_channel as channel
import simulation
from common import C, FC, FS, SEED, point
from interpolation import sample


class LinearOrbit:
    def __init__(self, position, velocity=None):
        self.position = np.asarray(position, dtype=float)
        self.velocity = np.zeros(3) if velocity is None else np.asarray(velocity, dtype=float)

    def state(self, times):
        times = np.asarray(times)
        return self.position + times[..., None] * self.velocity, np.broadcast_to(self.velocity, times.shape + (3,))


def scene(distance=1e6, velocity=0.):
    longitude, latitude = np.deg2rad([116., 40.])
    up = np.array([np.cos(latitude) * np.cos(longitude),
                   np.cos(latitude) * np.sin(longitude), np.sin(latitude)])
    receiver = point(116., 40., 50.)
    orbit = LinearOrbit(receiver + distance * up, velocity * up)
    rng = np.random.default_rng(11)
    tx = (rng.standard_normal(2048) + 1j * rng.standard_normal(2048)).astype(np.complex64)
    tx /= np.sqrt(np.mean(abs(tx)**2))
    frame = {"txIQ": tx, "config": {"fs": FS, "fc": FC, "payloadRms": 1.}}
    return receiver, orbit, frame


def install_small_window(monkeypatch, receiver, orbit):
    def window(launch, length, tle_orbits):
        arrival = launch
        for _ in range(5):
            position, _ = orbit.state(arrival)
            arrival = launch + np.linalg.norm(position - receiver) / C
        return arrival - 256 / FS, length + 513
    monkeypatch.setattr(channel, "receive_window", window)
    monkeypatch.setattr(simulation, "receive_window", window)


@pytest.mark.parametrize("profile", ["baseline", "open_los", "los_multipath", "nlos"])
def test_configuration_round_trip(profile):
    config = channel.ChannelConfig(profile=profile)
    config.validate()
    assert channel.ChannelConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    assert channel.ChannelConfig.from_dict({"scenario": profile}).profile == profile


@pytest.mark.parametrize("changes", [
    {"profile": "bad"}, {"environment": "bad"}, {"reference_range_m": 0},
    {"reference_range_m": np.nan}, {"reference_snr_db": np.inf}, {"reference_snr_db": 1e6},
    {"delay_spread_s": 0}, {"local_doppler_hz": -1}, {"shadow_correlation_s": 0},
    {"shadow_grid_s": -1}, {"extra_loss_db": -1}, {"seed": 1.5}, {"seed": True},
    {"sos_terms": 0}, {"noise_model": "measured"}, {"noise_model": "link_budget"},
    {"noise_figure_db": -1}, {"antenna_temperature_k": 0}, {"eirp_dbw": np.nan},
    {"profile": "baseline", "noise_model": "link_budget", "eirp_dbw": 10.},
])
def test_invalid_configuration(changes):
    with pytest.raises(ValueError):
        channel.ChannelConfig.from_dict(changes)


def test_unknown_or_conflicting_configuration():
    with pytest.raises(ValueError, match="Unknown"):
        channel.ChannelConfig.from_dict({"unrecognized": 4})
    with pytest.raises(ValueError, match="disagree"):
        channel.ChannelConfig.from_dict({"profile": "nlos", "scenario": "open_los"})


@pytest.mark.parametrize("alias,canonical", [("dense_urban", "denseurban"), ("suburban", "suburban_rural"), ("rural", "suburban_rural")])
def test_environment_aliases(alias, canonical):
    config = channel.ChannelConfig.from_dict({"environment": alias})
    assert config.environment == canonical
    assert config.to_dict()["environment"] == canonical


@pytest.mark.parametrize("profile,spread,taps", [("los_multipath", 5e-9, 2), ("nlos", 100e-9, 3)])
def test_tdl_raw_delays_average_power_and_rms_spread(profile, spread, taps):
    config = channel.ChannelConfig(profile=profile)
    tdl = channel.tap_profile(config)
    assert len(tdl["delays_s"]) == taps
    assert sum(tdl["mean_powers"]) == pytest.approx(1.)
    assert tdl["rms_delay_spread_s"] == pytest.approx(spread, rel=2e-4)
    if profile == "los_multipath":
        assert tdl["delays_s"][1] == pytest.approx(14.8124 * spread)
        los, diffuse, _ = tdl["component_mean_powers"]
        assert 10 * np.log10(los / diffuse) == pytest.approx(10.224)
    else:
        np.testing.assert_allclose(tdl["delays_s"], np.array([0., 1.0811, 2.8416]) * spread)


@pytest.mark.parametrize("profile", ["los_multipath", "nlos"])
def test_fading_ensemble_power_and_rician_mean(profile):
    config = channel.ChannelConfig(profile=profile)
    realizations = np.array([channel.tap_coefficients(np.array([0.]), replace(config, seed=seed), 0.)[:, 0]
                             for seed in range(2400)])
    tdl = channel.tap_profile(config)
    np.testing.assert_allclose(np.mean(abs(realizations)**2, axis=0), tdl["mean_powers"], rtol=.07)
    if profile == "los_multipath":
        assert realizations[:, 0].mean().real == pytest.approx(np.sqrt(tdl["component_mean_powers"][0]), abs=.025)
        assert abs(realizations[:, 1].mean()) < .006
    else:
        assert np.max(abs(realizations.mean(axis=0))) < .05
    # Individual realizations retain their random gain; no per-frame normalization.
    assert np.std(np.sum(abs(realizations)**2, axis=1)) > .1


def test_fading_zero_doppler_frozen_and_nonzero_continuous():
    times = np.array([-3., 0., 100., 1000.])
    config = channel.ChannelConfig(profile="nlos")
    h = channel.tap_coefficients(times, config, 0.)
    np.testing.assert_array_equal(h, np.repeat(h[:, :1], len(times), axis=1))
    config = replace(config, local_doppler_hz=200.)
    query = np.array([.1, .100000001, .2, .3])
    h = channel.tap_coefficients(query, config, 0.)
    assert np.max(abs(h[:, 1] - h[:, 0])) < 1e-5
    assert np.max(abs(h[:, 2] - h[:, 0])) > .01
    order = np.array([3, 1, 0, 2])
    np.testing.assert_array_equal(channel.tap_coefficients(query[order], config, 0.), h[:, order])
    with ThreadPoolExecutor(2) as pool:
        pieces = list(pool.map(lambda t: channel.tap_coefficients(np.array([t]), config, 0.), query[::-1]))
    np.testing.assert_array_equal(np.concatenate(pieces, axis=1), h[:, ::-1])


def test_shadow_variance_correlation_continuity_and_query_order():
    config = channel.ChannelConfig(profile="nlos", shadow_correlation_s=10., shadow_grid_s=.2)
    query = np.array([0., .1, .2, 10., -.1])
    draws = np.array([channel.shadow_standard_normal(query, replace(config, seed=seed), 0.)
                      for seed in range(2200)])
    np.testing.assert_allclose(draws.mean(axis=0), 0., atol=.06)
    np.testing.assert_allclose(draws.std(axis=0), 1., atol=.06)
    assert np.corrcoef(draws[:, 0], draws[:, 3])[0, 1] == pytest.approx(np.exp(-1), abs=.06)
    assert np.corrcoef(draws[:, 0], draws[:, 2])[0, 1] == pytest.approx(np.exp(-.02), abs=.01)
    target = channel.shadow_standard_normal(query, config, 0.)
    np.testing.assert_array_equal(channel.shadow_standard_normal(query[::-1], config, 0.), target[::-1])
    for i, time in enumerate(query):
        assert channel.shadow_standard_normal(np.array([time]), config, 0.)[0] == target[i]
    edge = channel.shadow_standard_normal(np.array([.2 - 1e-9, .2, .2 + 1e-9]), config, 0.)
    assert np.max(abs(np.diff(edge))) < 1e-7


def test_fading_and_shadow_match_in_separate_process():
    code = """import json
import numpy as np
from ntn_channel import ChannelConfig, tap_coefficients, shadow_standard_normal
c = ChannelConfig(profile='nlos', local_doppler_hz=200.)
t = np.array([100., -.1, 0., .2])
h = tap_coefficients(t, c, 0.)
print(json.dumps([h.real.tolist(), h.imag.tolist(), shadow_standard_normal(t, c, 0.).tolist()]))
"""
    result = json.loads(subprocess.check_output([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parent, text=True))
    times = np.array([100., -.1, 0., .2])
    config = channel.ChannelConfig(profile="nlos", local_doppler_hz=200.)
    coefficients = channel.tap_coefficients(times, config, 0.)
    assert result == [coefficients.real.tolist(), coefficients.imag.tolist(), channel.shadow_standard_normal(times, config, 0.).tolist()]


def test_s_band_nearest_elevation_clutter_and_edge_flag():
    config = channel.ChannelConfig(profile="nlos", environment="suburban_rural")
    sigma, clutter, elevation, clamped = channel.shadow_parameters(np.array([0., 10., 16., 30., 90., 95.]), config)
    np.testing.assert_array_equal(elevation, [10., 10., 20., 30., 90., 90.])
    np.testing.assert_allclose(sigma, [8.93, 8.93, 9.08, 8.78, 11.52, 11.52])
    np.testing.assert_allclose(clutter, [19.52, 19.52, 18.17, 18.42, 16.3, 16.3])
    np.testing.assert_array_equal(clamped, [True, False, False, False, False, True])
    sigma, clutter, _, _ = channel.shadow_parameters(np.array([10., 45., 90.]), replace(config, profile="open_los"))
    np.testing.assert_array_equal(sigma, 0.)
    np.testing.assert_array_equal(clutter, 0.)


def test_reference_noise_and_absolute_link_budget():
    reference = channel.noise_parameters(channel.ChannelConfig(), 2.)
    assert reference["noise_power"] == pytest.approx(.004)
    config = channel.ChannelConfig(noise_model="link_budget", eirp_dbw=30., receive_gain_dbi=5.,
                                   noise_figure_db=3., antenna_temperature_k=180.)
    config.validate()
    actual = channel.noise_parameters(config, 2.)
    temperature = 180 + 290 * (10**.3 - 1)
    physical_noise = channel.BOLTZMANN * temperature * FS
    reference_fspl = 20 * np.log10(4 * np.pi * 1e6 * FC / C)
    expected_snr = 30 + 5 - reference_fspl - 10 * np.log10(physical_noise)
    assert actual["thermal_noise_power_w"] == pytest.approx(physical_noise)
    assert actual["effective_reference_snr_db"] == pytest.approx(expected_snr)
    assert actual["noise_power"] == pytest.approx(4 * 10**(-expected_snr / 10))


def test_baseline_is_bit_exact(monkeypatch):
    receiver, orbit, frame = scene(velocity=100.)
    install_small_window(monkeypatch, receiver, orbit)
    args = (3, 0., frame, orbit, receiver, [orbit], 1e6)
    original, original_time = simulation.generate(*args)
    actual, time, diagnostics = channel.generate_ntn(*args, channel.ChannelConfig(profile="baseline"), 0.)
    np.testing.assert_array_equal(actual, original)
    assert time == original_time
    assert diagnostics["baseline_bit_exact"]


def test_baseline_nondefault_snr_is_identified_correctly(monkeypatch):
    receiver, orbit, frame = scene()
    install_small_window(monkeypatch, receiver, orbit)
    args = (3, 0., frame, orbit, receiver, [orbit], 1e6)
    config = channel.ChannelConfig(profile="baseline", reference_snr_db=20., seed=SEED + 99)
    actual, _, diagnostics = channel.generate_ntn(*args, config, 0.)
    original, _ = simulation.generate(*args, snr_db=20.)
    np.testing.assert_array_equal(actual, original)
    assert diagnostics["legacy_generator_bit_exact"]
    assert not diagnostics["baseline_bit_exact"]


def test_extra_loss_reduces_signal_without_changing_noise(monkeypatch):
    receiver, orbit, frame = scene()
    install_small_window(monkeypatch, receiver, orbit)
    args = (4, 0., frame, orbit, receiver, [orbit], 1e6)
    config = channel.ChannelConfig()
    clear, time, a = channel.generate_ntn(*args, config, 0.)
    lossy, lossy_time, b = channel.generate_ntn(*args, replace(config, extra_loss_db=20.), 0.)
    assert lossy_time == time
    assert a["noise_power"] == b["noise_power"]
    assert a["measured_noise_power"] == b["measured_noise_power"]
    assert b["measured_signal_power"] / a["measured_signal_power"] == pytest.approx(.01)
    assert a["ensemble_snr_db"] - b["ensemble_snr_db"] == pytest.approx(20.)
    np.testing.assert_array_equal(clear[:150], lossy[:150])
    assert a["elevation_deg"] == pytest.approx(90., abs=1e-5)
    assert a["measured_snr_db"] == pytest.approx(30., abs=.5)
    json.dumps(a, allow_nan=False)


def test_negative_shadow_gain_is_preserved_and_noise_is_seed_independent(monkeypatch):
    receiver, orbit, frame = scene()
    install_small_window(monkeypatch, receiver, orbit)
    monkeypatch.setattr(channel, "shadow_standard_normal", lambda times, cfg, ref: np.full(len(times), -1.))
    config = channel.ChannelConfig(profile="los_multipath")
    args = (4, 0., frame, orbit, receiver, [orbit], 1e6)
    _, _, first = channel.generate_ntn(*args, config, 0.)
    _, _, other = channel.generate_ntn(*args, replace(config, seed=SEED + 1), 0.)
    assert first["shadow_db"] == -4.
    assert first["ensemble_snr_db"] == pytest.approx(34.)
    assert first["measured_noise_power"] == other["measured_noise_power"]
    assert first["measured_signal_power"] != other["measured_signal_power"]


def test_generate_link_budget_power_and_cn0(monkeypatch):
    receiver, orbit, frame = scene()
    install_small_window(monkeypatch, receiver, orbit)
    config = channel.ChannelConfig(noise_model="link_budget", eirp_dbw=30., receive_gain_dbi=4., extra_loss_db=3.)
    _, _, diag = channel.generate_ntn(4, 0., frame, orbit, receiver, [orbit], 1e6, config, 0.)
    assert diag["received_ensemble_power_dbw"] == pytest.approx(30 + 4 - diag["fspl_db"] - 3)
    assert diag["cn0_dbhz"] == pytest.approx(diag["ensemble_snr_db"] + 10 * np.log10(FS))
    assert diag["ensemble_snr_db"] == pytest.approx(diag["received_ensemble_power_dbw"] - diag["thermal_noise_power_dbw"])
    json.dumps(diag, allow_nan=False)


def test_distance_loss_obeys_inverse_square_with_fixed_noise(monkeypatch):
    results = []
    for distance in (1e6, 2e6):
        receiver, orbit, frame = scene(distance)
        install_small_window(monkeypatch, receiver, orbit)
        _, _, diag = channel.generate_ntn(8, 0., frame, orbit, receiver, [orbit], distance,
                                          channel.ChannelConfig(), 0.)
        results.append(diag)
    assert results[0]["noise_power"] == results[1]["noise_power"]
    assert results[0]["ensemble_snr_db"] - results[1]["ensemble_snr_db"] == pytest.approx(20 * np.log10(2))
    assert results[1]["measured_signal_power"] / results[0]["measured_signal_power"] == pytest.approx(.25, rel=1e-5)


@pytest.mark.parametrize("carrier_hz", [FC, 4e9])
def test_tdl_delays_and_carrier_phase_applied_once(monkeypatch, carrier_hz):
    receiver, orbit, frame = scene(velocity=2000.)
    install_small_window(monkeypatch, receiver, orbit)
    frame["config"]["fc"] = carrier_hz
    config = channel.ChannelConfig(profile="nlos", delay_spread_s=1e-7, reference_snr_db=20.,
                                   carrier_hz=carrier_hz)
    monkeypatch.setattr(channel, "shadow_standard_normal", lambda times, cfg, ref: np.zeros(len(times)))
    monkeypatch.setattr(channel, "shadow_parameters", lambda elevations, cfg: (np.zeros(len(elevations)), np.zeros(len(elevations)), np.full(len(elevations), 90.), np.zeros(len(elevations), dtype=bool)))
    deterministic_taps = np.array([.6 + .1j, .2 - .3j, -.1 + .2j])
    monkeypatch.setattr(channel, "tap_coefficients", lambda times, cfg, ref: np.repeat(deterministic_taps[:, None], len(times), axis=1))
    iq, t0, diag = channel.generate_ntn(9, 0., frame, orbit, receiver, [orbit], 1e6, config, 0.)
    times = t0 + np.arange(len(iq)) / FS
    p, _ = orbit.state(times)
    ranges = np.linalg.norm(p - receiver, axis=1)
    relative = (times - ranges / C) * FS
    expected_signal = np.zeros(len(iq), dtype=complex)
    for weight, delay in zip(deterministic_taps, diag["tap_delays_s"]):
        delayed = relative - delay * FS
        keep = (delayed >= -96) & (delayed < len(frame["txIQ"]) + 96)
        expected_signal[keep] += weight * sample(frame["txIQ"], delayed[keep]) * np.exp(-2j * np.pi * carrier_hz * delay)
    expected_signal *= (1e6 / ranges) * np.exp(-2j * np.pi * carrier_hz / C * (ranges - 1e6))
    rng = np.random.default_rng(SEED + 9)
    noise = (np.sqrt(.01 / 2) * (rng.standard_normal(len(iq)) + 1j * rng.standard_normal(len(iq)))).astype(np.complex64)
    expected = noise + expected_signal.astype(np.complex64)
    np.testing.assert_allclose(iq, expected, rtol=2e-6, atol=2e-6)
    assert len(iq) == len(frame["txIQ"]) + 513 + int(np.ceil(max(diag["tap_delays_s"]) * FS))


def test_generate_uses_original_receive_window_and_is_order_independent():
    receiver, orbit, frame = scene()
    config = channel.ChannelConfig(profile="los_multipath", local_doppler_hz=200.)
    first = channel.generate_ntn(11, 0., frame, orbit, receiver, [orbit], 1e6, config, 0.)
    channel.generate_ntn(12, .2, frame, orbit, receiver, [orbit], 1e6, config, 0.)
    repeated = channel.generate_ntn(11, 0., frame, orbit, receiver, [orbit], 1e6, config, 0.)
    np.testing.assert_array_equal(first[0], repeated[0])
    assert first[1:] == repeated[1:]
    assert np.isfinite(first[0]).all()
    assert first[2]["shadow_db"] != 0
    json.dumps(first[2], allow_nan=False)


def test_generation_rejects_wrong_carrier(monkeypatch):
    receiver, orbit, frame = scene()
    install_small_window(monkeypatch, receiver, orbit)
    frame["config"]["fc"] = 20e9
    with pytest.raises(ValueError, match="fc"):
        channel.generate_ntn(0, 0., frame, orbit, receiver, [orbit], 1e6, channel.ChannelConfig(), 0.)
