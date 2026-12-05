"""DD-pilot ranging checks with unknown data and independently injected delays."""
import ast
import inspect

import numpy as np
import pytest

from dd_pilot_ranging import pilot_delay, TIMING_SIGMA_FLOOR_SAMPLES
from interpolation import sample
from waveform import modulate, frame


def random_payload(seed=77):
    config = dict(frame(120)['config'])
    n, m, cp = (int(config[k]) for k in ('n', 'm', 'cp'))
    rng = np.random.default_rng(seed)
    alphabet = np.array([-3., -1., 1., 3.])
    dd = (rng.choice(alphabet, (n, m))+1j*rng.choice(alphabet, (n, m)))/np.sqrt(10)
    lp, kp = int(config['pilotL'])-1, int(config['pilotK'])-1
    ls = (lp+np.arange(-int(config['lGuard']), int(config['lGuard'])+1)) % n
    ks = (kp+np.arange(-int(config['kGuard']), int(config['kGuard'])+1)) % m
    dd[np.ix_(ls, ks)] = 0
    dd[lp, kp] = np.sqrt(10**(config['boostDb']/10))
    return modulate(dd, cp), config


def injected(payload, config, fraction, frequency, gain=.7+.4j):
    indices = np.arange(len(payload))
    return gain*sample(payload, indices-fraction)*np.exp(2j*np.pi*frequency*indices/config['fs'])


@pytest.mark.parametrize('fraction,frequency', [(-.43, -3200.), (-.17, 1400.), (.23, -1500.), (.41, 2800.)])
def test_fractional_delay_with_unknown_qam_and_frequency(fraction, frequency):
    payload, config = random_payload()
    observation = injected(payload, config, fraction, frequency)
    result = pilot_delay(observation, config, frequency+2.)
    assert abs(result['delay_samples']-fraction) < .035
    # Data outside the finite guard leaks through fractional interpolation;
    # the nuisance Doppler is not claimed to be exact in this test.
    assert abs(result['fitted_doppler_hz']-frequency) < 3.
    assert result['quality'] > .95
    assert result['variance_samples2'] >= TIMING_SIGMA_FLOOR_SAMPLES**2


def test_noise_amplitude_and_new_unknown_data():
    errors = []
    for seed in range(10):
        payload, config = random_payload(seed)
        observed = injected(payload, config, .34, 1700., gain=.3-.4j)
        rng = np.random.default_rng(seed+100)
        power = np.mean(abs(observed)**2)
        observed += np.sqrt(power/10**3/2)*(rng.normal(size=len(payload))+1j*rng.normal(size=len(payload)))
        result = pilot_delay(observed, config, 1702.)
        errors.append(result['delay_samples']-.34)
    assert np.sqrt(np.mean(np.array(errors)**2)) < .04
    assert max(abs(np.array(errors))) < .08


def test_two_interpolations_do_not_reverse_delay():
    payload, config = random_payload(66)
    indices = np.arange(len(payload))
    observed = sample(sample(payload, indices-.37), indices+.14)
    result = pilot_delay(observed, config, 0.)
    assert abs(result['delay_samples']-.23) < .05


@pytest.mark.parametrize('frequency', [-4200., 3500.])
def test_geometric_residual_delay_drift(frequency):
    payload, config = random_payload(91)
    n, m, cp = (int(config[k]) for k in ('n', 'm', 'cp'))
    row = (1-int(config['pilotL'])) % n
    reference = cp+row+(m-1)*(n+cp)/2
    indices = np.arange(len(payload))
    time = (indices-reference)/config['fs']
    slope = -config['fs']/config['fc']*frequency
    # Explicit varying sample-coordinate delay is separate from estimator code.
    observed = sample(payload, indices-(.31+slope*time))*np.exp(2j*np.pi*frequency*time)
    result = pilot_delay(observed, config, frequency+2., geometric_delay_drift=True)
    assert abs(result['delay_samples']-.31) < .04
    assert abs(result['reference_sample']-reference) < 1e-10
    assert result['geometric_delay_drift'] is True


def test_weak_delayed_multipath_reports_effective_delay():
    payload, config = random_payload(84)
    observed = injected(payload, config, .25, 900.)
    observed += .04j*injected(payload, config, 8.25, 900.)
    result = pilot_delay(observed, config, 900.)
    assert abs(result['delay_samples']-.25) < .08
    assert 'effective_single_path' in result['multipath_interpretation']


def test_strong_resolved_multipath_is_not_accepted_as_single_los():
    payload, config = random_payload(89)
    observed = injected(payload, config, .25, 900.)+injected(payload, config, 5.25, 900.)
    with pytest.raises(ValueError, match='quality or search-bound'):
        pilot_delay(observed, config, 900.)


def test_tdl_d_like_delayed_tap_is_accepted_with_sub_tenth_sample_error():
    payload, config = random_payload(85)
    # Mimics TR 38.811 NTN-TDL-D tap 2 (+6.88 samples, -9.89 dB relative power)
    observed = injected(payload, config, .21, 900.)+0.32j*injected(payload, config, 7.09, 900.)
    result = pilot_delay(observed, config, 900.)
    assert abs(result['delay_samples']-.21) < .06
    assert result['quality'] >= .85
    assert result['secondary_peak_ratio'] < .55


def test_pure_noise_is_rejected_by_core_window_gate():
    _, config = random_payload(88)
    n, m, cp = (int(config[k]) for k in ('n', 'm', 'cp'))
    rng = np.random.default_rng(2026)
    noise = rng.normal(size=m*(n+cp))+1j*rng.normal(size=m*(n+cp))
    with pytest.raises(ValueError, match='quality or search-bound'):
        pilot_delay(noise, config, 0.)


def test_zero_signal_and_truncated_payload_fail():
    payload, config = random_payload()
    with pytest.raises(ValueError, match='No DD pilot energy'):
        pilot_delay(np.zeros_like(payload), config, 0.)
    with pytest.raises(ValueError, match='complete unequalized'):
        pilot_delay(payload[:-1], config, 0.)


def test_estimator_interface_has_no_oracle_or_sync_input():
    import dd_pilot_ranging
    source = inspect.getsource(dd_pilot_ranging)
    names = {node.id.lower() for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Name)}
    assert not names.intersection({'pod', 'truth', 'truth_llh', 'txiq', 'txdd', 'infobits', 'sync'})
    assert list(inspect.signature(pilot_delay).parameters) == [
        'payload', 'config', 'initial_doppler_hz', 'geometric_delay_drift']


def test_burst_coherent_joint_under_large_cfo_and_snr_gain():
    from dd_pilot_ranging import pilot_burst_joint

    payload, config = random_payload(123)
    fs = float(config['fs'])
    frame_step = int(frame(120)['meta']['numSamples'])
    k_frames = 4
    true_delay = 0.28
    true_freq = 1350.0  # >11 rad phase wrap between consecutive frames!
    n_p = len(payload)
    n, m, cp = (int(config[k]) for k in ('n', 'm', 'cp'))
    row = (1 - int(config['pilotL'])) % n
    ref = float(cp + row + (m - 1) * (n + cp) / 2)
    offsets_s = (np.arange(k_frames) - 0.5 * (k_frames - 1)) * (frame_step / fs)

    # Clean burst with huge inter-frame CFO
    idx = np.arange(n_p)
    shifted = sample(payload, idx - true_delay)
    burst = np.zeros((k_frames, n_p), dtype=np.complex128)
    for j in range(k_frames):
        t_j = offsets_s[j] + (idx - ref) / fs
        burst[j] = (0.6 - 0.5j) * shifted * np.exp(2j * np.pi * true_freq * t_j)

    res = pilot_burst_joint(burst, config, frame_step, geometric_delay_drift=False)
    assert res['joint'] is True
    assert abs(res['delay_samples'] - true_delay) < 0.03
    assert abs(res['residual_hz'] - true_freq) < 2.0
    # 2x2 joint covariance must be strictly positive definite
    det = res['variance_samples2'] * res['variance_hz2'] - res['delay_frequency_covariance_sample_hz'] ** 2
    assert det > 0.0

    # Coherent K=4 noise suppression vs K=1 at moderate SNR (~6 dB)
    rng = np.random.default_rng(999)
    sig_pow = float(np.mean(np.abs(burst) ** 2))
    noisy = burst + np.sqrt(sig_pow / 8.0) * (rng.normal(size=burst.shape) + 1j * rng.normal(size=burst.shape))
    res_k1 = pilot_burst_joint(noisy[:1], config, frame_step, geometric_delay_drift=False)
    res_k4 = pilot_burst_joint(noisy, config, frame_step, geometric_delay_drift=False)
    assert res_k1['joint'] is True and res_k4['joint'] is True
    assert res_k4['pilot_snr_db'] > res_k1['pilot_snr_db'] + 4.0
    assert res_k4['variance_hz2'] < res_k1['variance_hz2'] * 0.2

    # Threshold extension at ~3 dB payload SNR: K=1 fails while K=4 still locks cleanly
    rng_harsh = np.random.default_rng(1001)
    harsh = burst + np.sqrt(sig_pow / 4.0) * (rng_harsh.normal(size=burst.shape) + 1j * rng_harsh.normal(size=burst.shape))
    res_harsh_k1 = pilot_burst_joint(harsh[:1], config, frame_step, geometric_delay_drift=False)
    res_harsh_k4 = pilot_burst_joint(harsh, config, frame_step, geometric_delay_drift=False)
    assert res_harsh_k1['joint'] is False
    assert res_harsh_k4['joint'] is True
    assert abs(res_harsh_k4['delay_samples'] - true_delay) < 0.08
    assert abs(res_harsh_k4['residual_hz'] - true_freq) < 20.0


def test_burst_coherent_rejects_strong_equal_power_multipath():
    from dd_pilot_ranging import pilot_burst_joint

    payload, config = random_payload(124)
    fs = float(config['fs'])
    frame_step = int(frame(120)['meta']['numSamples'])
    k_frames = 4
    n_p = len(payload)
    idx = np.arange(n_p)
    mp = sample(payload, idx - 0.25) + sample(payload, idx - 5.25)
    burst = np.tile(mp, (k_frames, 1))
    res = pilot_burst_joint(burst, config, frame_step)
    assert res['joint'] is False
