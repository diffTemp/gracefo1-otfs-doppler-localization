"""Fractional physical delay from the public embedded OTFS DD pilot.

The receiver supplies an unequalized, coarsely synchronized payload. Neither
business symbols nor a transmitted payload template are inputs. The estimator
projects a small delay/Doppler guard neighbourhood and profiles a complex gain.
It estimates an effective single-path delay; it does not identify a hidden LOS
path in arbitrary NLOS channels. Absolute timestamps are restored by the caller.
"""
import numpy as np
from scipy.optimize import least_squares

TIMING_SIGMA_FLOOR_SAMPLES = .05
INTERPOLATION_HALF_WIDTH = 96
CORE_DELAY_RADIUS = 4
CORE_DOPPLER_RADIUS = 2
LOCAL_QUALITY_THRESHOLD = .70
SECONDARY_PEAK_MAX_RATIO = .55
SECONDARY_EXCLUSION_SAMPLES = 2.5


def pilot_delay(payload, config, initial_doppler_hz=None, *, geometric_delay_drift=False):
    """Return physical residual delay in samples relative to payload extraction.

    Positive delay means a later arrival. The current modulator maps DD row l
    to useful time row (-l) mod n, so reading DD index displacement directly
    with a positive sign would be incorrect. ``reference_sample`` is the public
    pilot pulse centre averaged across symbols, before the fitted delay.

    Frequency is fitted as a nuisance in this timing measurement. Its Fisher
    covariance with timing is diagnostic and is not the covariance with a
    separately computed frequency estimator.

    ``geometric_delay_drift`` couples the within-frame residual delay slope to
    total residual carrier frequency: d(delay_samples)/du = -fs/fc * frequency.
    Use this only for the project's geometric channel without independent CFO.
    """
    n, m, cp = (int(config[key]) for key in ('n', 'm', 'cp'))
    fs = float(config['fs'])
    carrier_hz = float(config['fc']) if geometric_delay_drift else None
    if geometric_delay_drift and (not np.isfinite(carrier_hz) or carrier_hz <= 0):
        raise ValueError('Geometric delay drift requires a positive carrier frequency')
    pilot_k = int(config['pilotK'])-1
    row = (1-int(config['pilotL'])) % n
    delay_guard, doppler_guard = int(config['lGuard']), int(config['kGuard'])
    if (n < 16 or m < 8 or cp < 0 or not np.isfinite(fs) or fs <= 0
            or not 0 <= pilot_k < m or delay_guard < 6 or doppler_guard < 3):
        raise ValueError('Unsupported DD pilot configuration')
    data = np.asarray(payload, dtype=np.complex128)
    if data.ndim != 1 or len(data) != m*(n+cp) or not np.isfinite(data).all():
        raise ValueError('DD ranging requires one finite, complete unequalized payload')
    if initial_doppler_hz is None:
        from receiver import pilot_frequency
        initial_doppler_hz = pilot_frequency(data, config)[0]
    initial_doppler_hz = float(initial_doppler_hz)
    if not np.isfinite(initial_doppler_hz):
        raise ValueError('Nonfinite initial Doppler')
    guard_radius = min(delay_guard//2, 12)
    guard_offsets = np.arange(-guard_radius, guard_radius+1)
    # Avoid wrapping into another CP or symbol; this model uses interior pulses.
    if row-guard_radius-INTERPOLATION_HALF_WIDTH < 0 or row+guard_radius+INTERPOLATION_HALF_WIDTH >= n:
        raise ValueError('DD pilot must lie away from symbol/CP boundaries')
    guard_rows = row+guard_offsets
    symbols = np.arange(m)
    reference = float(cp+row+(m-1)*(n+cp)/2)
    guard_sample_times = (cp+guard_rows[:, None]+symbols[None, :]*(n+cp)-reference)/fs
    received = data.reshape(m, n+cp)[:, cp+guard_rows].T
    rotated = received*np.exp(-2j*np.pi*initial_doppler_hz*guard_sample_times)
    # Only inner protected Doppler bins enter the guard patch and core timing fit.
    # Unknown data outside the guard is not inserted into the pilot model.
    guard_doppler_radius = min(doppler_guard//2, 3)
    guard_bins = (pilot_k+np.arange(-guard_doppler_radius, guard_doppler_radius+1)) % m
    guard_observed = np.fft.ifft(rotated, axis=1)[:, guard_bins]
    guard_energy = float(np.vdot(guard_observed, guard_observed).real)
    if guard_energy <= np.finfo(float).tiny:
        raise ValueError('No DD pilot energy for ranging')
    # Fit on the local pilot-support core window (±4 delay rows, ±1 Doppler bin)
    # to avoid diluting SNR across empty guard bins or resolved delayed taps,
    # then audit the full guard for strong secondary multipath peaks.
    core_radius = min(guard_radius, CORE_DELAY_RADIUS)
    core_doppler_radius = min(guard_doppler_radius, CORE_DOPPLER_RADIUS)
    row_slice = slice(guard_radius-core_radius, guard_radius+core_radius+1)
    bin_slice = slice(guard_doppler_radius-core_doppler_radius, guard_doppler_radius+core_doppler_radius+1)
    offsets = guard_offsets[row_slice]
    rows = guard_rows[row_slice]
    sample_times = guard_sample_times[row_slice]
    bins = guard_bins[bin_slice]
    observed = guard_observed[row_slice, bin_slice]
    energy = float(np.vdot(observed, observed).real)
    if energy <= np.finfo(float).tiny:
        raise ValueError('No DD pilot energy for ranging')
    tone = np.exp(-2j*np.pi*pilot_k*symbols/m)
    bin_hz = fs/(m*(n+cp))

    def _build_pattern(x, use_offsets, use_times, use_bins):
        frequency = initial_doppler_hz+x[1]*bin_hz
        slope = -fs/carrier_hz*frequency if geometric_delay_drift else 0.
        distance = use_offsets[:, None]-x[0]-slope*use_times
        # The public interpolation kernel; its normalization is absorbed by
        # the profiled gain. This uses no payload-dependent reference samples.
        pulse = np.sinc(distance)*(.5+.5*np.cos(np.pi*distance/(INTERPOLATION_HALF_WIDTH+1)))
        wave = pulse*tone[None, :]*np.exp(2j*np.pi*(x[1]*bin_hz)*use_times)
        return np.fft.ifft(wave, axis=1)[:, use_bins]

    def pattern(x):
        return _build_pattern(x, offsets, sample_times, bins)

    def fitted(x):
        template = pattern(x)
        gain = np.vdot(template, observed)/np.vdot(template, template).real
        return gain*template, template, gain

    scale = np.sqrt(energy/observed.size)

    def residual(x):
        error = (fitted(x)[0]-observed)/scale
        return np.r_[error.real.ravel(), error.imag.ravel()]

    bounds = ([-2., -.45], [2., .45])
    central_power = np.sum(abs(observed)**2, axis=1)
    coarse = float(np.clip(offsets[np.argmax(central_power)], -1.8, 1.8))
    result = least_squares(residual, [coarse, 0.], bounds=bounds,
        diff_step=1e-4, x_scale=[1., .1], max_nfev=60,
        ftol=1e-10, xtol=1e-10, gtol=1e-10)
    predicted, template, gain = fitted(result.x)
    quality = float(abs(np.vdot(template, observed))/np.sqrt(
        np.vdot(template, template).real*energy))

    # Full-guard secondary-peak multipath check: reject strong resolved echoes.
    guard_template = _build_pattern(result.x, guard_offsets, guard_sample_times, guard_bins)
    guard_denom = float(np.vdot(guard_template, guard_template).real)
    guard_gain = np.vdot(guard_template, guard_observed)/max(guard_denom, np.finfo(float).tiny)
    full_guard_quality = float(abs(np.vdot(guard_template, guard_observed))/np.sqrt(
        max(guard_denom*guard_energy, np.finfo(float).tiny)))
    guard_predicted = guard_gain*guard_template
    guard_residual = guard_observed-guard_predicted
    main_peak = float(np.max(np.abs(guard_predicted)))
    outer_mask = np.abs(guard_offsets-result.x[0]) > SECONDARY_EXCLUSION_SAMPLES
    secondary_peak = float(np.max(np.abs(guard_residual[outer_mask, :]))) if np.any(outer_mask) else 0.0
    secondary_peak_ratio = secondary_peak/max(main_peak, np.finfo(float).tiny)

    if (not result.success or abs(result.x[0]) > 1.98
            or abs(result.x[1]) > .445 or quality < LOCAL_QUALITY_THRESHOLD
            or secondary_peak_ratio >= SECONDARY_PEAK_MAX_RATIO):
        raise ValueError('DD pilot delay fit failed quality or search-bound check')

    def stack(z):
        return np.r_[z.real.ravel(), z.imag.ravel()]

    step = 1e-3
    derivatives = [gain*(pattern(result.x+delta)-pattern(result.x-delta))/(2*step)
                   for delta in (np.array([step, 0.]), np.array([0., step]))]
    gain_columns = np.column_stack((stack(template), stack(1j*template)))
    parameter_columns = np.column_stack([stack(value) for value in derivatives])
    projected = parameter_columns-gain_columns@np.linalg.lstsq(gain_columns, parameter_columns, rcond=None)[0]
    fisher = projected.T@projected
    eigenvalues = np.linalg.eigvalsh(fisher)
    if eigenvalues[0] <= 0 or not np.isfinite(eigenvalues).all():
        raise ValueError('Degenerate DD pilot timing information')
    difference = predicted-observed
    sigma2 = float(np.vdot(difference, difference).real/max(2*observed.size-4, 1))
    covariance = sigma2*np.linalg.inv(fisher)
    variance = max(float(covariance[0, 0]), TIMING_SIGMA_FLOOR_SAMPLES**2)
    return dict(delay_samples=float(result.x[0]), variance_samples2=variance,
        reference_sample=reference, quality=quality,
        local_quality=quality, full_guard_quality=full_guard_quality,
        secondary_peak_ratio=float(secondary_peak_ratio),
        fitted_doppler_hz=float(initial_doppler_hz+result.x[1]*bin_hz),
        nuisance_frequency_variance_hz2=float(covariance[1, 1]*bin_hz**2),
        nuisance_delay_frequency_covariance_sample_hz=float(covariance[0, 1]*bin_hz),
        fit_noise_per_real_component=sigma2, fit_nfev=int(result.nfev),
        delay_search_bound_samples=2., delay_rows=int(len(rows)), doppler_bins=int(len(bins)),
        guard_delay_rows=int(len(guard_rows)), guard_doppler_bins=int(len(guard_bins)),
        timing_sigma_floor_samples=TIMING_SIGMA_FLOOR_SAMPLES,
        geometric_delay_drift=bool(geometric_delay_drift),
        delay_slope_samples_per_second=float(-fs/carrier_hz*(initial_doppler_hz+result.x[1]*bin_hz)) if geometric_delay_drift else 0.,
        model='public_DD_pilot_core_window_profiled_complex_gain_fractional_delay_nuisance_Doppler',
        multipath_interpretation='effective_single_path_delay; guard_secondary_peak_rejected; no guaranteed LOS identification')


def pilot_burst_joint(burst_payloads, config, frame_step_samples, *, geometric_delay_drift=True):
    """Intra-burst coherent joint delay-Doppler MLE over K consecutive OTFS frames (< T_c).

    Parameters
    ----------
    burst_payloads : ndarray, shape (K, m*(n+cp))
        K consecutive CPF-timewarped unequalized payloads in a quasi-static burst.
    config : dict
        Public OTFS waveform configuration.
    frame_step_samples : int
        Transmitted sample spacing between consecutive frames in the burst (public protocol).
    geometric_delay_drift : bool
        When True (default), models the exact physical delay-Doppler coupling
        d(delay_samples)/du = -(fs / fc) * residual_hz across the burst frames.

    Returns a dict with coherent Doppler, fractional delay (when quality & multipath gates pass),
    and the statistically consistent 2x2 joint Fisher covariance matrix for downstream FGO.
    """
    from scipy.optimize import minimize_scalar

    n, m, cp = (int(config[key]) for key in ('n', 'm', 'cp'))
    fs = float(config['fs'])
    carrier_hz = float(config['fc']) if geometric_delay_drift else None
    if geometric_delay_drift and (not np.isfinite(carrier_hz) or carrier_hz <= 0):
        raise ValueError('Geometric delay drift requires a positive carrier frequency')
    pilot_k = int(config['pilotK']) - 1
    row = (1 - int(config['pilotL'])) % n
    delay_guard, doppler_guard = int(config['lGuard']), int(config['kGuard'])
    data = np.asarray(burst_payloads, dtype=np.complex128)
    if data.ndim != 2 or data.shape[0] < 1 or data.shape[1] != m * (n + cp) or not np.isfinite(data).all():
        raise ValueError('Burst joint estimator requires shape (K, m*(n+cp)) finite payloads')
    k_frames = int(data.shape[0])
    frame_dt_s = float(frame_step_samples) / fs
    frame_offsets_s = (np.arange(k_frames, dtype=float) - 0.5 * (k_frames - 1)) * frame_dt_s

    guard_radius = min(delay_guard // 2, 12)
    guard_offsets = np.arange(-guard_radius, guard_radius + 1)
    if row - guard_radius - INTERPOLATION_HALF_WIDTH < 0 or row + guard_radius + INTERPOLATION_HALF_WIDTH >= n:
        raise ValueError('DD pilot must lie away from symbol/CP boundaries')
    guard_rows = row + guard_offsets
    symbols = np.arange(m)
    reference = float(cp + row + (m - 1) * (n + cp) / 2)
    guard_sample_times = (cp + guard_rows[:, None] + symbols[None, :] * (n + cp) - reference) / fs

    # Extract pilot guard time-domain samples: shape (K, n_guard_rows, m)
    received = data.reshape(k_frames, m, n + cp)[:, :, cp + guard_rows].transpose(0, 2, 1)

    # Step 1: Non-coherent coarse fractional Doppler over the K frames across central +/-2 delay rows.
    freq_radius = int(config['lGuard']) // 2
    freq_rows = (row + np.arange(-freq_radius, freq_radius + 1)) % n
    freq_samples = data.reshape(k_frames, m, n + cp)[:, :, cp + freq_rows].transpose(0, 2, 1)
    guard_k = int(config['kGuard'])
    k_offsets = np.arange(-guard_k, guard_k + 1)
    spec_nc = np.mean(np.abs(np.fft.ifft(freq_samples, axis=2)) ** 2, axis=0)
    c_lo = max(0, freq_radius - 2)
    c_hi = min(len(freq_rows), freq_radius + 3)
    k_search = np.arange(-(guard_k - 1), guard_k)
    c_band_spec = np.max(spec_nc[c_lo:c_hi, :][:, (pilot_k + k_search) % m], axis=0)
    peak_off = int(k_search[np.argmax(c_band_spec)])
    leak_bins = (pilot_k + k_offsets[k_offsets != 0]) % m
    phase_sym = -2j * np.pi * np.arange(m) / m
    bin_hz = fs / (m * (n + cp))

    def _nc_leakage(shift):
        rot = freq_samples * np.exp(phase_sym * shift)[None, None, :]
        res = np.fft.ifft(rot, axis=2)[:, :, leak_bins]
        return float(np.vdot(res, res).real)

    center_shift = -peak_off
    opt_nc = minimize_scalar(_nc_leakage, bounds=(center_shift - 0.8, center_shift + 0.8),
                             method='bounded', options={'xatol': 1e-6})
    coarse_shift = float(opt_nc.x)
    coarse_hz = coarse_shift * bin_hz

    # Step 2: Intra-burst coherent Doppler refinement using inter-frame carrier phase continuity
    # summed across central +/-2 delay rows (robust to fractional/drifting integer-sample offset).
    burst_dur_s = max(k_frames * frame_dt_s, 1.0 / bin_hz)
    half_span_hz = min(0.6 * bin_hz, max(220.0, 2.5 / burst_dur_s))
    n_grid = max(25, int(np.ceil(2.0 * half_span_hz * 4.0 * burst_dur_s)))
    f_grid = coarse_hz + np.linspace(-half_span_hz, half_span_hz, n_grid)

    c_rows_abs = freq_rows[c_lo:c_hi]
    band_samples = freq_samples[:, c_lo:c_hi, :]  # (K, n_c, m)
    band_times = (frame_offsets_s[:, None, None]
                  + ((cp + c_rows_abs[:, None] + symbols[None, :] * (n + cp) - reference) / fs)[None, :, :])
    tone_conj = np.exp(2j * np.pi * pilot_k * symbols / m)

    def _coh_peak_power(f_hz):
        derot = band_samples * np.exp(-2j * np.pi * f_hz * band_times)
        coh_sym = np.mean(derot, axis=0)  # (n_c, m)
        vals = (coh_sym @ tone_conj) / m
        return float(np.vdot(vals, vals).real)

    if k_frames > 1:
        grid_p = np.array([_coh_peak_power(f) for f in f_grid])
        best_idx = int(np.argmax(grid_p))
        f_lo = f_grid[max(0, best_idx - 1)]
        f_hi = f_grid[min(len(f_grid) - 1, best_idx + 1)]
        opt_coh = minimize_scalar(lambda f: -_coh_peak_power(f), bounds=(f_lo, f_hi),
                                  method='bounded', options={'xatol': 1e-4})
        coh_hz = float(opt_coh.x) if opt_coh.success else float(f_grid[best_idx])
    else:
        coh_hz = coarse_hz

    # Compute coherent pilot guard SNR & standalone Doppler variance after coherent frame stacking
    full_t = frame_offsets_s[:, None, None] + ((cp + freq_rows[:, None] + symbols[None, :] * (n + cp) - reference) / fs)[None, :, :]
    stacked_freq = np.mean(freq_samples * np.exp(-2j * np.pi * coh_hz * full_t), axis=0)
    coh_spec = np.fft.ifft(stacked_freq, axis=1)
    guard_noise_e = float(np.vdot(coh_spec[:, leak_bins], coh_spec[:, leak_bins]).real)
    noise_per_bin = guard_noise_e / max(len(freq_rows) * len(leak_bins) - 0.5, 1.0)
    c_pows = np.abs(coh_spec[c_lo:c_hi, pilot_k]) ** 2
    pair_pows = 0.5 * (c_pows[:-1] + c_pows[1:]) if len(c_pows) >= 2 else c_pows
    pilot_power = float(max(np.max(c_pows), np.max(pair_pows)))
    ratio = pilot_power / max(noise_per_bin, 1e-30)
    if not opt_nc.success or ratio < 10.0 or abs(coh_hz / bin_hz) >= guard_k - 0.5:
        raise ValueError('Burst DD pilot missing or outside capture range')

    # Standalone coherent frequency Fisher variance from guard leakage derivative wrt frequency
    eps_f = 0.5
    def _coh_guard_vec(f_hz):
        st_f = np.mean(freq_samples * np.exp(-2j * np.pi * f_hz * full_t), axis=0)
        return np.fft.ifft(st_f, axis=1)[:, leak_bins]
    df_spec = (_coh_guard_vec(coh_hz + eps_f) - _coh_guard_vec(coh_hz - eps_f)) / (2.0 * eps_f)
    info_f = 2.0 * float(np.vdot(df_spec, df_spec).real)
    var_hz2 = max(noise_per_bin / max(info_f, 1e-30), 1e-4)

    out = dict(
        pilot=True,
        joint=False,
        residual_hz=float(coh_hz),
        variance_hz2=float(var_hz2),
        pilot_row=int(row),
        pilot_snr_db=float(10.0 * np.log10(ratio)),
        burst_k=k_frames,
        reference_sample=reference,
    )

    # Step 3: Coherent Joint Delay + Fine Doppler MLE on K x 9 x 5 tensor (single quasi-static gain g,
    # with exact inter-frame physical delay-Doppler coupling when geometric_delay_drift=True).
    guard_doppler_radius = min(doppler_guard // 2, 3)
    guard_bins = (pilot_k + np.arange(-guard_doppler_radius, guard_doppler_radius + 1)) % m
    rot_times = frame_offsets_s[:, None, None] + guard_sample_times[None, :, :]
    rotated_k = received * np.exp(-2j * np.pi * coh_hz * rot_times)
    guard_obs_k = np.fft.ifft(rotated_k, axis=2)[:, :, guard_bins]  # (K, n_guard, n_bins)
    guard_obs_mean = np.mean(guard_obs_k, axis=0)
    guard_energy = float(np.vdot(guard_obs_mean, guard_obs_mean).real)
    if guard_energy <= np.finfo(float).tiny:
        return out

    core_radius = min(guard_radius, CORE_DELAY_RADIUS)
    core_doppler_radius = min(guard_doppler_radius, CORE_DOPPLER_RADIUS)
    row_slice = slice(guard_radius - core_radius, guard_radius + core_radius + 1)
    bin_slice = slice(guard_doppler_radius - core_doppler_radius, guard_doppler_radius + core_doppler_radius + 1)
    offsets = guard_offsets[row_slice]
    sample_times = guard_sample_times[row_slice]
    bins = guard_bins[bin_slice]
    obs_core_k = guard_obs_k[:, row_slice, bin_slice]  # (K, 9, 5)
    obs_core_mean = np.mean(obs_core_k, axis=0)
    energy_mean = float(np.vdot(obs_core_mean, obs_core_mean).real)
    energy_k = float(np.vdot(obs_core_k, obs_core_k).real)
    if energy_mean <= np.finfo(float).tiny or energy_k <= np.finfo(float).tiny:
        return out

    tone = np.exp(-2j * np.pi * pilot_k * symbols / m)
    df_scale_hz = max(1.0 / burst_dur_s, 10.0)

    def _burst_pattern_grid(x, use_offsets, use_times, use_bins):
        df_hz = x[1] * df_scale_hz
        total_hz = coh_hz + df_hz
        slope = (-fs / carrier_hz * total_hz) if geometric_delay_drift else 0.0
        t_all = frame_offsets_s[:, None, None] + use_times[None, :, :]
        distance = use_offsets[None, :, None] - (x[0] + slope * t_all)
        pulse = np.sinc(distance) * (0.5 + 0.5 * np.cos(np.pi * distance / (INTERPOLATION_HALF_WIDTH + 1)))
        wave = pulse * tone[None, None, :] * np.exp(2j * np.pi * df_hz * t_all)
        return np.fft.ifft(wave, axis=2)[:, :, use_bins]

    def _burst_pattern(x):
        return _burst_pattern_grid(x, offsets, sample_times, bins)

    def _fitted(x):
        tpl = _burst_pattern(x)
        gain = np.vdot(tpl, obs_core_k) / np.vdot(tpl, tpl).real
        return gain * tpl, tpl, gain

    scale = np.sqrt(energy_k / obs_core_k.size)
    def _res(x):
        err = (_fitted(x)[0] - obs_core_k) / scale
        return np.r_[err.real.ravel(), err.imag.ravel()]

    central_power = np.sum(np.abs(obs_core_mean) ** 2, axis=1)
    coarse_d = float(np.clip(offsets[np.argmax(central_power)], -2.2, 2.2))
    df_bound = min(0.45 * bin_hz / df_scale_hz, 1.5)
    result = least_squares(_res, [coarse_d, 0.0], bounds=([-2.5, -df_bound], [2.5, df_bound]),
                           diff_step=1e-4, x_scale=[1.0, 0.2], max_nfev=60,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    predicted_k, tpl_k, gain = _fitted(result.x)

    # Drift-free coherent quality & 25x7 secondary multipath check:
    # subtracting the moving-delay template before coherent frame averaging suppresses AWGN by 1/K
    # without smearing LOS delay drift, while keeping quasi-static multipath at full coherent strength.
    df_fit_hz = float(result.x[1] * df_scale_hz)
    align_phase = np.exp(-2j * np.pi * df_fit_hz * frame_offsets_s)
    res_core_mean = np.mean((obs_core_k - predicted_k) * align_phase[:, None, None], axis=0)
    sig_e_frame = float(np.vdot(predicted_k, predicted_k).real) / k_frames
    res_e_coh = float(np.vdot(res_core_mean, res_core_mean).real)
    quality = float(np.sqrt(sig_e_frame / max(sig_e_frame + res_e_coh, np.finfo(float).tiny)))

    tpl_guard_k = _burst_pattern_grid(result.x, guard_offsets, guard_sample_times, guard_bins)
    g_denom = float(np.vdot(tpl_guard_k, tpl_guard_k).real)
    g_gain = np.vdot(tpl_guard_k, guard_obs_k) / max(g_denom, np.finfo(float).tiny)
    guard_pred_k = g_gain * tpl_guard_k
    guard_res_mean = np.mean((guard_obs_k - guard_pred_k) * align_phase[:, None, None], axis=0)
    main_peak = float(np.max(np.abs(guard_pred_k[k_frames // 2])))
    outer_mask = np.abs(guard_offsets - result.x[0]) > SECONDARY_EXCLUSION_SAMPLES
    sec_peak = float(np.max(np.abs(guard_res_mean[outer_mask, :]))) if np.any(outer_mask) else 0.0
    sec_ratio = sec_peak / max(main_peak, np.finfo(float).tiny)

    if (not result.success or abs(result.x[0]) > 2.45
            or abs(result.x[1]) > df_bound * 0.99 or quality < LOCAL_QUALITY_THRESHOLD
            or sec_ratio >= SECONDARY_PEAK_MAX_RATIO):
        out["reason"] = "Burst DD pilot delay fit failed quality or search-bound check"
        return out

    def _stack(z):
        return np.r_[z.real.ravel(), z.imag.ravel()]

    step = 1e-3
    derivs = [gain * (_burst_pattern(result.x + d) - _burst_pattern(result.x - d)) / (2.0 * step)
              for d in (np.array([step, 0.0]), np.array([0.0, step]))]
    gain_cols = np.column_stack((_stack(tpl_k), _stack(1j * tpl_k)))
    param_cols = np.column_stack([_stack(v) for v in derivs])
    proj = param_cols - gain_cols @ np.linalg.lstsq(gain_cols, param_cols, rcond=None)[0]
    fisher = proj.T @ proj
    eigs = np.linalg.eigvalsh(fisher)
    if eigs[0] <= 0 or not np.isfinite(eigs).all():
        out["reason"] = "Degenerate burst DD pilot timing information"
        return out

    diff = predicted_k - obs_core_k
    sigma2 = float(np.vdot(diff, diff).real / max(2 * obs_core_k.size - 4, 1))
    cov = sigma2 * np.linalg.inv(fisher)
    var_delay = max(float(cov[0, 0]), (TIMING_SIGMA_FLOOR_SAMPLES ** 2) / k_frames)
    var_freq = max(float(cov[1, 1] * (df_scale_hz ** 2)), 1e-4)
    cov_df = float(cov[0, 1] * df_scale_hz)

    out.update(
        joint=True,
        residual_hz=float(coh_hz + df_fit_hz),
        variance_hz2=float(var_freq),
        delay_samples=float(result.x[0]),
        variance_samples2=float(var_delay),
        delay_frequency_covariance_sample_hz=cov_df,
        quality=float(quality),
        secondary_peak_ratio=float(sec_ratio),
    )
    return out
