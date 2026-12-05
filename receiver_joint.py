"""IQ-only delay and DD-pilot Doppler observations with TLE precompensation.

Only public sync samples and the known UTC transmit schedule are used for
ranging. Satellite states in this module are the supplied receiver prior.
"""
import hashlib

import numpy as np
from scipy.optimize import least_squares

from common import C, FC, FS, REF_LLH, point, geometry
from interpolation import sample
from receiver import crop_energy, pilot_frequency
from waveform import receive, protocol


# A predeclared 1/20-sample standard-deviation floor guards interpolation and
# absolute-UTC floating-point errors; it is independent of the orbit/reference.
TIMING_SIGMA_FLOOR_SAMPLES = .05
# The generator and receiver each use a 96-sample interpolation half-width.
# A 256-sample interior margin covers their combined support and fractional lag.
SYNC_EDGE_MARGIN = 256


def sync_timing(pre, sync, integer_start, fs, coarse_frequency_hz):
    """Fit fractional sync arrival, complex gain and linear phase on known data.

    ``integer_start`` comes from waveform acquisition. The template is fitted
    to fixed received samples, so resampling never changes the observed noise.
    Edge samples are excluded because adjacent unknown fields leak through the
    finite interpolation kernels. The frequency fit here is a delay-estimation
    nuisance; it never replaces the DD-pilot Doppler measurement.
    """
    sync = np.asarray(sync, dtype=np.complex128)
    interior = np.arange(SYNC_EDGE_MARGIN, len(sync)-SYNC_EDGE_MARGIN)
    if len(interior) < 128:
        raise ValueError('Known sync is too short for fractional arrival fitting')
    positions = integer_start + interior
    if positions[0] < 0 or positions[-1] >= len(pre):
        raise ValueError('Sync timing fit is outside acquired receive buffer')
    reference = (len(sync)-1)/2
    relative_time = (interior-reference)/fs
    observed = np.asarray(pre)[positions] * np.exp(-2j*np.pi*coarse_frequency_hz*relative_time)
    energy = float(np.vdot(observed, observed).real)
    if energy <= 0:
        raise ValueError('No sync energy for ranging')

    def template(parameters):
        delay, frequency_khz = parameters
        return sample(sync, interior-delay) * np.exp(2j*np.pi*1000*frequency_khz*relative_time)

    def fitted(parameters):
        pattern = template(parameters)
        gain = np.vdot(pattern, observed)/np.vdot(pattern, pattern).real
        return gain*pattern, pattern, gain

    def residual(parameters):
        difference = fitted(parameters)[0]-observed
        # Fixed scaling keeps the numerical stopping criteria amplitude-neutral.
        difference = difference/np.sqrt(energy/len(interior))
        return np.r_[difference.real, difference.imag]

    result = least_squares(residual, [0., 0.], bounds=([-1.2, -5.], [1.2, 5.]),
                           diff_step=1e-4, x_scale=[1., 1.], max_nfev=80,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    fitted_signal, pattern, gain = fitted(result.x)
    difference = fitted_signal-observed
    quality = float(abs(np.vdot(pattern, observed))/np.sqrt(
        np.vdot(pattern, pattern).real*energy))
    if not result.success or abs(result.x[0]) > 1.19 or abs(result.x[1]) > 4.99 or quality < .8:
        raise ValueError('Fractional sync timing fit failed quality or search-bound check')

    # Real Gaussian Fisher information, profiling Re(gain), Im(gain), and CFO.
    step = np.array([1e-3, 0.])
    d_delay = gain*(template(result.x+step)-template(result.x-step))/(2*step[0])
    d_frequency = 2j*np.pi*relative_time*fitted_signal
    def real_stack(z):
        return np.r_[z.real, z.imag]
    nuisance = np.column_stack([real_stack(pattern), real_stack(1j*pattern),
                               real_stack(d_frequency)])
    column = real_stack(d_delay)
    remaining = column-nuisance@np.linalg.lstsq(nuisance, column, rcond=None)[0]
    information = float(remaining@remaining)
    sigma2 = float(np.vdot(difference, difference).real/(2*len(interior)-4))
    if information <= 0 or not np.isfinite(information):
        raise ValueError('Degenerate sync delay information')
    variance = max(sigma2/information, TIMING_SIGMA_FLOOR_SAMPLES**2)
    return dict(fractional_samples=float(result.x[0]), variance_samples2=variance,
                sync_reference_sample=reference, sync_fit_quality=quality,
                sync_fit_residual_frequency_hz=float(result.x[1]*1000),
                sync_fit_noise_per_real_component=sigma2, sync_fit_nfev=int(result.nfev))


def measure_joint(iq, t0, orbit, frame, phase_reference_m, launch_s):
    """Return original DD frequency plus measured absolute delay/pseudorange.

    Range and frequency have distinct measurement times (sync versus payload).
    Timing failure leaves an otherwise valid Doppler result intact.
    """
    iq_hash = hashlib.sha256(iq.tobytes()).hexdigest()
    cropped, t0 = crop_energy(iq, t0)
    t = t0+np.arange(len(cropped))/FS
    p, v = orbit.state(t)
    r, rate = geometry(p, v, point(*REF_LLH))
    carrier_hz = frame['config'].get('fc', FC)
    phase = -2*np.pi*carrier_hz/C*(r-phase_reference_m)
    rotated = cropped.astype(np.complex128)*np.exp(-1j*phase)
    u = t-r/C
    uniform = u[0]+np.arange(int(np.floor((u[-1]-u[0])*FS))+1)/FS
    receive_times = np.interp(uniform, u, t)
    pre = sample(rotated, (receive_times-t0)*FS)
    rx = receive(pre, protocol(frame))
    c, meta = frame['config'], frame['meta']
    n, cp, m = (int(c[key]) for key in ('n', 'cp', 'm'))
    begin = rx['startSampleZeroBased']+int(meta['offsets']['payload'])
    residual, variance_pre, row, pilot_snr = pilot_frequency(pre[begin:begin+m*(n+cp)], c)
    center = begin+cp+row+(m-1)*(n+cp)/2
    measurement_time = float(np.interp(center, np.arange(len(pre)), receive_times))
    p, v = orbit.state(measurement_time)
    _, rr = geometry(p, v, point(*REF_LLH))
    scale = 1-float(rr)/C
    predicted = -carrier_hz/C*float(rr)
    observation = dict(status='ok', time_s=measurement_time, residual_hz=residual,
                       predicted_hz=predicted, time_scale=scale,
                       pilot_residual_rx_hz=scale*residual,
                       observed_hz=predicted+scale*residual,
                       variance_hz2=variance_pre*scale**2,
                       pilot_guard_snr_db=pilot_snr, estimator='DD_payload_pilot',
                       sync_score=rx['syncScore'], training_snr_db=rx['trainingResidualSnrDb'],
                       input_iq_sha256=iq_hash)
    try:
        sync_start = rx['startSampleZeroBased']+int(meta['offsets']['sync'])
        timing = sync_timing(pre, frame['sync'], sync_start, FS, rx['cfoHz'])
        fitted_center = sync_start+timing['fractional_samples']+timing['sync_reference_sample']
        arrival_time = float(np.interp(fitted_center, np.arange(len(pre)), receive_times))
        transmit_offset = (int(meta['offsets']['sync'])+timing['sync_reference_sample'])/FS
        delay_s = float((arrival_time-launch_s)-transmit_offset)
        if not np.isfinite(delay_s) or delay_s <= 0:
            raise ValueError('Nonpositive or nonfinite measured propagation delay')
        rp, rv = orbit.state(arrival_time)
        predicted_range, reference_rate = geometry(rp, rv, point(*REF_LLH))
        range_scale = 1-float(reference_rate)/C
        if range_scale <= 0:
            raise ValueError('Invalid inverse timewarp scale')
        pseudorange = C*delay_s
        observation.update(timing_status='ok', range_time_s=arrival_time,
                           range_transmit_offset_s=transmit_offset,
                           range_launch_s=float(launch_s), delay_s=delay_s,
                           pseudorange_m=pseudorange,
                           variance_m2=timing['variance_samples2']*(C/(FS*range_scale))**2,
                           range_predicted_m=float(predicted_range),
                           range_residual_m=pseudorange-float(predicted_range),
                           range_time_scale=range_scale,
                           range_estimator='known_sync_fractional_complex_LS',
                           range_sync_quality=timing['sync_fit_quality'],
                           range_fractional_sync_samples=timing['fractional_samples'],
                           range_variance_floor_samples=TIMING_SIGMA_FLOOR_SAMPLES,
                           range_frequency_covariance_assumption='diagonal approximation; disjoint sync/DD samples share acquisition and timewarp',
                           **timing)
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        observation.update(timing_status='timing_failed', timing_message=str(exc))
    return observation
