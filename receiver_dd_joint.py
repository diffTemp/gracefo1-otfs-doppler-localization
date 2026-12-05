"""Public DD-pilot ranging and Doppler with coarse-sync absolute time anchoring.

The legacy sync-ranging receiver remains an independent control. This receiver
uses the public sync only for integer acquisition; all fractional ranging comes
from the embedded payload pilot. The UTC launch schedule is known externally.
"""
import hashlib

import numpy as np

from common import C, FC, FS, REF_LLH, point, geometry
from dd_pilot_ranging import pilot_delay
from interpolation import sample
from receiver import crop_energy, pilot_frequency
from waveform import receive, protocol


RANGE_ESTIMATOR = 'dd_pilot_fractional_LS'


def measure_joint(iq, t0, orbit, frame, phase_reference_m, launch_s):
    """Use raw, unequalized pilot samples for fractional arrival measurement.

Frequency processing is deliberately identical to the frozen Doppler receiver.
The pilot delay fit may profile a nuisance frequency, which never replaces or
gets added to the separately recorded DD frequency observable.
"""
    iq_hash = hashlib.sha256(iq.tobytes()).hexdigest()
    cropped, t0 = crop_energy(iq, t0)
    t = t0+np.arange(len(cropped))/FS
    p, v = orbit.state(t)
    r, _ = geometry(p, v, point(*REF_LLH))
    carrier_hz = frame['config'].get('fc', FC)
    phase = -2*np.pi*carrier_hz/C*(r-phase_reference_m)
    rotated = cropped.astype(np.complex128)*np.exp(-1j*phase)
    u = t-r/C
    uniform = u[0]+np.arange(int(np.floor((u[-1]-u[0])*FS))+1)/FS
    receive_times = np.interp(uniform, u, t)
    pre = sample(rotated, (receive_times-t0)*FS)
    acquired = receive(pre, protocol(frame))
    config, meta = frame['config'], frame['meta']
    n, cp, m = (int(config[key]) for key in ('n', 'cp', 'm'))
    begin = acquired['startSampleZeroBased']+int(meta['offsets']['payload'])
    payload = pre[begin:begin+m*(n+cp)]
    residual, variance_pre, row, pilot_snr = pilot_frequency(payload, config)
    center = begin+cp+row+(m-1)*(n+cp)/2
    measurement_time = float(np.interp(center, np.arange(len(pre)), receive_times))
    p, v = orbit.state(measurement_time)
    _, rr = geometry(p, v, point(*REF_LLH))
    scale = 1-float(rr)/C
    predicted = -carrier_hz/C*float(rr)
    observation = dict(status='ok', time_s=measurement_time, residual_hz=residual,
        predicted_hz=predicted, time_scale=scale, pilot_residual_rx_hz=scale*residual,
        observed_hz=predicted+scale*residual, variance_hz2=variance_pre*scale**2,
        pilot_guard_snr_db=pilot_snr, estimator='DD_payload_pilot',
        sync_score=acquired['syncScore'], training_snr_db=acquired['trainingResidualSnrDb'],
        input_iq_sha256=iq_hash, range_source='dd_pilot', range_estimator=RANGE_ESTIMATOR)
    try:
        # The current link generator has geometric carrier Doppler and no
        # independent oscillator offset. Fit its associated envelope drift.
        timing = pilot_delay(payload, config, initial_doppler_hz=residual,
                             geometric_delay_drift=True)
        reference_sample = float(timing['reference_sample'])
        fitted_center = begin+reference_sample+float(timing['delay_samples'])
        if not 0 <= fitted_center <= len(pre)-1:
            raise ValueError('DD pilot arrival is outside the acquired sample window')
        arrival_time = float(np.interp(fitted_center, np.arange(len(pre)), receive_times))
        transmit_offset = (int(meta['offsets']['payload'])+reference_sample)/FS
        delay_s = float((arrival_time-launch_s)-transmit_offset)
        if not np.isfinite(delay_s) or delay_s <= 0:
            raise ValueError('Nonpositive or nonfinite DD measured propagation delay')
        rp, rv = orbit.state(arrival_time)
        predicted_range, reference_rate = geometry(rp, rv, point(*REF_LLH))
        range_scale = 1-float(reference_rate)/C
        if not np.isfinite(range_scale) or range_scale <= 0:
            raise ValueError('Invalid inverse timewarp scale')
        variance_samples2 = float(timing['variance_samples2'])
        if not np.isfinite(variance_samples2) or variance_samples2 <= 0:
            raise ValueError('Invalid DD arrival variance')
        pseudorange = C*delay_s
        observation.update(timing_status='ok', range_time_s=arrival_time,
            range_transmit_offset_s=transmit_offset, range_launch_s=float(launch_s),
            delay_s=delay_s, pseudorange_m=pseudorange,
            variance_m2=variance_samples2*(C/(FS*range_scale))**2,
            range_predicted_m=float(predicted_range),
            range_residual_m=pseudorange-float(predicted_range), range_time_scale=range_scale,
            range_pilot_quality=float(timing['quality']),
            range_fractional_pilot_samples=float(timing['delay_samples']),
            pilot_reference_sample=reference_sample, variance_samples2=variance_samples2,
            range_fitted_pre_sample=float(fitted_center),
            range_coarse_frame_pre_sample=int(acquired['startSampleZeroBased']),
            range_frequency_covariance_assumption=(
                'diagonal approximation; delay and Doppler share the DD pilot; '
                'cross-covariance is not used or assumed proven zero'),
            dd_timing_diagnostics=timing)
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        # Never substitute a sync fit or a predicted satellite range on failure.
        observation.update(timing_status='timing_failed', timing_message=str(exc))
    return observation
