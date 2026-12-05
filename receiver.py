"""Receiver consumes IQ, TLE and coarse station prior; never imports truth/POD."""
import hashlib
import numpy as np
from common import C, FC, FS, REF_LLH, point, geometry
from interpolation import sample
from waveform import receive, protocol
from scipy.optimize import minimize_scalar

def crop_energy(iq, t0):
    # Acquisition from received energy, not the simulated propagation delay.
    power=np.abs(iq.astype(np.complex128))**2
    n=256
    sums=np.r_[0.,np.cumsum(power)]
    smooth=(sums[n:]-sums[:-n])/n
    threshold=min(max(float(np.median(smooth))*20,float(smooth.max())*.08),float(smooth.max())*.25)
    found=np.flatnonzero(smooth>threshold)
    if not len(found):raise ValueError('Energy acquisition failed')
    lo=max(0,int(found[0])-4096);hi=min(len(iq),int(found[-1])+n+4096)
    return iq[lo:hi],t0+lo/FS

def pilot_frequency(payload, config):
    """Estimate fractional Doppler using the embedded DD pilot and its zero guard."""
    n, m, cp = (int(config[k]) for k in ('n', 'm', 'cp'))
    period = (n + cp) / config['fs']
    bin_hz = 1 / (m * period)
    pilot_k = int(config['pilotK']) - 1
    # For this modulator a delay row l maps to useful time sample (-l) modulo n.
    row = (1 - int(config['pilotL'])) % n
    # Interior delay rows share the pilot Doppler and have empty guard bins.
    # Joint fitting uses the guard on both axes after fractional-delay leakage.
    radius = int(config['lGuard']) // 2
    rows = (row + np.arange(-radius, radius + 1)) % n
    samples = payload.reshape(m, n + cp)[:, cp + rows].T
    guard = int(config['kGuard'])
    offsets = np.arange(-guard, guard + 1)
    spectrum = np.fft.ifft(samples)
    peak = int(offsets[np.argmax(abs(spectrum[radius, (pilot_k + offsets) % m]))])
    bins = (pilot_k + offsets[offsets != 0]) % m
    phase = -2j * np.pi * np.arange(m) / m

    def guard_spectrum(shift):
        return np.fft.ifft(samples * np.exp(phase * shift))[:, bins]

    def leakage(shift):
        residual = guard_spectrum(shift)
        return float(np.vdot(residual, residual).real)

    # Positive physical frequency moves a peak toward smaller DD column indices.
    center = -peak
    opt = minimize_scalar(leakage, bounds=(center - 0.8, center + 0.8),
                          method='bounded', options={'xatol': 1e-7})
    shift = float(opt.x)
    corrected = np.fft.ifft(samples * np.exp(phase * shift))
    noise = opt.fun / (len(rows) * len(bins) - 0.5)
    ratio = float(abs(corrected[radius, pilot_k])**2 / max(noise, 1e-30))
    if not opt.success or ratio < 10 or abs(shift) >= guard - 0.5:
        raise ValueError('DD pilot missing or outside capture range')
    derivative = (guard_spectrum(shift + 1e-4) - guard_spectrum(shift - 1e-4)) / 2e-4
    information = 2 * np.vdot(derivative, derivative).real
    variance = max(bin_hz**2 * noise / max(information, 1e-30), 1e-4)
    return shift * bin_hz, variance, row, 10 * np.log10(ratio)


def measure(iq,t0,orbit,frame,phase_reference_m):
    iq_hash=hashlib.sha256(iq.tobytes()).hexdigest()
    cropped,t0=crop_energy(iq,t0)
    t=t0+np.arange(len(cropped))/FS
    p,v=orbit.state(t);r,rate=geometry(p,v,point(*REF_LLH))
    carrier_hz = frame['config'].get('fc', FC)
    phase=-2*np.pi*carrier_hz/C*(r-phase_reference_m)
    rotated=cropped.astype(np.complex128)*np.exp(-1j*phase)
    u=t-r/C
    uniform=u[0]+np.arange(int(np.floor((u[-1]-u[0])*FS))+1)/FS
    receive_times=np.interp(uniform,u,t)
    pre=sample(rotated,(receive_times-t0)*FS)
    rx=receive(pre,protocol(frame))
    c,meta=frame['config'],frame['meta']
    n,cp,m = (int(c[k]) for k in ('n','cp','m'))
    begin = rx['startSampleZeroBased'] + int(meta['offsets']['payload'])
    # Use the synchronized payload BEFORE any training-based CFO rotation.
    residual, variance_pre, row, pilot_snr = pilot_frequency(pre[begin:begin+m*(n+cp)], c)
    center = begin + cp + row + (m-1)*(n+cp)/2
    measurement_time=float(np.interp(center,np.arange(len(pre)),receive_times))
    p,v=orbit.state(measurement_time);_,rr=geometry(p,v,point(*REF_LLH))
    scale=1-float(rr)/C
    predicted=-carrier_hz/C*float(rr)
    return dict(status='ok',time_s=measurement_time,residual_hz=residual,
                predicted_hz=predicted,time_scale=scale,pilot_residual_rx_hz=scale*residual,
                observed_hz=predicted+scale*residual,variance_hz2=variance_pre*scale**2,
                pilot_guard_snr_db=pilot_snr,estimator='DD_payload_pilot',
                sync_score=rx['syncScore'],training_snr_db=rx['trainingResidualSnrDb'],
                input_iq_sha256=iq_hash)
