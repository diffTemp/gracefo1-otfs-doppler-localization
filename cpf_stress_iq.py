"""CPF-only public-pilot acquisition, and a separate IQ truth generator."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve
from scipy.stats import chi2

from common import C,FC,FS,geometry
from cpf_stress_models import REF,atmosphere,look
from dd_pilot_ranging import pilot_delay, pilot_burst_joint
from interpolation import sample
from ntn_channel import ChannelConfig, _diffuse_fading, shadow_standard_normal
from receiver import pilot_frequency


# 3GPP TR 38.811 v15.3.0 tables 6.9.2-3/4, unquantized normalized component delays and powers.
PROFILES = {"C": ([0.,0.,14.8124],[-.394,-10.618,-23.373]),
            "D": ([0.,0.,.5596,7.3340],[-.284,-11.991,-9.887,-16.771])}
DELAY_SPREAD_S = 100e-9


def paths(t,truth):
    p,v = truth["pod"].state(t)
    r,rr = geometry(p,v,truth["station"])
    i,n = atmosphere(t,p,truth["station"],truth["basis"],*truth["ll"][:2])
    # First-order one-way differential clocks in the nominal receive-time convention.
    b = C*(truth["user"].spline(t)-truth["sat"].spline(t))
    return r+b+n+i, r+b+n-i, rr


def render(launch,wave,truth,profile,seed):
    tx = wave["txIQ"]
    r0 = paths(launch,truth)[0]
    arrival = launch+r0/C
    arrival = launch+paths(arrival,truth)[0]/C
    # Simulator uses a sparse signal inside the publicly scheduled capture window.
    t0 = launch
    first = int(np.floor((arrival-t0)*FS))-200
    count = len(tx)+600
    t = t0+(first+np.arange(count))/FS
    knots = np.linspace(t[0],t[-1],9)
    group,phase,_ = paths(knots,truth)
    # Quadratic interpolation retains acceleration across this 1.36 ms frame.
    rg = CubicSpline(knots,group)(t)
    rp = CubicSpline(knots,phase)(t)
    source = ((t-launch)-rg/C)*FS
    normalized,power_db = PROFILES[profile]
    power = 10**(np.array(power_db)/10)
    power /= sum(power)
    delays = np.array(normalized)*DELAY_SPREAD_S
    assert source[0]<-96 and source[-1]>len(tx)+96+max(delays)*FS
    cfg = ChannelConfig(profile="los_multipath",local_doppler_hz=25.,seed=seed)
    grid = np.unique(np.r_[np.arange(0,count,64),count-1])
    sig = np.zeros(count,complex)
    for j,d in enumerate(np.unique(delays)):
        indices = np.where(delays==d)[0]
        h = np.zeros(len(grid),complex)
        for k in indices:
            h += np.sqrt(power[k])*(1. if k==0 else _diffuse_fading(t[grid],cfg,truth["start"],int(k)))
        coeff = np.interp(t,t[grid],h)
        sig += coeff*np.exp(-2j*np.pi*FC*d)*sample(tx,source-d*FS)
    center = t[count//2]
    pos,vel = truth["pod"].state(center)
    ran = geometry(pos,vel,truth["station"])[0]
    shadow = 4*shadow_standard_normal(np.array([center]),cfg,truth["start"])[0]
    sig *= (1.e6/ran)*10**(-shadow/20)*np.exp(-2j*np.pi*FC/C*(rp-truth["phase_ref"]))
    payload0 = wave["meta"]["offsets"]["payload"]
    c = wave["config"]
    inside = (source>=payload0)&(source<payload0+c["m"]*(c["n"]+c["cp"]))
    snr_gain = 10*np.log10(np.mean(abs(sig[inside])**2)/c["payloadRms"]**2)
    p0 = paths(center,truth)[1]
    pm = paths(center-.1,truth)[1]
    pp = paths(center+.1,truth)[1]
    return first,sig.astype(np.complex64),snr_gain,-FC/C*(pp-2*p0+pm)/.01


def receive(iq,t0,launch,cpf,wave,elapsed):
    """Absolute receiver timestamps use a CPF search gate and a public sync sequence only."""
    c,m = wave["config"],wave["meta"]
    ref_range,ref_rate = geometry(*cpf.state(launch),REF)
    # Coarse site uncertainty plus an a priori 1 ppm relative clock allowance.
    half_s = (100000.+C*1.e-6*elapsed)/C
    lo = max(0,int((launch-t0+ref_range/C-half_s)*FS))
    hi = min(len(iq),int((launch-t0+ref_range/C+half_s)*FS)+m["numSamples"])
    segment = iq[lo:hi]
    if len(segment)<m["numSamples"]:
        raise ValueError("CPF acquisition window too short")
    tbase = t0+lo/FS
    ts = np.arange(len(segment))/FS
    # Remove predicted carrier for the sync correlation. Exact CPF timewarp follows on pilot rows.
    baseband = segment*np.exp(2j*np.pi*FC/C*ref_rate*ts)
    sync = wave["sync"]
    off = int(m["offsets"]["sync"])
    corr = fftconvolve(baseband,np.conj(sync[::-1]),mode="valid")
    possible = abs(corr[off:len(segment)-m["numSamples"]+off+1])**2
    best = int(np.argmax(possible))
    scale = np.median(possible)/np.log(2.)
    if possible[best] <= max(scale,1e-30)*np.log(len(possible)/1.e-4):
        raise ValueError("public sync below search threshold")
    sync_t = tbase+(best+off)/FS
    rs = geometry(*cpf.state(sync_t),REF)[0]
    sync_u = sync_t-rs/C
    n,ns,cp = (int(c[k]) for k in ("n","m","cp"))
    row = (1-int(c["pilotL"]))%n
    radius = max(int(c["lGuard"])//2,12)
    rows = np.arange(row-radius,row+radius+1)
    indices = (np.arange(ns)[:,None]*(n+cp)+cp+rows).ravel()
    up = sync_u+(m["offsets"]["payload"]-off+indices)/FS
    def inverse(u):
        tt = u+rs/C
        for _ in range(2):
            rr = geometry(*cpf.state(tt),REF)[0]
            tt = u+rr/C
        return tt
    tt = inverse(up)
    # Interpolate the raw narrowband signal then derotate its carrier at the physical sample time.
    vals = sample(segment,(tt-tbase)*FS)
    r = geometry(*cpf.state(tt),REF)[0]
    vals *= np.exp(2j*np.pi*FC/C*(r-rs))
    payload = np.zeros(ns*(n+cp),complex)
    payload[indices] = vals
    residual,var,pilotrow,snr = pilot_frequency(payload,c)
    center = cp+pilotrow+(ns-1)*(n+cp)/2
    def receive_time(index):
        return float(inverse(sync_u+(m["offsets"]["payload"]-off+index)/FS))
    tf = receive_time(center)
    _,rate = geometry(*cpf.state(tf),REF)
    scale = 1-rate/C
    out = dict(pilot=True,joint=False,time_s=tf,sync_time_s=sync_t,observed_hz=-FC/C*rate+scale*residual,
               variance_hz2=var*scale**2,pilot_snr_db=snr)
    try:
        delay = pilot_delay(payload,c,residual,geometric_delay_drift=False)
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
        return dict(out,reason=str(exc))
    anchor = delay["reference_sample"]
    tr = receive_time(anchor+delay["delay_samples"])
    scale_m = C/(FS*scale)
    return dict(out,joint=True,range_time_s=tr,pseudorange_m=C*((tr-launch)-(m["offsets"]["payload"]+anchor)/FS),
                variance_m2=delay["variance_samples2"]*scale_m**2,
                range_quality=delay["quality"],
                range_secondary_ratio=delay.get("secondary_peak_ratio",0.0),
                range_doppler_cov_m_hz=delay["nuisance_delay_frequency_covariance_sample_hz"]*scale_m*scale)


def render_burst(launch, wave, truth, profile, seed, k_frames=4):
    """Render K consecutive OTFS frames in one physically continuous quasi-static burst (< T_c)."""
    if k_frames <= 1:
        return render(launch, wave, truth, profile, seed)
    tx_single = wave["txIQ"]
    tx = np.tile(tx_single, int(k_frames))
    r0 = paths(launch, truth)[0]
    arrival = launch + r0 / C
    arrival = launch + paths(arrival, truth)[0] / C
    t0 = launch
    first = int(np.floor((arrival - t0) * FS)) - 200
    count = len(tx) + 600
    t = t0 + (first + np.arange(count)) / FS
    knots = np.linspace(t[0], t[-1], max(9, 2 * int(k_frames) + 3))
    group, phase, _ = paths(knots, truth)
    rg = CubicSpline(knots, group)(t)
    rp = CubicSpline(knots, phase)(t)
    source = ((t - launch) - rg / C) * FS
    normalized, power_db = PROFILES[profile]
    power = 10 ** (np.array(power_db) / 10)
    power /= sum(power)
    delays = np.array(normalized) * DELAY_SPREAD_S
    assert source[0] < -96 and source[-1] > len(tx) + 96 + max(delays) * FS
    cfg = ChannelConfig(profile="los_multipath", local_doppler_hz=25., seed=seed)
    grid = np.unique(np.r_[np.arange(0, count, 64), count - 1])
    sig = np.zeros(count, complex)
    for d in np.unique(delays):
        indices = np.where(delays == d)[0]
        h = np.zeros(len(grid), complex)
        for k in indices:
            h += np.sqrt(power[k]) * (1. if k == 0 else _diffuse_fading(t[grid], cfg, truth["start"], int(k)))
        coeff = np.interp(t, t[grid], h)
        sig += coeff * np.exp(-2j * np.pi * FC * d) * sample(tx, source - d * FS)
    center = t[count // 2]
    pos, vel = truth["pod"].state(center)
    ran = geometry(pos, vel, truth["station"])[0]
    shadow = 4 * shadow_standard_normal(np.array([center]), cfg, truth["start"])[0]
    sig *= (1.e6 / ran) * 10 ** (-shadow / 20) * np.exp(-2j * np.pi * FC / C * (rp - truth["phase_ref"]))
    payload0 = wave["meta"]["offsets"]["payload"]
    c = wave["config"]
    inside = (source >= payload0) & (source < payload0 + c["m"] * (c["n"] + c["cp"]))
    snr_gain = 10 * np.log10(np.mean(abs(sig[inside]) ** 2) / c["payloadRms"] ** 2)
    p0 = paths(center, truth)[1]
    pm = paths(center - .1, truth)[1]
    pp = paths(center + .1, truth)[1]
    return first, sig.astype(np.complex64), snr_gain, -FC / C * (pp - 2 * p0 + pm) / .01


def receive_burst(iq, t0, launch, cpf, wave, elapsed, k_frames=4):
    """Non-coherent K-frame sync acquisition + intra-burst coherent DD pilot joint estimation."""
    if k_frames <= 1:
        return receive(iq, t0, launch, cpf, wave, elapsed)
    k_frames = int(k_frames)
    c, m = wave["config"], wave["meta"]
    frame_len = int(m["numSamples"])
    ref_range, ref_rate = geometry(*cpf.state(launch), REF)
    step_rx_nom = frame_len * (1.0 + ref_rate / C)
    burst_len = int(np.ceil((k_frames - 1) * max(step_rx_nom, frame_len) + frame_len)) + 32
    half_s = (100000. + C * 1.e-6 * elapsed) / C
    lo = max(0, int((launch - t0 + ref_range / C - half_s) * FS))
    hi = min(len(iq), int((launch - t0 + ref_range / C + half_s) * FS) + burst_len)
    segment = iq[lo:hi]
    if len(segment) < burst_len:
        raise ValueError("CPF burst acquisition window too short")
    tbase = t0 + lo / FS
    ts = np.arange(len(segment)) / FS
    baseband = segment * np.exp(2j * np.pi * FC / C * ref_rate * ts)
    sync = wave["sync"]
    off = int(m["offsets"]["sync"])
    corr = fftconvolve(baseband, np.conj(sync[::-1]), mode="valid")
    power_single = np.abs(corr) ** 2
    # Sum matched-filter power across CPF time-dilated burst offsets (+ small clock-drift hypotheses).
    drift_hyps = (-1.2e-6, 0.0, 1.2e-6) if k_frames >= 4 else (0.0,)
    best_peak = -1.0
    best = 0
    best_scale = 1e-30
    best_npos = 1
    med_chi2 = float(chi2.ppf(0.5, df=2 * k_frames))
    for dh in drift_hyps:
        step_h = frame_len * (1.0 + ref_rate / C + dh)
        max_shift = int(round((k_frames - 1) * step_h))
        n_pos = min(len(power_single) - off - max_shift,
                    len(segment) - int(np.ceil((k_frames - 1) * step_h + frame_len)) + 1)
        if n_pos <= 0:
            continue
        possible = np.zeros(n_pos, dtype=float)
        for j in range(k_frames):
            start_idx = off + int(round(j * step_h))
            possible += power_single[start_idx:start_idx + n_pos]
        idx_h = int(np.argmax(possible))
        val_h = float(possible[idx_h])
        if val_h > best_peak:
            best_peak = val_h
            best = idx_h
            best_scale = max(float(np.median(possible)) / med_chi2, 1e-30)
            best_npos = n_pos
    if best_peak < 0.0:
        raise ValueError("CPF burst acquisition window too short")
    # Exact chi2(2K) CFAR threshold calibrated to false-alarm probability 1e-4 across hypotheses.
    thresh_chi2 = float(chi2.isf(1.e-4 / max(len(drift_hyps) * best_npos, 1), df=2 * k_frames))
    if best_peak <= best_scale * thresh_chi2:
        raise ValueError("public burst sync below search threshold")

    sync_t = tbase + (best + off) / FS
    rs = geometry(*cpf.state(sync_t), REF)[0]
    sync_u = sync_t - rs / C
    n, ns, cp = (int(c[k]) for k in ("n", "m", "cp"))
    row = (1 - int(c["pilotL"])) % n
    radius = max(int(c["lGuard"]) // 2, 12)
    rows = np.arange(row - radius, row + radius + 1)
    indices_1 = (np.arange(ns)[:, None] * (n + cp) + cp + rows).ravel()

    def inverse(u):
        tt = u + rs / C
        for _ in range(2):
            rr = geometry(*cpf.state(tt), REF)[0]
            tt = u + rr / C
        return tt

    burst_payloads = np.zeros((k_frames, ns * (n + cp)), dtype=np.complex128)
    for j in range(k_frames):
        up_j = sync_u + (j * frame_len + m["offsets"]["payload"] - off + indices_1) / FS
        tt_j = inverse(up_j)
        vals_j = sample(segment, (tt_j - tbase) * FS)
        r_j = geometry(*cpf.state(tt_j), REF)[0]
        vals_j *= np.exp(2j * np.pi * FC / C * (r_j - rs))
        burst_payloads[j, indices_1] = vals_j

    res = pilot_burst_joint(burst_payloads, c, frame_len, geometric_delay_drift=True)
    # Burst center timestamp lies at midpoint of the K consecutive frames.
    mid_offset = 0.5 * (k_frames - 1) * frame_len
    center_sample = mid_offset + res["reference_sample"]
    def receive_time(index):
        return float(inverse(sync_u + (m["offsets"]["payload"] - off + index) / FS))
    tf = receive_time(center_sample)
    _, rate = geometry(*cpf.state(tf), REF)
    scale = 1 - rate / C
    out = dict(
        pilot=True,
        joint=False,
        burst_k=k_frames,
        time_s=tf,
        sync_time_s=sync_t,
        observed_hz=-FC / C * rate + scale * res["residual_hz"],
        variance_hz2=res["variance_hz2"] * scale ** 2,
        pilot_snr_db=res["pilot_snr_db"],
    )
    if not res["joint"]:
        return dict(out, reason=res.get("reason", "burst delay fit failed"))
    tr = receive_time(center_sample + res["delay_samples"])
    scale_m = C / (FS * scale)
    return dict(
        out,
        joint=True,
        range_time_s=tr,
        pseudorange_m=C * ((tr - launch) - (m["offsets"]["payload"] + center_sample) / FS),
        variance_m2=res["variance_samples2"] * scale_m ** 2,
        range_quality=res["quality"],
        range_secondary_ratio=res["secondary_peak_ratio"],
        range_doppler_cov_m_hz=res["delay_frequency_covariance_sample_hz"] * scale_m * scale,
    )
