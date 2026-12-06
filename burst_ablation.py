"""Physical-layer equal-energy and equal-duration ablation helpers for K-frame OTFS bursts.

All receiver-side operations strictly consume only public CPF ephemeris and received IQ;
ground-truth POD/clock splines are used solely inside signal rendering and post-hoc error evaluation.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve
from scipy.stats import chi2

from common import C, FC, FS, geometry
from cpf_stress_iq import PROFILES, DELAY_SPREAD_S, paths
from cpf_stress_models import REF
from dd_pilot_ranging import pilot_delay, pilot_burst_joint
from interpolation import sample
from ntn_channel import ChannelConfig, _diffuse_fading, shadow_standard_normal
from receiver import pilot_frequency


def render_slot_bank(launch, wave, truth, profile, seed, total_slots=8):
    """Pre-render per-slot received IQ over one shared continuous physical channel realization.

    Because the time-varying multipath channel is linear and each slot's transmitted waveform
    has disjoint support inside the burst, summing any subset of slots reproduces the exact
    physical channel realization (identical orbit spline, diffuse fading, and shadowing)
    without inter-slot sync cross-talk in independent split-receiver ablations.
    """
    tx_single = wave["txIQ"]
    frame_len = int(len(tx_single))
    total_slots = int(total_slots)
    total_tx_len = total_slots * frame_len

    r0 = paths(launch, truth)[0]
    arrival = launch + r0 / C
    arrival = launch + paths(arrival, truth)[0] / C
    t0 = launch
    first = int(np.floor((arrival - t0) * FS)) - 200
    count = total_tx_len + 600
    t = t0 + (first + np.arange(count)) / FS

    knots = np.linspace(t[0], t[-1], max(9, 2 * total_slots + 3))
    group, phase, _ = paths(knots, truth)
    rg = CubicSpline(knots, group)(t)
    rp = CubicSpline(knots, phase)(t)
    source = ((t - launch) - rg / C) * FS

    normalized, power_db = PROFILES[profile]
    power = 10.0 ** (np.array(power_db) / 10.0)
    power /= np.sum(power)
    delays = np.array(normalized) * DELAY_SPREAD_S
    max_delay_samp = float(np.max(delays) * FS)
    assert source[0] < -96 and source[-1] > total_tx_len + 96 + max_delay_samp

    cfg = ChannelConfig(profile="los_multipath", local_doppler_hz=25.0, seed=seed)
    grid = np.unique(np.r_[np.arange(0, count, 64), count - 1])
    unique_delays = np.unique(delays)

    tap_coeffs = []
    for d in unique_delays:
        indices = np.where(delays == d)[0]
        h = np.zeros(len(grid), complex)
        for k in indices:
            h += np.sqrt(power[k]) * (1.0 if k == 0 else _diffuse_fading(t[grid], cfg, truth["start"], int(k)))
        coeff = np.interp(t, t[grid], h) * np.exp(-2j * np.pi * FC * d)
        tap_coeffs.append((float(d * FS), coeff))

    center = t[count // 2]
    pos, vel = truth["pod"].state(center)
    ran = geometry(pos, vel, truth["station"])[0]
    shadow = 4.0 * shadow_standard_normal(np.array([center]), cfg, truth["start"])[0]
    env = (1.0e6 / ran) * (10.0 ** (-shadow / 20.0)) * np.exp(-2j * np.pi * FC / C * (rp - truth["phase_ref"]))

    pad = 64
    slot_entries = []
    for slot_idx in range(total_slots):
        s_start = slot_idx * frame_len
        s_end = (slot_idx + 1) * frame_len
        mask_lo = int(np.searchsorted(source, s_start - pad, side="left"))
        mask_hi = int(np.searchsorted(source, s_end + pad + max_delay_samp, side="right"))
        mask_lo = max(0, mask_lo)
        mask_hi = min(count, mask_hi)
        local_src = source[mask_lo:mask_hi] - s_start
        sig_j = np.zeros(mask_hi - mask_lo, dtype=np.complex128)
        for d_samp, coeff in tap_coeffs:
            sig_j += coeff[mask_lo:mask_hi] * sample(tx_single, local_src - d_samp)
        sig_j *= env[mask_lo:mask_hi]
        slot_entries.append((mask_lo, sig_j.astype(np.complex64)))

    payload0 = wave["meta"]["offsets"]["payload"]
    c = wave["config"]
    lo0, sig0 = slot_entries[0]
    src0 = source[lo0 : lo0 + len(sig0)]
    inside0 = (src0 >= payload0) & (src0 < payload0 + c["m"] * (c["n"] + c["cp"]))
    snr_gain = float(10.0 * np.log10(np.mean(np.abs(sig0[inside0]) ** 2) / (c["payloadRms"] ** 2)))

    return dict(
        first=first,
        count=count,
        total_slots=total_slots,
        frame_len=frame_len,
        snr_gain=snr_gain,
        slots=slot_entries,
    )


def add_slots_to_iq(iq_noise, slot_bank, slot_indices):
    """Return a copy of iq_noise with the requested slot waveforms linearly added."""
    iq = iq_noise.copy()
    first = slot_bank["first"]
    for idx in slot_indices:
        lo, sig_j = slot_bank["slots"][int(idx)]
        pos = first + lo
        iq[pos : pos + len(sig_j)] += sig_j
    return iq


def assemble_slots(slot_bank, slot_indices):
    """Assemble full burst baseband signal (matching render_burst layout) for verification/tests."""
    sig = np.zeros(slot_bank["count"], dtype=np.complex128)
    for idx in slot_indices:
        lo, sig_j = slot_bank["slots"][int(idx)]
        sig[lo : lo + len(sig_j)] += sig_j
    return slot_bank["first"], sig.astype(np.complex64)


def receive_burst_sparse(iq, t0, launch, cpf, wave, elapsed, k_frames=4, stride=2):
    """Non-coherent K-frame sync + intra-burst coherent DD pilot MLE with uniform frame stride."""
    k_frames = int(k_frames)
    stride = int(stride)
    c, m = wave["config"], wave["meta"]
    frame_len = int(m["numSamples"])
    step_tx = stride * frame_len
    ref_range, ref_rate = geometry(*cpf.state(launch), REF)
    step_rx_nom = step_tx * (1.0 + ref_rate / C)
    burst_len = int(np.ceil((k_frames - 1) * max(step_rx_nom, step_tx) + frame_len)) + 32
    half_s = (100000.0 + C * 1.0e-6 * elapsed) / C
    lo = max(0, int((launch - t0 + ref_range / C - half_s) * FS))
    hi = min(len(iq), int((launch - t0 + ref_range / C + half_s) * FS) + burst_len)
    segment = iq[lo:hi]
    if len(segment) < burst_len:
        raise ValueError("CPF sparse burst acquisition window too short")

    tbase = t0 + lo / FS
    ts = np.arange(len(segment)) / FS
    baseband = segment * np.exp(2j * np.pi * FC / C * ref_rate * ts)
    sync = wave["sync"]
    off = int(m["offsets"]["sync"])
    corr = fftconvolve(baseband, np.conj(sync[::-1]), mode="valid")
    power_single = np.abs(corr) ** 2

    drift_hyps = (-1.2e-6, 0.0, 1.2e-6) if (k_frames * stride) >= 4 else (0.0,)
    best_peak = -1.0
    best = 0
    best_scale = 1e-30
    best_npos = 1
    med_chi2 = float(chi2.ppf(0.5, df=2 * k_frames))
    for dh in drift_hyps:
        step_h = step_tx * (1.0 + ref_rate / C + dh)
        max_shift = int(round((k_frames - 1) * step_h))
        n_pos = min(
            len(power_single) - off - max_shift,
            len(segment) - int(np.ceil((k_frames - 1) * step_h + frame_len)) + 1,
        )
        if n_pos <= 0:
            continue
        possible = np.zeros(n_pos, dtype=float)
        for j in range(k_frames):
            start_idx = off + int(round(j * step_h))
            possible += power_single[start_idx : start_idx + n_pos]
        idx_h = int(np.argmax(possible))
        val_h = float(possible[idx_h])
        if val_h > best_peak:
            best_peak = val_h
            best = idx_h
            best_scale = max(float(np.median(possible)) / med_chi2, 1e-30)
            best_npos = n_pos

    if best_peak < 0.0:
        raise ValueError("CPF sparse burst acquisition window too short")
    thresh_chi2 = float(chi2.isf(1.0e-4 / max(len(drift_hyps) * best_npos, 1), df=2 * k_frames))
    if best_peak <= best_scale * thresh_chi2:
        raise ValueError("public sparse burst sync below search threshold")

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
        up_j = sync_u + (j * step_tx + m["offsets"]["payload"] - off + indices_1) / FS
        tt_j = inverse(up_j)
        vals_j = sample(segment, (tt_j - tbase) * FS)
        r_j = geometry(*cpf.state(tt_j), REF)[0]
        vals_j *= np.exp(2j * np.pi * FC / C * (r_j - rs))
        burst_payloads[j, indices_1] = vals_j

    res = pilot_burst_joint(burst_payloads, c, step_tx, geometric_delay_drift=True)
    mid_offset = 0.5 * (k_frames - 1) * step_tx
    center_sample = mid_offset + res["reference_sample"]

    def receive_time(index):
        return float(inverse(sync_u + (m["offsets"]["payload"] - off + index) / FS))

    tf = receive_time(center_sample)
    _, rate = geometry(*cpf.state(tf), REF)
    scale = 1.0 - rate / C
    out = dict(
        pilot=True,
        joint=False,
        burst_k=k_frames,
        stride=stride,
        time_s=tf,
        sync_time_s=sync_t,
        observed_hz=-FC / C * rate + scale * res["residual_hz"],
        variance_hz2=res["variance_hz2"] * scale ** 2,
        pilot_snr_db=res["pilot_snr_db"],
    )
    if not res["joint"]:
        return dict(out, reason=res.get("reason", "sparse burst delay fit failed"))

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


def align_obs_to_center_cpf(obs, t_mid, cpf):
    """Transport a single/sub-burst Doppler & pseudorange observation to t_mid using CPF only."""
    _, rr_j = geometry(*cpf.state(obs["time_s"]), REF)
    _, rr_mid = geometry(*cpf.state(t_mid), REF)
    f_mid = float(obs["observed_hz"] + (-FC / C) * (rr_mid - rr_j))
    out = dict(
        time_s=float(t_mid),
        observed_hz=f_mid,
        variance_hz2=float(obs["variance_hz2"]),
        joint=False,
    )
    if obs.get("joint") and obs.get("range_time_s") is not None and obs.get("pseudorange_m") is not None:
        r_j, _ = geometry(*cpf.state(obs["range_time_s"]), REF)
        r_mid, _ = geometry(*cpf.state(t_mid), REF)
        dt_r = float(t_mid - obs["range_time_s"])
        v_res = -(C / FC) * (float(obs["observed_hz"]) - (-FC / C) * float(rr_j))
        rho_mid = float(obs["pseudorange_m"] + (r_mid - r_j) + v_res * dt_r)
        out.update(
            joint=True,
            range_time_s=float(t_mid),
            pseudorange_m=rho_mid,
            variance_m2=float(obs["variance_m2"]),
        )
    return out


def fuse_split_observations(sub_obs_list, t_mid, cpf):
    """Inverse-variance weighted fusion of independent sub-burst observations at t_mid (CPF-only)."""
    valid_pilot = [o for o in sub_obs_list if o.get("pilot")]
    if not valid_pilot:
        return dict(pilot=False, joint=False, n_sub_pilot=0, n_sub_joint=0, reason="no sub-burst detected")

    aligned = [align_obs_to_center_cpf(o, t_mid, cpf) for o in valid_pilot]
    w_f = np.array([1.0 / max(a["variance_hz2"], 1e-12) for a in aligned], dtype=float)
    f_vals = np.array([a["observed_hz"] for a in aligned], dtype=float)
    f_fused = float(np.sum(w_f * f_vals) / np.sum(w_f))
    var_f = float(1.0 / np.sum(w_f))

    out = dict(
        pilot=True,
        joint=False,
        time_s=float(t_mid),
        observed_hz=f_fused,
        variance_hz2=var_f,
        n_sub_pilot=len(valid_pilot),
        n_sub_joint=0,
    )

    aligned_j = [a for a in aligned if a["joint"]]
    if aligned_j:
        w_r = np.array([1.0 / max(a["variance_m2"], 1e-12) for a in aligned_j], dtype=float)
        r_vals = np.array([a["pseudorange_m"] for a in aligned_j], dtype=float)
        r_fused = float(np.sum(w_r * r_vals) / np.sum(w_r))
        var_r = float(1.0 / np.sum(w_r))
        out.update(
            joint=True,
            range_time_s=float(t_mid),
            pseudorange_m=r_fused,
            variance_m2=var_r,
            n_sub_joint=len(aligned_j),
        )
    return out


def receive_k8_sync_noncoh_pilot(iq, t0, launch, cpf, wave, elapsed, k_frames=8):
    """K-frame non-coherent sync acquisition + per-frame independent DD pilot estimation & IVW fusion.

    Isolates the contribution of K-frame sync combining from inter-frame coherent DD phase linking.
    """
    k_frames = int(k_frames)
    c, m = wave["config"], wave["meta"]
    frame_len = int(m["numSamples"])
    ref_range, ref_rate = geometry(*cpf.state(launch), REF)
    step_rx_nom = frame_len * (1.0 + ref_rate / C)
    burst_len = int(np.ceil((k_frames - 1) * max(step_rx_nom, frame_len) + frame_len)) + 32
    half_s = (100000.0 + C * 1.0e-6 * elapsed) / C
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

    drift_hyps = (-1.2e-6, 0.0, 1.2e-6) if k_frames >= 4 else (0.0,)
    best_peak = -1.0
    best = 0
    best_scale = 1e-30
    best_npos = 1
    med_chi2 = float(chi2.ppf(0.5, df=2 * k_frames))
    for dh in drift_hyps:
        step_h = frame_len * (1.0 + ref_rate / C + dh)
        max_shift = int(round((k_frames - 1) * step_h))
        n_pos = min(
            len(power_single) - off - max_shift,
            len(segment) - int(np.ceil((k_frames - 1) * step_h + frame_len)) + 1,
        )
        if n_pos <= 0:
            continue
        possible = np.zeros(n_pos, dtype=float)
        for j in range(k_frames):
            start_idx = off + int(round(j * step_h))
            possible += power_single[start_idx : start_idx + n_pos]
        idx_h = int(np.argmax(possible))
        val_h = float(possible[idx_h])
        if val_h > best_peak:
            best_peak = val_h
            best = idx_h
            best_scale = max(float(np.median(possible)) / med_chi2, 1e-30)
            best_npos = n_pos

    if best_peak < 0.0:
        raise ValueError("CPF burst acquisition window too short")
    thresh_chi2 = float(chi2.isf(1.0e-4 / max(len(drift_hyps) * best_npos, 1), df=2 * k_frames))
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

    def receive_time(index):
        return float(inverse(sync_u + (m["offsets"]["payload"] - off + index) / FS))

    center_single = cp + row + (ns - 1) * (n + cp) / 2.0
    t_mid = receive_time(0.5 * (k_frames - 1) * frame_len + center_single)

    sub_obs = []
    for j in range(k_frames):
        up_j = sync_u + (j * frame_len + m["offsets"]["payload"] - off + indices_1) / FS
        tt_j = inverse(up_j)
        vals_j = sample(segment, (tt_j - tbase) * FS)
        r_j = geometry(*cpf.state(tt_j), REF)[0]
        vals_j *= np.exp(2j * np.pi * FC / C * (r_j - rs))
        payload_j = np.zeros(ns * (n + cp), dtype=np.complex128)
        payload_j[indices_1] = vals_j
        try:
            residual_j, var_j, pilotrow_j, snr_j = pilot_frequency(payload_j, c)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        c_j = j * frame_len + cp + pilotrow_j + (ns - 1) * (n + cp) / 2.0
        tf_j = receive_time(c_j)
        _, rate_j = geometry(*cpf.state(tf_j), REF)
        scale_j = 1.0 - rate_j / C
        obs_j = dict(
            pilot=True,
            joint=False,
            time_s=tf_j,
            observed_hz=-FC / C * rate_j + scale_j * residual_j,
            variance_hz2=var_j * scale_j ** 2,
            pilot_snr_db=snr_j,
        )
        try:
            delay_j = pilot_delay(payload_j, c, residual_j, geometric_delay_drift=False)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            pass
        else:
            anchor_j = delay_j["reference_sample"]
            tr_j = receive_time(j * frame_len + anchor_j + delay_j["delay_samples"])
            scale_m_j = C / (FS * scale_j)
            obs_j.update(
                joint=True,
                range_time_s=tr_j,
                pseudorange_m=C * ((tr_j - launch) - (m["offsets"]["payload"] + j * frame_len + anchor_j) / FS),
                variance_m2=delay_j["variance_samples2"] * scale_m_j ** 2,
            )
        sub_obs.append(obs_j)

    fused = fuse_split_observations(sub_obs, t_mid, cpf)
    if not fused["pilot"]:
        raise ValueError("K8 sync succeeded but no per-frame DD pilot detected")
    fused["sync_time_s"] = sync_t
    fused["burst_k"] = k_frames
    return fused


def compute_nominal_center_time(launch, wave, cpf, total_slots=8):
    """Compute CPF-nominal receive center time for a total_slots burst (used as common fusion reference)."""
    c, m = wave["config"], wave["meta"]
    frame_len = int(m["numSamples"])
    n, ns, cp = (int(c[k]) for k in ("n", "m", "cp"))
    row = (1 - int(c["pilotL"])) % n
    center_single = cp + row + (ns - 1) * (n + cp) / 2.0
    u_mid = launch + (m["offsets"]["payload"] + 0.5 * (total_slots - 1) * frame_len + center_single) / FS
    tt = u_mid + geometry(*cpf.state(u_mid), REF)[0] / C
    for _ in range(2):
        tt = u_mid + geometry(*cpf.state(tt), REF)[0] / C
    return float(tt)


def precompute_sync_corr_bank(base_noise, bank, launch, cpf, wave, elapsed, total_slots=8):
    """Precompute linear matched-filter sync correlations once per epoch (zero-loss acceleration)."""
    m = wave["meta"]
    frame_len = int(m["numSamples"])
    sync = wave["sync"]
    sync_len = int(len(sync))
    sync_rev = np.conj(sync[::-1])

    ref_range, ref_rate = geometry(*cpf.state(launch), REF)
    half_s = (100000.0 + C * 1.0e-6 * elapsed) / C

    # Cover all possible sub-burst [lo, hi] from slot 0 to slot (total_slots - 1) with safety margin.
    launch_last = launch + (total_slots - 1) * frame_len / FS
    ref_range_last, _ = geometry(*cpf.state(launch_last), REF)
    step_rx_nom = frame_len * (1.0 + ref_rate / C)
    burst_all_len = int(np.ceil((total_slots - 1) * max(step_rx_nom, frame_len) + frame_len)) + 32

    lo_0 = int((ref_range / C - half_s) * FS)
    hi_0 = int((ref_range / C + half_s) * FS) + burst_all_len
    hi_last = int((launch_last - launch + ref_range_last / C + half_s) * FS) + frame_len + 64

    lo_all = max(0, lo_0 - 1024)
    hi_all = min(len(base_noise), max(hi_0, hi_last) + 1024)

    ts = np.arange(hi_all - lo_all, dtype=np.float64) / FS
    exp_bb = np.exp(2j * np.pi * FC / C * ref_rate * ts)

    corr_noise = fftconvolve(
        base_noise[lo_all:hi_all].astype(np.complex128) * exp_bb, sync_rev, mode="valid"
    ).astype(np.complex64)

    corr_slots = []
    if bank is not None:
        first = bank["first"]
        for lo_j, sig_j in bank["slots"]:
            pos_j = first + lo_j
            len_j = len(sig_j)
            in_lo = max(lo_all, pos_j - sync_len + 1)
            in_hi = min(hi_all, pos_j + len_j + sync_len - 1)
            if in_hi - in_lo < sync_len:
                corr_slots.append((0, np.zeros(0, dtype=np.complex64)))
                continue
            buf = np.zeros(in_hi - in_lo, dtype=np.complex128)
            ov_lo = max(in_lo, pos_j)
            ov_hi = min(in_hi, pos_j + len_j)
            buf[ov_lo - in_lo : ov_hi - in_lo] = sig_j[ov_lo - pos_j : ov_hi - pos_j]
            buf *= exp_bb[in_lo - lo_all : in_hi - lo_all]
            c_j = fftconvolve(buf, sync_rev, mode="valid").astype(np.complex64)
            corr_slots.append((in_lo - lo_all, c_j))

    return dict(
        lo_all=lo_all,
        hi_all=hi_all,
        ref_range=float(ref_range),
        ref_rate=float(ref_rate),
        corr_noise=corr_noise,
        corr_slots=corr_slots,
        sync_len=sync_len,
    )


def receive_fast(
    iq_buf, t0, launch_sub, cpf, wave, elapsed,
    corr_bank, noise_scale, slot_indices,
    k_frames=1, stride=1, noncoh_pilot=False,
):
    """Exact-equivalent fast receiver using precomputed linear sync correlations (zero FFT per SNR)."""
    k_frames = int(k_frames)
    stride = int(stride)
    c, m = wave["config"], wave["meta"]
    frame_len = int(m["numSamples"])
    step_tx = stride * frame_len
    ref_range, ref_rate = geometry(*cpf.state(launch_sub), REF)
    half_s = (100000.0 + C * 1.0e-6 * elapsed) / C

    if k_frames == 1:
        burst_len = frame_len
    else:
        step_rx_nom = step_tx * (1.0 + ref_rate / C)
        burst_len = int(np.ceil((k_frames - 1) * max(step_rx_nom, step_tx) + frame_len)) + 32

    lo = max(0, int((launch_sub - t0 + ref_range / C - half_s) * FS))
    hi = min(len(iq_buf), int((launch_sub - t0 + ref_range / C + half_s) * FS) + burst_len)
    if hi - lo < burst_len:
        raise ValueError("CPF acquisition window too short")

    lo_all = corr_bank["lo_all"]
    sync_len = corr_bank["sync_len"]
    c_start = lo - lo_all
    c_end = hi - lo_all - sync_len + 1
    assert c_start >= 0 and c_end <= len(corr_bank["corr_noise"]), "Precomputed corr_bank bounds exceeded"

    corr_sub = corr_bank["corr_noise"][c_start:c_end].astype(np.complex64) * np.float32(noise_scale)
    if slot_indices and corr_bank["corr_slots"]:
        for idx in slot_indices:
            c_lo_j, c_j = corr_bank["corr_slots"][int(idx)]
            ov_lo = max(c_start, c_lo_j)
            ov_hi = min(c_end, c_lo_j + len(c_j))
            if ov_hi > ov_lo:
                corr_sub[ov_lo - c_start : ov_hi - c_start] += c_j[ov_lo - c_lo_j : ov_hi - c_lo_j]

    power_single = (corr_sub.real.astype(np.float64) ** 2) + (corr_sub.imag.astype(np.float64) ** 2)
    off = int(m["offsets"]["sync"])
    seg_len = hi - lo

    if k_frames == 1:
        possible = power_single[off : seg_len - frame_len + off + 1]
        best = int(np.argmax(possible))
        scale_cfar = float(np.median(possible)) / np.log(2.0)
        if possible[best] <= max(scale_cfar, 1e-30) * np.log(len(possible) / 1.0e-4):
            raise ValueError("public sync below search threshold")
    else:
        drift_hyps = (-1.2e-6, 0.0, 1.2e-6) if (k_frames * stride) >= 4 else (0.0,)
        best_peak = -1.0
        best = 0
        best_scale = 1e-30
        best_npos = 1
        med_chi2 = float(chi2.ppf(0.5, df=2 * k_frames))
        for dh in drift_hyps:
            step_h = step_tx * (1.0 + ref_rate / C + dh)
            max_shift = int(round((k_frames - 1) * step_h))
            n_pos = min(
                len(power_single) - off - max_shift,
                seg_len - int(np.ceil((k_frames - 1) * step_h + frame_len)) + 1,
            )
            if n_pos <= 0:
                continue
            possible = np.zeros(n_pos, dtype=float)
            for j in range(k_frames):
                start_idx = off + int(round(j * step_h))
                possible += power_single[start_idx : start_idx + n_pos]
            idx_h = int(np.argmax(possible))
            val_h = float(possible[idx_h])
            if val_h > best_peak:
                best_peak = val_h
                best = idx_h
                best_scale = max(float(np.median(possible)) / med_chi2, 1e-30)
                best_npos = n_pos
        if best_peak < 0.0:
            raise ValueError("CPF burst acquisition window too short")
        thresh_chi2 = float(chi2.isf(1.0e-4 / max(len(drift_hyps) * best_npos, 1), df=2 * k_frames))
        if best_peak <= best_scale * thresh_chi2:
            raise ValueError("public burst sync below search threshold")

    # Sync passed -> exact CPF timewarping and DD pilot estimation on segment iq_buf[lo:hi].
    segment = iq_buf[lo:hi]
    tbase = t0 + lo / FS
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

    def receive_time(index):
        return float(inverse(sync_u + (m["offsets"]["payload"] - off + index) / FS))

    if k_frames == 1:
        up = sync_u + (m["offsets"]["payload"] - off + indices_1) / FS
        tt = inverse(up)
        vals = sample(segment, (tt - tbase) * FS)
        r = geometry(*cpf.state(tt), REF)[0]
        vals *= np.exp(2j * np.pi * FC / C * (r - rs))
        payload = np.zeros(ns * (n + cp), dtype=np.complex128)
        payload[indices_1] = vals
        residual, var, pilotrow, snr = pilot_frequency(payload, c)
        center = cp + pilotrow + (ns - 1) * (n + cp) / 2
        tf = receive_time(center)
        _, rate = geometry(*cpf.state(tf), REF)
        scale = 1.0 - rate / C
        out = dict(
            pilot=True, joint=False, time_s=tf, sync_time_s=sync_t,
            observed_hz=-FC / C * rate + scale * residual,
            variance_hz2=var * scale ** 2, pilot_snr_db=snr,
        )
        try:
            delay = pilot_delay(payload, c, residual, geometric_delay_drift=False)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            return dict(out, reason=str(exc))
        anchor = delay["reference_sample"]
        tr = receive_time(anchor + delay["delay_samples"])
        scale_m = C / (FS * scale)
        return dict(
            out, joint=True, range_time_s=tr,
            pseudorange_m=C * ((tr - launch_sub) - (m["offsets"]["payload"] + anchor) / FS),
            variance_m2=delay["variance_samples2"] * scale_m ** 2,
            range_quality=delay["quality"],
            range_secondary_ratio=delay.get("secondary_peak_ratio", 0.0),
            range_doppler_cov_m_hz=delay["nuisance_delay_frequency_covariance_sample_hz"] * scale_m * scale,
        )

    if noncoh_pilot:
        center_single = cp + row + (ns - 1) * (n + cp) / 2.0
        t_mid = receive_time(0.5 * (k_frames - 1) * step_tx + center_single)
        sub_obs = []
        for j in range(k_frames):
            up_j = sync_u + (j * step_tx + m["offsets"]["payload"] - off + indices_1) / FS
            tt_j = inverse(up_j)
            vals_j = sample(segment, (tt_j - tbase) * FS)
            r_j = geometry(*cpf.state(tt_j), REF)[0]
            vals_j *= np.exp(2j * np.pi * FC / C * (r_j - rs))
            payload_j = np.zeros(ns * (n + cp), dtype=np.complex128)
            payload_j[indices_1] = vals_j
            try:
                residual_j, var_j, pilotrow_j, snr_j = pilot_frequency(payload_j, c)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                continue
            c_j = j * step_tx + cp + pilotrow_j + (ns - 1) * (n + cp) / 2.0
            tf_j = receive_time(c_j)
            _, rate_j = geometry(*cpf.state(tf_j), REF)
            scale_j = 1.0 - rate_j / C
            obs_j = dict(
                pilot=True, joint=False, time_s=tf_j,
                observed_hz=-FC / C * rate_j + scale_j * residual_j,
                variance_hz2=var_j * scale_j ** 2, pilot_snr_db=snr_j,
            )
            try:
                delay_j = pilot_delay(payload_j, c, residual_j, geometric_delay_drift=False)
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                pass
            else:
                anchor_j = delay_j["reference_sample"]
                tr_j = receive_time(j * step_tx + anchor_j + delay_j["delay_samples"])
                scale_m_j = C / (FS * scale_j)
                obs_j.update(
                    joint=True, range_time_s=tr_j,
                    pseudorange_m=C * ((tr_j - launch_sub) - (m["offsets"]["payload"] + j * step_tx + anchor_j) / FS),
                    variance_m2=delay_j["variance_samples2"] * scale_m_j ** 2,
                )
            sub_obs.append(obs_j)
        fused = fuse_split_observations(sub_obs, t_mid, cpf)
        if not fused["pilot"]:
            raise ValueError("K8 sync succeeded but no per-frame DD pilot detected")
        fused["sync_time_s"] = sync_t
        fused["burst_k"] = k_frames
        return fused

    burst_payloads = np.zeros((k_frames, ns * (n + cp)), dtype=np.complex128)
    for j in range(k_frames):
        up_j = sync_u + (j * step_tx + m["offsets"]["payload"] - off + indices_1) / FS
        tt_j = inverse(up_j)
        vals_j = sample(segment, (tt_j - tbase) * FS)
        r_j = geometry(*cpf.state(tt_j), REF)[0]
        vals_j *= np.exp(2j * np.pi * FC / C * (r_j - rs))
        burst_payloads[j, indices_1] = vals_j

    res = pilot_burst_joint(burst_payloads, c, step_tx, geometric_delay_drift=True)
    mid_offset = 0.5 * (k_frames - 1) * step_tx
    center_sample = mid_offset + res["reference_sample"]
    tf = receive_time(center_sample)
    _, rate = geometry(*cpf.state(tf), REF)
    scale = 1.0 - rate / C
    out = dict(
        pilot=True, joint=False, burst_k=k_frames, stride=stride,
        time_s=tf, sync_time_s=sync_t,
        observed_hz=-FC / C * rate + scale * res["residual_hz"],
        variance_hz2=res["variance_hz2"] * scale ** 2,
        pilot_snr_db=res["pilot_snr_db"],
    )
    if not res["joint"]:
        return dict(out, reason=res.get("reason", "burst delay fit failed"))
    tr = receive_time(center_sample + res["delay_samples"])
    scale_m = C / (FS * scale)
    return dict(
        out, joint=True, range_time_s=tr,
        pseudorange_m=C * ((tr - launch_sub) - (m["offsets"]["payload"] + center_sample) / FS),
        variance_m2=res["variance_samples2"] * scale_m ** 2,
        range_quality=res["quality"],
        range_secondary_ratio=res["secondary_peak_ratio"],
        range_doppler_cov_m_hz=res["delay_frequency_covariance_sample_hz"] * scale_m * scale,
    )

