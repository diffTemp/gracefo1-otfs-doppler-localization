"""Physical-layer & receiver-cost helpers for K in {1, 4, 8, 16, 32} burst-length selection study.

Zero-intrusion module: all receiver-side operations strictly consume only public CPF ephemeris
and received IQ. Ground-truth POD/clock splines are used solely in signal rendering and post-hoc
error evaluation.
"""
import time
import tracemalloc
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve
from scipy.stats import chi2

from common import C, FC, FS, geometry
from cpf_stress_iq import PROFILES, DELAY_SPREAD_S, paths
from cpf_stress_models import REF
from dd_pilot_ranging import pilot_burst_joint, pilot_delay
from interpolation import sample
from ntn_channel import ChannelConfig, _diffuse_fading, shadow_standard_normal
from receiver import pilot_frequency


def render_slot_bank_ext(launch, wave, truth, profile, seed, total_slots=32, local_doppler_hz=25.0):
    """Pre-render per-slot received IQ over one shared continuous physical channel realization."""
    tx_single = wave["txIQ"]
    frame_len = int(len(tx_single))
    total_slots = int(total_slots)
    total_tx_len = total_slots * frame_len

    r0 = paths(launch, truth)[0]
    arrival = launch + r0 / C
    arrival = launch + paths(arrival, truth)[0] / C
    t0 = launch
    first = int(np.floor((arrival - t0) * FS)) - 250
    count = total_tx_len + max(1200, 600 + 40 * total_slots)
    t = t0 + (first + np.arange(count)) / FS

    knots = np.linspace(t[0], t[-1], max(9, 2 * total_slots + 3))
    group, phase, _ = paths(knots, truth)
    rg = CubicSpline(knots, group)(t)
    rp = CubicSpline(knots, phase)(t)
    source = ((t - launch) - rg / C) * FS

    if profile == "AWGN":
        delays = np.array([0.0], dtype=float)
        power = np.array([1.0], dtype=float)
    else:
        normalized, power_db = PROFILES[profile]
        power = 10.0 ** (np.array(power_db, dtype=float) / 10.0)
        power /= np.sum(power)
        delays = np.array(normalized, dtype=float) * DELAY_SPREAD_S

    max_delay_samp = float(np.max(delays) * FS)
    assert source[0] < -96 and source[-1] > total_tx_len + 96 + max_delay_samp, (
        f"Slot bank padding insufficient: source=[{source[0]:.1f}, {source[-1]:.1f}], "
        f"need > {total_tx_len + 96 + max_delay_samp:.1f}"
    )

    cfg = ChannelConfig(profile="los_multipath", local_doppler_hz=float(local_doppler_hz), seed=seed)
    grid = np.unique(np.r_[np.arange(0, count, 64), count - 1])
    unique_delays = np.unique(delays)

    tap_coeffs = []
    for d in unique_delays:
        indices = np.where(delays == d)[0]
        h = np.zeros(len(grid), dtype=np.complex128)
        for k in indices:
            if profile == "AWGN" or k == 0:
                h += np.sqrt(power[k]) * 1.0
            else:
                h += np.sqrt(power[k]) * _diffuse_fading(t[grid], cfg, truth["start"], int(k))
        coeff = np.interp(t, t[grid], h) * np.exp(-2j * np.pi * FC * d)
        tap_coeffs.append((float(d * FS), coeff))

    center = t[count // 2]
    pos, vel = truth["pod"].state(center)
    ran = geometry(pos, vel, truth["station"])[0]
    shadow = 0.0 if profile == "AWGN" else float(4.0 * shadow_standard_normal(np.array([center]), cfg, truth["start"])[0])
    env = (1.0e6 / ran) * (10.0 ** (-shadow / 20.0)) * np.exp(-2j * np.pi * FC / C * (rp - truth["phase_ref"]))

    pad = 64
    slot_entries = []
    for slot_idx in range(total_slots):
        s_start = slot_idx * frame_len
        s_end = (slot_idx + 1) * frame_len
        mask_lo = max(0, int(np.searchsorted(source, s_start - pad, side="left")))
        mask_hi = min(count, int(np.searchsorted(source, s_end + pad + max_delay_samp, side="right")))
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


def precompute_noise_corr(base_noise, launch, cpf, wave, elapsed, total_slots=32):
    """Precompute linear matched-filter noise correlation once per epoch (shared across profiles)."""
    m = wave["meta"]
    frame_len = int(m["numSamples"])
    sync = wave["sync"]
    sync_len = int(len(sync))
    sync_rev = np.conj(sync[::-1])

    ref_range, ref_rate = geometry(*cpf.state(launch), REF)
    half_s = (100000.0 + C * 1.0e-6 * elapsed) / C

    launch_last = launch + (total_slots - 1) * frame_len / FS
    ref_range_last, _ = geometry(*cpf.state(launch_last), REF)
    step_rx_nom = frame_len * (1.0 + ref_rate / C)
    burst_all_len = int(np.ceil((total_slots - 1) * max(step_rx_nom, frame_len) + frame_len)) + 64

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

    return dict(
        lo_all=lo_all,
        hi_all=hi_all,
        ref_range=float(ref_range),
        ref_rate=float(ref_rate),
        exp_bb=exp_bb,
        corr_noise=corr_noise,
        sync_len=sync_len,
    )


def precompute_slot_corrs(bank, noise_corr_info, wave):
    """Precompute per-slot linear sync correlations for a channel profile, sharing noise_corr_info."""
    sync = wave["sync"]
    sync_len = int(len(sync))
    sync_rev = np.conj(sync[::-1])
    lo_all = noise_corr_info["lo_all"]
    hi_all = noise_corr_info["hi_all"]
    exp_bb = noise_corr_info["exp_bb"]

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
        ref_range=noise_corr_info["ref_range"],
        ref_rate=noise_corr_info["ref_rate"],
        corr_noise=noise_corr_info["corr_noise"],
        corr_slots=corr_slots,
        sync_len=sync_len,
    )


def make_drift_hyps(k_frames, frame_len, adapt=False, max_ppm=2.4e-6, max_walk_samp=0.65):
    """Return sync drift hypotheses (in s/s) for standard vs O(K)-adapted burst receivers."""
    k_frames = int(k_frames)
    if k_frames < 4:
        return (0.0,)
    if not adapt:
        return (-1.2e-6, 0.0, 1.2e-6)
    half_step = float(max_walk_samp) / max((k_frames - 1) * int(frame_len), 1)
    n_side = max(1, int(np.ceil(float(max_ppm) / (2.0 * half_step))))
    return tuple(float(v) for v in np.linspace(-float(max_ppm), float(max_ppm), 2 * n_side + 1))


def _sample_window(seg, positions):
    """Exact bit-identical windowed-sinc interpolation slicing only the needed [min-110, max+111] range."""
    s_lo = max(0, int(np.floor(np.min(positions))) - 110)
    s_hi = min(len(seg), int(np.ceil(np.max(positions))) + 111)
    return sample(np.asarray(seg[s_lo:s_hi], dtype=np.complex128), positions - s_lo)


def _finish_burst_demod(
    segment, tbase, launch_sub, cpf, wave, k_frames, best, best_dh, n_drift_hyps, adapt
):
    """Common CPF timewarp (with optional zero-truth RCMC) + unmodified DD pilot estimation."""
    c, m = wave["config"], wave["meta"]
    frame_len = int(m["numSamples"])
    off = int(m["offsets"]["sync"])
    sync_t = tbase + (best + off) / FS
    rs = geometry(*cpf.state(sync_t), REF)[0]
    sync_u = sync_t - rs / C

    n, ns, cp = (int(c[k]) for k in ("n", "m", "cp"))
    row = (1 - int(c["pilotL"])) % n
    radius = max(int(c["lGuard"]) // 2, 12)
    rows = np.arange(row - radius, row + radius + 1)
    indices_1 = (np.arange(ns)[:, None] * (n + cp) + cp + rows).ravel()

    alpha_c = float(best_dh) if (adapt and k_frames > 1) else 0.0

    def inverse_rcmc(u):
        tt = u + rs / C
        if alpha_c == 0.0:
            for _ in range(2):
                rr = geometry(*cpf.state(tt), REF)[0]
                tt = u + rr / C
        else:
            denom = 1.0 - alpha_c
            for _ in range(3):
                rr = geometry(*cpf.state(tt), REF)[0]
                tt = (u + rr / C - alpha_c * sync_t) / denom
        return tt

    def receive_time(index):
        return float(inverse_rcmc(sync_u + (m["offsets"]["payload"] - off + index) / FS))

    if k_frames == 1:
        up = sync_u + (m["offsets"]["payload"] - off + indices_1) / FS
        tt = inverse_rcmc(up)
        vals = _sample_window(segment, (tt - tbase) * FS)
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
            pilot=True,
            joint=False,
            burst_k=1,
            n_drift_hyps=1,
            sync_drift_ppm=0.0,
            time_s=tf,
            sync_time_s=sync_t,
            observed_hz=-FC / C * rate + scale * residual,
            variance_hz2=var * scale ** 2,
            pilot_snr_db=snr,
        )
        try:
            delay = pilot_delay(payload, c, residual, geometric_delay_drift=False)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            return dict(out, reason=str(exc))
        anchor = delay["reference_sample"]
        tr = receive_time(anchor + delay["delay_samples"])
        scale_m = C / (FS * scale)
        return dict(
            out,
            joint=True,
            range_time_s=tr,
            pseudorange_m=C * ((tr - launch_sub) - (m["offsets"]["payload"] + anchor) / FS),
            variance_m2=delay["variance_samples2"] * scale_m ** 2,
            range_quality=delay["quality"],
            range_secondary_ratio=delay.get("secondary_peak_ratio", 0.0),
            range_doppler_cov_m_hz=delay["nuisance_delay_frequency_covariance_sample_hz"] * scale_m * scale,
        )

    burst_payloads = np.zeros((k_frames, ns * (n + cp)), dtype=np.complex128)
    for j in range(k_frames):
        up_j = sync_u + (j * frame_len + m["offsets"]["payload"] - off + indices_1) / FS
        tt_j = inverse_rcmc(up_j)
        vals_j = _sample_window(segment, (tt_j - tbase) * FS)
        r_j = geometry(*cpf.state(tt_j), REF)[0]
        if alpha_c == 0.0:
            vals_j *= np.exp(2j * np.pi * FC / C * (r_j - rs))
        else:
            vals_j *= np.exp(2j * np.pi * FC * ((r_j - rs) / C + alpha_c * (tt_j - sync_t)))
        burst_payloads[j, indices_1] = vals_j

    res = pilot_burst_joint(burst_payloads, c, frame_len, geometric_delay_drift=True)
    mid_offset = 0.5 * (k_frames - 1) * frame_len
    center_sample = mid_offset + res["reference_sample"]
    tf = receive_time(center_sample)
    _, rate = geometry(*cpf.state(tf), REF)
    scale = 1.0 - rate / C - alpha_c
    out = dict(
        pilot=True,
        joint=False,
        burst_k=k_frames,
        n_drift_hyps=int(n_drift_hyps),
        sync_drift_ppm=float(alpha_c * 1.0e6),
        time_s=tf,
        sync_time_s=sync_t,
        observed_hz=-FC * (rate / C + alpha_c) + scale * res["residual_hz"],
        variance_hz2=res["variance_hz2"] * (scale ** 2),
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
        pseudorange_m=C * ((tr - launch_sub) - (m["offsets"]["payload"] + center_sample) / FS),
        variance_m2=res["variance_samples2"] * (scale_m ** 2),
        range_quality=res["quality"],
        range_secondary_ratio=res["secondary_peak_ratio"],
        range_doppler_cov_m_hz=res["delay_frequency_covariance_sample_hz"] * scale_m * scale,
    )


def _sync_search_power(power_f32, seg_len, frame_len, off, ref_rate, k_frames, adapt, max_ppm=2.4e-6):
    """Run cache-friendly float32 non-coherent K-frame sync peak search and CFAR check."""
    if k_frames == 1:
        possible = power_f32[off : seg_len - frame_len + off + 1]
        best = int(np.argmax(possible))
        scale_cfar = float(np.median(possible)) / np.log(2.0)
        if float(possible[best]) <= max(scale_cfar, 1e-30) * np.log(len(possible) / 1.0e-4):
            raise ValueError("public sync below search threshold")
        return best, 0.0, 1

    drift_hyps = make_drift_hyps(k_frames, frame_len, adapt=adapt, max_ppm=max_ppm)
    min_step = frame_len * (1.0 + ref_rate / C + min(drift_hyps))
    max_npos = max(
        1,
        min(
            len(power_f32) - off - int(round((k_frames - 1) * min_step)),
            seg_len - int(np.ceil((k_frames - 1) * min_step + frame_len)) + 1,
        ),
    )
    possible_buf = np.empty(max_npos, dtype=np.float32)

    best_peak = -1.0
    best = 0
    best_dh = 0.0
    best_scale = 1e-30
    best_npos = 1
    med_chi2 = float(chi2.ppf(0.5, df=2 * k_frames))
    for dh in drift_hyps:
        step_h = frame_len * (1.0 + ref_rate / C + dh)
        max_shift = int(round((k_frames - 1) * step_h))
        n_pos = min(
            len(power_f32) - off - max_shift,
            seg_len - int(np.ceil((k_frames - 1) * step_h + frame_len)) + 1,
        )
        if n_pos <= 0:
            continue
        view = possible_buf[:n_pos]
        view[:] = power_f32[off : off + n_pos]
        for j in range(1, k_frames):
            start_idx = off + int(round(j * step_h))
            np.add(view, power_f32[start_idx : start_idx + n_pos], out=view)
        idx_h = int(np.argmax(view))
        val_h = float(view[idx_h])
        if val_h > best_peak:
            best_peak = val_h
            best = idx_h
            best_dh = float(dh)
            best_scale = max(float(np.median(view)) / med_chi2, 1e-30)
            best_npos = n_pos

    if best_peak < 0.0:
        raise ValueError("CPF burst acquisition window too short")
    thresh_chi2 = float(chi2.isf(1.0e-4 / max(len(drift_hyps) * best_npos, 1), df=2 * k_frames))
    if best_peak <= best_scale * thresh_chi2:
        raise ValueError("public burst sync below search threshold")
    return best, best_dh, len(drift_hyps)


def receive_k_fast(
    iq_buf, t0, launch_sub, cpf, wave, elapsed,
    corr_bank, noise_scale, slot_indices,
    k_frames=1, adapt=False, max_ppm=2.4e-6,
):
    """Exact-equivalent fast receiver using precomputed linear sync correlations (supports K=1..32, std/adapt)."""
    k_frames = int(k_frames)
    m = wave["meta"]
    frame_len = int(m["numSamples"])
    ref_range, ref_rate = geometry(*cpf.state(launch_sub), REF)
    half_s = (100000.0 + C * 1.0e-6 * elapsed) / C

    if k_frames == 1:
        burst_len = frame_len
    else:
        max_dh = float(max_ppm) if adapt else 1.2e-6
        step_rx_max = frame_len * (1.0 + max(ref_rate / C + max_dh, 0.0))
        burst_len = int(np.ceil((k_frames - 1) * max(step_rx_max, frame_len) + frame_len)) + 64

    lo = max(0, int((launch_sub - t0 + ref_range / C - half_s) * FS))
    hi = min(len(iq_buf), int((launch_sub - t0 + ref_range / C + half_s) * FS) + burst_len)
    if hi - lo < burst_len:
        raise ValueError("CPF acquisition window too short")

    lo_all = corr_bank["lo_all"]
    sync_len = corr_bank["sync_len"]
    c_start = lo - lo_all
    c_end = hi - lo_all - sync_len + 1
    assert c_start >= 0 and c_end <= len(corr_bank["corr_noise"]), (
        f"Precomputed corr_bank bounds exceeded: [{c_start}, {c_end}] vs {len(corr_bank['corr_noise'])}"
    )

    corr_sub = corr_bank["corr_noise"][c_start:c_end] * np.float32(noise_scale)
    if slot_indices and corr_bank["corr_slots"]:
        for idx in slot_indices:
            c_lo_j, c_j = corr_bank["corr_slots"][int(idx)]
            ov_lo = max(c_start, c_lo_j)
            ov_hi = min(c_end, c_lo_j + len(c_j))
            if ov_hi > ov_lo:
                corr_sub[ov_lo - c_start : ov_hi - c_start] += c_j[ov_lo - c_lo_j : ov_hi - c_lo_j]

    power_f32 = (corr_sub.real ** 2) + (corr_sub.imag ** 2)
    off = int(m["offsets"]["sync"])
    best, best_dh, n_hyps = _sync_search_power(
        power_f32, hi - lo, frame_len, off, ref_rate, k_frames, adapt, max_ppm=max_ppm
    )
    return _finish_burst_demod(
        iq_buf[lo:hi], t0 + lo / FS, launch_sub, cpf, wave, k_frames, best, best_dh, n_hyps, adapt
    )


def receive_k_full_standalone(iq, t0, launch, cpf, wave, elapsed, k_frames=1, adapt=False, max_ppm=2.4e-6):
    """Standalone receiver computing real fftconvolve from scratch (for honest CPU & RAM benchmarking)."""
    k_frames = int(k_frames)
    m = wave["meta"]
    frame_len = int(m["numSamples"])
    ref_range, ref_rate = geometry(*cpf.state(launch), REF)
    half_s = (100000.0 + C * 1.0e-6 * elapsed) / C

    if k_frames == 1:
        burst_len = frame_len
    else:
        max_dh = float(max_ppm) if adapt else 1.2e-6
        step_rx_max = frame_len * (1.0 + max(ref_rate / C + max_dh, 0.0))
        burst_len = int(np.ceil((k_frames - 1) * max(step_rx_max, frame_len) + frame_len)) + 64

    lo = max(0, int((launch - t0 + ref_range / C - half_s) * FS))
    hi = min(len(iq), int((launch - t0 + ref_range / C + half_s) * FS) + burst_len)
    segment = iq[lo:hi]
    if len(segment) < burst_len:
        raise ValueError("CPF acquisition window too short")

    tbase = t0 + lo / FS
    ts = np.arange(len(segment), dtype=np.float64) / FS
    baseband = segment.astype(np.complex128) * np.exp(2j * np.pi * FC / C * ref_rate * ts)
    corr = fftconvolve(baseband, np.conj(wave["sync"][::-1]), mode="valid")
    power_f32 = (corr.real ** 2 + corr.imag ** 2).astype(np.float32)
    off = int(m["offsets"]["sync"])
    best, best_dh, n_hyps = _sync_search_power(
        power_f32, len(segment), frame_len, off, ref_rate, k_frames, adapt, max_ppm=max_ppm
    )
    return _finish_burst_demod(
        segment, tbase, launch, cpf, wave, k_frames, best, best_dh, n_hyps, adapt
    )


def benchmark_receiver_cost(wave, pub, ctx, elapsed=300.0, profile="C", snr_db=15, n_runs=5):
    """Measure honest single-threaded wall-clock CPU time (ms) and peak traced memory (MiB) per epoch."""
    frame_len = int(wave["meta"]["numSamples"])
    launch = ctx["start"] + float(elapsed)
    bank = render_slot_bank_ext(launch, wave, ctx["truth"], profile, ctx["seed"], total_slots=32)
    count = int(np.ceil(0.012 * FS)) + 32 * frame_len + 4096
    rng = np.random.default_rng(np.random.SeedSequence([ctx["seed"], int(elapsed), 991]))
    base_noise = (
        rng.standard_normal(count, dtype=np.float32) + 1j * rng.standard_normal(count, dtype=np.float32)
    ) * np.float32(wave["config"]["payloadRms"] / np.sqrt(2.0))
    scale = float(10.0 ** (-float(snr_db) / 20.0))

    modes = (
        ("k1", 1, False),
        ("k4", 4, False),
        ("k8", 8, False),
        ("k16_std", 16, False),
        ("k16_adapt", 16, True),
        ("k32_std", 32, False),
        ("k32_adapt", 32, True),
    )
    results = []
    for mode_name, k_val, adapt_flag in modes:
        iq = base_noise * np.float32(scale)
        for idx in range(k_val):
            lo_j, sig_j = bank["slots"][idx]
            pos = bank["first"] + lo_j
            iq[pos : pos + len(sig_j)] += sig_j

        try:
            receive_k_full_standalone(
                iq, launch, launch, ctx["cpf"], pub, float(elapsed), k_frames=k_val, adapt=adapt_flag
            )
        except Exception:
            pass

        tracemalloc.start()
        tracemalloc.reset_peak()
        try:
            receive_k_full_standalone(
                iq, launch, launch, ctx["cpf"], pub, float(elapsed), k_frames=k_val, adapt=adapt_flag
            )
        except Exception:
            pass
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        times_ms = []
        ok_runs = 0
        for _ in range(n_runs):
            t0 = time.perf_counter()
            try:
                obs = receive_k_full_standalone(
                    iq, launch, launch, ctx["cpf"], pub, float(elapsed), k_frames=k_val, adapt=adapt_flag
                )
                if obs.get("pilot"):
                    ok_runs += 1
            except Exception:
                pass
            times_ms.append((time.perf_counter() - t0) * 1.0e3)

        n_hyps = len(make_drift_hyps(k_val, frame_len, adapt=adapt_flag))
        results.append(dict(
            mode=mode_name,
            k_frames=k_val,
            adapt=adapt_flag,
            airtime_ms=float(k_val * frame_len / FS * 1.0e3),
            rx_samples=int(k_val * frame_len),
            iq_buffer_mb=float(k_val * frame_len * 8.0 / (1024.0 ** 2)),
            n_drift_hyps=n_hyps,
            cpu_ms_median=float(np.median(times_ms)),
            cpu_ms_min=float(np.min(times_ms)),
            peak_mem_mb=float(peak_bytes / (1024.0 ** 2)),
            ok_runs=ok_runs,
        ))
    return results

