"""IQ-domain NTN channel with fixed reference noise and reproducible fading.

TR 38.811 V15.1.0 supplies the S-band shadow/clutter tables and the raw
normalized TDL-A/C profiles. Shadow correlation time, its interpolation grid,
and the finite sum-of-sinusoids approximation are explicit engineering choices.
The TDL delays are relative excess delays, without an additional NLOS range bias.
"""
from dataclasses import asdict, dataclass, fields

import numpy as np
from scipy.signal import lfilter

from common import C, FC, FS, SEED, SNR_DB, geometry
from interpolation import sample
from light_time_geometry import waveform_light_time_geometry
from simulation import generate, receive_window


BOLTZMANN = 1.380649e-23
ELEVATIONS_DEG = np.arange(10., 91., 10.)
ENVIRONMENT_ALIASES = {"dense_urban": "denseurban", "suburban": "suburban_rural", "rural": "suburban_rural"}
SHADOW_TABLES = {
    "denseurban": {
        "los": [3.5, 3.4, 2.9, 3., 3.1, 2.7, 2.5, 2.3, 1.2],
        "nlos": [15.5, 13.9, 12.4, 11.7, 10.6, 10.5, 10.1, 9.2, 9.2],
        "clutter": [34.3, 30.9, 29., 27.7, 26.8, 26.2, 25.8, 25.5, 25.5],
    },
    "urban": {
        "los": [4.] * 9,
        "nlos": [6.] * 9,
        "clutter": [34.3, 30.9, 29., 27.7, 26.8, 26.2, 25.8, 25.5, 25.5],
    },
    "suburban_rural": {
        "los": [1.79, 1.14, 1.14, .92, 1.42, 1.56, .85, .72, .72],
        "nlos": [8.93, 9.08, 8.78, 10.25, 10.56, 10.74, 10.17, 11.52, 11.52],
        "clutter": [19.52, 18.17, 18.42, 18.28, 18.63, 17.68, 16.5, 16.3, 16.3],
    },
}


@dataclass(frozen=True)
class ChannelConfig:
    profile: str = "open_los"
    environment: str = "urban"
    delay_spread_s: float | None = None
    reference_range_m: float = 1_000_000.
    reference_snr_db: float = SNR_DB
    local_doppler_hz: float = 0.
    shadow_correlation_s: float = 10.
    shadow_grid_s: float = .2
    extra_loss_db: float = 0.
    seed: int = SEED  # Shadow and local fading only; AWGN always uses SEED + frame index.
    sos_terms: int = 32
    noise_model: str = "reference_snr"
    eirp_dbw: float | None = None
    receive_gain_dbi: float = 0.
    noise_figure_db: float = 7.
    antenna_temperature_k: float = 290.
    propagation_geometry: str = "simultaneous"
    carrier_hz: float = FC

    def __post_init__(self):
        if isinstance(self.environment, str):
            object.__setattr__(self, "environment", ENVIRONMENT_ALIASES.get(self.environment, self.environment))

    def validate(self):
        if self.propagation_geometry not in {"simultaneous", "light_time"}:
            raise ValueError("Unknown propagation_geometry")
        if self.profile == "baseline" and self.propagation_geometry != "simultaneous":
            raise ValueError("The legacy baseline requires simultaneous geometry")
        if not isinstance(self.profile, str) or self.profile not in {"baseline", "open_los", "los_multipath", "nlos"}:
            raise ValueError("Unknown channel profile")
        if not isinstance(self.environment, str) or self.environment not in SHADOW_TABLES:
            raise ValueError("Unknown S-band environment")
        if self.noise_model not in {"reference_snr", "link_budget"}:
            raise ValueError("noise_model must be reference_snr or link_budget")
        if self.profile == "baseline" and self.noise_model != "reference_snr":
            raise ValueError("baseline requires the original reference_snr noise model")
        for name in ("reference_range_m", "shadow_correlation_s", "shadow_grid_s",
                     "antenna_temperature_k", "carrier_hz"):
            value = getattr(self, name)
            if not _finite_number(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("local_doppler_hz", "extra_loss_db", "noise_figure_db"):
            value = getattr(self, name)
            if not _finite_number(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        for name in ("reference_snr_db", "receive_gain_dbi"):
            if not _finite_number(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.delay_spread_s is not None:
            if not _finite_number(self.delay_spread_s) or self.delay_spread_s <= 0:
                raise ValueError("delay_spread_s must be finite and positive")
        if self.eirp_dbw is not None and not _finite_number(self.eirp_dbw):
            raise ValueError("eirp_dbw must be finite")
        if self.noise_model == "link_budget" and self.eirp_dbw is None:
            raise ValueError("link_budget requires an explicit eirp_dbw")
        for name, minimum in (("seed", 0), ("sos_terms", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        # Check derived noise too, including otherwise finite but unrepresentable inputs.
        noise_parameters(self, 1.)

    @classmethod
    def from_dict(cls, values):
        values = dict(values)
        if "scenario" in values:
            scenario = values.pop("scenario")
            if "profile" in values and values["profile"] != scenario:
                raise ValueError("scenario and profile disagree")
            values["profile"] = scenario
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown channel configuration keys: {sorted(unknown)}")
        result = cls(**values)
        result.validate()
        return result

    def to_dict(self):
        return {key: value.item() if isinstance(value, np.generic) else value for key, value in asdict(self).items()}


def _finite_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and np.isfinite(value)


def noise_parameters(config, payload_rms):
    """Fixed complex AWGN variance in the same normalized units as the input IQ."""
    if not _finite_number(payload_rms) or payload_rms <= 0:
        raise ValueError("payloadRms must be finite and positive")
    temperature = noise_w = noise_dbw = noise_density_dbw_hz = None
    reference_snr = float(config.reference_snr_db)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        reference_fspl = 20 * np.log10(4 * np.pi * config.reference_range_m * config.carrier_hz / C)
        if config.noise_model == "link_budget":
            temperature = config.antenna_temperature_k + 290. * (np.power(10., config.noise_figure_db / 10.) - 1.)
            noise_w = BOLTZMANN * temperature * FS
            noise_dbw = 10 * np.log10(noise_w)
            noise_density_dbw_hz = 10 * np.log10(BOLTZMANN * temperature)
            reference_snr = config.eirp_dbw + config.receive_gain_dbi - reference_fspl - noise_dbw
        normalized_noise = np.square(float(payload_rms)) * np.power(10., -reference_snr / 10.)
    if not np.isfinite(reference_fspl) or not np.isfinite(reference_snr) or not np.isfinite(normalized_noise) or normalized_noise <= 0:
        raise ValueError("Channel noise parameters exceed the supported numeric range")
    if temperature is not None and (not np.isfinite(temperature) or temperature <= 0 or not np.isfinite(noise_w) or noise_w <= 0):
        raise ValueError("Link budget produces invalid system temperature or noise power")
    component_sigma = np.sqrt(normalized_noise / 2.)
    if component_sigma < np.finfo(np.float32).tiny or component_sigma > np.finfo(np.float32).max / 32:
        raise ValueError("Noise amplitude exceeds the supported complex64 numeric range")
    return {
        "effective_reference_snr_db": float(reference_snr),
        "reference_fspl_db": float(reference_fspl),
        "noise_power": float(normalized_noise),
        "normalized_noise_power": float(normalized_noise),
        "noise_equivalent_bandwidth_hz": float(FS),
        "system_temperature_k": None if temperature is None else float(temperature),
        "thermal_noise_power_w": None if noise_w is None else float(noise_w),
        "thermal_noise_power_dbw": None if noise_dbw is None else float(noise_dbw),
        "noise_density_dbw_hz": None if noise_density_dbw_hz is None else float(noise_density_dbw_hz),
    }


def tap_profile(config):
    """TR normalized delays scaled by desired RMS DS, before test-profile quantization."""
    if config.profile in {"baseline", "open_los"}:
        return dict(name="single_los", delays_s=[0.], mean_powers=[1.],
                    component_delays_s=[0.], component_mean_powers=[1.],
                    k_factor_db=None, requested_delay_spread_s=0., rms_delay_spread_s=0.)
    if config.profile == "los_multipath":
        spread = 5e-9 if config.delay_spread_s is None else config.delay_spread_s
        normalized_delays = np.array([0., 0., 14.8124])
        component_powers = np.power(10., np.array([-.394, -10.618, -23.373]) / 10.)
        name, k_factor = "NTN-TDL-C", 10.224
    else:
        spread = 100e-9 if config.delay_spread_s is None else config.delay_spread_s
        normalized_delays = np.array([0., 1.0811, 2.8416])
        component_powers = np.power(10., np.array([0., -4.675, -6.482]) / 10.)
        name, k_factor = "NTN-TDL-A", None
    component_powers /= component_powers.sum()
    component_delays = normalized_delays * spread
    delays = np.unique(component_delays)
    powers = np.array([component_powers[component_delays == delay].sum() for delay in delays])
    mean_delay = float(np.dot(delays, powers))
    rms = float(np.sqrt(np.dot((delays - mean_delay)**2, powers)))
    return dict(name=name, delays_s=delays.tolist(), mean_powers=powers.tolist(),
                component_delays_s=component_delays.tolist(), component_mean_powers=component_powers.tolist(),
                k_factor_db=k_factor, requested_delay_spread_s=float(spread), rms_delay_spread_s=rms)


def _rng(seed, stream, component=0):
    return np.random.default_rng(np.random.SeedSequence([int(seed), stream, component]))


def _diffuse_fading(times, config, reference_time_s, component):
    """Proper complex Gaussian SoS approximation to isotropic local scattering."""
    rng = _rng(config.seed, 701, component)
    angles = rng.uniform(0., 2 * np.pi, config.sos_terms)
    amplitudes = (rng.standard_normal(config.sos_terms) + 1j * rng.standard_normal(config.sos_terms)) / np.sqrt(2 * config.sos_terms)
    if config.local_doppler_hz == 0:
        return np.full(times.shape, amplitudes.sum(), dtype=np.complex128)
    relative = times - reference_time_s
    coefficients = np.zeros(times.shape, dtype=np.complex128)
    for angle, amplitude in zip(angles, amplitudes):
        frequency = config.local_doppler_hz * np.cos(angle)
        coefficients += amplitude * np.exp(2j * np.pi * frequency * relative)
    return coefficients


def tap_coefficients(times, config, reference_time_s):
    """Return (tap, time) coefficients with unit total ensemble mean power.

    A fixed seed defines one continuous pass realization. Frame index and worker
    order never enter the fading process. Excess-delay carrier phase is applied
    once in generate_ntn, separately from these stochastic coefficients.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or not _finite_number(reference_time_s):
        raise ValueError("Fading times and reference time must be finite")
    profile = tap_profile(config)
    if config.profile in {"baseline", "open_los"}:
        return np.ones((1, len(times)), dtype=np.complex128)
    powers = profile["component_mean_powers"]
    if config.profile == "los_multipath":
        first = np.sqrt(powers[0]) + np.sqrt(powers[1]) * _diffuse_fading(times, config, reference_time_s, 0)
        second = np.sqrt(powers[2]) * _diffuse_fading(times, config, reference_time_s, 1)
        return np.vstack((first, second))
    return np.vstack([np.sqrt(power) * _diffuse_fading(times, config, reference_time_s, i)
                      for i, power in enumerate(powers)])


def shadow_standard_normal(times, config, reference_time_s):
    """Stationary Gaussian OU grid with variance-preserving continuous interpolation.

    Both directions start from one stationary sample at the reference time.
    Regenerating deterministic innovation prefixes makes arbitrary query order
    and separate worker processes produce identical values at matching times.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or not _finite_number(reference_time_s):
        raise ValueError("Shadow times and reference time must be finite")
    if not len(times):
        return np.array([], dtype=float)
    grid_position = (times - reference_time_s) / config.shadow_grid_s
    lower = np.floor(grid_position).astype(np.int64)
    fraction = grid_position - lower
    indices = np.r_[lower, lower + 1]
    alpha = np.exp(-config.shadow_grid_s / config.shadow_correlation_s)
    beta = np.sqrt(-np.expm1(-2 * config.shadow_grid_s / config.shadow_correlation_s))
    anchor = float(_rng(config.seed, 801).standard_normal())
    values = np.full(len(indices), anchor)
    for sign, stream in ((1, 802), (-1, 803)):
        selected = indices * sign > 0
        if not np.any(selected):
            continue
        count = int(np.max(indices[selected] * sign))
        innovations = _rng(config.seed, stream).standard_normal(count)
        path, _ = lfilter([beta], [1., -alpha], innovations, zi=[alpha * anchor])
        values[selected] = path[indices[selected] * sign - 1]
    left, right = np.split(values, 2)
    interpolated = (1 - fraction) * left + fraction * right
    variance = (1 - fraction)**2 + fraction**2 + 2 * fraction * (1 - fraction) * alpha
    return interpolated / np.sqrt(variance)


def shadow_parameters(elevation_deg, config):
    """Nearest 10-degree TR table entry, clamped and explicitly reported at edges."""
    elevation = np.asarray(elevation_deg, dtype=float)
    if not np.isfinite(elevation).all():
        raise ValueError("Elevation must be finite")
    index = np.abs(elevation[..., None] - ELEVATIONS_DEG).argmin(axis=-1)
    if config.profile in {"baseline", "open_los"}:
        sigma = np.zeros_like(elevation)
        clutter = np.zeros_like(elevation)
    else:
        table = SHADOW_TABLES[config.environment]
        sigma = np.asarray(table["nlos" if config.profile == "nlos" else "los"])[index]
        clutter = np.asarray(table["clutter"])[index] if config.profile == "nlos" else np.zeros_like(elevation)
    return sigma, clutter, ELEVATIONS_DEG[index], (elevation < 10.) | (elevation > 90.)


def elevation_degrees(satellite_positions, receiver):
    """Geodetic WGS84 up direction at the fixed ground receiver."""
    receiver = np.asarray(receiver, dtype=float)
    x, y, z = receiver
    horizontal = np.hypot(x, y)
    if np.linalg.norm(receiver) == 0:
        raise ValueError("Receiver must have a defined terrestrial position")
    a = 6378137.
    b = a * (1 - 1 / 298.257223563)
    e2 = 1 - (b / a)**2
    ep2 = (a / b)**2 - 1
    theta = np.arctan2(z * a, horizontal * b)
    latitude = np.arctan2(z + ep2 * b * np.sin(theta)**3,
                          horizontal - e2 * a * np.cos(theta)**3)
    longitude = np.arctan2(y, x)
    up = np.array([np.cos(latitude) * np.cos(longitude),
                   np.cos(latitude) * np.sin(longitude), np.sin(latitude)])
    delta = np.asarray(satellite_positions) - receiver
    ranges = np.linalg.norm(delta, axis=-1)
    return np.rad2deg(np.arcsin(np.clip(delta @ up / ranges, -1., 1.)))


def _validate_generation(index, launch, frame, receiver, reference_time_s, carrier_hz):
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0:
        raise ValueError("Frame index must be a nonnegative integer")
    if not _finite_number(launch) or not _finite_number(reference_time_s):
        raise ValueError("Launch and reference times must be finite")
    for name, expected in (("fs", FS), ("fc", carrier_hz)):
        if frame["config"].get(name) != expected:
            raise ValueError(f"Channel context requires {name}={expected}")
    receiver = np.asarray(receiver, dtype=float)
    tx = np.asarray(frame["txIQ"])
    if receiver.shape != (3,) or not np.isfinite(receiver).all():
        raise ValueError("Receiver position must contain three finite ECEF coordinates")
    if tx.ndim != 1 or len(tx) == 0 or not np.isfinite(tx).all():
        raise ValueError("Transmit IQ must be a nonempty finite vector")


def generate_ntn(index, launch, frame, pod, truth_position, tle_orbits,
                 phase_reference_m, config, reference_time_s):
    """Generate a channel realization and diagnostics without frame-power rescaling."""
    if isinstance(config, dict):
        config = ChannelConfig.from_dict(config)
    config.validate()
    _validate_generation(index, launch, frame, truth_position, reference_time_s, config.carrier_hz)
    if not _finite_number(phase_reference_m):
        raise ValueError("Carrier phase reference must be finite")
    noise = noise_parameters(config, frame["config"]["payloadRms"])
    profile = tap_profile(config)
    diagnostics = dict(profile=config.profile, environment=config.environment,
                       propagation_geometry=config.propagation_geometry, carrier_hz=config.carrier_hz,
                       noise_model=config.noise_model, channel_seed=int(config.seed),
                       awgn_seed=int(SEED + index), reference_time_s=float(reference_time_s),
                       reference_range_m=float(config.reference_range_m),
                       reference_snr_db=float(noise["effective_reference_snr_db"]),
                       local_doppler_hz=float(config.local_doppler_hz),
                       shadow_correlation_s=float(config.shadow_correlation_s),
                       shadow_grid_s=float(config.shadow_grid_s),
                       tap_delays_s=profile["delays_s"], tap_mean_powers=profile["mean_powers"],
                       tap_component_mean_powers=profile["component_mean_powers"],
                       k_factor_db=profile["k_factor_db"],
                       rms_delay_spread_s=profile["rms_delay_spread_s"],
                       tdl_profile=profile["name"], **noise)
    if config.profile == "baseline":
        iq, t0 = generate(index, launch, frame, pod, truth_position, tle_orbits,
                          phase_reference_m, snr_db=config.reference_snr_db)
        if not np.isfinite(iq).all():
            raise ValueError("Legacy generator produced nonfinite complex64 IQ")
        diagnostics.update(baseline_bit_exact=bool(config.reference_snr_db == SNR_DB and config.carrier_hz == FC),
                           legacy_generator_bit_exact=True, range_scaling_applied=False,
                           shadow_db=0., clutter_db=0., ensemble_snr_db=float(config.reference_snr_db))
        return iq, t0, diagnostics

    tx = np.asarray(frame["txIQ"])
    delays = np.asarray(profile["delays_s"])
    t0, count = receive_window(launch, len(tx), tle_orbits)
    count += int(np.ceil(delays.max() * FS))
    times = t0 + np.arange(count) / FS
    if config.propagation_geometry == "light_time":
        positions, ranges, rates = waveform_light_time_geometry(pod, times, truth_position)
    else:
        positions, velocities = pod.state(times)
        ranges, rates = geometry(positions, velocities, truth_position)
    if not np.isfinite(ranges).all() or np.any(ranges <= 0):
        raise ValueError("Orbit produced invalid propagation ranges")
    source_positions = ((times - launch) - ranges / C) * FS
    # floor(position)+[-96,96] covers every nonzero finite-buffer sinc term.
    active = (source_positions >= -96) & (source_positions - delays.max() * FS < len(tx) + 96)
    if not np.any(active) or active[0] or active[-1]:
        raise ValueError("Receive window does not contain the complete delayed channel output")
    active_times = times[active]
    active_ranges = ranges[active]
    active_source = source_positions[active]
    elevation = elevation_degrees(positions[active], truth_position)
    sigma_shadow, clutter, table_elevation, clamped = shadow_parameters(elevation, config)
    if config.profile == "open_los":
        shadow = np.zeros(len(active_times))
    else:
        shadow = sigma_shadow * shadow_standard_normal(active_times, config, reference_time_s)
    amplitude = (config.reference_range_m / active_ranges) * np.power(10., -(shadow + clutter + config.extra_loss_db) / 20.)
    coefficients = tap_coefficients(active_times, config, reference_time_s)
    combined = np.zeros(len(active_times), dtype=np.complex128)
    for i, delay in enumerate(delays):
        delayed_positions = active_source - delay * FS
        support = (delayed_positions >= -96) & (delayed_positions < len(tx) + 96)
        excess_phase = np.exp(-2j * np.pi * config.carrier_hz * delay)
        combined[support] += coefficients[i, support] * excess_phase * sample(tx, delayed_positions[support])
    geometric_phase = np.exp(-2j * np.pi * config.carrier_hz / C * (active_ranges - phase_reference_m))
    signal = amplitude * geometric_phase * combined
    if not np.isfinite(signal).all():
        raise ValueError("Channel gain produced nonfinite IQ")
    rng = np.random.default_rng(SEED + index)
    sigma_noise = np.sqrt(noise["noise_power"] / 2.)
    iq = (sigma_noise * (rng.standard_normal(count) + 1j * rng.standard_normal(count))).astype(np.complex64)
    payload_begin = int(frame.get("meta", {}).get("offsets", {}).get("payload", 0))
    c = frame["config"]
    payload_length = int(c["m"] * (c["n"] + c["cp"])) if all(key in c for key in ("m", "n", "cp")) else len(tx) - payload_begin
    payload = (active_source >= payload_begin) & (active_source < payload_begin + payload_length)
    if not np.any(payload):
        raise ValueError("Receive window contains no payload samples")
    measured_noise = float(np.mean(abs(iq[active][payload].astype(np.complex128))**2))
    measured_signal = float(np.mean(abs(signal[payload])**2))
    iq[active] += signal.astype(np.complex64)
    if not np.isfinite(iq).all():
        raise ValueError("Channel output exceeds the finite complex64 numeric range")
    center = int(np.flatnonzero(payload)[len(np.flatnonzero(payload)) // 2])
    range_center = float(active_ranges[center])
    gain_db = float(20 * np.log10(config.reference_range_m / range_center))
    fspl_db = float(20 * np.log10(4 * np.pi * range_center * config.carrier_hz / C))
    loss_db = float(shadow[center] + clutter[center] + config.extra_loss_db)
    received_dbw = cn0 = None
    if config.noise_model == "link_budget":
        received_dbw = float(config.eirp_dbw + config.receive_gain_dbi - fspl_db - loss_db)
        cn0 = float(received_dbw - noise["noise_density_dbw_hz"])
    diagnostics.update(
        baseline_bit_exact=False, range_scaling_applied=True,
        diagnostic_time_s=float(active_times[center]), range_m=range_center,
        range_min_m=float(active_ranges.min()), range_max_m=float(active_ranges.max()),
        range_rate_mps=float(rates[active][center]), elevation_deg=float(elevation[center]),
        elevation_min_deg=float(elevation.min()), elevation_max_deg=float(elevation.max()),
        table_elevation_deg=float(table_elevation[center]), table_elevation_clamped=bool(np.any(clamped)),
        below_horizon=bool(np.any(elevation < 0)), fspl_db=fspl_db, reference_gain_db=gain_db,
        shadow_db=float(shadow[center]), shadow_sigma_db=float(sigma_shadow[center]),
        clutter_db=float(clutter[center]), extra_loss_db=float(config.extra_loss_db),
        ensemble_snr_db=float(noise["effective_reference_snr_db"] + gain_db - loss_db),
        measured_signal_power=measured_signal, measured_noise_power=measured_noise,
        measured_snr_db=None if measured_signal <= 0 else float(10 * np.log10(measured_signal / measured_noise)),
        instantaneous_tap_power=float(np.sum(abs(coefficients[:, center])**2)),
        received_ensemble_power_dbw=received_dbw, cn0_dbhz=cn0,
        eirp_dbw=config.eirp_dbw, receive_gain_dbi=float(config.receive_gain_dbi),
        noise_figure_db=float(config.noise_figure_db), antenna_temperature_k=float(config.antenna_temperature_k),
        sample_count=int(count), interpolation_half_width=96,
    )
    return iq, t0, diagnostics
