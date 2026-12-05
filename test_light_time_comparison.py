import numpy as np
from scipy.interpolate import CubicHermiteSpline

from common import C, FC
from solve_light_time_comparison import DATA, PairedFit, read_json


def test_clock_and_site_recovery_with_distinct_observation_times():
    # Use the same Hermite interpolation as the POD archive without ephemeris downloads.
    with np.load(DATA / "orbits.npz") as archive:
        spline = CubicHermiteSpline(archive["pod_t"], archive["pod_p"], archive["pod_v"],
                                    extrapolate=False)

    class Pod:
        def state(self, t):
            return spline(t), spline(t, 1)

    meta = read_json(DATA / "pass.json")
    reference = meta["start_s"]
    times = reference + np.linspace(130.4, 526.4, 92)
    obs = dict(range_times=times + .0011, times=times,
               pseudorange=np.zeros_like(times), frequency=np.zeros_like(times),
               range_variance=np.full_like(times, .05**2), frequency_variance=np.full_like(times, 6.**2))
    fit = PairedFit(Pod(), obs, len(times), reference)
    lonlat = meta["truth_llh"][:2]
    range_m, doppler_hz = fit.observables("light_time", lonlat)
    bias_m, drift_mps = 12.3, -.035
    fit.yr[:] = range_m + bias_m + drift_mps*fit.dt
    fit.yf[:] = doppler_hz - FC/C*drift_mps
    starts = fit.starts()
    corrected = fit.fit("light_time", starts)
    old = fit.fit("same_epoch", starts)
    assert np.allclose([corrected["longitude_deg"], corrected["latitude_deg"]],
                       lonlat, atol=1e-9, rtol=0)
    assert abs(corrected["bias_ref_m"] - bias_m) < 1e-6
    assert abs(corrected["drift_mps"] - drift_mps) < 1e-8
    assert abs(old["bias_ref_m"] - bias_m) > 1
    assert old["weighted_cost"] > corrected["weighted_cost"]
