"""Post-run orbit comparison and Doppler-model check; all velocities are Earth-fixed."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np
from scipy.interpolate import CubicHermiteSpline

from common import C, FC, ROOT, dump, geometry, point


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def compare_model(pod, tle, times, station, fitted, bias, measured):
    p, v = pod(times), pod(times, 1)
    q, w = tle(times), tle(times, 1)
    def sight(position):
        delta = position - station
        return delta / np.linalg.norm(delta, axis=1)[:, None]
    u, s = sight(p), sight(q)
    # Exact difference s.w - u.v = (s-u).v + s.(w-v).
    direction = -FC/C * np.sum((s-u)*v, axis=1)
    speed = -FC/C * np.sum(s*(w-v), axis=1)
    ideal = -FC/C * geometry(p, v, station)[1]
    true_model = -FC/C * geometry(q, w, station)[1]
    fit_model = -FC/C * geometry(q, w, fitted)[1] + bias
    np.testing.assert_allclose(direction + speed, true_model - ideal, atol=1e-8, rtol=0)
    return dict(frames=len(times), true_site_model_minus_pod_rms_hz=rms(true_model-ideal),
                sight_direction_term_rms_hz=rms(direction), velocity_term_rms_hz=rms(speed),
                measured_minus_pod_rms_hz=rms(measured-ideal),
                fitted_model_minus_measured_rms_hz=rms(fit_model-measured))


def main():
    out = ROOT / "results_pilot"
    meta = json.loads((ROOT / "data/pass.json").read_text())
    solutions = json.loads((out / "position_summary.json").read_text())
    with (out / "observations.csv").open() as stream:
        observations = list(csv.DictReader(stream))
    with np.load(ROOT / "data/orbits.npz") as archive:
        orbits = {k: CubicHermiteSpline(archive[k+"_t"], archive[k+"_p"], archive[k+"_v"],
                                       extrapolate=False) for k in ("pod", "tle7", "tle14")}
    # Uniform 0.2-s common grid plus the exact setting epoch.
    elapsed = np.r_[np.arange(0, meta["duration_s"], .2), meta["duration_s"]]
    times = meta["start_s"] + elapsed
    station = point(*meta["truth_llh"])
    lon, lat = np.deg2rad(meta["truth_llh"][:2])
    sl, cl, sp, cp = np.sin(lon), np.cos(lon), np.sin(lat), np.cos(lat)
    enu = np.array([[-sl, cl, 0], [-sp*cl, -sp*sl, cp], [cp*cl, cp*sl, sp]])
    pod = orbits["pod"]
    series, summary = {}, {}
    with (out / "orbit_errors.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "utc_seconds_of_day", "elapsed_s", "pos_e_km", "pos_n_km",
                         "pos_u_km", "pos_norm_km", "vel_e_m_s", "vel_n_m_s", "vel_u_m_s", "vel_norm_m_s"])
        for key in ("tle7", "tle14"):
            tle = orbits[key]
            dr = (tle(times) - pod(times)) / 1000
            dv = tle(times, 1) - pod(times, 1)
            cols = []
            for delta in (dr, dv):
                projected = delta @ enu.T
                norm = np.linalg.norm(delta, axis=1)
                assert np.isfinite(delta).all()
                np.testing.assert_allclose(np.linalg.norm(projected, axis=1), norm)
                cols.append(np.column_stack([projected, norm]))
            series[key] = cols
            for row in np.column_stack([times, elapsed, *cols]):
                writer.writerow([key, *row])
            last = solutions[key]["last_valid"]
            valid = [r for r in observations if r["group"] == key and r["status"] == "ok"
                     and float(r["time_s"]) <= meta["start_s"] + last["elapsed_s"]]
            assert len(valid) == last["observation_count"]
            model = compare_model(pod, tle, np.array([float(r["time_s"]) for r in valid]),
                                  station, point(last["longitude_deg"], last["latitude_deg"], meta["truth_llh"][2]),
                                  last["frequency_bias_hz"], np.array([float(r["observed_hz"]) for r in valid]))
            along = np.sum(dr * pod(times, 1), axis=1) / np.linalg.norm(pod(times, 1), axis=1)
            summary[key] = dict(position_norm_rms_km=rms(cols[0][:,3]), speed_vector_error_rms_m_s=rms(cols[1][:,3]),
                                north_position_range_km=[min(cols[0][:,1]), max(cols[0][:,1])],
                                ecef_track_projection_range_km=[min(along), max(along)], **model)
    dump(out / "orbit_errors_summary.json", summary)
    print(json.dumps(summary, indent=2))

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts), None)
    def label(zh, en):
        return zh if font else en
    plt.rcParams.update({"font.family": font or "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.7), sharex=True, sharey="row")
    fig.subplots_adjust(left=.09, right=.98, bottom=.11, top=.78, wspace=.10, hspace=.17)
    names = [label("东向", "East"), label("北向", "North"), label("天向", "Up"), label("三维模长", "3-D norm")]
    for j, (key, values) in enumerate(series.items()):
        age = meta["selected_tles"][key]["age_days"]
        axes[0,j].set_title(label(f"{age:.3f} 天旧 TLE", f"{age:.3f}-day TLE"), loc="left")
        for ax, data in zip(axes[:,j], values):
            ax.axhline(0, color=".75", lw=.7)
            for i, (color, style) in enumerate(zip(("#5D7891", "#007B75", "#C46A25", "#232833"),
                                                    ("-.", "-", "--", ":"))):
                ax.plot(elapsed, data[:,i], color=color, ls=style, lw=1.7, label=names[i])
            ax.set_xlim(0, elapsed[-1])
            ax.grid(axis="y", alpha=.16)
        axes[1,j].set_xlabel(label("过境起点后的时间（s）", "Time since rise (s)"))
    axes[0,0].set_ylabel(label("位置误差（km）", "Position error (km)"))
    axes[1,0].set_ylabel(label("速度误差（m/s）", "Velocity error (m/s)"))
    fig.suptitle(label("SWARM-C 过境轨道误差（TLE − POD）", "SWARM-C orbit errors (TLE minus POD)"),
                 fontsize=15, y=.975)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5,.915), ncol=4, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"orbit_errors.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
