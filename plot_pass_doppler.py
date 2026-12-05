"""Compare receiver observations to the precompensation prediction and POD orbit."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.interpolate import CubicHermiteSpline

from common import C, FC, ROOT, geometry, point


def orbit_doppler(archive, key, times, station):
    orbit = CubicHermiteSpline(archive[key + "_t"], archive[key + "_p"],
                               archive[key + "_v"], extrapolate=False)
    rate = geometry(orbit(times), orbit(times, 1), station)[1]
    assert np.isfinite(rate).all()
    return -FC / C * rate


def main():
    out = ROOT / "results_pilot"
    meta = json.loads((ROOT / "data/pass.json").read_text())
    validation = json.loads((out / "frequency_validation.json").read_text())
    with (out / "observations.csv").open() as stream:
        observations = list(csv.DictReader(stream))
    with np.load(ROOT / "data/orbits.npz") as archive:
        panels = {}
        records = []
        for group in ("tle7", "tle14"):
            rows = sorted((r for r in observations if r["group"] == group),
                          key=lambda r: int(r["index"]))
            good = np.array([r["status"] == "ok" for r in rows])
            # Use scheduled time for model-only values on frames with no measurement epoch.
            t = np.array([float(r["time_s"] or r["launch_s"]) for r in rows])
            elapsed = t - meta["start_s"]
            truth = orbit_doppler(archive, "pod", t, point(*meta["truth_llh"]))
            prediction = orbit_doppler(archive, group, t, point(*meta["reference_llh"]))
            def column(name):
                return np.array([float(r[name]) if ok else np.nan for r, ok in zip(rows, good)])
            observed = column("observed_hz")
            residual = column("pilot_residual_rx_hz")
            np.testing.assert_allclose(prediction[good], column("predicted_hz")[good], atol=1e-7, rtol=0)
            np.testing.assert_allclose(observed[good], (prediction + residual)[good], atol=1e-7, rtol=0)
            error = observed - truth
            rmse = np.sqrt(np.nanmean(error**2))
            assert good.sum() == validation[group]["n"]
            np.testing.assert_allclose(rmse, validation[group]["frequency_rmse_hz"], atol=1e-8, rtol=0)
            panels[group] = (elapsed, truth, prediction, observed, error, rmse, good.sum())
            print(group, "TLE / observation RMSE (Hz)", np.sqrt(np.mean((prediction[good]-truth[good])**2)), rmse)
            for i, r in enumerate(rows):
                records.append((group, r["index"], r["status"], "measurement" if good[i] else "launch",
                                t[i], elapsed[i], prediction[i], truth[i], residual[i] if good[i] else "",
                                observed[i] if good[i] else "", error[i] if good[i] else ""))
    with (out / "pass_doppler.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group", "index", "status", "epoch_basis", "utc_seconds_of_day", "elapsed_s",
                         "tle_prediction_hz", "pod_truth_hz", "pilot_residual_rx_hz", "observed_hz",
                         "observed_minus_pod_hz"))
        writer.writerows(records)

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    chinese_font = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in fonts), None)
    def label(zh, en):
        return zh if chinese_font else en
    plt.rcParams.update({"font.family": chinese_font or "DejaVu Sans", "pdf.fonttype": 42,
                         "font.size": 9, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.unicode_minus": False, "legend.frameon": False})
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.086, right=.975, top=.78, bottom=.115, hspace=.21, wspace=.12)
    blue = "#166592"
    for j, (group, (t, truth, prediction, observed, error, rmse, n)) in enumerate(panels.items()):
        ax, diff = axes[:, j]
        age = meta["selected_tles"][group]["age_days"]
        ax.set_title(label(f"{age:.3f} 天旧 TLE", f"{age:.3f}-day TLE"), loc="left", fontsize=11)
        pod_line, = ax.plot(t, truth / 1000, color="#343A40", lw=2.6, label=label("POD 真值", "POD truth"))
        tle_line, = ax.plot(t, prediction / 1000, color="#C26C22", lw=1.1, ls=(0,(5,3)),
                            label=label("TLE 预测", "TLE prediction"), zorder=4)
        obs_line, = ax.plot(t, observed / 1000, color=blue, lw=.65, marker="o", ms=3.3,
                            markerfacecolor="white", markevery=113, zorder=3,
                            label=label("观测（TLE 预测＋OTFS 导频残差）", "Observation (TLE + OTFS pilot residual)"))
        diff.axhline(0, color="#414951", lw=.75)
        diff.scatter(t, error, s=2, color=blue, alpha=.65, linewidths=0)
        diff.set_title(f"RMSE  {rmse:.2f} Hz     ·     n = {n}", loc="left", fontsize=9)
        for a in (ax, diff):
            a.grid(axis="y", alpha=.19)
            a.set_axisbelow(True)
            a.set_xlim(0, meta["duration_s"])
        diff.set_xticks(np.arange(0, 601, 100))
        diff.set_xlabel(label("过境起点后的时间（s）", "Time since rise (s)"))
    axes[0,0].set_ylabel(label("多普勒频移（kHz）", "Doppler shift (kHz)"))
    axes[1,0].set_ylabel(label("观测值 − POD 真值（Hz）", "Observation − POD (Hz)"))
    fig.suptitle(label("SWARM-C 丰台过境的多普勒频移", "Doppler shift during the SWARM-C pass over Fengtai"),
                 y=.98, fontsize=14)
    fig.legend(handles=[tle_line, obs_line, pod_line], loc="upper center",
               bbox_to_anchor=(.5,.928), ncol=3, columnspacing=2.3)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"pass_doppler.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
