"""Compare propagation models on one frozen Wuhan observation stream and solver orbit."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import least_squares

from common import C, FC, ROOT, digest, dump, geometry, point
from light_time_geometry import light_time_geometry
from positioning_joint import _profile_clock, grid_candidates_joint, parameter_bounds
from solve_ntn_positions import evaluate_positions, joint_observations


MODELS = ("same_epoch", "light_time")
DATA = ROOT / "data/tle_age_comparison"
PERIOD = .2


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


class PairedFit:
    """One immutable observation prefix with separate range and frequency epochs."""

    def __init__(self, orbit, observations, count, reference):
        self.orbit = orbit
        self.reference = reference
        self.tr = observations["range_times"][:count]
        self.tf = observations["times"][:count]
        self.yr = observations["pseudorange"][:count]
        self.yf = observations["frequency"][:count]
        self.vr = observations["range_variance"][:count]
        self.vf = observations["frequency_variance"][:count]
        self.pr, _ = orbit.state(self.tr)
        self.pf, self.vel = orbit.state(self.tf)
        self.dt = self.tr - reference
        self.low, self.high = parameter_bounds()

    def observables(self, model, xy):
        station = point(*xy)
        if model == "same_epoch":
            distance = np.linalg.norm(self.pr - station, axis=1)
            _, rate = geometry(self.pf, self.vel, station)
        elif model == "light_time":
            _, distance, _ = light_time_geometry(self.orbit, self.tr, station)
            _, _, rate = light_time_geometry(self.orbit, self.tf, station)
        else:
            raise ValueError(f"Unknown propagation model {model}")
        return distance, -FC / C * rate

    def profile(self, dr, df):
        _, bias, drift = _profile_clock(dr, df, self.dt, 1/self.vr, 1/self.vf,
                                       FC/C, self.high[2], self.high[3])
        return bias, drift

    def residual(self, xy, model):
        r, f = self.observables(model, xy)
        dr, df = self.yr - r, self.yf - f
        bias, drift = self.profile(dr, df)
        return dr - bias - drift*self.dt, df + FC/C*drift, bias, drift

    def starts(self):
        return grid_candidates_joint(self.yr, self.vr, self.tr, self.pr,
                                     self.yf, self.vf, self.pf, self.vel, self.reference)

    def fit(self, model, starts):
        def whitened(xy):
            dr, df, _, _ = self.residual(xy, model)
            return np.r_[dr/np.sqrt(self.vr), df/np.sqrt(self.vf)]

        fits = [least_squares(whitened, start[:2], bounds=(self.low[:2], self.high[:2]),
                              jac="3-point", diff_step=1e-7, ftol=1e-12, xtol=1e-12,
                              gtol=1e-12) for start in starts]
        valid = [fit for fit in fits if fit.success and np.isfinite(fit.cost)]
        if not valid:
            raise RuntimeError(f"All {len(starts)} starts failed for {model}")
        best = min(valid, key=lambda fit: fit.cost)
        dr, df, bias, drift = self.residual(best.x, model)
        state = np.r_[best.x, bias, drift]
        margin = np.minimum(state - self.low, self.high - state) / (self.high - self.low)
        return dict(model=model, status="ok", observation_count=len(dr),
                    longitude_deg=float(best.x[0]), latitude_deg=float(best.x[1]),
                    bias_ref_m=float(bias), bias_ref_ns=float(bias/C*1e9),
                    drift_mps=float(drift), drift_ns_per_s=float(drift/C*1e9),
                    bias_last_obs_m=float(bias + drift*self.dt[-1]),
                    range_residual_rms_m=rms(dr), doppler_residual_rms_hz=rms(df),
                    weighted_cost=float(2*best.cost), successful_starts=len(valid),
                    bound_active=bool(np.min(margin) < 1e-6))

    def geometry_audit(self, truth_xy):
        # Diagnostic only, after both positions have already been estimated.
        old_r, old_f = self.observables("same_epoch", truth_xy)
        new_r, new_f = self.observables("light_time", truth_xy)
        dr, df = new_r-old_r, new_f-old_f
        bias, drift = self.profile(dr, df)
        return dict(difference="light_time minus same_epoch at known station",
                    range_min_m=float(dr.min()), range_max_m=float(dr.max()),
                    range_rms_m=rms(dr), doppler_rms_hz=rms(df),
                    fixed_station_clock_projection_bias_m=float(bias),
                    fixed_station_clock_projection_drift_mps=float(drift),
                    rms_after_clock_projection_m=rms(dr-bias-drift*self.dt),
                    rms_after_clock_projection_hz=rms(df+FC/C*drift))


def compare(orbit, paired, indices, meta, interval):
    reference = meta["start_s"]
    duration = math.ceil(max(indices[-1]*PERIOD, paired["availability_times"][-1]-reference))
    start = math.ceil(indices[0]*PERIOD+30)
    deadlines = sorted(set([*range(start, duration, interval), duration]))
    rows = []
    for deadline in deadlines:
        n = int(np.searchsorted(paired["availability_times"], reference + deadline, side="right"))
        if n < 4:
            continue
        problem = PairedFit(orbit, paired, n, reference)
        starts = problem.starts()
        for model in MODELS:
            rows.append(dict(elapsed_s=deadline, **problem.fit(model, starts)))
    if not rows or rows[-1]["observation_count"] != len(paired["times"]):
        raise ValueError("Terminal comparison requires all paired observations")
    evaluate_positions(rows, meta["truth_llh"])
    for row in rows:
        row["horizontal_error_m"] = 1000*row.pop("horizontal_error_km")
    audit = problem.geometry_audit(meta["truth_llh"][:2])
    old, new = rows[-2:]
    delta = {k: old[k] - new[k] for k in ("east_error_m", "north_error_m",
                                           "bias_ref_m", "bias_ref_ns", "drift_mps",
                                           "drift_ns_per_s", "bias_last_obs_m")}
    delta["horizontal_separation_m"] = float(np.hypot(delta["east_error_m"], delta["north_error_m"]))
    return rows, audit, delta


def plot(path, rows, first_launch_elapsed, orbit_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.8, 6.1), constrained_layout=True)
    for model, label in zip(MODELS, (f"Same-epoch {orbit_label}", f"Light-time {orbit_label}")):
        selected = [r for r in rows if r["model"] == model]
        time = [r["elapsed_s"]-first_launch_elapsed for r in selected]
        for ax, key in zip(axes, ("horizontal_error_m", "bias_ref_ns")):
            ax.plot(time, [r[key] for r in selected], "o-", label=label, markersize=4)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Horizontal error (m)")
    axes[1].set_ylabel("Clock bias at pass start (ns)")
    axes[1].set_xlabel("Seconds since first selected launch")
    axes[0].legend()
    for ax in axes:
        ax.grid(True, which="both", alpha=.25)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    from orbits import Orbit
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--interval-s", type=int, default=30)
    parser.add_argument("--group", default="tle1", help="Receiver TLE precompensation group")
    parser.add_argument("--solver-ephemeris", choices=("pod", "tle1", "tle3", "tle7", "tle14"),
                        default="pod", help="Orbit used in both final positioning models")
    args = parser.parse_args()
    source, out = args.input.resolve(), args.out.resolve()
    if out.exists() or args.interval_s < 1:
        parser.error("Choose a new result directory and a positive interval")
    run = read_json(source / "run_manifest.json")
    checksum = digest(source / "observations.csv")
    if (run["status"] != "complete" or run["channel_config"].get("propagation_geometry") != "light_time"
            or run["outputs"]["observations.csv"] != checksum or args.group not in run["groups"]):
        raise ValueError("Expected a completed and checksum-verified light-time receiver run")
    with (source / "observations.csv").open(newline="", encoding="utf-8") as stream:
        obs = [row for row in csv.DictReader(stream) if row["group"] == args.group]
    indices = sorted(int(row["index"]) for row in obs)
    if not indices or indices != run["selected_indices"] or len(indices) != len(set(indices)):
        raise ValueError("Receiver rows do not match selected frame indices")
    paired = joint_observations(obs, args.group, PERIOD)
    if len(paired["times"]) != run["measurement_counts"][args.group]["paired_valid"]:
        raise ValueError("Paired observation count mismatch")
    inputs = run["signature"]["files"]
    pass_file = DATA / "pass.json"
    archive_file = DATA / "orbits.npz"
    orbit_hash = digest(archive_file)
    if (digest(pass_file) != inputs[pass_file.relative_to(ROOT).as_posix()]
            or orbit_hash != inputs[archive_file.relative_to(ROOT).as_posix()]):
        raise ValueError("Orbit archive or pass metadata differs from the frozen receiver run")
    meta = read_json(pass_file)
    key = args.solver_ephemeris
    tle = meta["selected_tles"].get(key)
    if key != "pod" and (not tle or digest(ROOT / tle["file"]) != tle["sha256"]):
        raise ValueError("Solver TLE file differs from the selected orbit manifest")
    with np.load(archive_file, allow_pickle=False) as archive:
        orbit = Orbit(*(archive[f"{key}_{field}"] for field in ("t", "p", "v")))
    rows, audit, delta = compare(orbit, paired, indices, meta, args.interval_s)
    for row in rows:
        row["solver_ephemeris"] = key
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        write_csv(stage / "positions.csv", rows)
        write_csv(stage / "terminal_positions.csv", rows[-2:])
        orbit_label = f'{tle["requested_age_days"]}-day TLE' if tle else "POD"
        plot(stage / "comparison.png", rows, indices[0]*PERIOD, orbit_label)
        dump(stage / "comparison.json", dict(
            group=args.group, selected_frames=len(indices), paired_frames=len(paired["times"]),
            input_dir=str(source), observations_sha256=checksum,
            receiver_manifest_sha256=digest(source/"run_manifest.json"),
            orbit_archive_sha256=orbit_hash, solver_ephemeris=key, solver_tle=tle,
            height_m=meta["truth_llh"][2],
            reference_time_s=meta["start_s"], reference_utc=meta["start_utc"],
            intervals_s=args.interval_s, terminal_elapsed_s=rows[-1]["elapsed_s"],
            clock_truth={"bias_m": 0, "drift_mps": 0},
            solver="bounded joint WLS with profiled clock; same five grid starts and diagonal weights",
            range_and_doppler_epochs="range_time_s and time_s respectively; receive times",
            selected_frame_mask="status == ok and timing_status == ok for both models",
            terminal_old_minus_corrected=delta, geometry_truth_audit=audit,
            sources={name: digest(ROOT / name) for name in (
                "solve_light_time_comparison.py", "light_time_geometry.py", "positioning_joint.py",
                "solve_ntn_positions.py", "orbits.py", "common.py")}))
        stage.rename(out)
    print(json.dumps({"old_minus_corrected": delta, "terminal": rows[-2:]}, indent=2))


if __name__ == "__main__":
    main()
