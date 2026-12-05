"""Replay the A-D TLE/CPF receivers on the same GRACE-FO-1 NTN captures."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import run_ntn_simulation as receiver
import numpy as np
from astropy import units as u
from astropy.time import Time
from astropy.utils import iers
from scipy.interpolate import make_interp_spline
from sgp4.io import verify_checksum

from common import ROOT, REF_LLH, digest, dump, geometry, point
from compare_gp_file import BASE, read_capture
from demo_ephemeris_errors import read_cpf, read_gnv, rtn_errors
from orbits import EPOCH, Orbit, propagate
from run_joint_simulation import PERIOD
from solve_ntn_positions import evaluate_positions, joint_observations, solve_track, validate_run

INPUT = ROOT / "data/age_nodes"
OUT = ROOT / "results_ntn/age_nodes"


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def load_predictions(sources, run):
    state = receiver.STATE
    scene = state["meta"]
    indices = run["selected_indices"]
    t0 = scene["start_s"]
    raw = ROOT / "data/raw"
    sec, ref_p, ref_v = read_gnv(raw/scene["truth_source"], Time(EPOCH),
                                 t0 + indices[0]*PERIOD, t0 + indices[-1]*PERIOD)
    fine = state["orbits"]["tle1"].t
    epochs = Time(EPOCH) + sec*u.s
    eop = raw/"eopc04.1962-now"
    samples, metrics = {}, {}
    for node, pair in sources["nodes"].items():
        for kind, info in pair.items():
            name = node + "_" + kind
            path = INPUT/info["file"]
            if digest(path) != info["sha256"]:
                raise ValueError(f"Changed source for {name}")
            if kind == "tle":
                lines = path.read_text().splitlines()
                verify_checksum(*lines)
                samples[name] = propagate(lines, sec, eop)
                p, v = propagate(lines, fine, eop)
            else:
                pn, vn, nodes, xyz, _ = read_cpf(path, Time(EPOCH), sec)
                samples[name] = pn, vn
                if not nodes[4] < fine[0] < fine[-1] < nodes[-5]:
                    raise ValueError(f"Insufficient CPF coverage for {name}")
                # Use exactly the existing CPF interpolation for receiver precompensation and fitting.
                spline = make_interp_spline(nodes, xyz, k=7)
                p, v = spline(fine), spline(fine, 1)
            orbit = Orbit(fine, p, v)
            state["orbits"][name] = orbit
            state["reference"][name] = float(geometry(*orbit.state(t0), point(*REF_LLH))[0])
            metrics[name] = dict(node=node, product=kind.upper(), age_h=info["age_h"],
                                 native_orbit_epochs=len(sec))
    iers.conf.auto_download = False
    with iers.earth_orientation_table.set(iers.IERS_B.open(str(eop))):
        residuals = rtn_errors(epochs, (ref_p, ref_v), samples)
    for name, (dr, dv, _, _) in residuals.items():
        metrics[name].update(orbit_3d_rmse_m=rms(np.linalg.norm(dr, axis=1)),
                            along_track_rmse_m=rms(dr[:, 1]), velocity_3d_rmse_m_s=rms(np.linalg.norm(dv, axis=1)))
    return metrics


def decode_frame(index):
    state = receiver.STATE
    launch, iq, arrival, checksum = read_capture(index)
    rows = []
    for name in state["comparison_names"]:
        try:
            obs = state["measure_joint"](iq, arrival, state["orbits"][name], state["waveform"],
                                         state["reference"][name], launch)
        except (ValueError, AssertionError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            obs = dict(status="receiver_failed", message=str(exc), input_iq_sha256=checksum)
        if obs["input_iq_sha256"] != checksum:
            raise ValueError(f"Receiver input differs at {index} for {name}")
        rows.append(dict(index=index, launch_s=launch, group=name, **obs))
    return rows


def plot_positions(rows, summaries):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.3), sharex=True, sharey=True, constrained_layout=True)
    for node, ax in zip("ABCD", axes.flat):
        for kind, color in (("tle", "#b15416"), ("cpf", "#007468")):
            key = f"{node}_{kind}"
            points = sorted((r for r in rows if r["group"] == key), key=lambda r: r["elapsed_s"])
            err = [r["horizontal_error_km"]*1000 if r["status"] == "ok" else np.nan for r in points]
            ax.plot([r["elapsed_s"] for r in points], err, color=color, lw=1.6,
                    label=f"{kind.upper()}   {summaries[key]['age_h']:.2f} h")
        ax.set_title(f"Node {node}")
        ax.set_yscale("log")
        ax.grid(axis="y", which="major", alpha=.24)
        ax.legend(fontsize=9)
    fig.supxlabel("Seconds from pass start")
    fig.supylabel("Horizontal position error (m)")
    fig.suptitle("GRACE-FO-1  |  Wuhan, 1 January 2024  |  Joint range and Doppler")
    fig.savefig(OUT/"horizontal_errors.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    sources = json.loads((INPUT/"sources.json").read_text())
    run = json.loads((BASE/"run_manifest.json").read_text())
    validate_run(BASE, run)
    solution = json.loads((BASE/"positioning_manifest.json").read_text())
    if solution["status"] != "complete" or digest(BASE/"positions.csv") != solution["outputs"]["positions.csv"]:
        raise ValueError("Baseline positions are incomplete")
    OUT.mkdir(exist_ok=True)
    receiver.initialize(OUT, run["channel_config"], run["signature_sha256"], [], run["range_source"])
    state = receiver.STATE
    metrics = load_predictions(sources, run)
    state["comparison_names"] = list(metrics)
    indices = run["selected_indices"]
    decoded = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for i, rows in enumerate(pool.map(decode_frame, indices, chunksize=4), 1):
            decoded.extend(rows)
            if i % 200 == 0:
                print(f"Decoded {i}/{len(indices)} captures", flush=True)
    receiver.write_csv(OUT/"observations.csv", decoded)
    schedule = solution["elapsed_seconds_schedule"]
    positions = []
    for name, summary in metrics.items():
        a = joint_observations(decoded, name, PERIOD)
        orbit = state["orbits"][name]
        pr, _ = orbit.state(a["range_times"])
        pf, vf = orbit.state(a["times"])
        rows = solve_track(name, "joint", a, pr, pf, vf, schedule, state["meta"]["start_s"])
        evaluate_positions(rows, state["meta"]["truth_llh"])
        if [r["elapsed_s"] for r in rows] != schedule:
            raise ValueError(f"Incomplete solution schedule for {name}")
        valid = [r for r in rows if r["status"] == "ok"]
        summary.update(paired_valid_frames=len(a["good"]), valid_epochs=len(valid), scheduled_epochs=len(schedule),
                       horizontal_rmse_m=rms([r["horizontal_error_km"]*1000 for r in valid]) if valid else None)
        positions.extend(rows)
    with (BASE/"positions.csv").open(newline="") as f:
        baseline = {(r["group"], int(r["elapsed_s"])):r for r in csv.DictReader(f) if r["method"] == "joint"}
    for r in positions:
        if r["group"] in ("C_cpf", "C_tle"):
            old = baseline["cpf" if r["group"] == "C_cpf" else "tle1", r["elapsed_s"]]
            if r["status"] != old["status"] or (r["status"] == "ok" and
                    abs(r["horizontal_error_km"] - float(old["horizontal_error_km"])) > 1e-5):
                raise ValueError("Node C disagrees with the independently run full baseline")
    receiver.write_csv(OUT/"positions.csv", positions)
    receiver.write_csv(OUT/"summary.csv", list(metrics.values()))
    plot_positions(positions, metrics)
    dump(OUT/"manifest.json", dict(verified_captures=len(indices), schedule=schedule,
         run_sha256=digest(BASE/"run_manifest.json"), source_manifest_sha256=digest(INPUT/"sources.json"),
         orbit_reference="native GNV1B seconds within selected frame window",
         software={p:digest(ROOT/p) for p in ("compare_age_nodes.py", "compare_gp_file.py", "demo_ephemeris_errors.py")},
         outputs={f:digest(OUT/f) for f in ("summary.csv", "positions.csv", "observations.csv", "horizontal_errors.png")}))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
