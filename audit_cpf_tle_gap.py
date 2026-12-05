"""Read-only baseline audit: source-node residuals, equal-frame orbit swaps and age sensitivity."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy.time import Time
from sgp4.io import verify_checksum

from common import C, FC, ROOT, digest, dump, geometry, point
from orbits import EPOCH, Orbit, propagate
from run_joint_simulation import DATA, PERIOD, load_age_orbits
from solve_ntn_positions import evaluate_positions, joint_observations, solve_track
from scipy.interpolate import make_interp_spline


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def read_cpf(path):
    lines = path.read_text().splitlines()
    header, target = lines[0].split(), lines[1].split()
    if header[1:3] != ["CPF", "2"] or header[-1] != "gracefo1" or target[3] != "43476" or target[19] != "0":
        raise ValueError("Unexpected identity, format or terrestrial frame")
    points = np.array([line.split()[2:8] for line in lines if line.startswith("10 0 ")], float)
    if np.any(points[:, 2]) or np.any(np.diff(points[:, 0]*86400 + points[:, 1]) != 120):
        raise ValueError("Unexpected leap flag or cadence")
    times = (points[:, 0] - Time(EPOCH).mjd)*86400 + points[:, 1]
    issued = datetime(*map(int, header[4:8]), tzinfo=timezone.utc)
    return times, points[:, 3:6], issued


def main():
    raw, baseline = ROOT/"data/raw", ROOT/"results_ntn/full"
    manifest = json.loads((baseline/"positioning_manifest.json").read_text())
    if manifest["status"] != "complete":
        raise ValueError("Incomplete baseline")
    for item in manifest["sources"].values():
        if digest(ROOT/item["path"]) != item["sha256"]:
            raise ValueError(f"Baseline changed: {item['path']}")
    meta = json.loads((DATA/"pass.json").read_text())
    for name, expected in meta["source_sha256"].items():
        if digest(raw/name) != expected:
            raise ValueError(f"Raw product changed: {name}")
    run = json.loads((baseline/"run_manifest.json").read_text())
    with (baseline/"observations.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    receivers = ("cpf", "tle1")
    groups = {key:{int(row["index"]):row for row in rows if row["group"] == key and
                   row["status"] == "ok" and row["timing_status"] == "ok"} for key in receivers}
    shared = sorted(groups["cpf"].keys() & groups["tle1"].keys())
    if not all(groups["cpf"][index]["input_iq_sha256"] == groups["tle1"][index]["input_iq_sha256"] for index in shared):
        raise ValueError("Unpaired IQ")
    reference = meta["start_s"]
    start = datetime.fromisoformat(meta["start_utc"])
    times = reference + PERIOD*np.array(run["selected_indices"])
    orbits = load_age_orbits()
    truth = orbits["pod"]
    truth_pos, truth_vel = truth.state(times)
    station = point(*meta["truth_llh"])
    true_range, true_rate = geometry(truth_pos, truth_vel, station)
    fine = orbits["tle1"].t
    audit = dict(shared_paired_frames=len(shared), launch_epochs=len(times), native_nodes={}, geometry={}, swaps={})
    for name, source in (("cpf", raw/meta["cpf_source"]), ("cpf_late", raw/"gracefo1_cpf_231231_36504.gfz")):
        nodes, positions, issued = read_cpf(source)
        if not issued < start or not nodes[5] < fine[0] < fine[-1] < nodes[-6]:
            raise ValueError("Missing CPF support or prediction issued too late")
        used = (times.min() <= nodes) & (nodes <= times.max())
        offsets = np.linalg.norm(positions[used] - truth.state(nodes[used])[0], axis=1)
        audit["native_nodes"][name] = dict(count=int(used.sum()), rms_m=rms(offsets),
            seconds_from_issue_hour=(start-issued).total_seconds(), sha256=digest(source), file=source.name)
        spline = make_interp_spline(nodes, positions, k=7)
        if name == "cpf_late":
            orbits[name] = Orbit(fine, spline(fine), spline(fine, 1))
    products = json.loads((raw/"space_track_gp_history_43476_20231231.json").read_text())
    eligible = [row for row in products if int(row["NORAD_CAT_ID"]) == 43476 and all(
        datetime.fromisoformat(row[key]).replace(tzinfo=timezone.utc) < start for key in ("CREATION_DATE", "EPOCH"))]
    newer = max(eligible, key=lambda row: row["EPOCH"])
    lines = (newer["TLE_LINE1"], newer["TLE_LINE2"])
    verify_checksum(*lines)
    orbits["tle_newer"] = Orbit(fine, *propagate(lines, fine, raw/"eopc04.1962-now"))
    audit["newer_tle"] = {key:newer[key] for key in ("GP_ID", "EPOCH", "CREATION_DATE")}
    for key in ("cpf", "tle1", "tle3", "tle7", "tle14", "cpf_late", "tle_newer"):
        positions, velocities = orbits[key].state(times)
        ranges, rates = geometry(positions, velocities, station)
        audit["geometry"][key] = dict(orbit_rms_m=rms(np.linalg.norm(positions-truth_pos, axis=1)),
            range_rms_m=rms(ranges-true_range), frequency_rms_hz=rms((rates-true_rate)*FC/C))
    for receiver in receivers:
        decoded = joint_observations([groups[receiver][index] for index in shared], receiver, PERIOD)
        models = ("cpf", "tle1", "cpf_late", "tle_newer") if receiver == "cpf" else receivers
        for model in models:
            range_states = orbits[model].state(decoded["range_times"])[0]
            freq_states, freq_vel = orbits[model].state(decoded["times"])
            fit = solve_track(model, "joint", decoded, range_states, freq_states, freq_vel,
                              manifest["elapsed_seconds_schedule"], reference)
            evaluate_positions(fit, meta["truth_llh"])
            if any(row["status"] != "ok" for row in fit):
                raise ValueError("Different sets of valid solution epochs")
            audit["swaps"][receiver+" -> "+model] = dict(epochs=len(fit),
                horizontal_rmse_m=rms([1000*row["horizontal_error_km"] for row in fit]),
                terminal_error_m=1000*fit[-1]["horizontal_error_km"])
    audit["script_sha256"] = digest(Path(__file__))
    dump(ROOT/"results_ntn/cpf_tle_audit/summary.json", audit)
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
