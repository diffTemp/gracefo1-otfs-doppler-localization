"""Replay the existing joint solver with one-way clock terms added to decoded observations."""
import csv
import json
from pathlib import Path

import numpy as np

from common import C, FC, ROOT, digest, dump
from run_joint_simulation import DATA, GROUPS, PERIOD, load_age_orbits
from solve_ntn_positions import evaluate_positions, joint_observations, solve_track


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    original = ROOT / "results_ntn/full"
    output = ROOT / "results_ntn/oneway_clocks"
    manifest = json.loads((original / "positioning_manifest.json").read_text())
    if manifest["status"] != "complete" or manifest["parameters"]["carrier_hz"] != FC:
        raise ValueError("Expected completed baseline with the solver's carrier frequency")
    for item in manifest["sources"].values():
        if digest(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Baseline source has changed: " + item["path"])
    if digest(original / "positions.csv") != manifest["outputs"]["positions.csv"]:
        raise ValueError("Baseline positions have changed")
    with (original / "observations.csv").open(newline="") as stream:
        decoded = list(csv.DictReader(stream))
    with (original / "positions.csv").open(newline="") as stream:
        baseline = [row for row in csv.DictReader(stream) if row["method"] == "joint"]
    scene = json.loads((DATA / "pass.json").read_text())
    reference = scene["start_s"]
    schedule = manifest["elapsed_seconds_schedule"]
    orbits = load_age_orbits()
    all_rows, summaries = [], []
    clock = dict(terminal_bias_s=50e-6, satellite_bias_s=2e-6,
                 terminal_fractional_frequency=0.5e-6, satellite_fractional_frequency=0.01e-6)
    bias = clock["terminal_bias_s"] - clock["satellite_bias_s"]
    drift = clock["terminal_fractional_frequency"] - clock["satellite_fractional_frequency"]
    scenarios = {"linear": 0., "terminal_frequency_ramp": 1e-8 / 500.}
    for group in GROUPS:
        measurements = joint_observations(decoded, group, PERIOD)
        range_elapsed = measurements["range_times"] - reference
        freq_elapsed = measurements["times"] - reference
        range_position, _ = orbits[group].state(measurements["range_times"])
        freq_position, freq_velocity = orbits[group].state(measurements["times"])
        for scenario, rate in [("baseline", None), *scenarios.items()]:
            if scenario == "baseline":
                rows = [row for row in baseline if row["group"] == group]
            else:
                adjusted = dict(measurements,
                    pseudorange=measurements["pseudorange"] + C*(bias + drift*range_elapsed + .5*rate*range_elapsed**2),
                    frequency=measurements["frequency"] - FC*(drift + rate*freq_elapsed))
                rows = solve_track(group, "joint", adjusted, range_position, freq_position, freq_velocity,
                                   schedule, reference)
                evaluate_positions(rows, scene["truth_llh"])
                all_rows.extend(dict(scenario=scenario, **row) for row in rows)
            if [int(row["elapsed_s"]) for row in rows] != schedule:
                raise ValueError("Unexpected epoch schedule")
            errors = np.array([1000*float(row["horizontal_error_km"]) for row in rows if row["status"] == "ok"])
            summaries.append(dict(group=group, scenario=scenario, valid_epochs=len(errors),
                scheduled_epochs=len(rows), mean_horizontal_error_m=float(errors.mean()) if len(errors) else None,
                horizontal_rmse_m=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
                terminal_error_m=1000*float(rows[-1]["horizontal_error_km"]) if rows[-1]["status"] == "ok" else None))
    output.mkdir(exist_ok=True)
    write_rows(output / "positions.csv", all_rows)
    write_rows(output / "summary.csv", summaries)
    dump(output / "experiment.json", dict(clock=clock, reference_elapsed_s=0,
         terminal_fractional_frequency_slope_per_s=scenarios, carrier_hz=FC,
         model="Decoded observation replay at unchanged baseline measurement epochs; no IQ or time-tag perturbation",
         baseline_manifest_sha256=digest(original / "positioning_manifest.json"),
         script_sha256=digest(Path(__file__)), outputs={name:digest(output / name) for name in ("positions.csv","summary.csv")}))


if __name__ == "__main__":
    main()
