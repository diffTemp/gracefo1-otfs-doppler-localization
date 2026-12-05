"""Score Wuhan 2/4 GHz OTFS frequency measurements, including matched successful frames."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from common import C, ROOT, digest, dump, point
from light_time_geometry import light_time_geometry
from orbits import Orbit


GROUP = "tle1"
DATA = ROOT / "data/tle_age_comparison"


def stats(errors):
    values = np.array(errors, dtype=float)
    if values.size == 0:
        return {"count": 0}
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite frequency error")
    return dict(count=len(values), bias_hz=float(values.mean()),
                rmse_hz=float(np.sqrt(np.mean(values**2))),
                std_hz=float(values.std()), median_abs_hz=float(np.median(abs(values))),
                p95_abs_hz=float(np.percentile(abs(values), 95)),
                max_abs_hz=float(np.max(abs(values))))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def score(directory, carrier, pod, station):
    run = load_json(directory / "run_manifest.json")
    signature = run["signature"]
    if (run["status"] != "complete" or run["groups"] != [GROUP]
            or signature["carrier_hz"] != carrier or not run["is_full_run"]
            or run["range_source"] != "dd_pilot"
            or run["channel_config"]["propagation_geometry"] != "light_time"):
        raise ValueError(f"Unexpected configuration in {directory}")
    for name in ("channel_metrics.csv", "observations.csv", "measurement_summary.json"):
        if digest(directory / name) != run["outputs"][name]:
            raise ValueError(f"Hash mismatch for {directory / name}")
    data_files = {k: v for k, v in signature["files"].items() if k.startswith("data/")}
    for file in (DATA / "orbits.npz", DATA / "pass.json"):
        if digest(file) != data_files[file.relative_to(ROOT).as_posix()]:
            raise ValueError(f"Truth inputs differ from receiver run: {file}")
    channels = load_csv(directory / "channel_metrics.csv")
    rows = load_csv(directory / "observations.csv")
    ids = run["selected_indices"]
    if (not all(r["group"] == GROUP for r in rows) or
            [int(r["index"]) for r in rows] != ids or len(set(ids)) != len(ids) or
            [int(r["index"]) for r in channels] != ids):
        raise ValueError("Observations or channel records do not cover the declared schedule")
    valid = [r for r in rows if r["status"] == "ok"]
    times = np.array([float(r["time_s"]) for r in valid])
    observed = np.array([float(r["observed_hz"]) for r in valid])
    rate = light_time_geometry(pod, times, station)[2] if len(valid) else np.empty(0)
    errors = observed + (carrier / C) * rate
    metrics = stats(errors)
    summary = load_json(directory / "measurement_summary.json")["groups"][GROUP]
    if summary["frequency_valid"] != len(valid) or summary["requested_frames"] != len(rows):
        raise ValueError("Frequency sample count differs from measurement summary")
    if valid:
        for key in ("rmse", "bias", "median_abs", "max_abs"):
            if not np.isclose(metrics[key+"_hz"], summary["frequency_error_hz"][key],
                              atol=1e-7, rtol=0):
                raise ValueError(f"Frequency {key} differs from measurement summary")
    config = {k: v for k, v in run["channel_config"].items() if k != "carrier_hz"}
    controls = {k: signature[k] for k in ("waveform_case", "sample_rate_hz", "frame_period_s",
                                          "min_elevation_deg", "reference_llh", "range_estimator",
                                          "groups", "packages")}
    controls.update(channel=config, data=data_files)
    schedule = [(r["index"], r["launch_s"], r["channel_seed"], r["awgn_seed"]) for r in channels]
    by_frame = {int(r["index"]): error for r, error in zip(valid, errors, strict=True)}
    return controls, schedule, by_frame, dict(carrier_hz=carrier,
        measurements_sha256=run["outputs"]["observations.csv"], all_valid=metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    with np.load(DATA / "orbits.npz", allow_pickle=False) as archive:
        pod = Orbit(*(archive["pod_"+k] for k in ("t", "p", "v")))
    station = point(*load_json(DATA / "pass.json")["truth_llh"])
    controls2, schedule2, errors2, result2 = score(args.baseline, 2e9, pod, station)
    controls4, schedule4, errors4, result4 = score(args.candidate, 4e9, pod, station)
    if controls2 != controls4 or schedule2 != schedule4:
        raise ValueError("Input, channel, sample rate, seed or schedule changed between runs")
    common = sorted(errors2.keys() & errors4.keys())
    for result, errors in ((result2, errors2), (result4, errors4)):
        result["common_valid"] = stats([errors[i] for i in common])
    output = dict(group=GROUP, geometry="light_time",
                  error_hz="observed_hz + (carrier_hz / c) * POD_range_rate_at_frequency_receive_time",
                  attempted=len(schedule2), common_valid=len(common),
                  only_2ghz_valid=len(errors2)-len(common), only_4ghz_valid=len(errors4)-len(common),
                  neither_valid=len(schedule2)-len(errors2.keys() | errors4.keys()),
                  waveform_case=controls2["waveform_case"], sample_rate_hz=controls2["sample_rate_hz"],
                  channel_config=controls2["channel"], baseline=result2, candidate=result4)
    destination = args.candidate / "carrier_doppler_comparison.json"
    dump(destination, output)
    print(destination)
    print(json.dumps({"2_GHz": result2, "4_GHz": result4}, indent=2))


if __name__ == "__main__":
    main()
