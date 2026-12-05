"""Compare a matched GP JSON with the 1-day TLE on the frozen GRACE-FO-1 IQ."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import run_ntn_simulation as receiver
import numpy as np
from astropy import units as units
from astropy.coordinates import CartesianDifferential, CartesianRepresentation, ITRS, TEME
from astropy.time import Time
from astropy.utils import iers
from sgp4 import exporter, omm
from sgp4.api import Satrec, WGS72
from sgp4.conveniences import sat_epoch_datetime
from sgp4.io import verify_checksum

from common import ROOT, REF_LLH, digest, dump, geometry, point
from ntn_channel import generate_ntn
from orbits import EPOCH, Orbit
from run_joint_simulation import DATA, GROUPS, PERIOD
from solve_ntn_positions import evaluate_positions, joint_observations, solve_track


BASE = ROOT / "results_ntn/full"


def utc(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def ephemeris(path, info, times, start):
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    records = records if isinstance(records, list) else [records]
    matches = [row for row in records if int(row["NORAD_CAT_ID"]) == 43476
               and abs((utc(row["EPOCH"])-utc(info["epoch_utc"])).total_seconds()) <= .001
               and row.get("OBJECT_ID") == "2018-047A"
               and (not row.get("CREATION_DATE") or utc(row["CREATION_DATE"]) <= start)]
    if len(matches) != 1:
        raise ValueError("Need exactly one matching GRACE-FO-1 GP record at the baseline TLE epoch")
    fields = dict(matches[0])
    for name, expected in dict(CENTER_NAME="EARTH", REF_FRAME="TEME", TIME_SYSTEM="UTC", MEAN_ELEMENT_THEORY="SGP4").items():
        if fields.get(name, expected) != expected:
            raise ValueError(f"Unsupported {name}")
    fields["EPOCH"] = utc(fields["EPOCH"]).replace(tzinfo=None).isoformat(timespec="microseconds")
    sat = Satrec()
    omm.initialize(sat, fields, WGS72)
    epochs = Time(EPOCH) + times*units.s
    status, positions, velocities = sat.sgp4_array(epochs.jd1, epochs.jd2)
    if np.any(status):
        raise ValueError("SGP4 propagation failed")
    teme = TEME(CartesianRepresentation(positions.T*units.km,
                differentials=CartesianDifferential(velocities.T*units.km/units.s)), obstime=epochs)
    iers.conf.auto_download = False
    with iers.earth_orientation_table.set(iers.IERS_B.open(str(ROOT/"data/raw/eopc04.1962-now"))):
        states = teme.transform_to(ITRS(obstime=epochs)).cartesian
    return Orbit(times, states.xyz.to_value(units.m).T, states.differentials["s"].d_xyz.to_value(units.m/units.s).T)


def read_capture(index):
    state = receiver.STATE
    launch = state["meta"]["start_s"] + index*PERIOD
    record = json.loads((BASE/"frames"/f"{index:05d}.json").read_text())
    if record["generation_status"] != "ok":
        raise ValueError("Missing baseline IQ")
    saved = BASE/"iq"/f"frame_{index:05d}.npz"
    if saved.is_file():
        with np.load(saved) as archive:
            iq, arrival = archive["iq"], float(archive["t0_s"])
    else:
        iq, arrival, _ = generate_ntn(index, launch, state["waveform"], state["orbits"]["pod"],
            state["truth"], [state["orbits"][key] for key in GROUPS], state["reference"]["pod"],
            state["config"], state["meta"]["start_s"])
    checksum = hashlib.sha256(iq.tobytes()).hexdigest()
    if checksum != record["input_iq_sha256"] or arrival != record["t0_s"]:
        raise ValueError(f"IQ or capture epoch differs from baseline at frame {index}")
    return launch, iq, arrival, checksum


def decode(index):
    state = receiver.STATE
    launch, iq, arrival, checksum = read_capture(index)
    try:
        measurement = state["measure_joint"](iq, arrival, state["orbits"]["gp"], state["waveform"],
                                             state["reference"]["gp"], launch)
    except (ValueError, AssertionError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        measurement = dict(status="receiver_failed", message=str(error), input_iq_sha256=checksum)
    return dict(index=index, group="gp", launch_s=launch, **measurement)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, help="Original archived GP JSON; omit only for TLE round-trip control")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    control = args.file is None
    incoming = None if control else json.loads(args.file.read_text(encoding="utf-8-sig"))
    ethz = isinstance(incoming, dict) and "results" in incoming
    source_kind = ("local TLE round-trip" if control else
                   "independently downloaded ETH Zurich archive; GP encoded as TLE, normalized to JSON"
                   if ethz else "archived GP JSON")
    out = ROOT/"results_ntn"/("gp_format_control" if control else "gp_archive_"+digest(args.file)[:12])
    out.mkdir(exist_ok=True)
    run = json.loads((BASE/"run_manifest.json").read_text())
    solution = json.loads((BASE/"positioning_manifest.json").read_text())
    for path, checksum in run["signature"]["files"].items():
        if digest(ROOT/path) != checksum:
            raise ValueError(f"Changed input: {path}")
    if solution["status"] != "complete" or digest(BASE/"positions.csv") != solution["outputs"]["positions.csv"]:
        raise ValueError("Incomplete or altered baseline")
    receiver.initialize(out, run["channel_config"], run["signature_sha256"], [], run["range_source"])
    state = receiver.STATE
    meta = state["meta"]
    info = meta["selected_tles"]["tle1"]
    path = args.file or out/"tle_derived_gp.json"
    if control:
        dump(path, exporter.export_omm(Satrec.twoline2rv(*info["lines"], WGS72), "GRACE-FO-1"))
    elif ethz:
        (out/"ethz_response.json").write_bytes(args.file.read_bytes())
        candidates = []
        for record in incoming["results"]:
            first, second = record["norad_str"].splitlines()[-2:]
            verify_checksum(first, second)
            satellite = Satrec.twoline2rv(first, second, WGS72)
            if satellite.satnum == 43476 and abs((sat_epoch_datetime(satellite)-utc(info["epoch_utc"])).total_seconds()) <= .001:
                candidates.append((record["id"], exporter.export_omm(satellite, "GRACE-FO-1")))
        if len(candidates) != 1:
            raise ValueError("Missing or ambiguous matched ETH archive record")
        path = out/"ethz_gp_normalized.json"
        dump(path, candidates[0][1])
    else:
        snapshot = out/"archived_gp.json"
        snapshot.write_bytes(path.read_bytes())
        path = snapshot
    tle = state["orbits"]["tle1"]
    gp = ephemeris(path, info, tle.t, utc(meta["start_utc"]))
    state["orbits"]["gp"] = gp
    reference = meta["start_s"]
    state["reference"]["gp"] = float(geometry(*gp.state(reference), point(*REF_LLH))[0])
    indices = run["selected_indices"]
    from multiprocessing import get_context
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("fork")) as pool:
        decoded = list(pool.map(decode, indices, chunksize=8))
    receiver.write_csv(out/"observations.csv", decoded)
    samples = joint_observations(decoded, "gp", PERIOD)
    positions, _ = gp.state(samples["range_times"])
    freq_pos, freq_vel = gp.state(samples["times"])
    schedule = solution["elapsed_seconds_schedule"]
    rows = solve_track("gp", "joint", samples, positions, freq_pos, freq_vel, schedule, reference)
    evaluate_positions(rows, meta["truth_llh"])
    receiver.write_csv(out/"positions.csv", rows)
    with (BASE/"positions.csv").open() as stream:
        baseline = [row for row in csv.DictReader(stream) if row["method"] == "joint" and row["group"] == "tle1"]
    times = reference + PERIOD*np.array(indices)
    truth = state["orbits"]["pod"].state(times)[0]
    arrays = {name:orbit.state(times)[0] for name, orbit in (("gp", gp), ("tle", tle))}
    summary = dict(source=source_kind, original_sha256=None if control else digest(args.file),
        file_sha256=digest(path), epoch_utc=info["epoch_utc"], age_days=info["age_days"],
        verified_iq_frames=len(indices), gp_tle_max_separation_m=float(np.max(np.linalg.norm(arrays["gp"]-arrays["tle"], axis=1))))
    if ethz:
        summary.update(ethz_record_id=candidates[0][0],
            url="https://satdb.ethz.ch/api/satellitedata/?norad-id=43476&start-datetime=20231230T0000&end-datetime=20240101T0634&without-frequency-data=True")
    for name, result in (("gp", rows), ("tle", baseline)):
        valid = [row for row in result if row["status"] == "ok"]
        if [int(row["elapsed_s"]) for row in valid] != schedule:
            raise ValueError("Different valid positioning epoch set; paired comparison required")
        errors = np.array([float(row["horizontal_error_km"])*1000 for row in valid])
        summary[name] = dict(valid_epochs=len(valid), valid_frames=int(valid[-1]["observation_count"]),
             horizontal_mean_m=float(errors.mean()), horizontal_rmse_m=float(np.sqrt(np.mean(errors**2))),
             terminal_error_m=float(errors[-1]), orbit_3d_rmse_m=float(np.sqrt(np.mean(np.sum((arrays[name]-truth)**2,axis=1)))))
    dump(out/"summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
